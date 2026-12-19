"""Dual-tier associative memory (SOMA v8): O(d) Conv-DeltaNet + Zero-Bleed Sparsemax Episodic KV Bank.

  GatedDeltaFastWeights   Tier-1 O(d) linear working scratchpad with multi-scale retention (half-lives 8..1024),
                          3-tap causal key/query mixing, exact parallel Schur-complement WY solve (training),
                          and exact O(1) single-step recurrence (cached autoregressive decoding).
  EpisodicLSRMemory       Tier-2 O(e^d) non-parametric Key-Value Episodic DenseAM using zero-bleed Temporal
                          Asymmetric Sparsemax (or Epanechnikov LSR2). Fine-grained 16-token chunks are
                          compressed into unit-RMS keys and values stored in a padding-safe FIFO bank outside
                          the 5M param cap, with loop-invariant precomputation (`EpisodicReadCache`) and
                          zero GPU->CPU syncs.
  PBWMWorkingMemory       Optional prefrontal registers (off by default in v8).

All mechanisms are strictly causal, ignore padding, isolate packed documents at `<BOS>`, and support exact
incremental caching during generation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, List, NamedTuple, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .primitives import CorticalColumnLinear, RMSNorm, causal_conv3, masked_sparsemax, unit_rms

_RESET_LOG_DECAY = -40.0
_COMPILED_DELTA_REC: Any = None
_COMPILED_LSR2_KERNEL: Any = None
_COMPILED_MEM_DYNAMIC: Optional[bool] = None


def disable_compiled_memory_kernels() -> None:
    """Restore eager memory kernels (avoids recompilation churn on variable-length stages like Stage 1B Imprinting)."""
    global _COMPILED_DELTA_REC, _COMPILED_LSR2_KERNEL, _COMPILED_MEM_DYNAMIC
    _COMPILED_DELTA_REC = None
    _COMPILED_LSR2_KERNEL = None
    _COMPILED_MEM_DYNAMIC = None


def enable_compiled_memory_kernels(dynamic: bool = True) -> None:
    """Compile pure-tensor DeltaNet recurrence & Episodic LSR2 kernels.

    `_delta_chunk_recurrence` always uses `dynamic=False` because symbolic `chunk_size` triggers SymPy
    RecursionError on `(-seq_len) % chunk_size` inside the 2x2 Schur inversion loop.
    """
    global _COMPILED_DELTA_REC, _COMPILED_LSR2_KERNEL, _COMPILED_MEM_DYNAMIC
    if _COMPILED_DELTA_REC is None or _COMPILED_MEM_DYNAMIC != dynamic:
        _COMPILED_DELTA_REC = torch.compile(_delta_chunk_recurrence, dynamic=False)
        _COMPILED_LSR2_KERNEL = torch.compile(_lsr2_retrieve_kernel, dynamic=dynamic)
        _COMPILED_MEM_DYNAMIC = dynamic


def _delta_chunk_recurrence(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_alpha: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    chunk_size: int,
    tril_mask: torch.Tensor,
    strict_tril_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    seq_len = q.shape[2]
    c = chunk_size
    pad = (-seq_len) % c
    if pad:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        log_alpha = F.pad(log_alpha, (0, pad))
        beta = F.pad(beta, (0, pad))

    n_chunks = (seq_len + pad) // c
    q_c = q.unflatten(2, (n_chunks, c))
    k_c = k.unflatten(2, (n_chunks, c))
    v_c = v.unflatten(2, (n_chunks, c))
    la_c = log_alpha.unflatten(2, (n_chunks, c))
    b_c = beta.unflatten(2, (n_chunks, c))

    g = la_c.cumsum(dim=-1)
    diff = (g.unsqueeze(-1) - g.unsqueeze(-2)).clamp(max=0.0)
    decay = torch.exp(diff) * tril_mask

    b = b_c.unsqueeze(-1)
    exp_g = torch.exp(g).unsqueeze(-1)

    a = (b * (decay * strict_tril_mask)) * (k_c @ k_c.transpose(-1, -2))
    inv_l = _invert_unit_lower_triangular(a)
    u0 = inv_l @ (b * v_c)
    w0 = inv_l @ (b * exp_g * k_c)

    g_end = g[..., -1:]
    decay_end = torch.exp(g_end).unsqueeze(-1)
    k_end = torch.exp((g_end - g).clamp(max=0.0)).unsqueeze(-1) * k_c

    u_chunks: List[torch.Tensor] = []
    s_chunks: List[torch.Tensor] = []
    for idx in range(n_chunks):
        s_chunks.append(state)
        u_i = u0[:, :, idx] - w0[:, :, idx] @ state.transpose(-1, -2)
        u_chunks.append(u_i)
        state = decay_end[:, :, idx] * state + u_i.transpose(-1, -2) @ k_end[:, :, idx]

    u_all = torch.stack(u_chunks, dim=2)
    s_all = torch.stack(s_chunks, dim=2)

    carried = exp_g * (q_c @ s_all.transpose(-1, -2))
    intra = (decay * (q_c @ k_c.transpose(-1, -2))) @ u_all
    out = (carried + intra).flatten(2, 3)[:, :, :seq_len, :]
    return out, state


def _lsr2_retrieve_kernel(
    u: torch.Tensor,
    key_bank: torch.Tensor,
    val_bank: torch.Tensor,
    read_mask: torch.Tensor,
    raw_beta_ep: torch.Tensor,
    d_model: int,
    ep_gain: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    dtype = u.dtype
    is_4d = u.ndim == 4
    k_d = key_bank.to(dtype)
    v_d = val_bank.to(dtype)

    if is_4d:
        bsz, k_c, seq_l, dim = u.shape
        u_flat = u.reshape(bsz, k_c * seq_l, dim)
        dot = torch.bmm(u_flat, k_d.transpose(1, 2)).view(bsz, k_c, seq_l, -1).float()
        u_sq = u.float().pow(2).sum(dim=-1, keepdim=True)
        k_sq = key_bank.float().pow(2).sum(dim=-1)[:, None, None, :]
        mask = read_mask[:, None, :, :]
    else:
        dot = torch.bmm(u, k_d.transpose(1, 2)).float()
        u_sq = u.float().pow(2).sum(dim=-1, keepdim=True)
        k_sq = key_bank.float().pow(2).sum(dim=-1).unsqueeze(1)
        mask = read_mask

    beta = F.softplus(raw_beta_ep).float().clamp(min=0.25, max=16.0)
    d_bar = ((u_sq + k_sq) * 0.5 - dot).clamp(min=0.0) / float(d_model)
    r = F.relu(1.0 - beta * d_bar).masked_fill(~mask, 0.0)
    denom = 1.0 + r.pow(2).sum(dim=-1, keepdim=True)
    w = (r / denom).to(dtype)

    if is_4d:
        delta = torch.bmm(w.reshape(bsz, k_c * seq_l, -1), v_d).view(bsz, k_c, seq_l, dim)
        if ep_gain is not None:
            delta = delta * ep_gain.to(dtype)
    else:
        delta = torch.bmm(w, v_d)
        if ep_gain is not None:
            delta = delta * ep_gain.to(dtype)

    valid_slots = mask.float().sum().clamp(min=1.0)
    activity = (r.detach() > 0).float().sum() / valid_slots
    return delta, activity


@dataclass
class SOMAState:
    """Memory content after some prefix of the stream. Disabled mechanisms leave their fields as None."""

    fast_weights: Optional[torch.Tensor] = None  # (B, H, D/H, D/H) float32
    slots: Optional[torch.Tensor] = None         # (B, S, D)
    ep_keys: Optional[torch.Tensor] = None       # (B, Cap, D) unit-RMS episode keys (float32)
    ep_vals: Optional[torch.Tensor] = None       # (B, Cap, D) episode values (float32)
    ep_valid: Optional[torch.Tensor] = None      # (B, Cap) bool
    ep_pos: Optional[torch.Tensor] = None        # (B, Cap) int64 monotonic episode timestamp (0 = empty)
    ep_step: Optional[torch.Tensor] = None       # (B,) int64 monotonic episode clock

    def _map(self, fn: Callable[[torch.Tensor], torch.Tensor]) -> "SOMAState":
        return SOMAState(
            fast_weights=None if self.fast_weights is None else fn(self.fast_weights),
            slots=None if self.slots is None else fn(self.slots),
            ep_keys=None if self.ep_keys is None else fn(self.ep_keys),
            ep_vals=None if self.ep_vals is None else fn(self.ep_vals),
            ep_valid=None if self.ep_valid is None else fn(self.ep_valid),
            ep_pos=None if self.ep_pos is None else fn(self.ep_pos),
            ep_step=None if self.ep_step is None else fn(self.ep_step),
        )

    def detach(self) -> "SOMAState":
        return self._map(lambda t: t.detach())

    def to(self, device: torch.device) -> "SOMAState":
        return self._map(lambda t: t.to(device))

    def expand(self, batch_size: int) -> "SOMAState":
        """Repeat a single-sample state for `batch_size` parallel branches."""
        return self._map(lambda t: t if t.shape[0] == batch_size else t.expand(batch_size, *t.shape[1:]))

    @classmethod
    def stack(cls, states: List["SOMAState"]) -> "SOMAState":
        """Concatenate a list of batch-size-1 states along dim 0 (used by batched multi-prompt rollouts)."""
        def _cat(attr: str) -> Optional[torch.Tensor]:
            vals = [getattr(s, attr) for s in states]
            if any(v is None for v in vals):
                return None
            return torch.cat(vals, dim=0)

        return cls(
            fast_weights=_cat("fast_weights"),
            slots=_cat("slots"),
            ep_keys=_cat("ep_keys"),
            ep_vals=_cat("ep_vals"),
            ep_valid=_cat("ep_valid"),
            ep_pos=_cat("ep_pos"),
            ep_step=_cat("ep_step"),
        )


@dataclass
class DeltaCache:
    """Exact O(1) incremental state for one GatedDeltaFastWeights module."""

    fast_weights: torch.Tensor                  # (N, H, D/H, D/H) float32
    q_conv: Optional[torch.Tensor] = None       # (N, 2, D)
    k_conv: Optional[torch.Tensor] = None       # (N, 2, D)


@dataclass
class EpisodicCache:
    """Exact incremental chunk-accumulation state for Temporal Asymmetric Episodic DAM."""

    ep_keys: torch.Tensor                       # (B, Cap, D) float32
    ep_vals: torch.Tensor                       # (B, Cap, D) float32
    ep_valid: torch.Tensor                      # (B, Cap) bool
    pending_x: torch.Tensor                     # (B, r, D) where 0 <= r < chunk_size
    ep_pos: Optional[torch.Tensor] = None       # (B, Cap) int64
    ep_step: Optional[torch.Tensor] = None      # (B,) int64
    pending_valid: Optional[torch.Tensor] = None  # (B, r) bool


@dataclass
class EpisodicReadCache:
    """Loop-invariant tensors precomputed once per forward pass for multi-head Temporal Sparsemax retrieval."""

    k_rot: torch.Tensor                         # (B, H, M, Dh) float32
    v_h: torch.Tensor                           # (B, H, M, Dh) act dtype
    t_cos: Optional[torch.Tensor]               # (B, 1, 1, T, rot_dim//2) float32
    t_sin: Optional[torch.Tensor]               # (B, 1, 1, T, rot_dim//2) float32
    recency_penalty: torch.Tensor               # (B, 1, 1, T, M) float32
    adj_f: Optional[torch.Tensor]               # (B, 1, 1, 1, M-1) float32
    vis_next: Optional[torch.Tensor]            # (B, 1, 1, T, M-1) float32


class MemoryResult(NamedTuple):
    hidden: torch.Tensor
    state: SOMAState
    surprise_lr: torch.Tensor
    slot_write: torch.Tensor
    ep_key_bank: Optional[torch.Tensor] = None   # (B, M, D) for looped episodic reads
    ep_val_bank: Optional[torch.Tensor] = None   # (B, M, D) for looped episodic reads
    ep_read_mask: Optional[torch.Tensor] = None  # (B, T, M) bool (causal & doc-isolated)
    ep_bank_pos: Optional[torch.Tensor] = None   # (B, M) int64 episode timestamps
    ep_tok_pos: Optional[torch.Tensor] = None    # (B, T) int64 token episode clock
    ep_bank_valid: Optional[torch.Tensor] = None # (B, M) bool valid slots in bank
    delta_cache: Optional[DeltaCache] = None
    ep_cache: Optional[EpisodicCache] = None
    ep_read_cache: Optional[EpisodicReadCache] = None


def _masked_mean(values: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    values = values.detach().float()
    if mask is None:
        return values.mean()
    mask = mask.expand_as(values)
    return (values * mask).sum() / mask.sum().clamp(min=1.0)


def _invert_unit_lower_triangular(a: torch.Tensor) -> torch.Tensor:
    """Exact inverse of `(I + a)` for strictly lower triangular `a: (..., C, C)` via 2x2 Schur inversion."""
    c = a.shape[-1]
    if c & (c - 1) != 0:
        eye = torch.eye(c, device=a.device, dtype=a.dtype)
        return torch.linalg.solve_triangular(eye + a, eye.expand_as(a), upper=False, unitriangular=True)

    lead = a.shape[:-2]
    n = a[..., 0, 0].numel()
    a_flat = a.reshape(n, c, c)
    inv = torch.ones((n, c, 1, 1), device=a.device, dtype=a.dtype)
    bs = 1
    while bs < c:
        n_pairs = c // (2 * bs)
        inv_pairs = inv.view(n, n_pairs, 2, bs, bs)
        inv_11 = inv_pairs[:, :, 0]
        inv_22 = inv_pairs[:, :, 1]
        a_grid = a_flat.view(n, n_pairs, 2, bs, n_pairs, 2, bs)
        l_21 = torch.diagonal(a_grid[:, :, 1, :, :, 0, :], dim1=1, dim2=3).movedim(-1, 1)
        inv_21 = -l_21 if bs == 1 else -(inv_22 @ l_21 @ inv_11)
        top = torch.cat([inv_11, torch.zeros_like(inv_11)], dim=-1)
        bot = torch.cat([inv_21, inv_22], dim=-1)
        inv = torch.cat([top, bot], dim=-2)
        bs *= 2
    return inv.reshape(*lead, c, c)


class GatedDeltaFastWeights(nn.Module):
    """Multi-scale Delta-rule fast weights: O(d) capacity, O(T) training, and O(1) incremental decoding."""

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 8,
        chunk_size: int = 64,
        min_halflife: float = 8.0,
        max_halflife: float = 1024.0,
        use_mem_conv: bool = True,
        use_post_norm: bool = False,
        n_columns: int = 1,
        tract_rank: int = 0,
        use_column_mix: bool = True,
    ) -> None:
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by mem_heads")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.chunk_size = max(4, int(chunk_size))
        self.use_mem_conv = bool(use_mem_conv)

        self.norm = RMSNorm(d_model)
        self.q_proj = CorticalColumnLinear(d_model, d_model, n_columns, tract_rank)
        self.k_proj = CorticalColumnLinear(d_model, d_model, n_columns, tract_rank)
        self.v_proj = CorticalColumnLinear(d_model, d_model, n_columns, tract_rank)
        self.o_proj = CorticalColumnLinear(d_model, d_model, n_columns, tract_rank, mix_input=use_column_mix)

        if self.use_mem_conv:
            self.q_conv = nn.Parameter(torch.zeros(3, d_model))
            self.k_conv = nn.Parameter(torch.zeros(3, d_model))
            with torch.no_grad():
                self.q_conv[0].fill_(1.0)
                self.k_conv[0].fill_(1.0)
        else:
            self.q_conv = self.k_conv = None

        self.alpha_proj = nn.Linear(d_model, n_heads)
        self.beta_proj = nn.Linear(d_model, n_heads)
        nn.init.zeros_(self.alpha_proj.weight)
        nn.init.zeros_(self.beta_proj.weight)
        nn.init.constant_(self.beta_proj.bias, -1.0)  # sigmoid ~ 0.27

        # Multi-scale log-spaced half-lives across heads (short local scratchpad -> long-horizon context)
        with torch.no_grad():
            lo, hi = max(2.0, float(min_halflife)), max(4.0, float(max_halflife))
            if n_heads == 1:
                half_lives = torch.tensor([math.sqrt(lo * hi)], dtype=torch.float32)
            else:
                half_lives = torch.exp(torch.linspace(math.log(lo), math.log(hi), n_heads, dtype=torch.float32))
            target_alpha = torch.exp(math.log(0.5) / half_lives).clamp(1e-4, 1.0 - 1e-4)
            self.alpha_proj.bias.copy_(torch.log(target_alpha / (1.0 - target_alpha)))

        self.post_norm = RMSNorm(d_model) if use_post_norm else None
        self.fast_gate = None if use_post_norm else nn.Parameter(torch.full((d_model,), 0.25))

        tril = torch.ones((self.chunk_size, self.chunk_size), dtype=torch.bool).tril()
        self.register_buffer("_tril_mask", tril, persistent=False)
        self.register_buffer("_strict_tril_mask", tril.tril(-1), persistent=False)

    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        return x.float().unflatten(-1, (self.n_heads, self.head_dim)).transpose(1, 2)

    def _run(
        self,
        x: torch.Tensor,
        state: Optional[torch.Tensor],
        tok_valid: Optional[torch.Tensor],
        doc_starts: Optional[torch.Tensor],
        q_conv_state: Optional[torch.Tensor],
        k_conv_state: Optional[torch.Tensor],
        need_cache: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[DeltaCache]]:
        xn = self.norm(x)
        if tok_valid is not None:
            xn = xn * tok_valid.to(xn.dtype).unsqueeze(-1)

        q_in = self.q_proj(xn)
        k_in = self.k_proj(xn)
        next_q_buf = next_k_buf = None
        if self.use_mem_conv:
            q_in, next_q_buf = causal_conv3(q_in, self.q_conv, doc_starts, q_conv_state, tok_valid, need_cache)
            k_in, next_k_buf = causal_conv3(k_in, self.k_conv, doc_starts, k_conv_state, tok_valid, need_cache)

        q = F.normalize(self._heads(q_in), dim=-1, eps=1e-5)
        k = F.normalize(self._heads(k_in), dim=-1, eps=1e-5)
        v = self._heads(self.v_proj(xn))

        log_alpha = F.logsigmoid(self.alpha_proj(xn).float()).transpose(1, 2)
        beta = torch.sigmoid(self.beta_proj(xn).float()).transpose(1, 2).clamp(max=0.95)
        if doc_starts is not None:
            log_alpha = log_alpha.masked_fill(doc_starts.unsqueeze(1), _RESET_LOG_DECAY)
        valid = None if tok_valid is None else tok_valid.float().unsqueeze(1)
        if valid is not None:
            log_alpha = log_alpha * valid
            beta = beta * valid

        if state is None:
            state = x.new_zeros((x.shape[0], self.n_heads, self.head_dim, self.head_dim), dtype=torch.float32)

        with torch.autocast(device_type=x.device.type, enabled=False):
            if q.shape[2] == 1:
                out, state = self._step_recurrence(q, k, v, log_alpha, beta, state.float())
            else:
                out, state = self._recurrence(q, k, v, log_alpha, beta, state.float())

        proj = self.o_proj(out.transpose(1, 2).flatten(2).to(x.dtype))
        if self.post_norm is not None:
            y = x + self.post_norm(proj)
        else:
            y = x + torch.tanh(self.fast_gate).to(x.dtype) * proj
        cache = DeltaCache(state, next_q_buf, next_k_buf) if need_cache else None
        return y, state, _masked_mean(beta, valid), cache

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[torch.Tensor] = None,
        tok_valid: Optional[torch.Tensor] = None,
        doc_starts: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        y, state, surprise, _ = self._run(x, state, tok_valid, doc_starts, None, None, need_cache=False)
        return y, state, surprise

    def forward_cached(
        self,
        x: torch.Tensor,
        cache: Optional[DeltaCache] = None,
        init_state: Optional[torch.Tensor] = None,
        tok_valid: Optional[torch.Tensor] = None,
        doc_starts: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, DeltaCache, torch.Tensor]:
        state = init_state if cache is None else cache.fast_weights
        q_buf = None if cache is None else cache.q_conv
        k_buf = None if cache is None else cache.k_conv
        y, _, surprise, next_cache = self._run(x, state, tok_valid, doc_starts, q_buf, k_buf, need_cache=True)
        return y, next_cache, surprise

    @staticmethod
    def _step_recurrence(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        log_alpha: torch.Tensor,
        beta: torch.Tensor,
        state: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact O(1) single-token recurrence matching the chunked WY solve."""
        alpha = torch.exp(log_alpha).unsqueeze(-1)              # (N, H, 1, 1)
        b = beta.unsqueeze(-1)                                  # (N, H, 1, 1)
        q0, k0, v0 = q[:, :, 0], k[:, :, 0], v[:, :, 0]        # (N, H, Dh)
        state = alpha * state
        pred = torch.einsum("bhij,bhj->bhi", state, k0)
        surprise = v0 - pred
        state = state + b * torch.einsum("bhi,bhj->bhij", surprise, k0)
        out = torch.einsum("bhij,bhj->bhi", state, q0).unsqueeze(2)
        return out, state

    def _recurrence(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        log_alpha: torch.Tensor,
        beta: torch.Tensor,
        state: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        use_compiled = (
            _COMPILED_DELTA_REC is not None
            and q.is_cuda
            and (not _COMPILED_MEM_DYNAMIC or (q.shape[2] % self.chunk_size) == 0)
        )
        fn = _COMPILED_DELTA_REC if use_compiled else _delta_chunk_recurrence
        return fn(q, k, v, log_alpha, beta, state, self.chunk_size, self._tril_mask, self._strict_tril_mask)


def _apply_partial_episode_rope_cos_sin(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rot_dim: int
) -> torch.Tensor:
    if rot_dim <= 0:
        return x
    x_pass = x[..., :-rot_dim]
    x_rot = x[..., -rot_dim:]
    half = rot_dim // 2
    x1, x2 = x_rot[..., :half], x_rot[..., half:]
    rotated = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
    return torch.cat([x_pass, rotated], dim=-1)


def _apply_partial_episode_rope(
    x: torch.Tensor, pos: torch.Tensor, inv_freq: torch.Tensor, rot_dim: int
) -> torch.Tensor:
    """Rotate the last `rot_dim` channels of `x: (..., L, Dh)` by episode timestamp `pos: (B, L)` (Decoupled RoPE).

    Leaves the leading `Dh - rot_dim` content channels unrotated so exact semantic content matching works at
    arbitrary elapsed distances while the rotated band encodes exact relative temporal distance `tau_now - tau_m`.
    """
    if rot_dim <= 0:
        return x
    angles = pos.float().unsqueeze(-1) * inv_freq.float().view(1, 1, -1)
    cos = angles.cos()
    sin = angles.sin()
    while cos.ndim < x.ndim:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    return _apply_partial_episode_rope_cos_sin(x, cos, sin, rot_dim)


def _sparsemax_retrieve_kernel(
    u: torch.Tensor,
    key_bank: torch.Tensor,
    val_bank: torch.Tensor,
    read_mask: torch.Tensor,
    raw_beta_ep: torch.Tensor,
    null_logit: torch.Tensor,
    d_model: int,
    ep_gain: Optional[torch.Tensor] = None,
    *,
    use_temporal: bool = False,
    n_ep_heads: int = 1,
    rot_dim: int = 0,
    inv_freq: Optional[torch.Tensor] = None,
    raw_recency_decay: Optional[torch.Tensor] = None,
    prev_gate: Optional[torch.Tensor] = None,
    next_gate: Optional[torch.Tensor] = None,
    bank_pos: Optional[torch.Tensor] = None,
    tok_pos: Optional[torch.Tensor] = None,
    bank_valid: Optional[torch.Tensor] = None,
    precomputed: Optional[EpisodicReadCache] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Zero-bleed Temporal Asymmetric Sparsemax Episodic retrieval with learnable null-slot.

    Combines:
      1. Exact masked Sparsemax + learnable abstention null-slot (unrelated past turns receive EXACT 0.0 weight).
      2. Decoupled Content (75%) + Relative Episode-RoPE (25%) over episode timestamps `tau_now - tau_m`.
      3. Multi-head learned recency bias `-lambda_h * log(1 + delta_tau)` (resolves state overwrites & topic shifts).
      4. Causal Asymmetric Temporal Chaining (`v_{m-1} <-> v_m <-> v_{m+1}`) gated & masked by strict causality.
    """
    dtype = u.dtype
    is_4d = u.ndim == 4
    bsz = key_bank.shape[0]
    m_slots = key_bank.shape[1]

    if not use_temporal or n_ep_heads <= 1 or raw_recency_decay is None:
        k_d = key_bank.to(dtype)
        v_d = val_bank.to(dtype)
        if is_4d:
            bsz, k_c, seq_l, dim = u.shape
            u_flat = u.reshape(bsz, k_c * seq_l, dim)
            dot = torch.bmm(u_flat, k_d.transpose(1, 2)).view(bsz, k_c, seq_l, -1).float()
            mask = read_mask[:, None, :, :]
        else:
            dot = torch.bmm(u, k_d.transpose(1, 2)).float()
            mask = read_mask

        beta = F.softplus(raw_beta_ep).float().clamp(min=0.5, max=24.0)
        scores = (beta / float(d_model)) * dot
        null_val = null_logit.float().mean() if null_logit.ndim > 0 else null_logit.float()
        null_col = null_val.view((1,) * (scores.ndim - 1) + (1,)).expand(*scores.shape[:-1], 1)
        null_mask = torch.ones_like(null_col, dtype=torch.bool)
        weights_all = masked_sparsemax(torch.cat([scores, null_col], dim=-1), torch.cat([mask, null_mask], dim=-1), dim=-1)
        w = weights_all[..., :-1].to(dtype)

        if is_4d:
            delta = torch.bmm(w.reshape(bsz, k_c * seq_l, -1), v_d).view(bsz, k_c, seq_l, dim)
        else:
            delta = torch.bmm(w, v_d)
        if ep_gain is not None:
            delta = delta * ep_gain.to(dtype)
        valid_slots = mask.float().sum().clamp(min=1.0)
        activity = (w.detach() > 0).float().sum() / valid_slots
        return delta, activity

    # ---- Multi-head Temporal Asymmetric Sparsemax path ----
    h_ep = n_ep_heads
    hd = d_model // h_ep
    if is_4d:
        _, k_c, seq_l, _ = u.shape
        u_f = u.float().view(bsz, k_c, seq_l, h_ep, hd).permute(0, 1, 3, 2, 4)  # (B, K, H, T, Dh)
    else:
        seq_l = u.shape[1]
        k_c = 1
        u_f = u.float().view(bsz, seq_l, h_ep, hd).transpose(1, 2).unsqueeze(1)  # (B, 1, H, T, Dh)

    if precomputed is not None:
        k_rot = precomputed.k_rot
        v_h = precomputed.v_h.to(dtype)
        if rot_dim > 0 and precomputed.t_cos is not None and precomputed.t_sin is not None:
            u_rot = _apply_partial_episode_rope_cos_sin(u_f, precomputed.t_cos, precomputed.t_sin, rot_dim)
        else:
            u_rot = u_f
        recency_penalty_5d = precomputed.recency_penalty
        adj_f_pre = precomputed.adj_f
        vis_next_pre = precomputed.vis_next
    else:
        k_f = key_bank.float()
        v_d = val_bank.to(dtype)
        k_h = k_f.view(bsz, m_slots, h_ep, hd).transpose(1, 2)                   # (B, H, M, Dh)
        v_h = v_d.view(bsz, m_slots, h_ep, hd).transpose(1, 2)                   # (B, H, M, Dh)

        if bank_pos is None:
            b_pos = torch.arange(1, m_slots + 1, device=u.device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
        else:
            b_pos = bank_pos.to(device=u.device, dtype=torch.long)
        if tok_pos is None:
            t_pos = torch.full((bsz, seq_l), m_slots + 1, device=u.device, dtype=torch.long)
        else:
            t_pos = tok_pos.to(device=u.device, dtype=torch.long)

        if rot_dim > 0 and inv_freq is not None:
            u_rot = _apply_partial_episode_rope(u_f, t_pos, inv_freq, rot_dim)   # (B, K, H, T, Dh)
            k_rot = _apply_partial_episode_rope(k_h, b_pos, inv_freq, rot_dim)   # (B, H, M, Dh)
        else:
            u_rot, k_rot = u_f, k_h

        delta_tau = (t_pos.unsqueeze(-1) - b_pos.unsqueeze(1)).clamp(min=0).float()
        recency_penalty_5d = torch.log1p(delta_tau)[:, None, None, :, :]         # (B, 1, 1, T, M)
        adj_f_pre = None
        vis_next_pre = None

    dot = torch.einsum("bkhtd,bhmd->bkhtm", u_rot, k_rot)                        # (B, K, H, T, M)
    beta = F.softplus(raw_beta_ep).float().clamp(min=0.5, max=24.0)
    scores = (beta / float(hd)) * dot

    # 2. Multi-Head Learned Recency Bias: -lambda_h * log(1 + max(0, tau_now - tau_m))
    lam = F.softplus(raw_recency_decay.float()).clamp(max=4.0).view(1, 1, h_ep, 1, 1)
    scores = scores - lam * recency_penalty_5d

    # 3. Exact per-head Masked Sparsemax + learnable null-slot abstention
    mask = read_mask[:, None, None, :, :].expand(bsz, k_c, h_ep, seq_l, m_slots)
    null_vec = null_logit.float().view(1, 1, h_ep, 1, 1) if null_logit.ndim > 0 else null_logit.float().view(1, 1, 1, 1, 1)
    null_col = null_vec.expand(bsz, k_c, h_ep, seq_l, 1)
    null_mask = torch.ones_like(null_col, dtype=torch.bool)

    weights_all = masked_sparsemax(torch.cat([scores, null_col], dim=-1), torch.cat([mask, null_mask], dim=-1), dim=-1)
    w = weights_all[..., :-1].to(dtype)                                          # (B, K, H, T, M)

    # Direct slot readout
    delta_cur = torch.einsum("bkhtm,bhmd->bkthd", w, v_h).reshape(bsz, k_c, seq_l, d_model)

    # 4. Strictly-Causal Asymmetric Temporal Chaining (v_{m-1} <-> v_m <-> v_{m+1}) — zero CPU sync (CUDA Graph safe!)
    if prev_gate is not None and next_gate is not None and m_slots >= 2:
        if adj_f_pre is not None and vis_next_pre is not None:
            adj_f = adj_f_pre.to(dtype)
            vis_next = vis_next_pre.to(dtype)
        else:
            b_pos_cur = (
                torch.arange(1, m_slots + 1, device=u.device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
                if bank_pos is None
                else bank_pos.to(device=u.device, dtype=torch.long)
            )
            b_val = bank_valid if bank_valid is not None else (b_pos_cur > 0)
            adj_f = (b_val[:, :-1] & b_val[:, 1:] & (b_pos_cur[:, 1:] == b_pos_cur[:, :-1] + 1)).to(dtype)[:, None, None, None, :]
            vis_next = read_mask[:, :, 1:].to(dtype)[:, None, None, :, :]
        w_prev = w[..., 1:] * adj_f
        delta_prev = torch.einsum("bkhtm,bhmd->bkthd", w_prev, v_h[:, :, :-1]).reshape(bsz, k_c, seq_l, d_model)
        w_next = w[..., :-1] * adj_f * vis_next
        delta_next = torch.einsum("bkhtm,bhmd->bkthd", w_next, v_h[:, :, 1:]).reshape(bsz, k_c, seq_l, d_model)
        delta = (
            delta_cur
            + torch.tanh(prev_gate).to(dtype) * delta_prev
            + torch.tanh(next_gate).to(dtype) * delta_next
        )
    else:
        delta = delta_cur

    if not is_4d:
        delta = delta[:, 0]
    if ep_gain is not None:
        delta = delta * ep_gain.to(dtype)

    valid_slots = mask.float().sum().clamp(min=1.0)
    activity = (w.detach() > 0).float().sum() / valid_slots
    return delta, activity


class EpisodicLSRMemory(nn.Module):
    """Non-parametric O(e^d) Temporal Asymmetric Key-Value Episodic DAM (Zero-Bleed Sparsemax or Epanechnikov LSR2).

    Compresses chunks (from Organ-1 sensory stream or Organ-2 post-cortex settled latents) into unit-RMS keys,
    content values, and monotonic episode timestamps `ep_pos` stored in a padding-safe FIFO bank outside the 5M cap.
    """

    def __init__(
        self,
        d_model: int = 256,
        chunk_size: int = 16,
        capacity: int = 256,
        n_columns: int = 1,
        tract_rank: int = 0,
        use_column_mix: bool = True,
        mode: str = "sparsemax",
        use_temporal: bool = True,
        n_ep_heads: int = 4,
    ) -> None:
        super().__init__()
        if mode not in ("sparsemax", "lsr2"):
            raise ValueError(f"episodic mode must be 'sparsemax' or 'lsr2', got {mode!r}")
        self.d_model = d_model
        self.chunk_size = max(4, int(chunk_size))
        self.capacity = max(4, int(capacity))
        self.mode = mode
        self.use_temporal = bool(use_temporal) and (mode == "sparsemax")

        h_ep = max(1, int(n_ep_heads))
        while h_ep > 1 and (d_model % h_ep != 0 or (d_model // h_ep) < 8):
            h_ep -= 1
        self.n_ep_heads = h_ep if self.use_temporal else 1
        self.ep_head_dim = d_model // self.n_ep_heads
        rot = max(2, (self.ep_head_dim // 4) // 2 * 2) if self.use_temporal else 0
        self.ep_rot_dim = rot if rot <= self.ep_head_dim else 0
        if self.ep_rot_dim > 0:
            inv_freq = 1.0 / (1000.0 ** (torch.arange(0, self.ep_rot_dim, 2, dtype=torch.float32) / self.ep_rot_dim))
            self.register_buffer("_ep_inv_freq", inv_freq, persistent=False)
        else:
            self.register_buffer("_ep_inv_freq", torch.zeros(0), persistent=False)

        self.ep_norm = RMSNorm(d_model)
        self.ep_pool_q = nn.Parameter(torch.randn(d_model) / math.sqrt(d_model))
        self.ep_key_proj = CorticalColumnLinear(d_model, d_model, n_columns, tract_rank, orthogonal=True)
        self.ep_val_proj = CorticalColumnLinear(
            d_model, d_model, n_columns, tract_rank, orthogonal=True, mix_input=use_column_mix
        )
        self.ep_q_proj = CorticalColumnLinear(d_model, d_model, n_columns, tract_rank, orthogonal=True)

        init_beta = 3.0 if mode == "sparsemax" else 1.0
        self.raw_beta_ep = nn.Parameter(torch.tensor(math.log(math.expm1(init_beta))))
        if mode == "sparsemax":
            if self.use_temporal and self.n_ep_heads > 1:
                self.ep_null_logit = nn.Parameter(torch.full((self.n_ep_heads,), 1.0))
                init_decays = torch.linspace(0.02, 0.55, self.n_ep_heads)
                self.raw_recency_decay = nn.Parameter(torch.log(torch.expm1(init_decays.clamp(min=1e-3))))
                self.ep_prev_gate = nn.Parameter(torch.full((d_model,), 0.15))
                self.ep_next_gate = nn.Parameter(torch.full((d_model,), 0.15))
            else:
                self.ep_null_logit = nn.Parameter(torch.tensor(1.0))
                self.raw_recency_decay = None
                self.ep_prev_gate = None
                self.ep_next_gate = None
        else:
            self.ep_null_logit = None
            self.raw_recency_decay = None
            self.ep_prev_gate = None
            self.ep_next_gate = None
        self.ep_gate = nn.Parameter(torch.full((d_model,), 0.20))

    def prepare_read_cache(
        self,
        key_bank: torch.Tensor,
        val_bank: torch.Tensor,
        read_mask: torch.Tensor,
        bank_pos: Optional[torch.Tensor],
        tok_pos: Optional[torch.Tensor],
        bank_valid: Optional[torch.Tensor],
        dtype: torch.dtype,
    ) -> Optional[EpisodicReadCache]:
        """Precompute loop-invariant rotated keys, RoPE cos/sin, recency penalty, and chain masks once per forward."""
        if not (self.mode == "sparsemax" and self.use_temporal and self.n_ep_heads > 1 and self.raw_recency_decay is not None):
            return None
        bsz, m_slots, _ = key_bank.shape
        seq_l = read_mask.shape[1]
        h_ep, hd = self.n_ep_heads, self.ep_head_dim
        device = key_bank.device

        k_h = key_bank.float().view(bsz, m_slots, h_ep, hd).transpose(1, 2)
        v_h = val_bank.to(dtype).view(bsz, m_slots, h_ep, hd).transpose(1, 2)
        b_pos = (
            torch.arange(1, m_slots + 1, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
            if bank_pos is None
            else bank_pos.to(device=device, dtype=torch.long)
        )
        t_pos = (
            torch.full((bsz, seq_l), m_slots + 1, device=device, dtype=torch.long)
            if tok_pos is None
            else tok_pos.to(device=device, dtype=torch.long)
        )

        if self.ep_rot_dim > 0 and self._ep_inv_freq.numel() > 0:
            k_rot = _apply_partial_episode_rope(k_h, b_pos, self._ep_inv_freq, self.ep_rot_dim)
            t_ang = t_pos.float().unsqueeze(-1) * self._ep_inv_freq.float().view(1, 1, -1)
            t_cos: Optional[torch.Tensor] = t_ang.cos()[:, None, None, :, :]
            t_sin: Optional[torch.Tensor] = t_ang.sin()[:, None, None, :, :]
        else:
            k_rot = k_h
            t_cos = t_sin = None

        delta_tau = (t_pos.unsqueeze(-1) - b_pos.unsqueeze(1)).clamp(min=0).float()
        recency_penalty = torch.log1p(delta_tau)[:, None, None, :, :]

        if self.ep_prev_gate is not None and self.ep_next_gate is not None and m_slots >= 2:
            b_val = bank_valid if bank_valid is not None else (b_pos > 0)
            adj_f: Optional[torch.Tensor] = (
                b_val[:, :-1] & b_val[:, 1:] & (b_pos[:, 1:] == b_pos[:, :-1] + 1)
            ).float()[:, None, None, None, :]
            vis_next: Optional[torch.Tensor] = read_mask[:, :, 1:].float()[:, None, None, :, :]
        else:
            adj_f = vis_next = None

        return EpisodicReadCache(k_rot, v_h, t_cos, t_sin, recency_penalty, adj_f, vis_next)

    def _pool_chunks(
        self, x_chunks: torch.Tensor, writable: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pool `(B, N_c, C, D)` into `(keys, vals, valid)` where keys lie on the unit-RMS sphere."""
        dtype = x_chunks.dtype
        xn = self.ep_norm(x_chunks)
        scores = (xn @ self.ep_pool_q.to(xn.dtype)).float() / math.sqrt(self.d_model)
        scores = scores.masked_fill(~writable, -1e4)
        new_valid = writable.any(dim=-1)
        weights = F.softmax(scores, dim=-1).to(xn.dtype) * new_valid.unsqueeze(-1)
        pooled = (weights.unsqueeze(-1) * xn).sum(dim=-2)                     # (B, N_c, D)
        new_k = unit_rms(self.ep_key_proj(pooled).float()).to(dtype) * new_valid.to(dtype).unsqueeze(-1)
        new_v = self.ep_val_proj(pooled).to(dtype) * new_valid.to(dtype).unsqueeze(-1)
        return new_k, new_v, new_valid

    def _compact_fifo(
        self,
        key_bank: torch.Tensor,
        val_bank: torch.Tensor,
        out_valid: torch.Tensor,
        pos_bank: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Keep valid episodes in exact chronological order at the right end of the FIFO (padding-safe)."""
        order = out_valid.to(torch.int8).argsort(dim=1, stable=True)
        idx = order.unsqueeze(-1).expand_as(key_bank)
        next_k = key_bank.gather(1, idx)[:, -self.capacity:].float()
        next_v = val_bank.gather(1, idx)[:, -self.capacity:].float()
        next_valid = out_valid.gather(1, order)[:, -self.capacity:]
        if pos_bank is None:
            next_pos = torch.zeros_like(next_valid, dtype=torch.long)
        else:
            next_pos = pos_bank.gather(1, order)[:, -self.capacity:]
            next_pos = torch.where(next_valid, next_pos, torch.zeros_like(next_pos))
        return next_k, next_v, next_valid, next_pos

    def _init_prev(
        self,
        x: torch.Tensor,
        ep_keys: Optional[torch.Tensor],
        ep_vals: Optional[torch.Tensor],
        ep_valid: Optional[torch.Tensor],
        ep_pos: Optional[torch.Tensor],
        ep_step: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, _, dim = x.shape
        device = x.device
        if ep_keys is None or ep_vals is None or ep_valid is None:
            prev_k = x.new_zeros((bsz, self.capacity, dim))
            prev_v = x.new_zeros((bsz, self.capacity, dim))
            prev_valid = torch.zeros((bsz, self.capacity), dtype=torch.bool, device=device)
            prev_pos = torch.zeros((bsz, self.capacity), dtype=torch.long, device=device)
            prev_step = torch.zeros((bsz,), dtype=torch.long, device=device)
        else:
            prev_k = ep_keys.to(x.dtype)
            prev_v = ep_vals.to(x.dtype)
            prev_valid = ep_valid.to(device=device, dtype=torch.bool)
            if ep_pos is not None:
                prev_pos = ep_pos.to(device=device, dtype=torch.long)
            else:
                prev_pos = prev_valid.long().cumsum(dim=1) * prev_valid.long()
            if ep_step is not None:
                prev_step = ep_step.to(device=device, dtype=torch.long)
            else:
                prev_step = prev_pos.amax(dim=1)
        return prev_k, prev_v, prev_valid, prev_pos, prev_step

    def _compute_chunk_timestamps(
        self,
        new_valid: torch.Tensor,
        prev_step: torch.Tensor,
        tok_chunk: torch.Tensor,
        chunk_doc_id: Optional[torch.Tensor],
        tok_doc_id: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute exact padding-safe, <BOS>-isolated episode timestamps `(new_pos: (B, Nc), tok_pos: (B, T))`."""
        bsz, n_chunks = new_valid.shape
        c_val = new_valid.long()
        global_cum = c_val.cumsum(dim=1)

        if chunk_doc_id is None or tok_doc_id is None:
            new_pos = (prev_step.unsqueeze(1) + global_cum) * c_val
            excl = global_cum - c_val
            tok_pos = prev_step.unsqueeze(1) + excl[:, tok_chunk] + 1
            return new_pos, tok_pos

        is_start = torch.zeros_like(chunk_doc_id, dtype=torch.bool)
        is_start[:, 0] = chunk_doc_id[:, 0] > 0
        if n_chunks > 1:
            is_start[:, 1:] = chunk_doc_id[:, 1:] != chunk_doc_id[:, :-1]
        reset_val = torch.where(is_start, global_cum - c_val, torch.zeros_like(global_cum))
        base = reset_val.cummax(dim=1).values
        within_cum = global_cum - base
        add_prev = torch.where(chunk_doc_id == 0, prev_step.unsqueeze(1), torch.zeros_like(chunk_doc_id, dtype=torch.long))
        new_pos = (add_prev + within_cum) * c_val

        excl_within = within_cum - c_val
        tok_c_idx = tok_chunk.unsqueeze(0).expand(bsz, -1)
        tok_c_doc = chunk_doc_id.gather(1, tok_c_idx)
        tok_same = tok_c_doc == tok_doc_id
        prev_c_idx = (tok_c_idx - 1).clamp(min=0)
        prev_c_cum = torch.where(tok_c_idx > 0, within_cum.gather(1, prev_c_idx), torch.zeros_like(tok_c_idx))
        tok_excl = torch.where(tok_same, excl_within.gather(1, tok_c_idx), prev_c_cum)
        tok_add = torch.where(tok_doc_id == 0, prev_step.unsqueeze(1), torch.zeros_like(tok_doc_id, dtype=torch.long))
        tok_pos = tok_add + tok_excl + 1
        return new_pos, tok_pos

    def read_lsr2(
        self,
        h: torch.Tensor,
        key_bank: torch.Tensor,
        val_bank: torch.Tensor,
        read_mask: torch.Tensor,
        ep_gain: Optional[torch.Tensor] = None,
        bank_pos: Optional[torch.Tensor] = None,
        tok_pos: Optional[torch.Tensor] = None,
        bank_valid: Optional[torch.Tensor] = None,
        precomputed: Optional[EpisodicReadCache] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact compact-support Key-Value Episodic retrieval (Temporal Asymmetric Sparsemax or Epanechnikov LSR2)."""
        q = self.ep_q_proj(h)
        u = unit_rms(q.float()).to(h.dtype)
        if self.mode == "sparsemax" and self.ep_null_logit is not None:
            return _sparsemax_retrieve_kernel(
                u, key_bank, val_bank, read_mask, self.raw_beta_ep, self.ep_null_logit, self.d_model, ep_gain,
                use_temporal=self.use_temporal, n_ep_heads=self.n_ep_heads,
                rot_dim=self.ep_rot_dim, inv_freq=self._ep_inv_freq if self.ep_rot_dim > 0 else None,
                raw_recency_decay=self.raw_recency_decay,
                prev_gate=self.ep_prev_gate, next_gate=self.ep_next_gate,
                bank_pos=bank_pos, tok_pos=tok_pos, bank_valid=bank_valid,
                precomputed=precomputed,
            )
        fn = (
            _COMPILED_LSR2_KERNEL
            if (_COMPILED_LSR2_KERNEL is not None and u.is_cuda and not (hasattr(torch, "compiler") and torch.compiler.is_compiling()))
            else _lsr2_retrieve_kernel
        )
        return fn(u, key_bank, val_bank, read_mask, self.raw_beta_ep, self.d_model, ep_gain)

    def write_episodes(
        self,
        z: torch.Tensor,
        ep_keys: Optional[torch.Tensor] = None,
        ep_vals: Optional[torch.Tensor] = None,
        ep_valid: Optional[torch.Tensor] = None,
        ep_pos: Optional[torch.Tensor] = None,
        ep_step: Optional[torch.Tensor] = None,
        tok_valid: Optional[torch.Tensor] = None,
        doc_starts: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Write chunked representations `z: (B, T, D)` (e.g. post-cortex settled latents) into the Temporal FIFO bank."""
        bsz, seq_len, _ = z.shape
        c = self.chunk_size
        valid = torch.ones((bsz, seq_len), device=z.device, dtype=torch.bool) if tok_valid is None else tok_valid > 0.5
        prev_k, prev_v, prev_valid, prev_pos, prev_step = self._init_prev(z, ep_keys, ep_vals, ep_valid, ep_pos, ep_step)

        pad = (-seq_len) % c
        n_chunks = (seq_len + pad) // c
        z_pad = F.pad(z, (0, 0, 0, pad)) if pad else z
        v_pad = F.pad(valid, (0, pad), value=False) if pad else valid

        if doc_starts is not None:
            ds_pad = F.pad(doc_starts, (0, pad), value=False) if pad else doc_starts
            doc_ids_full = ds_pad.to(torch.int32).cumsum(dim=1)
            doc_ids_c = doc_ids_full.unflatten(1, (n_chunks, c))
            chunk_doc_id = doc_ids_c[:, :, -1]
            writable = v_pad.unflatten(1, (n_chunks, c)) & (doc_ids_c == chunk_doc_id.unsqueeze(-1))
            tok_doc_id = doc_ids_full[:, :seq_len]
        else:
            chunk_doc_id = None
            writable = v_pad.unflatten(1, (n_chunks, c))
            tok_doc_id = None

        new_k, new_v, new_valid = self._pool_chunks(z_pad.unflatten(1, (n_chunks, c)), writable)
        tok_chunk = torch.arange(seq_len, device=z.device) // c
        new_pos, _ = self._compute_chunk_timestamps(new_valid, prev_step, tok_chunk, chunk_doc_id, tok_doc_id)

        key_bank = torch.cat([prev_k, new_k], dim=1)
        val_bank = torch.cat([prev_v, new_v], dim=1)
        bank_valid = torch.cat([prev_valid, new_valid], dim=1)
        bank_pos = torch.cat([prev_pos, new_pos], dim=1)

        if tok_doc_id is not None and chunk_doc_id is not None:
            prev_doc_id = torch.zeros((bsz, self.capacity), dtype=torch.int32, device=z.device)
            bank_doc_id = torch.cat([prev_doc_id, chunk_doc_id], dim=1)
            last_doc = tok_doc_id[:, -1:]
            out_valid = bank_valid & (bank_doc_id == last_doc)
        else:
            out_valid = bank_valid

        next_k, next_v, next_valid, next_pos = self._compact_fifo(key_bank, val_bank, out_valid, bank_pos)
        next_step = next_pos.amax(dim=1)
        return next_k, next_v, next_valid, next_pos, next_step

    def write_episodes_cached(
        self,
        z: torch.Tensor,
        cache: Optional[EpisodicCache] = None,
        init_keys: Optional[torch.Tensor] = None,
        init_vals: Optional[torch.Tensor] = None,
        init_valid: Optional[torch.Tensor] = None,
        init_pos: Optional[torch.Tensor] = None,
        init_step: Optional[torch.Tensor] = None,
        tok_valid: Optional[torch.Tensor] = None,
    ) -> EpisodicCache:
        """Exact incremental chunk writer matching `write_episodes` across prefill & single-token decode steps."""
        bsz, seq_len, dim = z.shape
        c = self.chunk_size
        cur_valid = torch.ones((bsz, seq_len), device=z.device, dtype=torch.bool) if tok_valid is None else (tok_valid > 0.5)
        if cache is None:
            prev_k, prev_v, prev_valid, prev_pos, prev_step = self._init_prev(
                z, init_keys, init_vals, init_valid, init_pos, init_step
            )
            prev_k, prev_v = prev_k.float(), prev_v.float()
            pending = z.new_zeros((bsz, 0, dim))
            pending_v = torch.zeros((bsz, 0), device=z.device, dtype=torch.bool)
        else:
            prev_k, prev_v, prev_valid, pending = cache.ep_keys, cache.ep_vals, cache.ep_valid, cache.pending_x
            prev_pos = cache.ep_pos if cache.ep_pos is not None else (prev_valid.long().cumsum(dim=1) * prev_valid.long())
            prev_step = cache.ep_step if cache.ep_step is not None else prev_pos.amax(dim=1)
            pending_v = (
                cache.pending_valid
                if cache.pending_valid is not None
                else torch.ones((bsz, pending.shape[1]), device=z.device, dtype=torch.bool)
            )

        combined = torch.cat([pending, z], dim=1)
        combined_v = torch.cat([pending_v, cur_valid], dim=1)
        total = combined.shape[1]
        n_full = total // c
        rem = total % c
        if n_full > 0:
            full_chunks = combined[:, : n_full * c].unflatten(1, (n_full, c))
            v_full = combined_v[:, : n_full * c].unflatten(1, (n_full, c))
            new_k, new_v, new_valid = self._pool_chunks(full_chunks, v_full)
            c_val = new_valid.long()
            new_pos = (prev_step.unsqueeze(1) + c_val.cumsum(dim=1)) * c_val
            next_k, next_v, next_valid, next_pos = self._compact_fifo(
                torch.cat([prev_k.to(z.dtype), new_k], dim=1),
                torch.cat([prev_v.to(z.dtype), new_v], dim=1),
                torch.cat([prev_valid, new_valid], dim=1),
                torch.cat([prev_pos, new_pos], dim=1),
            )
            next_step = prev_step + c_val.sum(dim=1)
        else:
            next_k, next_v, next_valid, next_pos, next_step = prev_k, prev_v, prev_valid, prev_pos, prev_step

        pending_next = combined[:, n_full * c :] if rem > 0 else z.new_zeros((bsz, 0, dim))
        pending_v_next = combined_v[:, n_full * c :] if rem > 0 else torch.zeros((bsz, 0), device=z.device, dtype=torch.bool)
        return EpisodicCache(next_k, next_v, next_valid, pending_next, next_pos, next_step, pending_v_next)

    def forward(
        self,
        x: torch.Tensor,
        ep_keys: Optional[torch.Tensor] = None,
        ep_vals: Optional[torch.Tensor] = None,
        ep_valid: Optional[torch.Tensor] = None,
        tok_valid: Optional[torch.Tensor] = None,
        doc_starts: Optional[torch.Tensor] = None,
        ep_pos: Optional[torch.Tensor] = None,
        ep_step: Optional[torch.Tensor] = None,
    ) -> Tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, Optional[EpisodicReadCache],
    ]:
        """Zero-sync forward returning updated FIFO state, read banks, activity, and loop-invariant `read_cache`."""
        bsz, seq_len, _ = x.shape
        c = self.chunk_size
        has_prev = ep_keys is not None and ep_vals is not None and ep_valid is not None
        valid = torch.ones((bsz, seq_len), device=x.device, dtype=torch.bool) if tok_valid is None else tok_valid > 0.5
        prev_k, prev_v, prev_valid, prev_pos, prev_step = self._init_prev(x, ep_keys, ep_vals, ep_valid, ep_pos, ep_step)

        pad = (-seq_len) % c
        n_chunks = (seq_len + pad) // c
        x_pad = F.pad(x, (0, 0, 0, pad)) if pad else x
        v_pad = F.pad(valid, (0, pad), value=False) if pad else valid

        if doc_starts is not None:
            ds_pad = F.pad(doc_starts, (0, pad), value=False) if pad else doc_starts
            doc_ids_full = ds_pad.to(torch.int32).cumsum(dim=1)
            doc_ids_c = doc_ids_full.unflatten(1, (n_chunks, c))
            chunk_doc_id = doc_ids_c[:, :, -1]
            writable = v_pad.unflatten(1, (n_chunks, c)) & (doc_ids_c == chunk_doc_id.unsqueeze(-1))
            tok_doc_id = doc_ids_full[:, :seq_len]
        else:
            chunk_doc_id = None
            writable = v_pad.unflatten(1, (n_chunks, c))
            tok_doc_id = None

        new_k, new_v, new_valid = self._pool_chunks(x_pad.unflatten(1, (n_chunks, c)), writable)
        tok_chunk = torch.arange(seq_len, device=x.device) // c
        new_pos, tok_pos = self._compute_chunk_timestamps(new_valid, prev_step, tok_chunk, chunk_doc_id, tok_doc_id)

        key_bank = torch.cat([prev_k, new_k], dim=1)
        val_bank = torch.cat([prev_v, new_v], dim=1)
        bank_valid = torch.cat([prev_valid, new_valid], dim=1)
        bank_pos = torch.cat([prev_pos, new_pos], dim=1)

        slot_idx = torch.arange(self.capacity + n_chunks, device=x.device)
        causal_slot = slot_idx.unsqueeze(0) < (self.capacity + tok_chunk).unsqueeze(1)
        read_mask = causal_slot.unsqueeze(0) & bank_valid.unsqueeze(1)

        if tok_doc_id is not None and chunk_doc_id is not None:
            prev_doc_id = torch.zeros((bsz, self.capacity), dtype=torch.int32, device=x.device)
            bank_doc_id = torch.cat([prev_doc_id, chunk_doc_id], dim=1)
            read_mask = read_mask & (tok_doc_id.unsqueeze(2) == bank_doc_id.unsqueeze(1))
            last_doc = tok_doc_id[:, -1:]
            out_valid = bank_valid & (bank_doc_id == last_doc)
        else:
            out_valid = bank_valid

        next_k, next_v, next_valid, next_pos = self._compact_fifo(key_bank, val_bank, out_valid, bank_pos)
        next_step = next_pos.amax(dim=1)

        # Static zero-sync trim: when no previous window exists, first `capacity` slots are guaranteed empty!
        if not has_prev:
            r_key, r_val, r_mask, r_pos, r_valid = (
                new_k, new_v, read_mask[:, :, self.capacity :], new_pos, new_valid
            )
        else:
            r_key, r_val, r_mask, r_pos, r_valid = key_bank, val_bank, read_mask, bank_pos, bank_valid

        read_cache = self.prepare_read_cache(r_key, r_val, r_mask, r_pos, tok_pos, r_valid, x.dtype)
        delta, activity = self.read_lsr2(
            x, r_key, r_val, r_mask, bank_pos=r_pos, tok_pos=tok_pos, bank_valid=r_valid, precomputed=read_cache
        )
        y = x + torch.tanh(self.ep_gate).to(x.dtype) * delta
        return (
            y, next_k, next_v, next_valid, next_pos, next_step,
            r_key, r_val, r_mask, r_pos, tok_pos, r_valid, activity, read_cache,
        )

    def forward_cached(
        self,
        x: torch.Tensor,
        cache: Optional[EpisodicCache] = None,
        init_keys: Optional[torch.Tensor] = None,
        init_vals: Optional[torch.Tensor] = None,
        init_valid: Optional[torch.Tensor] = None,
        tok_valid: Optional[torch.Tensor] = None,
        init_pos: Optional[torch.Tensor] = None,
        init_step: Optional[torch.Tensor] = None,
    ) -> Tuple[
        torch.Tensor, EpisodicCache, torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[EpisodicReadCache],
    ]:
        """Exact incremental prefill or single-step episodic read/write matching full forward."""
        bsz, seq_len, dim = x.shape
        c = self.chunk_size
        cur_valid = torch.ones((bsz, seq_len), device=x.device, dtype=torch.bool) if tok_valid is None else (tok_valid > 0.5)
        if cache is None:
            prev_k, prev_v, prev_valid, prev_pos, prev_step = self._init_prev(
                x, init_keys, init_vals, init_valid, init_pos, init_step
            )
            prev_k, prev_v = prev_k.float(), prev_v.float()
            pending = x.new_zeros((bsz, 0, dim))
            pending_v = torch.zeros((bsz, 0), device=x.device, dtype=torch.bool)
        else:
            prev_k, prev_v, prev_valid, pending = cache.ep_keys, cache.ep_vals, cache.ep_valid, cache.pending_x
            prev_pos = cache.ep_pos if cache.ep_pos is not None else (prev_valid.long().cumsum(dim=1) * prev_valid.long())
            prev_step = cache.ep_step if cache.ep_step is not None else prev_pos.amax(dim=1)
            pending_v = (
                cache.pending_valid
                if cache.pending_valid is not None
                else torch.ones((bsz, pending.shape[1]), device=x.device, dtype=torch.bool)
            )

        if seq_len == 1:
            read_mask = prev_valid.unsqueeze(1)                               # (B, 1, Cap)
            tok_pos = (prev_step + 1).unsqueeze(1)                            # (B, 1)
            read_cache = self.prepare_read_cache(prev_k, prev_v, read_mask, prev_pos, tok_pos, prev_valid, x.dtype)
            delta, activity = self.read_lsr2(
                x, prev_k, prev_v, read_mask, bank_pos=prev_pos, tok_pos=tok_pos, bank_valid=prev_valid,
                precomputed=read_cache,
            )
            y = x + torch.tanh(self.ep_gate).to(x.dtype) * delta
            key_bank, val_bank, bank_pos, bank_valid = prev_k, prev_v, prev_pos, prev_valid

            pending_next = torch.cat([pending, x], dim=1)
            pending_v_next = torch.cat([pending_v, cur_valid], dim=1)
            if pending_next.shape[1] >= c:
                chunk = pending_next[:, :c].unsqueeze(1)
                writable = pending_v_next[:, :c].unsqueeze(1)
                new_k, new_v, new_valid = self._pool_chunks(chunk, writable)
                c_val = new_valid.long()
                new_pos = (prev_step.unsqueeze(1) + c_val) * c_val
                next_k, next_v, next_valid, next_pos = self._compact_fifo(
                    torch.cat([prev_k.to(x.dtype), new_k], dim=1),
                    torch.cat([prev_v.to(x.dtype), new_v], dim=1),
                    torch.cat([prev_valid, new_valid], dim=1),
                    torch.cat([prev_pos, new_pos], dim=1),
                )
                next_step = prev_step + c_val.squeeze(1)
                pending_next = pending_next[:, c:]
                pending_v_next = pending_v_next[:, c:]
            else:
                next_k, next_v, next_valid, next_pos, next_step = prev_k, prev_v, prev_valid, prev_pos, prev_step
            return (
                y, EpisodicCache(next_k, next_v, next_valid, pending_next, next_pos, next_step, pending_v_next),
                key_bank, val_bank, read_mask, bank_pos, tok_pos, bank_valid, activity, read_cache,
            )

        # Prefill path (`seq_len > 1`): commit only FULL chunks into next cache; keep remainder in pending
        combined = torch.cat([pending, x], dim=1)
        combined_v = torch.cat([pending_v, cur_valid], dim=1)
        total = combined.shape[1]
        n_full = total // c
        rem = total % c
        if n_full > 0:
            full_chunks = combined[:, : n_full * c].unflatten(1, (n_full, c))
            v_full = combined_v[:, : n_full * c].unflatten(1, (n_full, c))
            new_k, new_v, new_valid = self._pool_chunks(full_chunks, v_full)
            c_val = new_valid.long()
            new_pos = (prev_step.unsqueeze(1) + c_val.cumsum(dim=1)) * c_val
            key_bank = torch.cat([prev_k.to(x.dtype), new_k], dim=1)
            val_bank = torch.cat([prev_v.to(x.dtype), new_v], dim=1)
            bank_valid = torch.cat([prev_valid, new_valid], dim=1)
            bank_pos = torch.cat([prev_pos, new_pos], dim=1)
            next_k, next_v, next_valid, next_pos = self._compact_fifo(key_bank, val_bank, bank_valid, bank_pos)
            next_step = prev_step + c_val.sum(dim=1)
            excl_pad = F.pad(c_val.cumsum(dim=1), (1, 0), value=0)
        else:
            key_bank, val_bank, bank_valid, bank_pos = prev_k.to(x.dtype), prev_v.to(x.dtype), prev_valid, prev_pos
            next_k, next_v, next_valid, next_pos, next_step = prev_k, prev_v, prev_valid, prev_pos, prev_step
            excl_pad = torch.zeros((bsz, 1), device=x.device, dtype=torch.long)

        tok_chunk = (torch.arange(seq_len, device=x.device) + pending.shape[1]) // c
        slot_idx = torch.arange(self.capacity + n_full, device=x.device)
        causal_slot = slot_idx.unsqueeze(0) < (self.capacity + tok_chunk).unsqueeze(1)
        read_mask = causal_slot.unsqueeze(0) & bank_valid.unsqueeze(1)
        tok_pos = prev_step.unsqueeze(1) + excl_pad[:, tok_chunk.clamp(max=n_full)] + 1

        read_cache = self.prepare_read_cache(key_bank, val_bank, read_mask, bank_pos, tok_pos, bank_valid, x.dtype)
        delta, activity = self.read_lsr2(
            x, key_bank, val_bank, read_mask, bank_pos=bank_pos, tok_pos=tok_pos, bank_valid=bank_valid,
            precomputed=read_cache,
        )
        y = x + torch.tanh(self.ep_gate).to(x.dtype) * delta
        pending_next = combined[:, n_full * c :] if rem > 0 else x.new_zeros((bsz, 0, dim))
        pending_v_next = combined_v[:, n_full * c :] if rem > 0 else torch.zeros((bsz, 0), device=x.device, dtype=torch.bool)
        return (
            y, EpisodicCache(next_k, next_v, next_valid, pending_next, next_pos, next_step, pending_v_next),
            key_bank, val_bank, read_mask, bank_pos, tok_pos, bank_valid, activity, read_cache,
        )


class PBWMWorkingMemory(nn.Module):
    """Prefrontal registers (optional, disabled by default in v8)."""

    def __init__(self, d_model: int = 256, n_slots: int = 12, d_slot: int = 128, chunk_size: int = 32) -> None:
        super().__init__()
        self.chunk_size = max(4, int(chunk_size))
        self.scale = 1.0 / math.sqrt(d_slot)

        self.init_slots = nn.Parameter(torch.randn(1, n_slots, d_model) * 0.04)
        self.slot_norm = RMSNorm(d_model)
        self.in_norm = RMSNorm(d_model)

        self.w_q = nn.Linear(d_model, d_slot, bias=False)
        self.w_k = nn.Linear(d_model, d_slot, bias=False)
        self.w_v = nn.Linear(d_model, d_slot, bias=False)
        self.w_o = nn.Linear(d_slot, d_model, bias=False)
        self.write_gate = nn.Linear(2 * d_model, d_model)
        nn.init.zeros_(self.write_gate.weight)
        nn.init.constant_(self.write_gate.bias, -1.5)

        self.r_q = nn.Linear(d_model, d_slot, bias=False)
        self.r_k = nn.Linear(d_model, d_slot, bias=False)
        self.r_v = nn.Linear(d_model, d_slot, bias=False)
        self.r_o = nn.Linear(d_slot, d_model, bias=False)
        self.read_gate = nn.Parameter(torch.full((d_model,), 0.20))

    def _attend(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        scores = (q @ k.transpose(1, 2)).float() * self.scale
        if mask is not None:
            scores = scores.masked_fill(~mask.unsqueeze(1), -1e4)
        return F.softmax(scores, dim=-1).to(v.dtype) @ v

    def _read(self, xn: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
        sn = self.slot_norm(slots)
        return self.r_o(self._attend(self.r_q(xn), self.r_k(sn), self.r_v(sn)))

    def _write(
        self, xn: torch.Tensor, slots: torch.Tensor, writable: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        sn = self.slot_norm(slots)
        cand = self.w_o(self._attend(self.w_q(sn), self.w_k(xn), self.w_v(xn), mask=writable))
        gate = torch.sigmoid(self.write_gate(torch.cat([sn, cand], dim=-1)).float()).to(slots.dtype)
        gate = gate * writable.any(dim=1).to(slots.dtype)[:, None, None]
        return slots + gate * (cand.to(slots.dtype) - slots), gate

    def forward(
        self,
        x: torch.Tensor,
        slots: Optional[torch.Tensor] = None,
        tok_valid: Optional[torch.Tensor] = None,
        doc_starts: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = x.shape
        fresh = self.init_slots.to(x.dtype).expand(bsz, -1, -1)
        slots = fresh if slots is None else slots.to(x.dtype)
        valid = torch.ones((bsz, seq_len), device=x.device, dtype=torch.bool) if tok_valid is None else tok_valid > 0.5
        gain = torch.tanh(self.read_gate).to(x.dtype)

        outputs: List[torch.Tensor] = []
        gates: List[torch.Tensor] = []
        for start in range(0, seq_len, self.chunk_size):
            span = slice(start, start + self.chunk_size)
            x_c = x[:, span]
            xn = self.in_norm(x_c)
            read = self._read(xn, slots)
            writable = valid[:, span]

            if doc_starts is not None:
                doc_in_chunk = doc_starts[:, span].cumsum(dim=1)
                read = torch.where((doc_in_chunk > 0).unsqueeze(-1), self._read(xn, fresh), read)
                last_doc = doc_in_chunk[:, -1:]
                slots = torch.where((last_doc > 0).unsqueeze(-1), fresh, slots)
                writable = writable & (doc_in_chunk == last_doc)

            outputs.append(x_c + gain * read.to(x.dtype))
            slots, gate = self._write(xn, slots, writable)
            gates.append(gate.detach().float().mean())
        return torch.cat(outputs, dim=1), slots, torch.stack(gates).mean()


class PlasticWorkingMemory(nn.Module):
    """Sensory dual-tier memory: O(d) Conv-DeltaNet scratchpad + O(e^d) Key-Value Episodic Sparsemax/LSR2 bank."""

    def __init__(
        self,
        d_model: int = 256,
        mem_heads: int = 8,
        mem_slots: int = 12,
        mem_slot_dim: int = 128,
        chunk_size: int = 64,
        use_fast_weights: bool = True,
        use_slots: bool = False,
        min_halflife: float = 8.0,
        max_halflife: float = 1024.0,
        use_mem_conv: bool = True,
        use_episodic: bool = True,
        ep_chunk_size: int = 16,
        ep_capacity: int = 256,
        ep_mode: str = "sparsemax",
        ep_temporal: bool = True,
        ep_heads: int = 4,
        n_columns: int = 1,
        tract_rank: int = 0,
        use_column_mix: bool = True,
    ) -> None:
        super().__init__()
        self.fast = (
            GatedDeltaFastWeights(
                d_model, mem_heads, chunk_size, min_halflife, max_halflife, use_mem_conv,
                n_columns=n_columns, tract_rank=tract_rank, use_column_mix=use_column_mix,
            )
            if use_fast_weights
            else None
        )
        self.episodic = (
            EpisodicLSRMemory(
                d_model, ep_chunk_size, ep_capacity,
                n_columns=n_columns, tract_rank=tract_rank, use_column_mix=use_column_mix,
                mode=ep_mode, use_temporal=ep_temporal, n_ep_heads=ep_heads,
            )
            if use_episodic
            else None
        )
        self.pbwm = PBWMWorkingMemory(d_model, mem_slots, mem_slot_dim, chunk_size) if use_slots else None

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[SOMAState] = None,
        tok_valid: Optional[torch.Tensor] = None,
        doc_starts: Optional[torch.Tensor] = None,
        delta_cache: Optional[DeltaCache] = None,
        ep_cache: Optional[EpisodicCache] = None,
        use_cache: bool = False,
    ) -> MemoryResult:
        state = state or SOMAState()
        for held in (state.fast_weights, state.slots, state.ep_keys):
            if held is not None and held.shape[0] != x.shape[0]:
                raise ValueError(f"Memory state holds {held.shape[0]} samples but the batch has {x.shape[0]}.")

        surprise = slot_write = x.new_zeros((), dtype=torch.float32)
        fast_weights = slots = next_k = next_v = next_valid = next_pos = next_step = None
        ep_k_bank = ep_v_bank = ep_read_mask = ep_bank_pos = ep_tok_pos = ep_bank_valid = None
        next_delta_cache = next_ep_cache = ep_read_cache = None

        if self.fast is not None:
            if use_cache or delta_cache is not None:
                x, next_delta_cache, surprise = self.fast.forward_cached(
                    x, delta_cache, state.fast_weights, tok_valid, doc_starts
                )
                fast_weights = next_delta_cache.fast_weights
            else:
                x, fast_weights, surprise = self.fast(x, state.fast_weights, tok_valid, doc_starts)

        if self.episodic is not None:
            if use_cache or ep_cache is not None:
                (
                    x, next_ep_cache, ep_k_bank, ep_v_bank, ep_read_mask,
                    ep_bank_pos, ep_tok_pos, ep_bank_valid, ep_act, ep_read_cache,
                ) = self.episodic.forward_cached(
                    x, ep_cache, state.ep_keys, state.ep_vals, state.ep_valid, tok_valid,
                    init_pos=state.ep_pos, init_step=state.ep_step,
                )
                next_k, next_v, next_valid = next_ep_cache.ep_keys, next_ep_cache.ep_vals, next_ep_cache.ep_valid
                next_pos, next_step = next_ep_cache.ep_pos, next_ep_cache.ep_step
            else:
                (
                    x, next_k, next_v, next_valid, next_pos, next_step,
                    ep_k_bank, ep_v_bank, ep_read_mask, ep_bank_pos, ep_tok_pos, ep_bank_valid, ep_act, ep_read_cache,
                ) = self.episodic(
                    x, state.ep_keys, state.ep_vals, state.ep_valid, tok_valid, doc_starts,
                    ep_pos=state.ep_pos, ep_step=state.ep_step,
                )
            slot_write = ep_act

        if self.pbwm is not None:
            x, slots, slot_write = self.pbwm(x, state.slots, tok_valid, doc_starts)

        return MemoryResult(
            x, SOMAState(fast_weights, slots, next_k, next_v, next_valid, next_pos, next_step), surprise, slot_write,
            ep_k_bank, ep_v_bank, ep_read_mask, ep_bank_pos, ep_tok_pos, ep_bank_valid,
            next_delta_cache, next_ep_cache, ep_read_cache,
        )