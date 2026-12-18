"""Dual-tier associative memory (SOMA v6): O(d) Conv-DeltaNet + O(e^d) Key-Value Epanechnikov LSR2.

  GatedDeltaFastWeights   Tier-1 O(d) linear working scratchpad with multi-scale retention (half-lives 8..1024),
                          3-tap causal key/query mixing, exact parallel Schur-complement WY solve (training),
                          and exact O(1) single-step recurrence (cached autoregressive decoding).
  EpisodicLSRMemory       Tier-2 O(e^d) non-parametric Key-Value Episodic DenseAM using compact-support
                          Epanechnikov LSR2 (arXiv:2506.10801). Fine-grained 16-token chunks are compressed into
                          unit-RMS keys and values stored in a padding-safe FIFO bank outside the 5M param cap.
  PBWMWorkingMemory       Optional prefrontal registers (off by default in v6).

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

from .primitives import CorticalColumnLinear, RMSNorm, causal_conv3, unit_rms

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
    """Compile pure-tensor DeltaNet recurrence & Episodic LSR2 kernels (avoids `state is None` recompile churn)."""
    global _COMPILED_DELTA_REC, _COMPILED_LSR2_KERNEL, _COMPILED_MEM_DYNAMIC
    if _COMPILED_DELTA_REC is None or _COMPILED_MEM_DYNAMIC != dynamic:
        _COMPILED_DELTA_REC = torch.compile(_delta_chunk_recurrence, dynamic=dynamic)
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

    def _map(self, fn: Callable[[torch.Tensor], torch.Tensor]) -> "SOMAState":
        return SOMAState(
            fast_weights=None if self.fast_weights is None else fn(self.fast_weights),
            slots=None if self.slots is None else fn(self.slots),
            ep_keys=None if self.ep_keys is None else fn(self.ep_keys),
            ep_vals=None if self.ep_vals is None else fn(self.ep_vals),
            ep_valid=None if self.ep_valid is None else fn(self.ep_valid),
        )

    def detach(self) -> "SOMAState":
        return self._map(lambda t: t.detach())

    def to(self, device: torch.device) -> "SOMAState":
        return self._map(lambda t: t.to(device))

    def expand(self, batch_size: int) -> "SOMAState":
        """Repeat a single-sample state for `batch_size` parallel branches."""
        return self._map(lambda t: t if t.shape[0] == batch_size else t.expand(batch_size, *t.shape[1:]))


@dataclass
class DeltaCache:
    """Exact O(1) incremental state for one GatedDeltaFastWeights module."""

    fast_weights: torch.Tensor                  # (N, H, D/H, D/H) float32
    q_conv: Optional[torch.Tensor] = None       # (N, 2, D)
    k_conv: Optional[torch.Tensor] = None       # (N, 2, D)


@dataclass
class EpisodicCache:
    """Exact incremental chunk-accumulation state for Key-Value EpisodicLSRMemory."""

    ep_keys: torch.Tensor                       # (B, Cap, D) float32
    ep_vals: torch.Tensor                       # (B, Cap, D) float32
    ep_valid: torch.Tensor                      # (B, Cap) bool
    pending_x: torch.Tensor                     # (B, r, D) where 0 <= r < chunk_size


class MemoryResult(NamedTuple):
    hidden: torch.Tensor
    state: SOMAState
    surprise_lr: torch.Tensor
    slot_write: torch.Tensor
    ep_key_bank: Optional[torch.Tensor] = None   # (B, M, D) for looped LSR2 reads
    ep_val_bank: Optional[torch.Tensor] = None   # (B, M, D) for looped LSR2 reads
    ep_read_mask: Optional[torch.Tensor] = None  # (B, T, M) bool (causal & doc-isolated)
    delta_cache: Optional[DeltaCache] = None
    ep_cache: Optional[EpisodicCache] = None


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
        fn = _COMPILED_DELTA_REC if (_COMPILED_DELTA_REC is not None and q.is_cuda) else _delta_chunk_recurrence
        return fn(q, k, v, log_alpha, beta, state, self.chunk_size, self._tril_mask, self._strict_tril_mask)


class EpisodicLSRMemory(nn.Module):
    """Non-parametric O(e^d) Key-Value Episodic DenseAM using compact-support Epanechnikov LSR2 (arXiv:2506.10801).

    Compresses fine-grained 16-token chunks into separate unit-RMS keys `xi_key` and content values `xi_val`
    stored in a padding-safe FIFO bank carried in `SOMAState` (capacity 256..1024+ outside the 5M param cap):
        r_mu = ReLU(1 - beta_ep * ||u - xi_key_mu||^2 / (2 d))   (EXACTLY 0.0 outside the Epanechnikov ball!)
        delta = (sum_mu r_mu * xi_val_mu) / (1 + sum_mu r_mu^2)
    so unrelated memories contribute zero interference while matching long-range episodes snap cleanly.
    """

    def __init__(
        self,
        d_model: int = 256,
        chunk_size: int = 16,
        capacity: int = 256,
        n_columns: int = 1,
        tract_rank: int = 0,
        use_column_mix: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.chunk_size = max(4, int(chunk_size))
        self.capacity = max(4, int(capacity))

        self.ep_norm = RMSNorm(d_model)
        self.ep_pool_q = nn.Parameter(torch.randn(d_model) / math.sqrt(d_model))
        self.ep_key_proj = CorticalColumnLinear(d_model, d_model, n_columns, tract_rank, orthogonal=True)
        self.ep_val_proj = CorticalColumnLinear(
            d_model, d_model, n_columns, tract_rank, orthogonal=True, mix_input=use_column_mix
        )
        self.ep_q_proj = CorticalColumnLinear(d_model, d_model, n_columns, tract_rank, orthogonal=True)

        # Initial beta_ep = 1.0 -> activates for cos(u, k) > 0.0 so gradients flow cleanly from step 0
        self.raw_beta_ep = nn.Parameter(torch.tensor(math.log(math.expm1(1.0))))
        self.ep_gate = nn.Parameter(torch.full((d_model,), 0.20))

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
        self, key_bank: torch.Tensor, val_bank: torch.Tensor, out_valid: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Keep valid episodes in exact chronological order at the right end of the FIFO (padding-safe)."""
        order = out_valid.to(torch.int8).argsort(dim=1, stable=True)
        idx = order.unsqueeze(-1).expand_as(key_bank)
        next_k = key_bank.gather(1, idx)[:, -self.capacity:].float()
        next_v = val_bank.gather(1, idx)[:, -self.capacity:].float()
        next_valid = out_valid.gather(1, order)[:, -self.capacity:]
        return next_k, next_v, next_valid

    def read_lsr2(
        self,
        h: torch.Tensor,
        key_bank: torch.Tensor,
        val_bank: torch.Tensor,
        read_mask: torch.Tensor,
        ep_gain: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact compact-support Key-Value Epanechnikov LSR2 retrieval.

        Supports `h` of shape `(B, T, D)` or `(B, K, T, D)`, `key_bank`/`val_bank`: `(B, M, D)`,
        `read_mask`: `(B, T, M)`. Optional `ep_gain: (1, K, 1, 1)` scales per-cell episodic sensitivity.
        """
        q = self.ep_q_proj(h)
        u = unit_rms(q.float()).to(h.dtype)
        fn = (
            _COMPILED_LSR2_KERNEL
            if (_COMPILED_LSR2_KERNEL is not None and u.is_cuda and not (hasattr(torch, "compiler") and torch.compiler.is_compiling()))
            else _lsr2_retrieve_kernel
        )
        return fn(u, key_bank, val_bank, read_mask, self.raw_beta_ep, self.d_model, ep_gain)

    def forward(
        self,
        x: torch.Tensor,
        ep_keys: Optional[torch.Tensor] = None,
        ep_vals: Optional[torch.Tensor] = None,
        ep_valid: Optional[torch.Tensor] = None,
        tok_valid: Optional[torch.Tensor] = None,
        doc_starts: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(x_out, next_k, next_v, next_valid, key_bank, val_bank, read_mask, activity)`."""
        bsz, seq_len, dim = x.shape
        c = self.chunk_size
        valid = torch.ones((bsz, seq_len), device=x.device, dtype=torch.bool) if tok_valid is None else tok_valid > 0.5

        if ep_keys is None or ep_vals is None or ep_valid is None:
            prev_k = x.new_zeros((bsz, self.capacity, dim))
            prev_v = x.new_zeros((bsz, self.capacity, dim))
            prev_valid = torch.zeros((bsz, self.capacity), dtype=torch.bool, device=x.device)
        else:
            prev_k = ep_keys.to(x.dtype)
            prev_v = ep_vals.to(x.dtype)
            prev_valid = ep_valid.to(device=x.device, dtype=torch.bool)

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
        key_bank = torch.cat([prev_k, new_k], dim=1)
        val_bank = torch.cat([prev_v, new_v], dim=1)
        bank_valid = torch.cat([prev_valid, new_valid], dim=1)

        # Strictly causal visibility: token t in chunk c_t only reads prev_ep + completed chunks < c_t
        tok_chunk = torch.arange(seq_len, device=x.device) // c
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

        delta, activity = self.read_lsr2(x, key_bank, val_bank, read_mask)
        y = x + torch.tanh(self.ep_gate).to(x.dtype) * delta

        next_k, next_v, next_valid = self._compact_fifo(key_bank, val_bank, out_valid)
        return y, next_k, next_v, next_valid, key_bank, val_bank, read_mask, activity

    def forward_cached(
        self,
        x: torch.Tensor,
        cache: Optional[EpisodicCache] = None,
        init_keys: Optional[torch.Tensor] = None,
        init_vals: Optional[torch.Tensor] = None,
        init_valid: Optional[torch.Tensor] = None,
        tok_valid: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, EpisodicCache, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact incremental prefill or single-step episodic read/write matching full forward."""
        bsz, seq_len, dim = x.shape
        c = self.chunk_size
        if cache is None:
            if init_keys is None or init_vals is None or init_valid is None:
                prev_k = x.new_zeros((bsz, self.capacity, dim), dtype=torch.float32)
                prev_v = x.new_zeros((bsz, self.capacity, dim), dtype=torch.float32)
                prev_valid = torch.zeros((bsz, self.capacity), dtype=torch.bool, device=x.device)
            else:
                prev_k = init_keys.float()
                prev_v = init_vals.float()
                prev_valid = init_valid.to(device=x.device, dtype=torch.bool)
            pending = x.new_zeros((bsz, 0, dim))
        else:
            prev_k, prev_v, prev_valid, pending = cache.ep_keys, cache.ep_vals, cache.ep_valid, cache.pending_x

        if seq_len == 1:
            # Token at current partial chunk reads only already-completed episodes in prev_k/prev_v
            read_mask = prev_valid.unsqueeze(1)                               # (B, 1, Cap)
            delta, activity = self.read_lsr2(x, prev_k, prev_v, read_mask)
            y = x + torch.tanh(self.ep_gate).to(x.dtype) * delta
            key_bank, val_bank = prev_k, prev_v

            # Append x into pending chunk; if a full chunk of `c` tokens finishes, commit it for future tokens
            pending_next = torch.cat([pending, x], dim=1)
            if pending_next.shape[1] >= c:
                chunk = pending_next[:, :c].unsqueeze(1)                      # (B, 1, C, D)
                writable = torch.ones((bsz, 1, c), device=x.device, dtype=torch.bool)
                new_k, new_v, new_valid = self._pool_chunks(chunk, writable)
                if tok_valid is not None:
                    new_valid = new_valid & (tok_valid[:, 0] > 0.5).unsqueeze(1)
                next_k, next_v, next_valid = self._compact_fifo(
                    torch.cat([prev_k.to(x.dtype), new_k], dim=1),
                    torch.cat([prev_v.to(x.dtype), new_v], dim=1),
                    torch.cat([prev_valid, new_valid], dim=1),
                )
                pending_next = pending_next[:, c:]
            else:
                next_k, next_v, next_valid = prev_k, prev_v, prev_valid
            return y, EpisodicCache(next_k, next_v, next_valid, pending_next), key_bank, val_bank, read_mask, activity

        # Prefill path (`seq_len > 1`, `pending` is empty): commit only FULL chunks into next cache; keep remainder
        combined = torch.cat([pending, x], dim=1)
        total = combined.shape[1]
        n_full = total // c
        rem = total % c
        if n_full > 0:
            full_chunks = combined[:, : n_full * c].unflatten(1, (n_full, c))
            if tok_valid is not None:
                v_full = F.pad(tok_valid > 0.5, (pending.shape[1], 0), value=True)[:, : n_full * c].unflatten(1, (n_full, c))
            else:
                v_full = torch.ones((bsz, n_full, c), device=x.device, dtype=torch.bool)
            new_k, new_v, new_valid = self._pool_chunks(full_chunks, v_full)
            key_bank = torch.cat([prev_k.to(x.dtype), new_k], dim=1)
            val_bank = torch.cat([prev_v.to(x.dtype), new_v], dim=1)
            bank_valid = torch.cat([prev_valid, new_valid], dim=1)
            next_k, next_v, next_valid = self._compact_fifo(key_bank, val_bank, bank_valid)
        else:
            key_bank, val_bank, bank_valid = prev_k.to(x.dtype), prev_v.to(x.dtype), prev_valid
            next_k, next_v, next_valid = prev_k, prev_v, prev_valid

        tok_chunk = (torch.arange(seq_len, device=x.device) + pending.shape[1]) // c
        slot_idx = torch.arange(self.capacity + n_full, device=x.device)
        causal_slot = slot_idx.unsqueeze(0) < (self.capacity + tok_chunk).unsqueeze(1)
        read_mask = causal_slot.unsqueeze(0) & bank_valid.unsqueeze(1)

        delta, activity = self.read_lsr2(x, key_bank, val_bank, read_mask)
        y = x + torch.tanh(self.ep_gate).to(x.dtype) * delta
        pending_next = combined[:, n_full * c :] if rem > 0 else x.new_zeros((bsz, 0, dim))
        return y, EpisodicCache(next_k, next_v, next_valid, pending_next), key_bank, val_bank, read_mask, activity


class PBWMWorkingMemory(nn.Module):
    """Prefrontal registers (optional, disabled by default in v6)."""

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
    """Sensory dual-tier memory: O(d) Conv-DeltaNet scratchpad + O(e^d) Key-Value Episodic LSR2 bank."""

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
        fast_weights = slots = next_k = next_v = next_valid = ep_k_bank = ep_v_bank = ep_read_mask = None
        next_delta_cache = next_ep_cache = None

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
                x, next_ep_cache, ep_k_bank, ep_v_bank, ep_read_mask, ep_act = self.episodic.forward_cached(
                    x, ep_cache, state.ep_keys, state.ep_vals, state.ep_valid, tok_valid
                )
                next_k, next_v, next_valid = next_ep_cache.ep_keys, next_ep_cache.ep_vals, next_ep_cache.ep_valid
            else:
                x, next_k, next_v, next_valid, ep_k_bank, ep_v_bank, ep_read_mask, ep_act = self.episodic(
                    x, state.ep_keys, state.ep_vals, state.ep_valid, tok_valid, doc_starts
                )
            slot_write = ep_act

        if self.pbwm is not None:
            x, slots, slot_write = self.pbwm(x, state.slots, tok_valid, doc_starts)

        return MemoryResult(
            x, SOMAState(fast_weights, slots, next_k, next_v, next_valid), surprise, slot_write,
            ep_k_bank, ep_v_bank, ep_read_mask, next_delta_cache, next_ep_cache,
        )
