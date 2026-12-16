"""Plastic working memory: the part of SOMA that keeps learning while it runs.

Two complementary mechanisms write into one `SOMAState` that can be carried across windows and turns:

  GatedDeltaFastWeights   W_t = a_t W_{t-1} + b_t (v_t - a_t W_{t-1} k_t) k_t^T,   o_t = W_t q_t
                          Multi-scale retention across heads (half-lives 8..512 tokens), causal 3-tap
                          key/query mixing, and exact parallel chunkwise WY evaluation via bottom-up
                          Schur-complement block inversion (zero `solve_triangular` calls).
  PBWMWorkingMemory       Optional prefrontal registers updated once per chunk.

Both are strictly causal, ignore padding, and reset cleanly at `<BOS>` document boundaries.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, List, NamedTuple, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .primitives import RMSNorm, causal_conv3

# log-decay applied at a document start: exp(-40) ~ 4e-18 erases the past without hurting float32 precision
_RESET_LOG_DECAY = -40.0


@dataclass
class SOMAState:
    """Memory content after some prefix of the stream. A disabled mechanism leaves its field as None."""

    fast_weights: Optional[torch.Tensor] = None  # (B, H, D/H, D/H)
    slots: Optional[torch.Tensor] = None         # (B, S, D)

    def _map(self, fn: Callable[[torch.Tensor], torch.Tensor]) -> "SOMAState":
        return SOMAState(
            fast_weights=None if self.fast_weights is None else fn(self.fast_weights),
            slots=None if self.slots is None else fn(self.slots),
        )

    def detach(self) -> "SOMAState":
        return self._map(lambda t: t.detach())

    def to(self, device: torch.device) -> "SOMAState":
        return self._map(lambda t: t.to(device))

    def expand(self, batch_size: int) -> "SOMAState":
        """Repeat a single-sample state for `batch_size` parallel branches."""
        return self._map(lambda t: t if t.shape[0] == batch_size else t.expand(batch_size, *t.shape[1:]))


class MemoryResult(NamedTuple):
    hidden: torch.Tensor
    state: SOMAState
    surprise_lr: torch.Tensor
    slot_write: torch.Tensor


def _masked_mean(values: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    values = values.detach().float()
    if mask is None:
        return values.mean()
    mask = mask.expand_as(values)
    return (values * mask).sum() / mask.sum().clamp(min=1.0)


def _invert_unit_lower_triangular(a: torch.Tensor) -> torch.Tensor:
    """Exact inverse of `(I + a)` where `a` is strictly lower triangular of shape `(..., C, C)`.

    For power-of-2 `C` (default 32), computes the exact inverse via bottom-up 2x2 Schur-complement block
    inversion: every intermediate block is the exact inverse of a sub-chunk, so entries remain O(1) even for
    identical keys (no Neumann cancellation) while using pure batched matmuls instead of `solve_triangular`.
    """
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
    """Multi-scale Delta-rule fast weights: each token corrects what memory currently predicts for its key."""

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 8,
        chunk_size: int = 32,
        min_halflife: float = 8.0,
        max_halflife: float = 512.0,
        use_mem_conv: bool = True,
    ) -> None:
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by mem_heads")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.chunk_size = max(4, int(chunk_size))
        self.use_mem_conv = bool(use_mem_conv)

        self.norm = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        if self.use_mem_conv:
            # Causal 3-tap n-gram mixing on q and k (initialized to exact identity)
            self.q_conv = nn.Parameter(torch.zeros(3, d_model))
            self.k_conv = nn.Parameter(torch.zeros(3, d_model))
            with torch.no_grad():
                self.q_conv[0].fill_(1.0)
                self.k_conv[0].fill_(1.0)
        else:
            self.q_conv = self.k_conv = None

        self.alpha_proj = nn.Linear(d_model, n_heads)  # per-head retention
        self.beta_proj = nn.Linear(d_model, n_heads)   # per-head write rate
        nn.init.zeros_(self.alpha_proj.weight)
        nn.init.zeros_(self.beta_proj.weight)
        nn.init.constant_(self.beta_proj.bias, -1.0)   # sigmoid ~ 0.27

        # Multi-scale log-spaced half-lives across heads: fast local heads + slow cross-window heads
        with torch.no_grad():
            lo, hi = max(2.0, float(min_halflife)), max(4.0, float(max_halflife))
            if n_heads == 1:
                half_lives = torch.tensor([math.sqrt(lo * hi)], dtype=torch.float32)
            else:
                half_lives = torch.exp(torch.linspace(math.log(lo), math.log(hi), n_heads, dtype=torch.float32))
            target_alpha = torch.exp(math.log(0.5) / half_lives).clamp(1e-4, 1.0 - 1e-4)
            self.alpha_proj.bias.copy_(torch.log(target_alpha / (1.0 - target_alpha)))

        self.fast_gate = nn.Parameter(torch.full((d_model,), 0.25))

        tril = torch.ones((self.chunk_size, self.chunk_size), dtype=torch.bool).tril()
        self.register_buffer("_tril_mask", tril, persistent=False)
        self.register_buffer("_strict_tril_mask", tril.tril(-1), persistent=False)

    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        return x.float().unflatten(-1, (self.n_heads, self.head_dim)).transpose(1, 2)

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[torch.Tensor] = None,
        tok_valid: Optional[torch.Tensor] = None,
        doc_starts: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(x_out, final_state, mean_write_rate)`."""
        xn = self.norm(x)
        if tok_valid is not None:
            xn = xn * tok_valid.to(xn.dtype).unsqueeze(-1)

        q_in = self.q_proj(xn)
        k_in = self.k_proj(xn)
        if self.use_mem_conv:
            q_in = causal_conv3(q_in, self.q_conv, doc_starts)
            k_in = causal_conv3(k_in, self.k_conv, doc_starts)

        q = F.normalize(self._heads(q_in), dim=-1)
        k = F.normalize(self._heads(k_in), dim=-1)
        v = self._heads(self.v_proj(xn))

        log_alpha = F.logsigmoid(self.alpha_proj(xn).float()).transpose(1, 2)  # (B, H, T)
        beta = torch.sigmoid(self.beta_proj(xn).float()).transpose(1, 2).clamp(max=0.95)
        if doc_starts is not None:
            log_alpha = log_alpha.masked_fill(doc_starts.unsqueeze(1), _RESET_LOG_DECAY)
        valid = None if tok_valid is None else tok_valid.float().unsqueeze(1)
        if valid is not None:  # padding neither decays nor writes
            log_alpha = log_alpha * valid
            beta = beta * valid

        if state is None:
            state = x.new_zeros((x.shape[0], self.n_heads, self.head_dim, self.head_dim), dtype=torch.float32)

        # Keep the recurrence in float32 so bf16/fp16 rounding never drifts across chunks
        with torch.autocast(device_type=x.device.type, enabled=False):
            out, state = self._recurrence(q, k, v, log_alpha, beta, state.float())

        gate = torch.tanh(self.fast_gate).to(x.dtype)
        y = x + gate * self.o_proj(out.transpose(1, 2).flatten(2).to(x.dtype))
        return y, state, _masked_mean(beta, valid)

    def _recurrence(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        log_alpha: torch.Tensor,
        beta: torch.Tensor,
        state: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact parallel chunkwise WY evaluation of the gated delta recurrence."""
        seq_len = q.shape[2]
        c = self.chunk_size
        pad = (-seq_len) % c
        if pad:
            # Dummy pad tokens have log_alpha=0 (retention=1) and beta=0 (no write), leaving `state` exact
            q = F.pad(q, (0, 0, 0, pad))
            k = F.pad(k, (0, 0, 0, pad))
            v = F.pad(v, (0, 0, 0, pad))
            log_alpha = F.pad(log_alpha, (0, pad))
            beta = F.pad(beta, (0, pad))

        n_chunks = (seq_len + pad) // c
        q_c = q.unflatten(2, (n_chunks, c))       # (B, H, N, C, Dh)
        k_c = k.unflatten(2, (n_chunks, c))
        v_c = v.unflatten(2, (n_chunks, c))
        la_c = log_alpha.unflatten(2, (n_chunks, c))  # (B, H, N, C)
        b_c = beta.unflatten(2, (n_chunks, c))

        g = la_c.cumsum(dim=-1)                   # (B, H, N, C), <= 0
        diff = (g.unsqueeze(-1) - g.unsqueeze(-2)).clamp(max=0.0)
        decay = torch.exp(diff) * self._tril_mask  # (B, H, N, C, C), lower triangular

        b = b_c.unsqueeze(-1)                     # (B, H, N, C, 1)
        exp_g = torch.exp(g).unsqueeze(-1)        # (B, H, N, C, 1)

        # Invert (I + A) in parallel across all chunks via Schur block inversion
        a = (b * (decay * self._strict_tril_mask)) * (k_c @ k_c.transpose(-1, -2))
        inv_l = _invert_unit_lower_triangular(a)
        u0 = inv_l @ (b * v_c)                    # (B, H, N, C, Dh)
        w0 = inv_l @ (b * exp_g * k_c)            # (B, H, N, C, Dh)

        g_end = g[..., -1:]                       # (B, H, N, 1)
        decay_end = torch.exp(g_end).unsqueeze(-1)  # (B, H, N, 1, 1)
        k_end = torch.exp((g_end - g).clamp(max=0.0)).unsqueeze(-1) * k_c

        # Inter-chunk state carry (only N tiny matmuls, no solves)
        u_chunks: List[torch.Tensor] = []
        s_chunks: List[torch.Tensor] = []
        for idx in range(n_chunks):
            s_chunks.append(state)
            u_i = u0[:, :, idx] - w0[:, :, idx] @ state.transpose(-1, -2)
            u_chunks.append(u_i)
            state = decay_end[:, :, idx] * state + u_i.transpose(-1, -2) @ k_end[:, :, idx]

        u_all = torch.stack(u_chunks, dim=2)
        s_all = torch.stack(s_chunks, dim=2)

        # Parallel intra-chunk + carried readouts across all chunks
        carried = exp_g * (q_c @ s_all.transpose(-1, -2))
        intra = (decay * (q_c @ k_c.transpose(-1, -2))) @ u_all
        out = (carried + intra).flatten(2, 3)[:, :, :seq_len, :]
        return out, state


class PBWMWorkingMemory(nn.Module):
    """Prefrontal registers: a chunk reads what earlier chunks wrote, then decides what to write or keep."""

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
        """Return `(x_out, final_slots, mean_write_gate)`."""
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
    """Fast weights followed by optional working-memory registers, sharing one `SOMAState`."""

    def __init__(
        self,
        d_model: int = 256,
        mem_heads: int = 8,
        mem_slots: int = 12,
        mem_slot_dim: int = 128,
        chunk_size: int = 32,
        use_fast_weights: bool = True,
        use_slots: bool = False,
        min_halflife: float = 8.0,
        max_halflife: float = 512.0,
        use_mem_conv: bool = True,
    ) -> None:
        super().__init__()
        self.fast = (
            GatedDeltaFastWeights(d_model, mem_heads, chunk_size, min_halflife, max_halflife, use_mem_conv)
            if use_fast_weights
            else None
        )
        self.pbwm = PBWMWorkingMemory(d_model, mem_slots, mem_slot_dim, chunk_size) if use_slots else None

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[SOMAState] = None,
        tok_valid: Optional[torch.Tensor] = None,
        doc_starts: Optional[torch.Tensor] = None,
    ) -> MemoryResult:
        state = state or SOMAState()
        for held in (state.fast_weights, state.slots):
            if held is not None and held.shape[0] != x.shape[0]:
                raise ValueError(f"Memory state holds {held.shape[0]} samples but the batch has {x.shape[0]}.")

        surprise = slot_write = x.new_zeros((), dtype=torch.float32)
        fast_weights = slots = None
        if self.fast is not None:
            x, fast_weights, surprise = self.fast(x, state.fast_weights, tok_valid, doc_starts)
        if self.pbwm is not None:
            x, slots, slot_write = self.pbwm(x, state.slots, tok_valid, doc_starts)
        return MemoryResult(x, SOMAState(fast_weights, slots), surprise, slot_write)