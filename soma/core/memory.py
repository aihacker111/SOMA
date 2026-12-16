"""Plastic working memory + Non-parametric Episodic Epanechnikov LSR2 DenseAM (arXiv:2506.10801).

  GatedDeltaFastWeights   O(n) working scratchpad with multi-scale retention (half-lives 8..512 tokens),
                          3-tap causal key/query mixing, and exact parallel Schur-complement WY solve.
  EpisodicLSRMemory       O(e^n) non-parametric episodic buffer of compressed chunk/turn vectors read via
                          exact compact-support Epanechnikov LSR2 gradient (0.0 outside ball radius).
  PBWMWorkingMemory       Optional prefrontal registers (off by default in v5.2).

All mechanisms are strictly causal, ignore padding, and isolate packed documents at `<BOS>`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, List, NamedTuple, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .primitives import RMSNorm, causal_conv3, unit_rms

_RESET_LOG_DECAY = -40.0


@dataclass
class SOMAState:
    """Memory content after some prefix of the stream. Disabled mechanisms leave their fields as None."""

    fast_weights: Optional[torch.Tensor] = None  # (B, H, D/H, D/H)
    slots: Optional[torch.Tensor] = None         # (B, S, D)
    episodic: Optional[torch.Tensor] = None      # (B, Cap, D) unit-RMS episode bank (float32)
    ep_valid: Optional[torch.Tensor] = None      # (B, Cap) bool

    def _map(self, fn: Callable[[torch.Tensor], torch.Tensor]) -> "SOMAState":
        return SOMAState(
            fast_weights=None if self.fast_weights is None else fn(self.fast_weights),
            slots=None if self.slots is None else fn(self.slots),
            episodic=None if self.episodic is None else fn(self.episodic),
            ep_valid=None if self.ep_valid is None else fn(self.ep_valid),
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
    ep_bank: Optional[torch.Tensor] = None       # (B, Cap + N_c, D) for looped LSR2 reads
    ep_read_mask: Optional[torch.Tensor] = None  # (B, T, Cap + N_c) bool (causal & doc-isolated)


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
    """Multi-scale Delta-rule fast weights: O(n) working scratchpad updated at every token."""

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 8,
        chunk_size: int = 64,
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

        # Multi-scale log-spaced half-lives across heads (8..512 tokens)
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
        seq_len = q.shape[2]
        c = self.chunk_size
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
        decay = torch.exp(diff) * self._tril_mask

        b = b_c.unsqueeze(-1)
        exp_g = torch.exp(g).unsqueeze(-1)

        a = (b * (decay * self._strict_tril_mask)) * (k_c @ k_c.transpose(-1, -2))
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


class EpisodicLSRMemory(nn.Module):
    """Non-parametric O(e^n) Episodic DenseAM using compact-support Epanechnikov LSR2 (arXiv:2506.10801).

    Compresses each chunk into one unit-RMS episode vector stored in a fixed-capacity FIFO bank carried in
    `SOMAState`. Reading performs an exact Epanechnikov LSR2 gradient step:
        r_mu = ReLU(1 - beta_ep * ||u - xi_mu||^2 / (2 d))   (EXACTLY 0.0 outside the Epanechnikov ball!)
        delta = (sum_mu r_mu * xi_mu - (sum_mu r_mu) * u) / (1 + sum_mu r_mu^2)
    so unrelated older episodes contribute zero interference while matching long-range memories snap cleanly.
    """

    def __init__(self, d_model: int = 256, chunk_size: int = 64, capacity: int = 64) -> None:
        super().__init__()
        self.d_model = d_model
        self.chunk_size = max(4, int(chunk_size))
        self.capacity = max(4, int(capacity))

        self.ep_norm = RMSNorm(d_model)
        self.ep_pool_q = nn.Parameter(torch.randn(d_model) / math.sqrt(d_model))
        self.ep_write_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.orthogonal_(self.ep_write_proj.weight)

        # Initial beta_ep ~ 1.15 -> Epanechnikov ball activates for cosine > ~0.13 (0.0 for unrelated turns!)
        self.raw_beta_ep = nn.Parameter(torch.tensor(math.log(math.expm1(1.15))))
        self.ep_gate = nn.Parameter(torch.full((d_model,), 0.20))

    def read_lsr2(
        self, h: torch.Tensor, bank: torch.Tensor, read_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact compact-support Epanechnikov LSR2 retrieval gradient.

        Supports `h` of shape `(B, T, D)` or `(B, K, T, D)`, `bank: (B, M, D)`, `read_mask: (B, T, M)`.
        Returns `(delta_like_h, mean_active_fraction)`.
        """
        dtype = h.dtype
        is_4d = h.ndim == 4
        if is_4d:
            u = unit_rms(h.float()).to(dtype)                                # (B, K, T, D)
            dot = torch.einsum("bktd,bmd->bktm", u, bank.to(dtype)).float()
            u_sq = u.float().pow(2).sum(dim=-1, keepdim=True)                # (B, K, T, 1)
            b_sq = bank.float().pow(2).sum(dim=-1)[:, None, None, :]         # (B, 1, 1, M)
            mask = read_mask[:, None, :, :]                                  # (B, 1, T, M)
        else:
            u = unit_rms(h.float()).to(dtype)                                # (B, T, D)
            dot = (u @ bank.to(dtype).transpose(-1, -2)).float()             # (B, T, M)
            u_sq = u.float().pow(2).sum(dim=-1, keepdim=True)                # (B, T, 1)
            b_sq = bank.float().pow(2).sum(dim=-1).unsqueeze(1)              # (B, 1, M)
            mask = read_mask                                                 # (B, T, M)

        beta = F.softplus(self.raw_beta_ep).float().clamp(min=0.25, max=16.0)
        d_bar = ((u_sq + b_sq) * 0.5 - dot).clamp(min=0.0) / self.d_model
        r = F.relu(1.0 - beta * d_bar).masked_fill(~mask, 0.0)               # EXACT 0.0 outside ball or masked!
        denom = 1.0 + r.pow(2).sum(dim=-1, keepdim=True)
        w = (r / denom).to(dtype)
        w_sum = w.sum(dim=-1, keepdim=True)

        if is_4d:
            retrieved = torch.einsum("bktm,bmd->bktd", w, bank.to(dtype))
        else:
            retrieved = w @ bank.to(dtype)
        delta = retrieved - w_sum * u
        activity = (r.detach() > 0).float().mean()
        return delta, activity

    def forward(
        self,
        x: torch.Tensor,
        episodic: Optional[torch.Tensor] = None,
        ep_valid: Optional[torch.Tensor] = None,
        tok_valid: Optional[torch.Tensor] = None,
        doc_starts: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(x_out, next_ep, next_valid, bank, read_mask, activity)`."""
        bsz, seq_len, dim = x.shape
        c = self.chunk_size
        valid = torch.ones((bsz, seq_len), device=x.device, dtype=torch.bool) if tok_valid is None else tok_valid > 0.5

        if episodic is None or ep_valid is None:
            prev_ep = x.new_zeros((bsz, self.capacity, dim))
            prev_valid = torch.zeros((bsz, self.capacity), dtype=torch.bool, device=x.device)
        else:
            prev_ep = episodic.to(x.dtype)
            prev_valid = ep_valid.to(device=x.device, dtype=torch.bool)

        pad = (-seq_len) % c
        n_chunks = (seq_len + pad) // c
        x_pad = F.pad(x, (0, 0, 0, pad)) if pad else x
        v_pad = F.pad(valid, (0, pad), value=False) if pad else valid

        if doc_starts is not None:
            ds_pad = F.pad(doc_starts, (0, pad), value=False) if pad else doc_starts
            doc_ids_full = ds_pad.to(torch.int32).cumsum(dim=1)
            doc_ids_c = doc_ids_full.unflatten(1, (n_chunks, c))
            chunk_doc_id = doc_ids_c[:, :, -1]                               # (B, N_c)
            writable = v_pad.unflatten(1, (n_chunks, c)) & (doc_ids_c == chunk_doc_id.unsqueeze(-1))
            tok_doc_id = doc_ids_full[:, :seq_len]                           # (B, T)
        else:
            chunk_doc_id = None
            writable = v_pad.unflatten(1, (n_chunks, c))
            tok_doc_id = None

        # Attention-pool every chunk in parallel into 1 unit-RMS episode vector
        xn = self.ep_norm(x_pad.unflatten(1, (n_chunks, c)))                 # (B, N_c, C, D)
        scores = (xn @ self.ep_pool_q.to(xn.dtype)).float() / math.sqrt(dim) # (B, N_c, C)
        scores = scores.masked_fill(~writable, -1e4)
        new_valid = writable.any(dim=-1)                                     # (B, N_c)
        weights = F.softmax(scores, dim=-1).to(xn.dtype) * new_valid.unsqueeze(-1)
        pooled = (weights.unsqueeze(-1) * xn).sum(dim=-2)                    # (B, N_c, D)
        new_ep = unit_rms(self.ep_write_proj(pooled).float()).to(x.dtype)
        new_ep = new_ep * new_valid.to(x.dtype).unsqueeze(-1)

        bank = torch.cat([prev_ep, new_ep], dim=1)                           # (B, Cap + N_c, D)
        bank_valid = torch.cat([prev_valid, new_valid], dim=1)               # (B, Cap + N_c)

        # Strictly causal slot visibility: token t in chunk c_t only reads prev_ep + chunks < c_t
        tok_chunk = torch.arange(seq_len, device=x.device) // c
        slot_idx = torch.arange(self.capacity + n_chunks, device=x.device)
        causal_slot = slot_idx.unsqueeze(0) < (self.capacity + tok_chunk).unsqueeze(1)  # (T, Cap + N_c)
        read_mask = causal_slot.unsqueeze(0) & bank_valid.unsqueeze(1)       # (B, T, Cap + N_c)

        if tok_doc_id is not None and chunk_doc_id is not None:
            prev_doc_id = torch.zeros((bsz, self.capacity), dtype=torch.int32, device=x.device)
            bank_doc_id = torch.cat([prev_doc_id, chunk_doc_id], dim=1)
            read_mask = read_mask & (tok_doc_id.unsqueeze(2) == bank_doc_id.unsqueeze(1))
            last_doc = tok_doc_id[:, -1:]
            out_valid = bank_valid & (bank_doc_id == last_doc)
        else:
            out_valid = bank_valid

        delta, activity = self.read_lsr2(x, bank, read_mask)
        y = x + torch.tanh(self.ep_gate).to(x.dtype) * delta

        next_ep = bank[:, -self.capacity:].float()
        next_valid = out_valid[:, -self.capacity:]
        return y, next_ep, next_valid, bank, read_mask, activity


class PBWMWorkingMemory(nn.Module):
    """Prefrontal registers (optional, disabled by default in v5.2)."""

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
    """Dual-tier memory: O(n) DeltaNet scratchpad + O(e^n) Episodic Epanechnikov LSR2 bank (+ optional slots)."""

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
        max_halflife: float = 512.0,
        use_mem_conv: bool = True,
        use_episodic: bool = True,
        ep_capacity: int = 64,
    ) -> None:
        super().__init__()
        self.fast = (
            GatedDeltaFastWeights(d_model, mem_heads, chunk_size, min_halflife, max_halflife, use_mem_conv)
            if use_fast_weights
            else None
        )
        self.episodic = EpisodicLSRMemory(d_model, chunk_size, ep_capacity) if use_episodic else None
        self.pbwm = PBWMWorkingMemory(d_model, mem_slots, mem_slot_dim, chunk_size) if use_slots else None

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[SOMAState] = None,
        tok_valid: Optional[torch.Tensor] = None,
        doc_starts: Optional[torch.Tensor] = None,
    ) -> MemoryResult:
        state = state or SOMAState()
        for held in (state.fast_weights, state.slots, state.episodic):
            if held is not None and held.shape[0] != x.shape[0]:
                raise ValueError(f"Memory state holds {held.shape[0]} samples but the batch has {x.shape[0]}.")

        surprise = slot_write = x.new_zeros((), dtype=torch.float32)
        fast_weights = slots = next_ep = next_valid = ep_bank = ep_read_mask = None
        if self.fast is not None:
            x, fast_weights, surprise = self.fast(x, state.fast_weights, tok_valid, doc_starts)
        if self.episodic is not None:
            x, next_ep, next_valid, ep_bank, ep_read_mask, ep_act = self.episodic(
                x, state.episodic, state.ep_valid, tok_valid, doc_starts
            )
            slot_write = ep_act
        if self.pbwm is not None:
            x, slots, slot_write = self.pbwm(x, state.slots, tok_valid, doc_starts)
        return MemoryResult(
            x, SOMAState(fast_weights, slots, next_ep, next_valid), surprise, slot_write, ep_bank, ep_read_mask
        )