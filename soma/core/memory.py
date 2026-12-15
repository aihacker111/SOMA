"""Plastic working memory: the part of SOMA that keeps learning while it runs.

Two complementary mechanisms write into one `SOMAState` that can be carried across windows and turns:

  GatedDeltaFastWeights   W_t = a_t W_{t-1} + b_t (v_t - a_t W_{t-1} k_t) k_t^T,   o_t = W_t q_t
                          Evaluated exactly, one chunk at a time, through a triangular solve.
  PBWMWorkingMemory       A few registers with learned write / keep / read gates, updated once per chunk.

Both are strictly causal, ignore padding, and can be reset at document boundaries.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, List, NamedTuple, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .primitives import RMSNorm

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


class GatedDeltaFastWeights(nn.Module):
    """Delta-rule fast weights: each token corrects what the memory currently predicts for its key."""

    def __init__(self, d_model: int = 256, n_heads: int = 8, chunk_size: int = 32) -> None:
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by mem_heads")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.chunk_size = max(4, int(chunk_size))

        self.norm = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        self.alpha_proj = nn.Linear(d_model, n_heads)  # retention
        self.beta_proj = nn.Linear(d_model, n_heads)   # write rate
        nn.init.zeros_(self.alpha_proj.weight)
        nn.init.constant_(self.alpha_proj.bias, 2.2)   # sigmoid ~ 0.90
        nn.init.zeros_(self.beta_proj.weight)
        nn.init.constant_(self.beta_proj.bias, -1.5)   # sigmoid ~ 0.18
        self.fast_gate = nn.Parameter(torch.full((d_model,), 0.25))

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
        q = F.normalize(self._heads(self.q_proj(xn)), dim=-1)
        k = F.normalize(self._heads(self.k_proj(xn)), dim=-1)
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

        # bf16 autocast would round the recurrence at every chunk, so it stays in float32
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
        """Solve the delta recurrence exactly in chunks (WY form), instead of one token at a time."""
        outputs: List[torch.Tensor] = []
        for q_c, k_c, v_c, la_c, b_c in zip(
            *(t.split(self.chunk_size, dim=2) for t in (q, k, v, log_alpha, beta))
        ):
            n = q_c.shape[2]
            g = la_c.cumsum(dim=-1)                                                # (B, H, n), <= 0
            decay = torch.exp((g.unsqueeze(-1) - g.unsqueeze(-2)).clamp(max=0.0)).tril()  # i >= j

            # (I + T) [U | W] = [b V | b exp(g) K], with T strictly lower triangular
            b = b_c.unsqueeze(-1)
            lhs = torch.eye(n, device=q.device) + b * decay.tril(-1) * (k_c @ k_c.transpose(-1, -2))
            rhs = torch.cat([b * v_c, b * torch.exp(g).unsqueeze(-1) * k_c], dim=-1)
            u, w = torch.linalg.solve_triangular(lhs, rhs, upper=False, unitriangular=True).split(
                self.head_dim, dim=-1
            )
            u = u - w @ state.transpose(-1, -2)                                    # correct for the incoming state

            carried = torch.exp(g).unsqueeze(-1) * (q_c @ state.transpose(-1, -2))
            outputs.append(carried + (decay * (q_c @ k_c.transpose(-1, -2))) @ u)

            g_end = g[..., -1:]
            k_end = torch.exp((g_end - g).clamp(max=0.0)).unsqueeze(-1) * k_c
            state = torch.exp(g_end).unsqueeze(-1) * state + u.transpose(-1, -2) @ k_end
        return torch.cat(outputs, dim=2), state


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
                # Tokens of a document that begins inside this chunk must not see the previous document.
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
    """Fast weights followed by working-memory registers, sharing one `SOMAState`."""

    def __init__(
        self,
        d_model: int = 256,
        mem_heads: int = 8,
        mem_slots: int = 12,
        mem_slot_dim: int = 128,
        chunk_size: int = 32,
        use_fast_weights: bool = True,
        use_slots: bool = True,
    ) -> None:
        super().__init__()
        self.fast = GatedDeltaFastWeights(d_model, mem_heads, chunk_size) if use_fast_weights else None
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
