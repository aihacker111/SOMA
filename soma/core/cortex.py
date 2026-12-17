"""Unified Associative Cortex blocks (SOMA v6): DeltaNet, Forgetting Attention (FoX), and Compositional DenseAM."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .memory import DeltaCache, GatedDeltaFastWeights
from .primitives import (
    CorticalColumnLinear,
    RMSNorm,
    apply_rope,
    causal_attention,
    column_shuffle,
    forgetting_causal_attention,
    merge_heads,
    selective_causal_attention,
    split_heads,
    unit_rms,
)


@dataclass
class LayerCache:
    """Exact incremental state for one cortical layer at one loop depth.

    When `length` is set, `k`/`v`/`g` are pre-allocated static buffers updated in-place up to `length`
    (zero `torch.cat` allocations during autoregressive rollouts).
    """

    delta: Optional[DeltaCache] = None
    k: Optional[torch.Tensor] = None  # (N, n_kv_heads, T_or_Cap, head_dim)
    v: Optional[torch.Tensor] = None  # (N, n_kv_heads, T_or_Cap, head_dim)
    g: Optional[torch.Tensor] = None  # (N, n_heads, T_or_Cap) float32 cumulative log-forget gate (FoX)
    length: Optional[int] = None


class DaughterWeights(NamedTuple):
    """Private weights of daughter cells `1..K-1` for one layer. Leading dimension is the daughter."""

    q_lens: Optional[Tuple[torch.Tensor, torch.Tensor]]
    v_lens: Optional[Tuple[torch.Tensor, torch.Tensor]]
    lens_gain: torch.Tensor
    niche_dam: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]  # (xi, gate, raw_beta)
    niche_gain: torch.Tensor


class SwiGLU(nn.Module):
    """Dense SwiGLU (`n_columns == 1`) or Monarch Cortical Column SwiGLU (`n_columns > 1`: local + shuffle + tract)."""

    def __init__(
        self, d_model: int, hidden: int, n_columns: int = 1, tract_rank: int = 0, use_column_mix: bool = True
    ) -> None:
        super().__init__()
        self.n_columns = max(1, int(n_columns))
        self.tract_rank = max(0, int(tract_rank)) if self.n_columns > 1 else 0
        self.mix_columns = bool(use_column_mix) and self.n_columns > 1

        if self.n_columns == 1:
            self.w1 = nn.Linear(d_model, hidden, bias=False)
            self.w3 = nn.Linear(d_model, hidden, bias=False)
            self.w2 = nn.Linear(hidden, d_model, bias=False)
            self.w1_col = self.w3_col = self.w2_col = None
            self.tract_in = self.tract_out = None
        else:
            if d_model % self.n_columns or hidden % self.n_columns:
                raise ValueError(
                    f"d_model ({d_model}) and hidden ({hidden}) must be divisible by n_columns ({self.n_columns})."
                )
            self.col_d = d_model // self.n_columns
            self.col_h = hidden // self.n_columns
            self.w1 = self.w3 = self.w2 = None
            self.w1_col = nn.Parameter(torch.empty(self.n_columns, self.col_h, self.col_d))
            self.w3_col = nn.Parameter(torch.empty(self.n_columns, self.col_h, self.col_d))
            self.w2_col = nn.Parameter(torch.empty(self.n_columns, self.col_d, self.col_h))
            nn.init.normal_(self.w1_col, std=1.0 / math.sqrt(self.col_d))
            nn.init.normal_(self.w3_col, std=1.0 / math.sqrt(self.col_d))
            out_scale = 1.0 / math.sqrt(2.0 * self.col_h) if self.tract_rank > 0 else 1.0 / math.sqrt(self.col_h)
            nn.init.normal_(self.w2_col, std=out_scale)

            if self.tract_rank > 0:
                self.tract_in = nn.Parameter(torch.empty(self.tract_rank, d_model))
                self.tract_out = nn.Parameter(torch.empty(d_model, self.tract_rank))
                nn.init.normal_(self.tract_in, std=1.0 / math.sqrt(d_model))
                nn.init.normal_(self.tract_out, std=1.0 / math.sqrt(2.0 * self.tract_rank))
            else:
                self.tract_in = self.tract_out = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.w1 is not None:
            return self.w2(F.silu(self.w1(x)) * self.w3(x))
        dtype = x.dtype
        xc = x.unflatten(-1, (self.n_columns, self.col_d))
        gate = F.silu(torch.einsum("...gi,goi->...go", xc, self.w1_col.to(dtype)))
        val = torch.einsum("...gi,goi->...go", xc, self.w3_col.to(dtype))
        h = gate * val
        if self.mix_columns:
            # Monarch association-fiber interleave: every output column reads nonlinear features from ALL columns
            h = column_shuffle(h.flatten(-2), self.n_columns).unflatten(-1, (self.n_columns, self.col_h))
        out = torch.einsum("...go,gio->...gi", h, self.w2_col.to(dtype)).flatten(-2)
        if self.tract_in is not None and self.tract_out is not None:
            out = out + F.linear(F.silu(F.linear(x, self.tract_in.to(dtype))), self.tract_out.to(dtype))
        return out


class MotorBlock(nn.Module):
    """Lightweight token-wise motor projection (`RMSNorm -> SwiGLU -> RMSNorm`), zero O(T^2) attention."""

    def __init__(
        self, d_model: int, mlp_hidden: int, n_columns: int = 1, tract_rank: int = 0, use_column_mix: bool = True
    ) -> None:
        super().__init__()
        self.pre_norm = RMSNorm(d_model)
        self.ffn = SwiGLU(
            d_model, mlp_hidden, n_columns=n_columns, tract_rank=tract_rank, use_column_mix=use_column_mix
        )
        self.post_norm = RMSNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.post_norm(self.ffn(self.pre_norm(x)))


class HybridDAMFFN(nn.Module):
    """Auto-Associative Hybrid LSE + Epanechnikov LSR2 DenseAM FFN (arXiv:2506.10801).

    Prototypes `xi` are stored at standard `1/sqrt(d)` scale and projected onto the unit-RMS sphere via
    `unit_rms(xi)` in forward, satisfying exact Euclidean gradient descent `out = -softplus(eta) * dE/du`.
    """

    def __init__(self, d_model: int, n_memories: int = 2816, mode: str = "hybrid") -> None:
        super().__init__()
        if mode not in ("hybrid", "lse", "lsr"):
            raise ValueError(f"dam_mode must be 'hybrid', 'lse' or 'lsr', got {mode!r}")
        self.d_model = d_model
        self.n_memories = n_memories
        self.mode = mode

        self.xi = nn.Parameter(torch.randn(n_memories, d_model) / math.sqrt(d_model))

        inv_sp = lambda v: math.log(math.expm1(max(v, 1e-4)))
        self.raw_beta_lse = nn.Parameter(torch.tensor(inv_sp(math.sqrt(d_model)))) if mode in ("hybrid", "lse") else None
        self.raw_beta_lsr = nn.Parameter(torch.tensor(inv_sp(1.15))) if mode in ("hybrid", "lsr") else None
        self.raw_alpha_lse = nn.Parameter(torch.tensor(inv_sp(0.7))) if mode in ("hybrid", "lse") else None
        self.raw_alpha_lsr = nn.Parameter(torch.tensor(inv_sp(0.7))) if mode in ("hybrid", "lsr") else None
        self.raw_eta = nn.Parameter(torch.zeros(d_model))

    def forward(
        self, u: torch.Tensor, return_energy: bool = False, temp_scale: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        dtype = u.dtype
        xi_u = unit_rms(self.xi.float())
        xi_d = xi_u.to(dtype)
        dot = (u @ xi_d.t()).float()
        u_sq = u.float().pow(2).sum(dim=-1, keepdim=True)
        xi_sq = xi_u.pow(2).sum(dim=-1)
        d_bar = ((u_sq + xi_sq) * 0.5 - dot).clamp(min=0.0) / self.d_model
        ts = 1.0 if temp_scale is None else temp_scale.float()

        w_tot = None
        s_tot = None
        energy = None

        if self.mode in ("hybrid", "lse"):
            beta_e = (F.softplus(self.raw_beta_lse).float() * ts).clamp(min=0.5, max=128.0)
            alpha_e = F.softplus(self.raw_alpha_lse).float()
            logits_e = (beta_e / self.d_model) * (dot - 0.5 * xi_sq)
            p_lse = F.softmax(logits_e, dim=-1)
            w_tot = alpha_e * p_lse
            s_tot = alpha_e.expand_as(u_sq)
            if return_energy:
                b_s = beta_e.squeeze(-1) if isinstance(beta_e, torch.Tensor) and beta_e.ndim > 0 else beta_e
                energy = -alpha_e * (self.d_model / b_s) * torch.logsumexp(-beta_e * d_bar, dim=-1)

        if self.mode in ("hybrid", "lsr"):
            beta_r = (F.softplus(self.raw_beta_lsr).float() * ts).clamp(min=0.25, max=32.0)
            alpha_r = F.softplus(self.raw_alpha_lsr).float()
            r = F.relu(1.0 - beta_r * d_bar)
            denom = 1.0 + r.pow(2).sum(dim=-1, keepdim=True)
            w_lsr = r / denom
            w_tot = alpha_r * w_lsr if w_tot is None else w_tot + alpha_r * w_lsr
            s_lsr = alpha_r * w_lsr.sum(dim=-1, keepdim=True)
            s_tot = s_lsr if s_tot is None else s_tot + s_lsr
            if return_energy:
                b_r = beta_r.squeeze(-1) if isinstance(beta_r, torch.Tensor) and beta_r.ndim > 0 else beta_r
                e_lsr = -alpha_r * (self.d_model / (2.0 * b_r)) * torch.log(denom.squeeze(-1))
                energy = e_lsr if energy is None else energy + e_lsr

        delta = w_tot.to(dtype) @ xi_d - s_tot.to(dtype) * u
        out = F.softplus(self.raw_eta).to(dtype) * delta
        return out, energy


class HeteroDAMFFN(nn.Module):
    """Hetero-Associative Hybrid LSE + Epanechnikov LSR2 DenseAM FFN."""

    def __init__(self, d_model: int, n_memories: int = 1408, mode: str = "hybrid") -> None:
        super().__init__()
        if mode not in ("hybrid", "lse", "lsr"):
            raise ValueError(f"dam_mode must be 'hybrid', 'lse' or 'lsr', got {mode!r}")
        self.d_model = d_model
        self.n_memories = n_memories
        self.mode = mode

        self.xi_key = nn.Parameter(torch.randn(n_memories, d_model) / math.sqrt(d_model))
        self.xi_val = nn.Parameter(torch.randn(n_memories, d_model) / math.sqrt(d_model))

        inv_sp = lambda v: math.log(math.expm1(max(v, 1e-4)))
        self.raw_beta_lse = nn.Parameter(torch.tensor(inv_sp(math.sqrt(d_model)))) if mode in ("hybrid", "lse") else None
        self.raw_beta_lsr = nn.Parameter(torch.tensor(inv_sp(1.15))) if mode in ("hybrid", "lsr") else None
        self.raw_alpha_lse = nn.Parameter(torch.tensor(inv_sp(0.7))) if mode in ("hybrid", "lse") else None
        self.raw_alpha_lsr = nn.Parameter(torch.tensor(inv_sp(0.7))) if mode in ("hybrid", "lsr") else None
        self.raw_eta = nn.Parameter(torch.zeros(d_model))

    def forward(
        self, u: torch.Tensor, return_energy: bool = False, temp_scale: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        dtype = u.dtype
        k_u = unit_rms(self.xi_key.float())
        dot = (u @ k_u.to(dtype).t()).float()
        u_sq = u.float().pow(2).sum(dim=-1, keepdim=True)
        k_sq = k_u.pow(2).sum(dim=-1)
        d_bar = ((u_sq + k_sq) * 0.5 - dot).clamp(min=0.0) / self.d_model
        ts = 1.0 if temp_scale is None else temp_scale.float()

        w_tot = None
        energy = None

        if self.mode in ("hybrid", "lse"):
            beta_e = (F.softplus(self.raw_beta_lse).float() * ts).clamp(min=0.5, max=128.0)
            alpha_e = F.softplus(self.raw_alpha_lse).float()
            logits_e = (beta_e / self.d_model) * (dot - 0.5 * k_sq)
            p_lse = F.softmax(logits_e, dim=-1)
            w_tot = alpha_e * p_lse
            if return_energy:
                b_s = beta_e.squeeze(-1) if isinstance(beta_e, torch.Tensor) and beta_e.ndim > 0 else beta_e
                energy = -alpha_e * (self.d_model / b_s) * (
                    torch.logsumexp(-beta_e * d_bar, dim=-1) - math.log(self.n_memories)
                )

        if self.mode in ("hybrid", "lsr"):
            beta_r = (F.softplus(self.raw_beta_lsr).float() * ts).clamp(min=0.25, max=32.0)
            alpha_r = F.softplus(self.raw_alpha_lsr).float()
            r = F.relu(1.0 - beta_r * d_bar)
            denom = 1.0 + r.pow(2).sum(dim=-1, keepdim=True)
            w_lsr = r / denom
            w_tot = alpha_r * w_lsr if w_tot is None else w_tot + alpha_r * w_lsr
            if return_energy:
                b_r = beta_r.squeeze(-1) if isinstance(beta_r, torch.Tensor) and beta_r.ndim > 0 else beta_r
                e_lsr = -alpha_r * (self.d_model / (2.0 * b_r)) * torch.log(denom.squeeze(-1))
                energy = e_lsr if energy is None else energy + e_lsr

        out = F.softplus(self.raw_eta).to(dtype) * (w_tot.to(dtype) @ self.xi_val.to(dtype))
        return out, energy


class MHGatedDAMFFN(nn.Module):
    """Compositional Multi-Head Gated Hybrid DenseAM FFN (arXiv:2506.10801 + SwiGLU bilinear gating).

    Splits `d_model` into `H_m = 4` independent associative energy heads (`d_h = 64`, `M_h = 1152` -> 4,608
    prototypes per layer and `1152^4` combinatorial states for generalization!), each with multi-scale LSE
    (smooth generalization) + compact-support Epanechnikov LSR2 (sharp memorization). Optional per-cell
    epigenetic `temp_scale` lets differentiated cells specialize into sharper precision vs smoother empathy.
    """

    def __init__(
        self,
        d_model: int,
        n_memories_per_head: int = 896,
        n_mem_heads: int = 8,
        mode: str = "hybrid",
        n_columns: int = 1,
        tract_rank: int = 0,
        use_column_mix: bool = True,
    ) -> None:
        super().__init__()
        if d_model % n_mem_heads != 0:
            raise ValueError("d_model must be divisible by n_mem_heads")
        if mode not in ("hybrid", "lse", "lsr"):
            raise ValueError(f"dam_mode must be 'hybrid', 'lse' or 'lsr', got {mode!r}")
        self.d_model = d_model
        self.n_mem_heads = n_mem_heads
        self.head_dim = d_model // n_mem_heads
        self.m_per_head = n_memories_per_head
        self.mode = mode

        # ParameterList of 2D (M_h, d_h) matrices -> each column/head gets independent Muon orthogonalization
        scale = 1.0 / math.sqrt(self.head_dim)
        self.xi_key = nn.ParameterList(
            [nn.Parameter(torch.randn(n_memories_per_head, self.head_dim) * scale) for _ in range(n_mem_heads)]
        )
        self.xi_val = nn.ParameterList(
            [nn.Parameter(torch.randn(n_memories_per_head, self.head_dim) * scale) for _ in range(n_mem_heads)]
        )
        self.val_norm = RMSNorm(self.head_dim, eps=1e-2)
        self.w_gate = CorticalColumnLinear(d_model, d_model, n_columns, tract_rank, mix_input=use_column_mix)
        self.w_out = CorticalColumnLinear(d_model, d_model, n_columns, tract_rank, mix_input=use_column_mix)

        inv_sp = lambda vals: torch.tensor([math.log(math.expm1(max(v, 1e-4))) for v in vals], dtype=torch.float32)
        b_lse = torch.linspace(0.75 * math.sqrt(self.head_dim), 1.75 * math.sqrt(self.head_dim), n_mem_heads).tolist()
        b_lsr = torch.linspace(0.95, 1.20, n_mem_heads).tolist()
        self.raw_beta_lse = nn.Parameter(inv_sp(b_lse)) if mode in ("hybrid", "lse") else None
        self.raw_beta_lsr = nn.Parameter(inv_sp(b_lsr)) if mode in ("hybrid", "lsr") else None
        self.raw_alpha_lse = nn.Parameter(inv_sp([0.7] * n_mem_heads)) if mode in ("hybrid", "lse") else None
        self.raw_alpha_lsr = nn.Parameter(inv_sp([0.7] * n_mem_heads)) if mode in ("hybrid", "lsr") else None
        self.raw_eta = nn.Parameter(torch.zeros(d_model))

    def forward(
        self, u: torch.Tensor, return_energy: bool = False, temp_scale: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        lead = u.shape[:-1]
        dtype = u.dtype
        u_flat = u.reshape(-1, self.d_model)                                    # (N, D)
        u_h = u_flat.view(-1, self.n_mem_heads, self.head_dim).transpose(0, 1)  # (Hm, N, Dh)

        if temp_scale is not None:
            ts = temp_scale.float().expand(*lead, 1).reshape(1, -1, 1)          # (1, N, 1)
        else:
            ts = 1.0

        k_raw = torch.stack(list(self.xi_key), dim=0)                           # (Hm, Mh, Dh)
        v_mat = torch.stack(list(self.xi_val), dim=0).to(dtype)                 # (Hm, Mh, Dh)
        k_u = unit_rms(k_raw.float())

        dot = torch.bmm(u_h, k_u.to(dtype).transpose(1, 2)).float()             # (Hm, N, Mh)
        u_sq = u_h.float().pow(2).sum(dim=-1, keepdim=True)                     # (Hm, N, 1)
        k_sq = k_u.pow(2).sum(dim=-1).unsqueeze(1)                              # (Hm, 1, Mh)
        d_bar = ((u_sq + k_sq) * 0.5 - dot).clamp(min=0.0) / self.head_dim

        w_tot = None
        energy = None

        if self.mode in ("hybrid", "lse"):
            beta_e = (F.softplus(self.raw_beta_lse).float()[:, None, None] * ts).clamp(min=0.5, max=128.0)
            alpha_e = F.softplus(self.raw_alpha_lse).float()[:, None, None]
            logits_e = (beta_e / self.head_dim) * (dot - 0.5 * k_sq)
            p_lse = F.softmax(logits_e, dim=-1)
            w_tot = alpha_e * p_lse
            if return_energy:
                # Reference-centered free energy (minus log M_h) stays comparable across differing cell betas
                energy = -alpha_e.squeeze(-1) * (self.head_dim / beta_e.squeeze(-1)) * (
                    torch.logsumexp(-beta_e * d_bar, dim=-1) - math.log(self.m_per_head)
                )

        if self.mode in ("hybrid", "lsr"):
            beta_r = (F.softplus(self.raw_beta_lsr).float()[:, None, None] * ts).clamp(min=0.25, max=32.0)
            alpha_r = F.softplus(self.raw_alpha_lsr).float()[:, None, None]
            r = F.relu(1.0 - beta_r * d_bar)
            denom = 1.0 + r.pow(2).sum(dim=-1, keepdim=True)
            w_lsr = r / denom
            w_tot = alpha_r * w_lsr if w_tot is None else w_tot + alpha_r * w_lsr
            if return_energy:
                e_lsr = -alpha_r.squeeze(-1) * (self.head_dim / (2.0 * beta_r.squeeze(-1))) * torch.log(
                    denom.squeeze(-1)
                )
                energy = e_lsr if energy is None else energy + e_lsr

        retrieved = self.val_norm(torch.bmm(w_tot.to(dtype), v_mat))              # (Hm, N, Dh) balanced across betas
        r_cat = retrieved.transpose(0, 1).reshape(*lead, self.d_model)
        out = F.softplus(self.raw_eta).to(dtype) * (F.silu(self.w_gate(u)) * self.w_out(r_cat))
        out_e = None if energy is None else energy.sum(dim=0).view(*lead)
        return out, out_e


class ParallelSwiGLUDAMFFN(nn.Module):
    """Parallel Monarch SwiGLU + 8-Column Compositional DenseAM FFN.

    Combines SwiGLU's high-capacity nonlinear feature mixing (LM sharpness) with MHGatedDAMFFN's
    combinatorial associative retrieval and exact free-energy landscape (reasoning, proactive-interference
    resistance, epigenetic beta_k specialization, and energy-guided cell consensus).
    """

    def __init__(
        self,
        d_model: int,
        mlp_hidden: int,
        n_memories_per_head: int = 512,
        n_mem_heads: int = 8,
        mode: str = "hybrid",
        n_columns: int = 1,
        tract_rank: int = 0,
        ffn_tract_rank: int = 0,
        use_column_mix: bool = True,
    ) -> None:
        super().__init__()
        self.swiglu = SwiGLU(
            d_model, mlp_hidden, n_columns=n_columns, tract_rank=ffn_tract_rank, use_column_mix=use_column_mix
        )
        self.dam = MHGatedDAMFFN(
            d_model, n_memories_per_head=n_memories_per_head, n_mem_heads=n_mem_heads, mode=mode,
            n_columns=n_columns, tract_rank=tract_rank, use_column_mix=use_column_mix,
        )
        # Soft-start gate: preserves full SwiGLU sharpness from step 0 while feeding live gradients into DAM prototypes
        self.dam_gate = nn.Parameter(torch.full((d_model,), 0.05))

    def forward(
        self,
        h: torch.Tensor,
        h_dam: Optional[torch.Tensor] = None,
        return_energy: bool = False,
        temp_scale: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        u = unit_rms(h.float()).to(h.dtype) if h_dam is None else h_dam
        dam_out, energy = self.dam(u, return_energy=return_energy, temp_scale=temp_scale)
        return self.swiglu(h) + torch.tanh(self.dam_gate).to(h.dtype) * dam_out, energy


def _daughter_niche_dam(
    h_d: torch.Tensor,
    xi: torch.Tensor,
    gate: torch.Tensor,
    raw_beta: torch.Tensor,
    gain: torch.Tensor,
    mode: str,
) -> torch.Tensor:
    """Per-daughter specialized DenseAM bank (`(K-1, N_tok, D)` -> `delta`), supporting 3D dense or 4D columnar `xi`."""
    dtype = h_d.dtype
    d_cnt, n_tok, full_dim = h_d.shape
    columnar = xi.ndim == 4
    if columnar:
        _, g_cols, m_col, dim = xi.shape
        h_in = unit_rms(h_d.view(d_cnt, n_tok, g_cols, dim).float()).to(dtype)
        h_in = h_in.transpose(1, 2).reshape(d_cnt * g_cols, n_tok, dim)
        xi_in = xi.reshape(d_cnt * g_cols, m_col, dim)
        rb_in = raw_beta.repeat_interleave(g_cols, dim=0)
    else:
        dim = full_dim
        h_in, xi_in, rb_in = h_d, xi, raw_beta

    xi_u = unit_rms(xi_in.float())
    xi_d = xi_u.to(dtype)
    dot = torch.bmm(h_in, xi_d.transpose(1, 2)).float()
    u_sq = h_in.float().pow(2).sum(dim=-1, keepdim=True)
    xi_sq = xi_u.pow(2).sum(dim=-1).unsqueeze(1)
    d_bar = ((u_sq + xi_sq) * 0.5 - dot).clamp(min=0.0) / dim

    w_tot = None
    s_tot = None

    if mode in ("hybrid", "lse"):
        beta_e = F.softplus(rb_in[:, 0]).float().clamp(min=0.25, max=32.0)[:, None, None]
        logits_e = (beta_e / dim) * (dot - 0.5 * xi_sq)
        w_tot = F.softmax(logits_e, dim=-1)
        s_tot = torch.ones_like(u_sq)

    if mode in ("hybrid", "lsr"):
        lsr_idx = 1 if mode == "hybrid" else 0
        beta_r = F.softplus(rb_in[:, lsr_idx]).float().clamp(min=0.25, max=16.0)[:, None, None]
        r = F.relu(1.0 - beta_r * d_bar)
        denom = 1.0 + r.pow(2).sum(dim=-1, keepdim=True)
        w_lsr = r / denom
        w_tot = w_lsr if w_tot is None else (0.5 * w_tot + 0.5 * w_lsr)
        s_lsr = w_lsr.sum(dim=-1, keepdim=True)
        s_tot = s_lsr if s_tot is None else (0.5 * s_tot + 0.5 * s_lsr)

    delta = torch.bmm(w_tot.to(dtype), xi_d) - s_tot.to(dtype) * h_in
    if columnar:
        delta = delta.view(d_cnt, g_cols, n_tok, dim).transpose(1, 2).reshape(d_cnt, n_tok, full_dim)
    return delta * (torch.tanh(gate).to(dtype).unsqueeze(1) * gain.to(dtype))


class ShellBlock(nn.Module):
    """Sandwich-norm transformer block with QK-norm grouped-query attention (used by TransformerBaseline)."""

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, mlp_hidden: int) -> None:
        super().__init__()
        if d_model % n_heads or n_heads % n_kv_heads:
            raise ValueError("d_model must be divisible by n_heads, and n_heads by n_kv_heads")
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        head_dim = d_model // n_heads
        kv_dim = n_kv_heads * head_dim
        self.split_sizes = [d_model, kv_dim, kv_dim]

        self.attn_pre_norm = RMSNorm(d_model)
        self.q_norm = RMSNorm(head_dim)
        self.k_norm = RMSNorm(head_dim)
        self.qkv_proj = nn.Linear(d_model, sum(self.split_sizes), bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_post_norm = RMSNorm(d_model)
        self.ffn_pre_norm = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, mlp_hidden)
        self.ffn_post_norm = RMSNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q, k, v = self.qkv_proj(self.attn_pre_norm(x)).split(self.split_sizes, dim=-1)
        q = apply_rope(self.q_norm(split_heads(q, self.n_heads)), cos, sin)
        k = apply_rope(self.k_norm(split_heads(k, self.n_kv_heads)), cos, sin)
        attn = causal_attention(q, k, split_heads(v, self.n_kv_heads), attn_mask)
        x = x + self.attn_post_norm(self.o_proj(merge_heads(attn)))
        return x + self.ffn_post_norm(self.ffn(self.ffn_pre_norm(x)))


class RelationalAttention(nn.Module):
    """Attention whose values carry position only: reports *where* a match is, never *what* it was (optional)."""

    def __init__(self, d_model: int, rel_heads: int, head_dim: int) -> None:
        super().__init__()
        self.rel_heads = rel_heads
        rel_dim = rel_heads * head_dim
        self.q_proj = nn.Linear(d_model, rel_dim, bias=False)
        self.k_proj = nn.Linear(d_model, rel_dim, bias=False)
        self.role_proj = nn.Linear(head_dim, rel_dim, bias=False)
        self.o_proj = nn.Linear(rel_dim, d_model, bias=False)
        self.gate = nn.Parameter(torch.full((d_model,), 0.15))

    def forward(
        self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attn_mask: Optional[torch.Tensor]
    ) -> torch.Tensor:
        q = apply_rope(unit_rms(split_heads(self.q_proj(h), self.rel_heads).float()).to(h.dtype), cos, sin)
        k = apply_rope(unit_rms(split_heads(self.k_proj(h), self.rel_heads).float()).to(h.dtype), cos, sin)
        position = torch.cat([cos, sin], dim=-1).squeeze(1)
        roles = split_heads(self.role_proj(position), self.rel_heads).expand(h.shape[0], -1, -1, -1)
        out = self.o_proj(merge_heads(causal_attention(q, k, roles.to(h.dtype), attn_mask)))
        return torch.tanh(self.gate).to(h.dtype) * out


class UnifiedAssociativeLayer(nn.Module):
    """One cortical layer in the Unified Multi-Tier Associative Cortex.

    - `mixer_type == "deltanet"`: Tier-1 O(d) linear working memory (O(T) training, O(1) cached decoding).
    - `mixer_type == "fox"`:      Tier-2 O(e^d) Forgetting Attention (ICLR 2025) with multi-scale forget gates,
                                  exact O(t) KV-cache, and optional per-daughter low-rank Q/V lenses.
    - `mixer_type == "selective" | "standard"`: Ablation attention variants.
    - FFN: Compositional `MHGatedDAMFFN`, `HeteroDAMFFN`, `HybridDAMFFN`, or `SwiGLU` (+ optional daughter niche).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        mlp_hidden: int,
        mixer_type: str = "fox",
        ffn_type: str = "mh_gdam",
        n_memories: int = 7168,
        dam_mode: str = "hybrid",
        mem_heads: int = 8,
        mem_chunk_size: int = 64,
        mem_min_halflife: float = 8.0,
        mem_max_halflife: float = 1024.0,
        use_mem_conv: bool = True,
        fox_min_halflife: float = 16.0,
        fox_max_halflife: float = 2048.0,
        n_columns: int = 1,
        tract_rank: int = 0,
        ffn_tract_rank: int = 0,
        use_column_mix: bool = True,
    ) -> None:
        super().__init__()
        if mixer_type not in ("deltanet", "fox", "selective", "standard"):
            raise ValueError(f"Unknown mixer_type={mixer_type!r}")
        if ffn_type not in ("parallel_mh", "mh_gdam", "hetero_dam", "hybrid_dam", "swiglu"):
            raise ValueError(f"Unknown ffn_type={ffn_type!r}")
        if d_model % n_heads or n_heads % n_kv_heads:
            raise ValueError("d_model must be divisible by n_heads, and n_heads by n_kv_heads")

        self.mixer_type = mixer_type
        self.ffn_type = ffn_type
        self.dam_mode = dam_mode
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        n_cols = max(1, int(n_columns))

        if mixer_type == "deltanet":
            self.delta = GatedDeltaFastWeights(
                d_model, mem_heads, mem_chunk_size, mem_min_halflife, mem_max_halflife,
                use_mem_conv, use_post_norm=True, n_columns=n_cols, tract_rank=tract_rank,
                use_column_mix=use_column_mix,
            )
            self.attn_pre_norm = self.q_norm = self.k_norm = self.o_proj = self.attn_post_norm = None
            self.qkv_proj = self.q_proj = self.kv_proj = self.f_proj = None
        else:
            self.delta = None
            head_dim = d_model // n_heads
            kv_dim = n_kv_heads * head_dim
            self.kv_dim = kv_dim
            self.split_sizes = [d_model, kv_dim, kv_dim]
            self.attn_pre_norm = RMSNorm(d_model)
            self.q_norm = RMSNorm(head_dim)
            self.k_norm = RMSNorm(head_dim)
            if n_cols > 1:
                self.qkv_proj = None
                self.q_proj = CorticalColumnLinear(d_model, d_model, n_cols, tract_rank)
                self.kv_proj = nn.Linear(d_model, 2 * kv_dim, bias=False)
                self.o_proj = CorticalColumnLinear(d_model, d_model, n_cols, tract_rank, mix_input=use_column_mix)
            else:
                self.qkv_proj = nn.Linear(d_model, sum(self.split_sizes), bias=False)
                self.q_proj = self.kv_proj = None
                self.o_proj = nn.Linear(d_model, d_model, bias=False)
            self.attn_post_norm = RMSNorm(d_model)

            if mixer_type == "fox":
                self.f_proj = nn.Linear(d_model, n_heads)
                nn.init.zeros_(self.f_proj.weight)
                with torch.no_grad():
                    lo, hi = max(4.0, float(fox_min_halflife)), max(8.0, float(fox_max_halflife))
                    if n_heads == 1:
                        hl = torch.tensor([math.sqrt(lo * hi)], dtype=torch.float32)
                    else:
                        hl = torch.exp(torch.linspace(math.log(lo), math.log(hi), n_heads, dtype=torch.float32))
                    alpha = torch.exp(math.log(0.5) / hl).clamp(1e-4, 1.0 - 1e-4)
                    self.f_proj.bias.copy_(torch.log(alpha / (1.0 - alpha)))
            else:
                self.f_proj = None

        self.ffn_pre_norm = RMSNorm(d_model)
        if ffn_type in ("parallel_mh", "mh_gdam"):
            if n_cols > 1:
                n_mem_heads = n_cols
                m_h = max(32, n_memories // n_mem_heads)
            else:
                n_mem_heads = 4
                m_h = max(64, (n_memories - 2 * d_model) // 2) if n_memories > 2 * d_model else max(32, n_memories // 4)
            if ffn_type == "parallel_mh":
                self.ffn = ParallelSwiGLUDAMFFN(
                    d_model, mlp_hidden, n_memories_per_head=m_h, n_mem_heads=n_mem_heads, mode=dam_mode,
                    n_columns=n_cols, tract_rank=tract_rank, ffn_tract_rank=ffn_tract_rank,
                    use_column_mix=use_column_mix,
                )
            else:
                self.ffn = MHGatedDAMFFN(
                    d_model, n_memories_per_head=m_h, n_mem_heads=n_mem_heads, mode=dam_mode,
                    n_columns=n_cols, tract_rank=tract_rank, use_column_mix=use_column_mix,
                )
        elif ffn_type == "hetero_dam":
            self.ffn = HeteroDAMFFN(d_model, n_memories=max(64, n_memories // 2), mode=dam_mode)
        elif ffn_type == "hybrid_dam":
            self.ffn = HybridDAMFFN(d_model, n_memories=n_memories, mode=dam_mode)
        else:
            self.ffn = SwiGLU(
                d_model, mlp_hidden, n_columns=n_cols, tract_rank=ffn_tract_rank, use_column_mix=use_column_mix
            )
        self.ffn_post_norm = RMSNorm(d_model)

    @property
    def is_attention(self) -> bool:
        return self.mixer_type != "deltanet"

    @property
    def is_dam(self) -> bool:
        return self.ffn_type in ("parallel_mh", "mh_gdam", "hetero_dam", "hybrid_dam")

    @staticmethod
    def _add_to_daughters(x: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        bsz, k_cells, seq_len, dim = x.shape
        delta = delta.view(k_cells - 1, bsz, seq_len, dim).transpose(0, 1)
        return torch.cat([x[:, :1], x[:, 1:] + delta], dim=1)

    def forward(
        self,
        z: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        daughters: Optional[DaughterWeights] = None,
        attn_mask: Optional[torch.Tensor] = None,
        doc_starts: Optional[torch.Tensor] = None,
        tok_valid: Optional[torch.Tensor] = None,
        return_energy: bool = False,
        temp_scale: Optional[torch.Tensor] = None,
        init_fast_state: Optional[torch.Tensor] = None,
        layer_cache: Optional[LayerCache] = None,
        use_cache: bool = False,
        max_cache_len: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[LayerCache]]:
        """`z`: (B, K, T, D). Returns `(z_out, cell_energy (B, K, T) or None, next_layer_cache)`."""
        bsz, k_cells, seq_len, dim = z.shape
        dtype = z.dtype
        next_cache: Optional[LayerCache] = None

        tv_k = None if tok_valid is None else (
            tok_valid if k_cells == 1 else tok_valid.repeat_interleave(k_cells, dim=0)
        )
        ds_k = None if doc_starts is None else (
            doc_starts if k_cells == 1 else doc_starts.repeat_interleave(k_cells, dim=0)
        )

        if self.mixer_type == "deltanet":
            z_flat = z.flatten(0, 1)
            s_init = None
            if init_fast_state is not None and layer_cache is None:
                s_init = init_fast_state if k_cells == 1 else init_fast_state.repeat_interleave(k_cells, dim=0)
            if use_cache or layer_cache is not None:
                d_cache = None if layer_cache is None else layer_cache.delta
                z_out_flat, next_d, _ = self.delta.forward_cached(z_flat, d_cache, s_init, tv_k, ds_k)
                next_cache = LayerCache(delta=next_d)
            else:
                z_out_flat, _, _ = self.delta(z_flat, s_init, tv_k, ds_k)
            z = z_out_flat.view(bsz, k_cells, seq_len, dim)
        else:
            if attn_mask is not None and k_cells > 1 and attn_mask.shape[0] == bsz:
                attn_mask = attn_mask.repeat_interleave(k_cells, dim=0)

            h = self.attn_pre_norm(z)
            if self.qkv_proj is not None:
                q, k, v = self.qkv_proj(h).split(self.split_sizes, dim=-1)
            else:
                q = self.q_proj(h)
                k, v = self.kv_proj(h).split((self.kv_dim, self.kv_dim), dim=-1)
            if daughters is not None and daughters.q_lens is not None and daughters.v_lens is not None:
                h_d = h[:, 1:].transpose(0, 1).flatten(1, 2)  # (K-1, B*T, D)

                def lens(weights: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
                    down, up = (w.to(dtype) for w in weights)
                    return F.gelu(h_d @ down) @ up * daughters.lens_gain.to(dtype)

                q = self._add_to_daughters(q, lens(daughters.q_lens))
                v = self._add_to_daughters(v, lens(daughters.v_lens))

            q_h = apply_rope(self.q_norm(split_heads(q.flatten(0, 1), self.n_heads)), cos, sin)
            k_h = apply_rope(self.k_norm(split_heads(k.flatten(0, 1), self.n_kv_heads)), cos, sin)
            v_h = split_heads(v.flatten(0, 1), self.n_kv_heads)

            cache_k_buf: Optional[torch.Tensor] = None
            cache_v_buf: Optional[torch.Tensor] = None
            cache_len: Optional[int] = None
            want_cache = use_cache or (layer_cache is not None)
            if layer_cache is not None and layer_cache.k is not None:
                if layer_cache.length is not None and layer_cache.length + seq_len <= layer_cache.k.shape[2]:
                    pos = layer_cache.length
                    end = pos + seq_len
                    layer_cache.k[:, :, pos:end] = k_h
                    layer_cache.v[:, :, pos:end] = v_h
                    cache_k_buf, cache_v_buf, cache_len = layer_cache.k, layer_cache.v, end
                    k_all, v_all = cache_k_buf[:, :, :end], cache_v_buf[:, :, :end]
                else:
                    prev_k = layer_cache.k if layer_cache.length is None else layer_cache.k[:, :, : layer_cache.length]
                    prev_v = layer_cache.v if layer_cache.length is None else layer_cache.v[:, :, : layer_cache.length]
                    k_all = torch.cat([prev_k, k_h], dim=2)
                    v_all = torch.cat([prev_v, v_h], dim=2)
            else:
                k_all, v_all = k_h, v_h
                if want_cache and max_cache_len is not None and max_cache_len >= seq_len:
                    cache_k_buf = k_h.new_empty(k_h.shape[0], k_h.shape[1], max_cache_len, k_h.shape[3])
                    cache_v_buf = v_h.new_empty(v_h.shape[0], v_h.shape[1], max_cache_len, v_h.shape[3])
                    cache_k_buf[:, :, :seq_len] = k_h
                    cache_v_buf[:, :, :seq_len] = v_h
                    cache_len = seq_len

            if self.mixer_type == "fox":
                log_f = F.logsigmoid(self.f_proj(h.flatten(0, 1)).float()).transpose(1, 2)  # (N, H, T)
                if ds_k is not None:
                    log_f = log_f.masked_fill(ds_k.unsqueeze(1), 0.0)
                if tv_k is not None:
                    log_f = log_f * tv_k.float().unsqueeze(1)
                g_new = log_f.cumsum(dim=-1)
                cache_g_buf: Optional[torch.Tensor] = None
                if layer_cache is not None and layer_cache.g is not None:
                    if layer_cache.length is not None and cache_len is not None and cache_len <= layer_cache.g.shape[2]:
                        pos = layer_cache.length
                        g_new = g_new + layer_cache.g[:, :, pos - 1 : pos]
                        layer_cache.g[:, :, pos:cache_len] = g_new
                        cache_g_buf = layer_cache.g
                        g_all = cache_g_buf[:, :, :cache_len]
                    else:
                        prev_g = layer_cache.g if layer_cache.length is None else layer_cache.g[:, :, : layer_cache.length]
                        g_new = g_new + prev_g[:, :, -1:]
                        g_all = torch.cat([prev_g, g_new], dim=-1)
                else:
                    g_all = g_new
                    if cache_len is not None and max_cache_len is not None:
                        cache_g_buf = g_new.new_empty(g_new.shape[0], g_new.shape[1], max_cache_len)
                        cache_g_buf[:, :, :seq_len] = g_new
                attn = forgetting_causal_attention(q_h, k_all, v_all, g_new, g_all, attn_mask)
                if want_cache:
                    if cache_len is not None and cache_g_buf is not None:
                        next_cache = LayerCache(k=cache_k_buf, v=cache_v_buf, g=cache_g_buf, length=cache_len)
                    else:
                        next_cache = LayerCache(k=k_all, v=v_all, g=g_all)
            elif self.mixer_type == "selective":
                attn = selective_causal_attention(q_h, k_all, v_all, attn_mask, doc_starts, tok_valid)
                if want_cache:
                    next_cache = (
                        LayerCache(k=cache_k_buf, v=cache_v_buf, length=cache_len)
                        if cache_len is not None
                        else LayerCache(k=k_all, v=v_all)
                    )
            else:
                causal_flag = (attn_mask is None) and (q_h.shape[2] == k_all.shape[2])
                attn = causal_attention(q_h, k_all, v_all, attn_mask, is_causal=causal_flag)
                if want_cache:
                    next_cache = (
                        LayerCache(k=cache_k_buf, v=cache_v_buf, length=cache_len)
                        if cache_len is not None
                        else LayerCache(k=k_all, v=v_all)
                    )

            mixed = self.o_proj(merge_heads(attn))
            z = z + self.attn_post_norm(mixed).view(bsz, k_cells, seq_len, dim)

        h = self.ffn_pre_norm(z)
        has_niche = daughters is not None and daughters.niche_dam is not None
        h_dam = unit_rms(h.float()).to(dtype) if (self.is_dam or has_niche) else h

        cell_energy: Optional[torch.Tensor] = None
        if self.ffn_type == "parallel_mh":
            ffn, cell_energy = self.ffn(h, h_dam=h_dam, return_energy=return_energy, temp_scale=temp_scale)
        elif self.is_dam:
            ffn, cell_energy = self.ffn(h_dam, return_energy=return_energy, temp_scale=temp_scale)
        else:
            ffn = self.ffn(h)

        if has_niche:
            h_d = h_dam[:, 1:].transpose(0, 1).flatten(1, 2)
            xi_d, gate_d, beta_d = daughters.niche_dam
            niche = _daughter_niche_dam(h_d, xi_d, gate_d, beta_d, daughters.niche_gain, self.dam_mode)
            ffn = self._add_to_daughters(ffn, niche)

        return z + self.ffn_post_norm(ffn), cell_energy, next_cache

    def forward_static_step(
        self,
        z: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
        g_buf: torch.Tensor,
        pos_t: torch.Tensor,
        prev_pos_t: torch.Tensor,
        kv_valid: torch.Tensor,
        daughters: Optional[DaughterWeights] = None,
        tok_valid: Optional[torch.Tensor] = None,
        return_energy: bool = False,
        temp_scale: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Fixed-shape, zero-sync single-token FoX decode step (CUDA Graph capture-safe, bit-for-bit exact)."""
        bsz, k_cells, _, dim = z.shape
        dtype = z.dtype

        h = self.attn_pre_norm(z)
        if self.qkv_proj is not None:
            q, k, v = self.qkv_proj(h).split(self.split_sizes, dim=-1)
        else:
            q = self.q_proj(h)
            k, v = self.kv_proj(h).split((self.kv_dim, self.kv_dim), dim=-1)
        if daughters is not None and daughters.q_lens is not None and daughters.v_lens is not None:
            h_d = h[:, 1:].transpose(0, 1).flatten(1, 2)  # (K-1, B, D)

            def lens(weights: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
                down, up = (w.to(dtype) for w in weights)
                return F.gelu(h_d @ down) @ up * daughters.lens_gain.to(dtype)

            q = self._add_to_daughters(q, lens(daughters.q_lens))
            v = self._add_to_daughters(v, lens(daughters.v_lens))

        q_h = apply_rope(self.q_norm(split_heads(q.flatten(0, 1), self.n_heads)), cos, sin)
        k_h = apply_rope(self.k_norm(split_heads(k.flatten(0, 1), self.n_kv_heads)), cos, sin)
        v_h = split_heads(v.flatten(0, 1), self.n_kv_heads)

        k_buf.index_copy_(2, pos_t, k_h)
        v_buf.index_copy_(2, pos_t, v_h)

        log_f = F.logsigmoid(self.f_proj(h.flatten(0, 1)).float()).transpose(1, 2)  # (N, H, 1)
        if tok_valid is not None:
            tv_k = tok_valid if k_cells == 1 else tok_valid.repeat_interleave(k_cells, dim=0)
            log_f = log_f * tv_k.float().unsqueeze(1)
        g_new = log_f + g_buf.index_select(2, prev_pos_t)
        g_buf.index_copy_(2, pos_t, g_new)

        bias = (g_new.unsqueeze(-1) - g_buf.unsqueeze(-2)).clamp(min=-60.0, max=0.0).to(q_h.dtype)
        bias = bias.masked_fill(~kv_valid, float("-inf"))
        repeat = self.n_heads // self.n_kv_heads
        if repeat > 1:
            k_rep = k_buf.repeat_interleave(repeat, dim=1)
            v_rep = v_buf.repeat_interleave(repeat, dim=1)
        else:
            k_rep, v_rep = k_buf, v_buf
        attn = F.scaled_dot_product_attention(q_h, k_rep, v_rep, attn_mask=bias, is_causal=False)

        mixed = self.o_proj(merge_heads(attn))
        z = z + self.attn_post_norm(mixed).view(bsz, k_cells, 1, dim)

        h = self.ffn_pre_norm(z)
        has_niche = daughters is not None and daughters.niche_dam is not None
        h_dam = unit_rms(h.float()).to(dtype) if (self.is_dam or has_niche) else h

        cell_energy: Optional[torch.Tensor] = None
        if self.ffn_type == "parallel_mh":
            ffn, cell_energy = self.ffn(h, h_dam=h_dam, return_energy=return_energy, temp_scale=temp_scale)
        elif self.is_dam:
            ffn, cell_energy = self.ffn(h_dam, return_energy=return_energy, temp_scale=temp_scale)
        else:
            ffn = self.ffn(h)

        if has_niche:
            h_d = h_dam[:, 1:].transpose(0, 1).flatten(1, 2)
            xi_d, gate_d, beta_d = daughters.niche_dam
            niche = _daughter_niche_dam(h_d, xi_d, gate_d, beta_d, daughters.niche_gain, self.dam_mode)
            ffn = self._add_to_daughters(ffn, niche)

        return z + self.ffn_post_norm(ffn), cell_energy
