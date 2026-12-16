"""Cortical blocks: ShellBlock, Hybrid LSE+Epanechnikov LSR2 DenseAM FFN, Selective GQA layer & CTM."""

from __future__ import annotations

import math
from typing import NamedTuple, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .primitives import (
    RMSNorm, apply_rope, causal_attention, merge_heads, selective_causal_attention, split_heads, unit_rms,
)


class DaughterWeights(NamedTuple):
    """Private weights of daughter cells `1..K-1` for one layer. Leading dimension is the daughter."""

    q_lens: Tuple[torch.Tensor, torch.Tensor]
    v_lens: Tuple[torch.Tensor, torch.Tensor]
    lens_gain: torch.Tensor
    niche_dam: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]  # (xi, gate, raw_beta)
    niche_gain: torch.Tensor


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(d_model, hidden, bias=False)
        self.w3 = nn.Linear(d_model, hidden, bias=False)
        self.w2 = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class HybridDAMFFN(nn.Module):
    """Auto-Associative Hybrid LSE + Epanechnikov LSR2 DenseAM FFN (arXiv:2506.10801).

    Prototypes `xi` are stored at standard 1/sqrt(d) scale and projected onto the unit-RMS sphere via
    `unit_rms(xi)` in forward (fixes 16x slow LR), with crisp `beta_lse = sqrt(d)` temperature scaling.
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
        self.raw_beta_lse = nn.Parameter(torch.tensor(inv_sp(math.sqrt(d_model))))  # logit std = 1.0!
        self.raw_beta_lsr = nn.Parameter(torch.tensor(inv_sp(1.15)))
        self.raw_alpha_lse = nn.Parameter(torch.tensor(inv_sp(0.7)))
        self.raw_alpha_lsr = nn.Parameter(torch.tensor(inv_sp(0.7)))
        self.raw_eta = nn.Parameter(torch.zeros(d_model))

    def forward(self, u: torch.Tensor, return_energy: bool = False) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        dtype = u.dtype
        xi_u = unit_rms(self.xi.float())                              # exact unit-RMS sphere: ||xi_u||^2 == d
        xi_d = xi_u.to(dtype)
        dot = (u @ xi_d.t()).float()
        u_sq = u.float().pow(2).sum(dim=-1, keepdim=True)
        xi_sq = xi_u.pow(2).sum(dim=-1)
        d_bar = ((u_sq + xi_sq) * 0.5 - dot).clamp(min=0.0) / self.d_model

        w_tot = None
        s_tot = None
        energy = None

        if self.mode in ("hybrid", "lse"):
            beta_e = F.softplus(self.raw_beta_lse).float().clamp(min=0.5, max=128.0)
            alpha_e = F.softplus(self.raw_alpha_lse).float()
            logits_e = (beta_e / self.d_model) * (dot - 0.5 * xi_sq)
            p_lse = F.softmax(logits_e, dim=-1)
            w_tot = alpha_e * p_lse
            s_tot = alpha_e.expand_as(u_sq)
            if return_energy:
                energy = -alpha_e * (self.d_model / beta_e) * torch.logsumexp(-beta_e * d_bar, dim=-1)

        if self.mode in ("hybrid", "lsr"):
            beta_r = F.softplus(self.raw_beta_lsr).float().clamp(min=0.25, max=32.0)
            alpha_r = F.softplus(self.raw_alpha_lsr).float()
            r = F.relu(1.0 - beta_r * d_bar)
            denom = 1.0 + r.pow(2).sum(dim=-1, keepdim=True)
            w_lsr = r / denom
            w_tot = alpha_r * w_lsr if w_tot is None else w_tot + alpha_r * w_lsr
            s_lsr = alpha_r * w_lsr.sum(dim=-1, keepdim=True)
            s_tot = s_lsr if s_tot is None else s_tot + s_lsr
            if return_energy:
                e_lsr = -alpha_r * (self.d_model / (2.0 * beta_r)) * torch.log(denom.squeeze(-1))
                energy = e_lsr if energy is None else energy + e_lsr

        delta = w_tot.to(dtype) @ xi_d - s_tot.to(dtype) * u
        out = F.softplus(self.raw_eta).to(dtype) * delta
        return out, energy


class HeteroDAMFFN(nn.Module):
    """Hetero-Associative Hybrid LSE + Epanechnikov LSR2 DenseAM FFN (arXiv:2506.10801 + Modern Hopfield).

    Spherical keys `unit_rms(xi_key)` compute exact LSE + compact-support Epanechnikov LSR2 weights and energy;
    value bank `xi_val` maps retrieved concepts asymmetrically to next-token features (M = 1408 = 1.5x SwiGLU,
    2 GEMMs total, identical parameter count to HybridDAMFFN(2816)).
    """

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
        self.raw_beta_lse = nn.Parameter(torch.tensor(inv_sp(math.sqrt(d_model))))  # logit std = 1.0!
        self.raw_beta_lsr = nn.Parameter(torch.tensor(inv_sp(1.15)))
        self.raw_alpha_lse = nn.Parameter(torch.tensor(inv_sp(0.7)))
        self.raw_alpha_lsr = nn.Parameter(torch.tensor(inv_sp(0.7)))
        self.raw_eta = nn.Parameter(torch.zeros(d_model))

    def forward(self, u: torch.Tensor, return_energy: bool = False) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        dtype = u.dtype
        k_u = unit_rms(self.xi_key.float())
        dot = (u @ k_u.to(dtype).t()).float()                         # (..., M)
        u_sq = u.float().pow(2).sum(dim=-1, keepdim=True)
        k_sq = k_u.pow(2).sum(dim=-1)
        d_bar = ((u_sq + k_sq) * 0.5 - dot).clamp(min=0.0) / self.d_model

        w_tot = None
        energy = None

        if self.mode in ("hybrid", "lse"):
            beta_e = F.softplus(self.raw_beta_lse).float().clamp(min=0.5, max=128.0)
            alpha_e = F.softplus(self.raw_alpha_lse).float()
            logits_e = (beta_e / self.d_model) * (dot - 0.5 * k_sq)
            p_lse = F.softmax(logits_e, dim=-1)
            w_tot = alpha_e * p_lse
            if return_energy:
                energy = -alpha_e * (self.d_model / beta_e) * torch.logsumexp(-beta_e * d_bar, dim=-1)

        if self.mode in ("hybrid", "lsr"):
            beta_r = F.softplus(self.raw_beta_lsr).float().clamp(min=0.25, max=32.0)
            alpha_r = F.softplus(self.raw_alpha_lsr).float()
            r = F.relu(1.0 - beta_r * d_bar)                          # EXACT 0.0 outside Epanechnikov ball!
            denom = 1.0 + r.pow(2).sum(dim=-1, keepdim=True)
            w_lsr = r / denom
            w_tot = alpha_r * w_lsr if w_tot is None else w_tot + alpha_r * w_lsr
            if return_energy:
                e_lsr = -alpha_r * (self.d_model / (2.0 * beta_r)) * torch.log(denom.squeeze(-1))
                energy = e_lsr if energy is None else energy + e_lsr

        out = F.softplus(self.raw_eta).to(dtype) * (w_tot.to(dtype) @ self.xi_val.to(dtype))
        return out, energy


class MHGatedDAMFFN(nn.Module):
    """Unified Multi-Head Gated Hybrid DenseAM FFN (arXiv:2506.10801 + SwiGLU bilinear gating).

    Splits d_model into H_m=4 independent DenseAM energy heads (d_h=64, M_h=1152 -> 4,608 prototypes/layer,
    13,824 across 3 core layers at identical 721K params/layer!), each with its own multi-scale LSE +
    compact-support Epanechnikov LSR2 temperatures, fused through a SwiGLU-style bilinear input gate.
    """

    def __init__(
        self, d_model: int, n_memories_per_head: int = 1152, n_mem_heads: int = 4, mode: str = "hybrid"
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

        # ParameterList of 2D (M_h, d_h) matrices -> each head gets independent Muon orthogonalization!
        scale = 1.0 / math.sqrt(self.head_dim)
        self.xi_key = nn.ParameterList(
            [nn.Parameter(torch.randn(n_memories_per_head, self.head_dim) * scale) for _ in range(n_mem_heads)]
        )
        self.xi_val = nn.ParameterList(
            [nn.Parameter(torch.randn(n_memories_per_head, self.head_dim) * scale) for _ in range(n_mem_heads)]
        )
        self.w_gate = nn.Linear(d_model, d_model, bias=False)
        self.w_out = nn.Linear(d_model, d_model, bias=False)

        # Multi-scale per-head temperatures: smooth contextual heads + sharp exact-attractor heads
        inv_sp = lambda vals: torch.tensor([math.log(math.expm1(max(v, 1e-4))) for v in vals], dtype=torch.float32)
        b_lse = torch.linspace(0.75 * math.sqrt(self.head_dim), 1.75 * math.sqrt(self.head_dim), n_mem_heads).tolist()
        b_lsr = torch.linspace(1.15, 1.65, n_mem_heads).tolist()
        self.raw_beta_lse = nn.Parameter(inv_sp(b_lse))
        self.raw_beta_lsr = nn.Parameter(inv_sp(b_lsr))
        self.raw_alpha_lse = nn.Parameter(inv_sp([0.7] * n_mem_heads))
        self.raw_alpha_lsr = nn.Parameter(inv_sp([0.7] * n_mem_heads))
        self.raw_eta = nn.Parameter(torch.zeros(d_model))

    def forward(self, u: torch.Tensor, return_energy: bool = False) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        lead = u.shape[:-1]
        dtype = u.dtype
        u_flat = u.reshape(-1, self.d_model)                          # (N, D)
        u_h = u_flat.view(-1, self.n_mem_heads, self.head_dim).transpose(0, 1)  # (Hm, N, Dh)

        k_raw = torch.stack(list(self.xi_key), dim=0)                 # (Hm, Mh, Dh)
        v_mat = torch.stack(list(self.xi_val), dim=0).to(dtype)       # (Hm, Mh, Dh)
        k_u = unit_rms(k_raw.float())

        dot = torch.bmm(u_h, k_u.to(dtype).transpose(1, 2)).float()   # (Hm, N, Mh)
        u_sq = u_h.float().pow(2).sum(dim=-1, keepdim=True)           # (Hm, N, 1)
        k_sq = k_u.pow(2).sum(dim=-1).unsqueeze(1)                    # (Hm, 1, Mh)
        d_bar = ((u_sq + k_sq) * 0.5 - dot).clamp(min=0.0) / self.head_dim

        w_tot = None
        energy = None

        if self.mode in ("hybrid", "lse"):
            beta_e = F.softplus(self.raw_beta_lse).float().clamp(min=0.5, max=128.0)[:, None, None]
            alpha_e = F.softplus(self.raw_alpha_lse).float()[:, None, None]
            logits_e = (beta_e / self.head_dim) * (dot - 0.5 * k_sq)
            p_lse = F.softmax(logits_e, dim=-1)
            w_tot = alpha_e * p_lse
            if return_energy:
                energy = -alpha_e.squeeze(-1) * (self.head_dim / beta_e.squeeze(-1)) * torch.logsumexp(
                    -beta_e * d_bar, dim=-1
                )

        if self.mode in ("hybrid", "lsr"):
            beta_r = F.softplus(self.raw_beta_lsr).float().clamp(min=0.25, max=32.0)[:, None, None]
            alpha_r = F.softplus(self.raw_alpha_lsr).float()[:, None, None]
            r = F.relu(1.0 - beta_r * d_bar)                          # EXACT 0.0 outside per-head Epanechnikov ball!
            denom = 1.0 + r.pow(2).sum(dim=-1, keepdim=True)
            w_lsr = r / denom
            w_tot = alpha_r * w_lsr if w_tot is None else w_tot + alpha_r * w_lsr
            if return_energy:
                e_lsr = -alpha_r.squeeze(-1) * (self.head_dim / (2.0 * beta_r.squeeze(-1))) * torch.log(
                    denom.squeeze(-1)
                )
                energy = e_lsr if energy is None else energy + e_lsr

        retrieved = torch.bmm(w_tot.to(dtype), v_mat)                 # (Hm, N, Dh)
        r_cat = retrieved.transpose(0, 1).reshape(*lead, self.d_model)
        # Bilinear SwiGLU gate + cross-head mixing
        out = F.softplus(self.raw_eta).to(dtype) * (F.silu(self.w_gate(u)) * self.w_out(r_cat))
        out_e = None if energy is None else energy.sum(dim=0).view(*lead)
        return out, out_e


def _daughter_niche_dam(
    h_d: torch.Tensor,
    xi: torch.Tensor,
    gate: torch.Tensor,
    raw_beta: torch.Tensor,
    gain: torch.Tensor,
    mode: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-daughter specialized DenseAM bank (K-1, N_tok, D) -> `(delta, niche_energy (K-1, N_tok))`."""
    dtype = h_d.dtype
    dim = h_d.shape[-1]
    xi_d = xi.to(dtype)                                               # (K-1, M_n, D)
    dot = torch.bmm(h_d, xi_d.transpose(1, 2)).float()                # (K-1, N_tok, M_n)
    u_sq = h_d.float().pow(2).sum(dim=-1, keepdim=True)               # (K-1, N_tok, 1)
    xi_sq = xi.float().pow(2).sum(dim=-1).unsqueeze(1)                # (K-1, 1, M_n)
    d_bar = ((u_sq + xi_sq) * 0.5 - dot).clamp(min=0.0) / dim

    beta_e = F.softplus(raw_beta[:, 0]).float().clamp(min=0.25, max=32.0)[:, None, None]
    beta_r = F.softplus(raw_beta[:, 1]).float().clamp(min=0.25, max=16.0)[:, None, None]

    w_tot = None
    s_tot = None
    energy = torch.zeros_like(u_sq.squeeze(-1))

    if mode in ("hybrid", "lse"):
        logits_e = (beta_e / dim) * (dot - 0.5 * xi_sq)
        p_lse = F.softmax(logits_e, dim=-1)
        w_tot = p_lse
        s_tot = torch.ones_like(u_sq)
        energy = energy - (dim / beta_e.squeeze(-1)) * torch.logsumexp(-beta_e * d_bar, dim=-1)

    if mode in ("hybrid", "lsr"):
        r = F.relu(1.0 - beta_r * d_bar)
        denom = 1.0 + r.pow(2).sum(dim=-1, keepdim=True)
        w_lsr = r / denom
        w_tot = w_lsr if w_tot is None else (0.5 * w_tot + 0.5 * w_lsr)
        s_lsr = w_lsr.sum(dim=-1, keepdim=True)
        s_tot = s_lsr if s_tot is None else (0.5 * s_tot + 0.5 * s_lsr)
        energy = energy - (dim / (2.0 * beta_r.squeeze(-1))) * torch.log(denom.squeeze(-1))

    delta = torch.bmm(w_tot.to(dtype), xi_d) - s_tot.to(dtype) * h_d
    # `gate` starts at exact 0.0 -> exact newborn invariance when budding from mother
    out = delta * (torch.tanh(gate).to(dtype).unsqueeze(1) * gain.to(dtype))
    return out, energy


class ShellBlock(nn.Module):
    """Sandwich-norm transformer block with QK-norm grouped-query attention (prelude and coda)."""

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
    """Attention whose values carry position only: reports *where* a match is, never *what* it was."""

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


class RelationalCorticalLayer(nn.Module):
    """Mother-cell looped layer: local perception, Selective Causal GQA, and Hybrid DAM-FFN (or SwiGLU)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        mlp_hidden: int,
        rel_heads: int = 2,
        use_relational: bool = False,
        use_selective_attn: bool = True,
        ffn_type: str = "hybrid_dam",
        n_memories: int = 2816,
        dam_mode: str = "hybrid",
    ) -> None:
        super().__init__()
        if d_model % n_heads or n_heads % n_kv_heads:
            raise ValueError("d_model must be divisible by n_heads, and n_heads by n_kv_heads")
        if ffn_type not in ("hybrid_dam", "hetero_dam", "mh_gdam", "swiglu"):
            raise ValueError(f"Unknown ffn_type={ffn_type!r}")
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.use_selective_attn = bool(use_selective_attn)
        self.ffn_type = ffn_type
        self.dam_mode = dam_mode

        head_dim = d_model // n_heads
        kv_dim = n_kv_heads * head_dim
        self.split_sizes = [d_model, kv_dim, kv_dim]

        self.nca_norm = RMSNorm(d_model)
        self.nca_kernel = nn.Parameter(torch.zeros(3, d_model))
        with torch.no_grad():
            self.nca_kernel[0] = 0.25
        self.grad_gate = nn.Parameter(torch.zeros(d_model))
        self.nca_gate = nn.Parameter(torch.full((d_model,), 0.20))

        self.attn_pre_norm = RMSNorm(d_model)
        self.q_norm = RMSNorm(head_dim)
        self.k_norm = RMSNorm(head_dim)
        self.qkv_proj = nn.Linear(d_model, sum(self.split_sizes), bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.relational = RelationalAttention(d_model, rel_heads, head_dim) if use_relational else None
        self.attn_post_norm = RMSNorm(d_model)

        self.ffn_pre_norm = RMSNorm(d_model)
        if ffn_type == "hybrid_dam":
            self.ffn = HybridDAMFFN(d_model, n_memories=n_memories, mode=dam_mode)
        elif ffn_type == "hetero_dam":
            self.ffn = HeteroDAMFFN(d_model, n_memories=max(64, n_memories // 2), mode=dam_mode)
        elif ffn_type == "mh_gdam":
            m_h = max(64, (n_memories - 2 * d_model) // 2)
            self.ffn = MHGatedDAMFFN(d_model, n_memories_per_head=m_h, n_mem_heads=4, mode=dam_mode)
        else:
            self.ffn = SwiGLU(d_model, mlp_hidden)
        self.ffn_post_norm = RMSNorm(d_model)

    def _local_perception(self, z: torch.Tensor, doc_starts: Optional[torch.Tensor]) -> torch.Tensor:
        starts = None if doc_starts is None else doc_starts[:, None, :, None]

        def shift(x: torch.Tensor) -> torch.Tensor:
            x = F.pad(x[:, :, :-1], (0, 0, 1, 0))
            return x if starts is None else x.masked_fill(starts, 0.0)

        zn = self.nca_norm(z)
        back1 = shift(zn)
        k0, k1, k2 = self.nca_kernel.to(z.dtype)
        local = k0 * zn + k1 * back1 + k2 * shift(back1)

        change = F.pad(zn[:, :, 1:] - zn[:, :, :-1], (0, 0, 1, 0))
        if starts is not None:
            change = change.masked_fill(starts, 0.0)
        return torch.tanh(self.nca_gate).to(z.dtype) * (local + torch.tanh(self.grad_gate).to(z.dtype) * change)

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
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """`z`: (B, K, T, D). Returns `(z_out, cell_energy (B, K, T) or None)`."""
        bsz, k_cells, seq_len, dim = z.shape
        dtype = z.dtype
        if attn_mask is not None and k_cells > 1 and attn_mask.shape[0] == bsz:
            attn_mask = attn_mask.repeat_interleave(k_cells, dim=0)

        z = z + self._local_perception(z, doc_starts)

        h = self.attn_pre_norm(z)
        q, k, v = self.qkv_proj(h).split(self.split_sizes, dim=-1)
        if daughters is not None:
            h_d = h[:, 1:].transpose(0, 1).flatten(1, 2)  # (K-1, B*T, D)

            def lens(weights: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
                down, up = (w.to(dtype) for w in weights)
                return F.gelu(h_d @ down) @ up * daughters.lens_gain.to(dtype)

            q = self._add_to_daughters(q, lens(daughters.q_lens))
            v = self._add_to_daughters(v, lens(daughters.v_lens))

        q_h = apply_rope(self.q_norm(split_heads(q.flatten(0, 1), self.n_heads)), cos, sin)
        k_h = apply_rope(self.k_norm(split_heads(k.flatten(0, 1), self.n_kv_heads)), cos, sin)
        v_h = split_heads(v.flatten(0, 1), self.n_kv_heads)

        if self.use_selective_attn:
            attn = selective_causal_attention(q_h, k_h, v_h, attn_mask, doc_starts, tok_valid)
        else:
            attn = causal_attention(q_h, k_h, v_h, attn_mask)

        mixed = self.o_proj(merge_heads(attn))
        if self.relational is not None:
            mixed = mixed + self.relational(h.flatten(0, 1), cos, sin, attn_mask)
        z = z + self.attn_post_norm(mixed).view(bsz, k_cells, seq_len, dim)

        h = self.ffn_pre_norm(z)
        cell_energy: Optional[torch.Tensor] = None
        if self.ffn_type in ("hybrid_dam", "hetero_dam", "mh_gdam"):
            ffn, cell_energy = self.ffn(h, return_energy=return_energy)
        else:
            ffn = self.ffn(h)

        if daughters is not None and daughters.niche_dam is not None:
            h_d = h[:, 1:].transpose(0, 1).flatten(1, 2)
            xi_d, gate_d, beta_d = daughters.niche_dam
            niche, niche_e = _daughter_niche_dam(h_d, xi_d, gate_d, beta_d, daughters.niche_gain, self.dam_mode)
            ffn = self._add_to_daughters(ffn, niche)
            if return_energy:
                gate_strength = torch.tanh(gate_d).float().abs().mean(dim=-1)[:, None]
                niche_e_bkt = (niche_e * gate_strength).view(k_cells - 1, bsz, seq_len).transpose(0, 1)
                if cell_energy is None:
                    cell_energy = torch.cat([niche_e_bkt.new_zeros((bsz, 1, seq_len)), niche_e_bkt], dim=1)
                else:
                    cell_energy = torch.cat([cell_energy[:, :1], cell_energy[:, 1:] + niche_e_bkt], dim=1)

        return z + self.ffn_post_norm(ffn), cell_energy


class CTMSynchronization(nn.Module):
    """Continuous-Thought-Machine readout (optional, off by default)."""

    def __init__(self, d_model: int = 256, history_len: int = 6, n_sync_pairs: int = 256, seed: int = 2026) -> None:
        super().__init__()
        self.history_len = max(2, int(history_len))
        self.n_sync_pairs = int(n_sync_pairs)

        self.nlm_w1 = nn.Parameter(torch.randn(d_model, self.history_len, 8) * (0.08 / math.sqrt(self.history_len)))
        self.nlm_w2 = nn.Parameter(torch.randn(d_model, 8, 1) * 0.02)
        self.nlm_gate = nn.Parameter(torch.full((d_model,), 0.15))

        gen = torch.Generator().manual_seed(seed)
        first = torch.arange(self.n_sync_pairs) % d_model
        offset = torch.randint(1, d_model, (self.n_sync_pairs,), generator=gen)
        self.register_buffer("pair_a", first)
        self.register_buffer("pair_b", (first + offset) % d_model)

        self.r_decay = nn.Parameter(torch.zeros(self.n_sync_pairs))
        self.sync_proj = nn.Linear(self.n_sync_pairs, d_model, bias=False)
        nn.init.normal_(self.sync_proj.weight, mean=0.0, std=0.02)
        self.sync_norm = RMSNorm(d_model)
        self.sync_gate = nn.Parameter(torch.full((d_model,), 0.15))

    def temporal_filter(self, history: Tuple[torch.Tensor, ...]) -> torch.Tensor:
        stacked = torch.stack(history, dim=-1)
        dtype = stacked.dtype
        hidden = F.silu(torch.einsum("...dh,dhr->...dr", stacked, self.nlm_w1.to(dtype)))
        delta = torch.einsum("...dr,dro->...do", hidden, self.nlm_w2.to(dtype)).squeeze(-1)
        return torch.tanh(self.nlm_gate).to(dtype) * delta

    def init_sync(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        num = z.new_zeros((*z.shape[:-1], self.n_sync_pairs), dtype=torch.float32)
        return num, z.new_zeros((self.n_sync_pairs,), dtype=torch.float32)

    def update(self, z: torch.Tensor, num: torch.Tensor, den: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        decay = torch.exp(-0.25 * F.softplus(self.r_decay.float()))
        zf = z.float()
        return decay * num + zf[..., self.pair_a] * zf[..., self.pair_b], decay * den + 1.0

    def readout(
        self, y: torch.Tensor, num: torch.Tensor, den: torch.Tensor, sync_gain: torch.Tensor
    ) -> torch.Tensor:
        sync = (num / den.clamp(min=1e-4).sqrt()).to(y.dtype)
        gate = torch.tanh(self.sync_gate).to(y.dtype)
        return y + sync_gain.to(y.dtype) * gate * self.sync_norm(self.sync_proj(sync))