"""Unified Associative Cortex blocks (SOMA v8): H-LPT Shared-KV FoX, FPRM Scaling & Distributed Exponential DAM.

Key SOMA v8 cortical upgrades grounded in 2025-2026 frontier research:
  - H-LPT Shared Loop-1 KV Cache (Monea et al., Oct 2026): Loop 0 computes and writes one full-context FoX
    KV cache per layer; Loops 1..R-1 skip K/V/f projections and read Loop 0's shared KV directly, cutting KV
    VRAM by ~75% while creating a direct gradient highway back to Loop 0.
  - Distributed Exponential DAM (Kafraj, Krotov & Latham, ICLR 2026 + Krotov & Hopfield 2019): Replaces
    linear-capacity grandmother-cell MH-GDAM with an inverted-regime (N_h < D) distributed associative basis
    using steep adiabatic thresholds and lateral competition for O(2^N_h) compositional capacity at ~1/4 the
    parameter cost.
  - FPRM Residual Scaling (Movahedi et al., NeurIPS 2026): Bounded per-layer residual scaling keeps hidden
    norms stable across arbitrary test-time loop counts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional, Tuple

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

SharedKV = Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]


@dataclass
class LayerCache:
    """Exact incremental state for one cortical layer.

    With H-LPT shared KV (`shared_kv=True`), only ONE `LayerCache` per layer is stored across ALL loops!
    When `length` is set, `k`/`v`/`g` are pre-allocated static buffers updated in-place up to `length`.
    """

    delta: Optional[DeltaCache] = None
    k: Optional[torch.Tensor] = None  # (N, n_kv_heads, T_or_Cap, head_dim)
    v: Optional[torch.Tensor] = None  # (N, n_kv_heads, T_or_Cap, head_dim)
    g: Optional[torch.Tensor] = None  # (N, n_heads, T_or_Cap) float32 cumulative log-forget gate (FoX)
    length: Optional[int] = None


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
        lead = x.shape[:-1]
        dtype = x.dtype
        xc = x.reshape(-1, self.n_columns, self.col_d).transpose(0, 1)  # (G, N, col_d)
        w13 = torch.cat([self.w1_col, self.w3_col], dim=1).to(dtype).transpose(1, 2)  # (G, col_d, 2*col_h)
        gate, val = torch.bmm(xc, w13).chunk(2, dim=-1)
        h = (F.silu(gate) * val).transpose(0, 1)  # (N, G, col_h)
        if self.mix_columns:
            h = column_shuffle(h.reshape(-1, self.n_columns * self.col_h), self.n_columns).reshape(
                -1, self.n_columns, self.col_h
            )
        out = torch.bmm(h.transpose(0, 1), self.w2_col.to(dtype).transpose(1, 2)).transpose(0, 1)
        out = out.reshape(*lead, self.n_columns * self.col_d)
        if self.tract_in is not None and self.tract_out is not None:
            out = out + F.linear(F.silu(F.linear(x, self.tract_in.to(dtype))), self.tract_out.to(dtype))
        return out


class MotorBlock(nn.Module):
    """Untied Coda readout block (`RMSNorm -> SwiGLU -> RMSNorm`), decoupling token readout from core loops."""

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


class DistributedExponentialDAM(nn.Module):
    """Biologically Plausible Exponential-Capacity Distributed DAM (Kafraj, Krotov & Latham, ICLR 2026).

    Works in the inverted distributed regime (`n_hidden <= d_model`, e.g., N_h=256 for D=512) with adiabatic
    fast hidden thresholding `p_mu = sigmoid(gamma_mu * (a_tilde_mu - theta_mu))` and lateral competitive
    inhibition (`Krotov & Hopfield 2019`; `Ororbia & Kifer 2022`). Reusable basis features compose via sparse
    binary-like superpositions (~20% active units -> C(256, 51) compositional basins) in O(N_h * D) weights.
    """

    def __init__(self, d_model: int = 512, n_hidden: int = 256, init_gamma: float = 5.0, init_theta: float = 0.25) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_hidden = max(16, int(n_hidden))
        self.inv_sqrt_d = 1.0 / math.sqrt(d_model)

        self.xi_in = nn.Parameter(torch.randn(self.n_hidden, d_model) / math.sqrt(d_model))
        self.w_out = nn.Parameter(torch.randn(self.n_hidden, d_model) / math.sqrt(self.n_hidden))
        self.raw_gamma = nn.Parameter(torch.full((self.n_hidden,), math.log(math.expm1(max(init_gamma, 0.5)))))
        self.theta = nn.Parameter(torch.full((self.n_hidden,), float(init_theta)))
        # Learnable lateral competitive inhibition strength rho in (0, 1) (starts at ~0.5)
        self.raw_inhib = nn.Parameter(torch.zeros(()))
        self.raw_eta = nn.Parameter(torch.zeros(d_model))

    def forward(
        self,
        u: torch.Tensor,
        return_energy: bool = False,
        temp_scale: Optional[torch.Tensor] = None,
        tok_valid: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        """`u`: unit-RMS tensor `(..., D)`. Returns `(out, energy or None, mean_firing_rate)`."""
        dtype = u.dtype
        xi_u = unit_rms(self.xi_in.float())                                   # (N_h, D)
        a = F.linear(u.float(), xi_u) * self.inv_sqrt_d                       # (..., N_h), cosine-like in ~[-1, 1]

        # Lateral inhibition suppresses global DC excitation so orthogonal features compete
        rho = torch.sigmoid(self.raw_inhib.float())
        a_comp = a - rho * a.mean(dim=-1, keepdim=True)

        ts = 1.0 if temp_scale is None else temp_scale.float()
        gamma = (F.softplus(self.raw_gamma.float()) * ts).clamp(min=1.0, max=24.0)
        z = gamma * (a_comp - self.theta.float())
        p = torch.sigmoid(z)                                                  # (..., N_h) in (0, 1)

        out = F.softplus(self.raw_eta).to(dtype) * F.linear(p.to(dtype), self.w_out.to(dtype).t())
        if tok_valid is not None:
            v = tok_valid.float()
            if p.ndim == 4 and v.ndim == 2:
                v = v[:, None, :]
            firing_rate = (p.mean(dim=-1) * v).sum() / v.sum().clamp(min=1.0)
        else:
            firing_rate = p.mean()

        energy: Optional[torch.Tensor] = None
        if return_energy:
            # Analytic Helmholtz free energy E(u) whose gradient gives the adiabatic hidden expectation p
            energy = -(F.softplus(z) / gamma).mean(dim=-1)
        return out, energy, firing_rate

    def free_energy(self, u: torch.Tensor, temp_scale: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Analytic Helmholtz free energy `E_DAM(u)` of shape `u.shape[:-1]` (true scalar energy landscape)."""
        xi_u = unit_rms(self.xi_in.float())
        a = F.linear(u.float(), xi_u) * self.inv_sqrt_d
        rho = torch.sigmoid(self.raw_inhib.float())
        a_comp = a - rho * a.mean(dim=-1, keepdim=True)
        ts = 1.0 if temp_scale is None else temp_scale.float()
        gamma = (F.softplus(self.raw_gamma.float()) * ts).clamp(min=1.0, max=24.0)
        z = gamma * (a_comp - self.theta.float())
        return -(F.softplus(z) / gamma).mean(dim=-1)

    def symmetric_eqprop_loss(
        self,
        u_settled: torch.Tensor,
        grad_hint: torch.Tensor,
        tok_valid: Optional[torch.Tensor] = None,
        beta: float = 0.15,
        n_steps: int = 2,
        temp_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Local Symmetric Centered Equilibrium Propagation (Scellier & Bengio 2017; De 2026) on Distributed DAM.

        Runs `n_steps` local relaxation phases purely in DAM latent space (no Attention / no BPTT!):
          1. Free phase: relax `u0` toward local DAM energy minimum.
          2. Centered nudging `(+beta, -beta)`: push toward lower LM loss (`-grad_hint`) and higher LM loss
             (`+grad_hint`) symmetrically to cancel O(beta) finite-step bias to O(beta^2).
          3. Surrogate energy contrast `(E_DAM(u^{+beta}) - E_DAM(u^{-beta})) / (2*beta)` wrapped in a smooth
             margin `0.5 * tanh(delta / 0.5)` so gradients match exact EqProp near 0 without unbounded runaway.
        """
        beta_f = max(float(beta), 1e-3)
        steps = max(1, int(n_steps))
        step_eta = 0.25
        dtype = u_settled.dtype
        g_norm = unit_rms(grad_hint.detach().float())
        # Zero nudging on tokens whose target was ignored (grad_hint == 0)
        has_g = (grad_hint.detach().float().pow(2).sum(dim=-1, keepdim=True) > 1e-12).float()
        g_dir = (g_norm * has_g).to(dtype)

        with torch.no_grad():
            u_free = unit_rms(u_settled.detach().float()).to(dtype)
            for _ in range(steps):
                d_free, _, _ = self.forward(u_free, return_energy=False, temp_scale=temp_scale)
                u_free = unit_rms((u_free + step_eta * d_free).float()).to(dtype)

            u_pos = u_free
            u_neg = u_free
            for _ in range(steps):
                d_pos, _, _ = self.forward(u_pos, return_energy=False, temp_scale=temp_scale)
                u_pos = unit_rms((u_pos + step_eta * (d_pos - beta_f * g_dir)).float()).to(dtype)
                d_neg, _, _ = self.forward(u_neg, return_energy=False, temp_scale=temp_scale)
                u_neg = unit_rms((u_neg + step_eta * (d_neg + beta_f * g_dir)).float()).to(dtype)

        e_pos = self.free_energy(u_pos.detach(), temp_scale=temp_scale)
        e_neg = self.free_energy(u_neg.detach(), temp_scale=temp_scale)
        raw_contrast = (e_pos - e_neg) / (2.0 * beta_f)
        # Exact slope=1.0 at contrast=0 (exact Bengio EqProp gradient) while smoothly bounded in (-0.5, +0.5)
        bounded = 0.5 * torch.tanh(raw_contrast / 0.5)
        valid_g = has_g.squeeze(-1)
        if tok_valid is not None:
            v = tok_valid.float()
            if bounded.ndim == 3 and v.ndim == 2:
                v = v[:, None, :]
            valid_g = valid_g * v
        return (bounded * valid_g).sum() / valid_g.sum().clamp(min=1.0)


class ParallelSwiGLUDistDAM(nn.Module):
    """Parallel Monarch SwiGLU + Kafraj 2026 Distributed Exponential DAM (SOMA v8 flagship FFN)."""

    def __init__(
        self,
        d_model: int,
        mlp_hidden: int,
        n_hidden: int = 256,
        n_columns: int = 1,
        ffn_tract_rank: int = 0,
        use_column_mix: bool = True,
    ) -> None:
        super().__init__()
        self.swiglu = SwiGLU(
            d_model, mlp_hidden, n_columns=n_columns, tract_rank=ffn_tract_rank, use_column_mix=use_column_mix
        )
        self.dam = DistributedExponentialDAM(d_model, n_hidden=n_hidden)
        self.dam_gate = nn.Parameter(torch.full((d_model,), 0.15))

    def forward(
        self,
        h: torch.Tensor,
        h_dam: Optional[torch.Tensor] = None,
        return_energy: bool = False,
        temp_scale: Optional[torch.Tensor] = None,
        tok_valid: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        u = unit_rms(h.float()).to(h.dtype) if h_dam is None else h_dam
        dam_out, energy, firing = self.dam(u, return_energy=return_energy, temp_scale=temp_scale, tok_valid=tok_valid)
        return self.swiglu(h) + torch.tanh(self.dam_gate).to(h.dtype) * dam_out, energy, firing


class HybridDAMFFN(nn.Module):
    """Auto-Associative Hybrid LSE + Epanechnikov LSR2 DenseAM FFN (kept for ablations & exact energy gradient tests)."""

    def __init__(self, d_model: int, n_memories: int = 1024, mode: str = "hybrid") -> None:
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

        w_tot = s_tot = energy = None
        if self.mode in ("hybrid", "lse"):
            beta_e = (F.softplus(self.raw_beta_lse).float() * ts).clamp(min=0.5, max=128.0)
            alpha_e = F.softplus(self.raw_alpha_lse).float()
            p_lse = F.softmax((beta_e / self.d_model) * (dot - 0.5 * xi_sq), dim=-1)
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
        return F.softplus(self.raw_eta).to(dtype) * delta, energy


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
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attn_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        q, k, v = self.qkv_proj(self.attn_pre_norm(x)).split(self.split_sizes, dim=-1)
        q = apply_rope(self.q_norm(split_heads(q, self.n_heads)), cos, sin)
        k = apply_rope(self.k_norm(split_heads(k, self.n_kv_heads)), cos, sin)
        attn = causal_attention(q, k, split_heads(v, self.n_kv_heads), attn_mask)
        x = x + self.attn_post_norm(self.o_proj(merge_heads(attn)))
        return x + self.ffn_post_norm(self.ffn(self.ffn_pre_norm(x)))


class UnifiedAssociativeLayer(nn.Module):
    """One cortical layer of the SOMA v8 Recurrent Cortex.

    Supports:
      - `mixer_type == "fox"`: Forgetting Attention (Triton FlexAttention fused) with native H-LPT Shared Loop-1 KV
        (Loop 0 writes K/V/g; Loops 1..R-1 read Loop 0's donor KV directly -> 75% less KV VRAM + gradient highway).
      - `mixer_type == "deltanet" | "selective" | "standard"`: Ablation mixer variants.
      - `ffn_type == "parallel_dist_dam"`: Monarch SwiGLU + Kafraj 2026 Distributed Exponential DAM.
      - `ffn_type == "dist_dam" | "hybrid_dam" | "swiglu"`: Clean ablation variants.
      - FPRM Pre-Norm Residual Scaling (`attn_res_scale`, `ffn_res_scale`) for deep-loop stability.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        mlp_hidden: int,
        mixer_type: str = "fox",
        ffn_type: str = "parallel_dist_dam",
        n_memories: int = 256,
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
        res_scale_init: float = 1.0,
    ) -> None:
        super().__init__()
        if mixer_type not in ("deltanet", "fox", "selective", "standard"):
            raise ValueError(f"Unknown mixer_type={mixer_type!r}")
        if ffn_type not in ("parallel_dist_dam", "dist_dam", "hybrid_dam", "swiglu"):
            raise ValueError(f"Unknown ffn_type={ffn_type!r}")
        if d_model % n_heads or n_heads % n_kv_heads:
            raise ValueError("d_model must be divisible by n_heads, and n_heads by n_kv_heads")

        self.d_model = d_model
        self.mixer_type = mixer_type
        self.ffn_type = ffn_type
        self.dam_mode = dam_mode
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        n_cols = max(1, int(n_columns))

        # FPRM residual scales (softplus-bounded around res_scale_init)
        rs_init = max(0.25, float(res_scale_init))
        self.raw_attn_scale = nn.Parameter(torch.tensor(math.log(math.expm1(rs_init))))
        self.raw_ffn_scale = nn.Parameter(torch.tensor(math.log(math.expm1(rs_init))))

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
        if ffn_type == "parallel_dist_dam":
            self.ffn = ParallelSwiGLUDistDAM(
                d_model, mlp_hidden, n_hidden=n_memories,
                n_columns=n_cols, ffn_tract_rank=ffn_tract_rank, use_column_mix=use_column_mix,
            )
        elif ffn_type == "dist_dam":
            self.ffn = DistributedExponentialDAM(d_model, n_hidden=n_memories)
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
        return self.ffn_type in ("parallel_dist_dam", "dist_dam", "hybrid_dam")

    def _project_q(self, h: torch.Tensor) -> torch.Tensor:
        if self.q_proj is not None:
            return self.q_proj(h)
        assert self.qkv_proj is not None
        return F.linear(h, self.qkv_proj.weight[: self.d_model])

    def _run_ffn(
        self,
        z: torch.Tensor,
        return_energy: bool,
        temp_scale: Optional[torch.Tensor],
        tok_valid: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        h = self.ffn_pre_norm(z)
        h_dam = unit_rms(h.float()).to(z.dtype) if self.is_dam else h
        energy: Optional[torch.Tensor] = None
        firing: Optional[torch.Tensor] = None
        if self.ffn_type == "parallel_dist_dam":
            ffn, energy, firing = self.ffn(
                h, h_dam=h_dam, return_energy=return_energy, temp_scale=temp_scale, tok_valid=tok_valid
            )
        elif self.ffn_type == "dist_dam":
            ffn, energy, firing = self.ffn(
                h_dam, return_energy=return_energy, temp_scale=temp_scale, tok_valid=tok_valid
            )
        elif self.ffn_type == "hybrid_dam":
            ffn, energy = self.ffn(h_dam, return_energy=return_energy, temp_scale=temp_scale)
        else:
            ffn = self.ffn(h)
        ffn_s = F.softplus(self.raw_ffn_scale).clamp(max=2.0).to(z.dtype)
        return z + ffn_s * self.ffn_post_norm(ffn), energy, firing

    def forward(
        self,
        z: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        doc_starts: Optional[torch.Tensor] = None,
        tok_valid: Optional[torch.Tensor] = None,
        return_energy: bool = False,
        temp_scale: Optional[torch.Tensor] = None,
        init_fast_state: Optional[torch.Tensor] = None,
        layer_cache: Optional[LayerCache] = None,
        use_cache: bool = False,
        max_cache_len: Optional[int] = None,
        block_mask: Any = None,
        donor_kv: Optional[SharedKV] = None,
        return_kv: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[LayerCache], Optional[SharedKV]]:
        """`z`: `(B, 1, T, D)`. Returns `(z_out, energy, dam_firing_rate, next_layer_cache, shared_kv)`."""
        bsz, k_cells, seq_len, dim = z.shape
        next_cache: Optional[LayerCache] = None
        shared_kv: Optional[SharedKV] = None
        attn_s = F.softplus(self.raw_attn_scale).clamp(max=2.0).to(z.dtype)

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
            z = z + attn_s * (z_out_flat.view(bsz, k_cells, seq_len, dim) - z)
        else:
            if attn_mask is not None and k_cells > 1 and attn_mask.shape[0] == bsz:
                attn_mask = attn_mask.repeat_interleave(k_cells, dim=0)

            h = self.attn_pre_norm(z)

            if donor_kv is not None and self.mixer_type in ("fox", "standard"):
                # H-LPT Shared Loop-1 KV Reader (Loops 1..R-1): skip K/V/f projections completely!
                q = self._project_q(h)
                q_h = apply_rope(self.q_norm(split_heads(q.flatten(0, 1), self.n_heads)), cos, sin)
                k_all, v_all, g_all = donor_kv
                if self.mixer_type == "fox":
                    assert g_all is not None
                    g_q = g_all[:, :, -seq_len:]
                    attn = forgetting_causal_attention(q_h, k_all, v_all, g_q, g_all, attn_mask, block_mask=block_mask)
                else:
                    causal_flag = (attn_mask is None) and (q_h.shape[2] == k_all.shape[2])
                    attn = causal_attention(q_h, k_all, v_all, attn_mask, is_causal=causal_flag)
            else:
                if self.qkv_proj is not None:
                    q, k, v = self.qkv_proj(h).split(self.split_sizes, dim=-1)
                else:
                    q = self.q_proj(h)
                    k, v = self.kv_proj(h).split((self.kv_dim, self.kv_dim), dim=-1)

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
                    attn = forgetting_causal_attention(q_h, k_all, v_all, g_new, g_all, attn_mask, block_mask=block_mask)
                    if return_kv:
                        shared_kv = (k_all, v_all, g_all)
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
                    if return_kv:
                        shared_kv = (k_all, v_all, None)
                    if want_cache:
                        next_cache = (
                            LayerCache(k=cache_k_buf, v=cache_v_buf, length=cache_len)
                            if cache_len is not None
                            else LayerCache(k=k_all, v=v_all)
                        )

            mixed = self.o_proj(merge_heads(attn))
            z = z + attn_s * self.attn_post_norm(mixed).view(bsz, k_cells, seq_len, dim)

        z_out, energy, firing = self._run_ffn(z, return_energy, temp_scale, tok_valid=tok_valid)
        return z_out, energy, firing, next_cache, shared_kv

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
        tok_valid: Optional[torch.Tensor] = None,
        return_energy: bool = False,
        temp_scale: Optional[torch.Tensor] = None,
        write_kv: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Fixed-shape, zero-sync single-token FoX decode step (CUDA Graph capture-safe, supports H-LPT shared KV)."""
        bsz, k_cells, _, dim = z.shape
        attn_s = F.softplus(self.raw_attn_scale).clamp(max=2.0).to(z.dtype)
        h = self.attn_pre_norm(z)

        if write_kv:
            if self.qkv_proj is not None:
                q, k, v = self.qkv_proj(h).split(self.split_sizes, dim=-1)
            else:
                q = self.q_proj(h)
                k, v = self.kv_proj(h).split((self.kv_dim, self.kv_dim), dim=-1)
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
        else:
            q = self._project_q(h)
            q_h = apply_rope(self.q_norm(split_heads(q.flatten(0, 1), self.n_heads)), cos, sin)
            g_new = g_buf.index_select(2, pos_t)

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
        z = z + attn_s * self.attn_post_norm(mixed).view(bsz, k_cells, 1, dim)

        z_out, energy, _ = self._run_ffn(z, return_energy, temp_scale)
        return z_out, energy
