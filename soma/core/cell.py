"""Upgraded v0.3 ~426K-parameter Looped Transformer Cell:
  - Multi-Head Self-Attention with RoPE + QK-Norm (stable across deep loops)
  - SwiGLU FFN + Pre-RMSNorm + Post-Loop RMSNorm Stabilization (bounded dH)
  - Gated Multi-Head Cross-Attention directly onto FSQ Discrete Inter-Cellular Language tokens
  - PonderNet Geometric Halting KL Loss (prevents halt_prob collapse to 0)
  - Deep Supervision intermediate hidden state + JEPA Latent World Predictor
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * rms * self.weight


_ROPE_CACHE: dict[tuple[int, int, str, torch.dtype], Tuple[torch.Tensor, torch.Tensor]] = {}


def _build_rope_cache(seq_len: int, head_dim: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
    key = (seq_len, head_dim, str(device), dtype)
    cached = _ROPE_CACHE.get(key)
    if cached is not None:
        return cached
    half = head_dim // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    cos = freqs.cos().to(dtype)[None, None, :, :]
    sin = freqs.sin().to(dtype)[None, None, :, :]
    if len(_ROPE_CACHE) >= 32:
        _ROPE_CACHE.clear()
    _ROPE_CACHE[key] = (cos, sin)
    return cos, sin


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_up = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class LoopedTransformerBlock(nn.Module):
    """Grouped-Query Self-Attention (RoPE + QK-Norm) + SwiGLU with Pre-RMSNorm."""

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        mlp_hidden: int = 192,
        n_kv_heads: Optional[int] = None,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")
        self.n_heads = n_heads
        self.n_kv_heads = n_heads if n_kv_heads is None else int(n_kv_heads)
        if self.n_kv_heads <= 0 or n_heads % self.n_kv_heads != 0:
            raise ValueError(f"n_heads ({n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads}).")
        self.n_rep = n_heads // self.n_kv_heads
        self.head_dim = d_model // n_heads
        if self.head_dim % 2 != 0:
            raise ValueError("head_dim must be even for RoPE.")

        self.norm1 = RMSNorm(d_model)
        qkv_dim = (self.n_heads + 2 * self.n_kv_heads) * self.head_dim
        self.qkv = nn.Linear(d_model, qkv_dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(d_model, d_model, bias=False)

        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, mlp_hidden)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        residual_scale: float = 1.0,
    ) -> torch.Tensor:
        bsz, seqlen, dim = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h)
        q_dim = self.n_heads * self.head_dim
        kv_dim = self.n_kv_heads * self.head_dim
        q, k, v = qkv.split((q_dim, kv_dim, kv_dim), dim=-1)
        q = self.q_norm(q.view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2))
        k = self.k_norm(k.view(bsz, seqlen, self.n_kv_heads, self.head_dim).transpose(1, 2))
        v = v.view(bsz, seqlen, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seqlen, dim)
        x = x + residual_scale * self.proj(attn_out)
        x = x + residual_scale * self.ffn(self.norm2(x))
        return x


class GatedBusCrossAttention(nn.Module):
    """Gated GQA Cross-Attention letting a receiving cell selectively attend to emergent bus tokens."""

    def __init__(self, d_model: int = 128, n_heads: int = 4, n_kv_heads: Optional[int] = None) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_heads if n_kv_heads is None else int(n_kv_heads)
        self.n_rep = n_heads // self.n_kv_heads
        self.head_dim = d_model // n_heads
        self.norm_q = RMSNorm(d_model)
        self.norm_kv = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.kv_proj = nn.Linear(d_model, 2 * self.n_kv_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.gate = nn.Parameter(torch.full((d_model,), 0.1))

    def forward(self, x: torch.Tensor, bus_tokens: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, dim = x.shape
        msg_len = bus_tokens.shape[1]

        q = self.q_proj(self.norm_q(x)).view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(self.norm_kv(bus_tokens)).view(bsz, msg_len, 2, self.n_kv_heads, self.head_dim)
        k, v = kv.unbind(dim=2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).contiguous().view(bsz, seqlen, dim)
        return x + torch.tanh(self.gate).view(1, 1, -1) * self.out_proj(attn)


@dataclass
class LoopStepTrace:
    loop_idx: int
    halt_prob: float
    state_delta: float


@dataclass
class CellOutput:
    hidden: torch.Tensor          # (B, L, d_model) final output
    mid_hidden: torch.Tensor      # (B, L, d_model) mid-loop state for Deep Supervision
    jepa_pred: torch.Tensor       # (B, d_model)
    halt_kl_loss: torch.Tensor    # scalar PonderNet geometric KL regularization
    effective_loops: torch.Tensor # 0-d detached tensor (avoids torch.compile .item() graph break!)
    cell_summary: torch.Tensor    # (B, d_model)
    loop_trace: List[LoopStepTrace]


class LoopedCell(nn.Module):
    """
    v0.3 Evolutionary Cell (~426K parameters):
      - 2 weight-shared Looped Transformer blocks (RoPE + QK-Norm Self-Attention + SwiGLU)
      - Post-Loop RMSNorm + Residual Damping (keeps state_delta bounded across deep loops)
      - Gated Multi-Head Cross-Attention onto FSQ discrete inter-cellular language sequence
      - PonderNet Geometric Halting KL (adaptive compute without halt collapse)
      - Deep Supervision mid-loop state + JEPA World Predictor + Zero-Init Mitosis Gate
    """

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        mlp_hidden: int = 192,
        n_blocks: int = 2,
        jepa_hidden: int = 160,
        max_loops: int = 64,
        default_loops: int = 6,
        bptt_loops: int = 0,
        halt_prior_p: float = 0.25,
        specialty: str = "stem_root",
        generation: int = 0,
        zero_init_gate: bool = False,
        n_kv_heads: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_heads if n_kv_heads is None else int(n_kv_heads)
        self.head_dim = d_model // n_heads
        self.max_loops = max_loops
        self.default_loops = default_loops
        self.bptt_loops = max(0, int(bptt_loops))
        self.early_exit_tol: float = 0.0  # >0 enables dynamic inference early-exit when dH converges!
        self.halt_prior_p = halt_prior_p
        self.specialty = specialty
        self.generation = generation

        self.blocks = nn.ModuleList(
            [
                LoopedTransformerBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    mlp_hidden=mlp_hidden,
                    n_kv_heads=self.n_kv_heads,
                )
                for _ in range(n_blocks)
            ]
        )
        self.bus_cross_attn = GatedBusCrossAttention(d_model=d_model, n_heads=n_heads, n_kv_heads=self.n_kv_heads)
        self.loop_norm = RMSNorm(d_model)  # Stabilizes state norm after every recurrent step

        self.input_inject = nn.Linear(d_model, d_model, bias=False)
        self.inject_norm = RMSNorm(d_model)
        # Learned per-channel anchor gate (sigmoid(-1.386) ~= 0.20 at init, adapts per cell via Hyper-Connection dynamics)
        self.anchor_gate = nn.Parameter(torch.full((d_model,), -1.386))
        self.loop_step_emb = nn.Embedding(max_loops, d_model)
        nn.init.normal_(self.loop_step_emb.weight, mean=0.0, std=0.02)

        self.jepa_predictor = nn.Sequential(
            nn.Linear(d_model, jepa_hidden),
            nn.GELU(),
            nn.Linear(jepa_hidden, d_model),
        )

        self.halting_head = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        # Calibrate initial halting bias so deep-loop cells (e.g. 50 loops) start with healthy gradient flow across ALL loops!
        init_p = min(0.25, 2.0 / max(float(default_loops), 4.0))
        init_bias = math.log(init_p / max(1.0 - init_p, 1e-4))
        nn.init.constant_(self.halting_head[-1].bias, init_bias)

        self.bus_out_proj = nn.Linear(d_model, d_model, bias=False)

        init_val = 0.02 if zero_init_gate else 1.0
        self.out_gate = nn.Parameter(torch.full((d_model,), init_val))

        self.register_buffer("fitness_ema", torch.tensor(0.0))
        self.register_buffer("usage_ema", torch.tensor(0.0))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _pondernet_kl(self, halt_dist: torch.Tensor) -> torch.Tensor:
        """KL(q_halt || Geometric(p)) keeps halting probability healthy and adapts smoothly up to 50+ loops."""
        n_steps = halt_dist.shape[-1]
        p = min(self.halt_prior_p, 2.5 / max(float(n_steps), 4.0))
        prior_vals = [(1.0 - p) ** k * p for k in range(n_steps - 1)]
        prior_vals.append(max(1.0 - sum(prior_vals), 1e-4))
        view_shape = (1,) * (halt_dist.ndim - 1) + (n_steps,)
        prior = torch.tensor(prior_vals, device=halt_dist.device, dtype=halt_dist.dtype).view(*view_shape)
        q = torch.clamp(halt_dist, min=1e-5)
        prior = torch.clamp(prior, min=1e-5)
        return (q * (q.log() - prior.log())).sum(dim=-1).mean()

    def forward(
        self,
        x_in: torch.Tensor,
        num_visual_tokens: int,
        loops: Optional[int] = None,
        attn_mask: Optional[torch.Tensor] = None,
        bus_tokens: Optional[torch.Tensor] = None,
        record_trace: bool = False,
        summary_token_idx: Optional[torch.Tensor] = None,
        use_step_res_scale: bool = False,
    ) -> CellOutput:
        bsz, seqlen, _ = x_in.shape
        n_loops = min(loops if loops is not None else self.default_loops, self.max_loops)
        cos, sin = _build_rope_cache(seqlen, self.head_dim, x_in.device, x_in.dtype)

        # Anchor residual damping to the cell's trained `default_loops` so inference can safely run fewer loops
        # (e.g. --loops 16 or early-exit on a 50-loop trained model) WITHOUT 2-3x scale shock!
        # Short fixed-depth auxiliary decoders (e.g. 3-loop Broca translator) pass `use_step_res_scale=True`.
        scale_loops = n_loops if use_step_res_scale else self.default_loops
        res_scale = 1.0 / math.sqrt(max(scale_loops, 1))
        anchor = self.inject_norm(self.input_inject(x_in))
        a_gate = torch.sigmoid(self.anchor_gate).view(1, 1, -1)
        h = self.loop_norm(x_in)

        # Huginn-style Truncated Loop BPTT: run early loops in no_grad(), backprop through the last `bptt_loops`!
        eff_bptt = int(getattr(self, "bptt_loops", 0))
        grad_start = max(0, n_loops - eff_bptt) if (self.training and eff_bptt > 0 and n_loops > eff_bptt) else 0

        step_weights = []
        trace: List[LoopStepTrace] = []
        acc_h = torch.zeros_like(h)
        mid_idx = (
            max(grad_start, grad_start + ((n_loops - grad_start) // 2) - 1)
            if grad_start > 0
            else max(0, (n_loops // 2) - 1)
        )
        mid_h = h

        remaining = torch.ones(bsz, seqlen, 1, device=x_in.device, dtype=x_in.dtype)
        expected_steps = torch.zeros(bsz, seqlen, device=x_in.device, dtype=x_in.dtype)

        min_p = min(0.05, 0.5 / max(float(n_loops), 1.0))
        p_span = 0.95 - min_p

        if grad_start > 0:
            anchor_ng = anchor.detach()
            a_gate_ng = a_gate.detach()
            bus_ng = bus_tokens.detach() if bus_tokens is not None else None
            with torch.no_grad():
                for step in range(grad_start):
                    h_prev = h
                    step_vec = (0.22 * F.normalize(self.loop_step_emb.weight[step], dim=-1)).view(1, 1, -1)
                    h = h + a_gate_ng * anchor_ng + step_vec
                    if bus_ng is not None:
                        h = self.bus_cross_attn(h, bus_ng)
                    for blk in self.blocks:
                        h = blk(h, cos=cos, sin=sin, attn_mask=attn_mask, residual_scale=res_scale)
                    h = self.loop_norm(h)
                    p_halt = min_p + p_span * torch.sigmoid(self.halting_head(h))
                    weight = remaining * p_halt
                    step_weights.append(weight)
                    acc_h = acc_h + weight * h
                    expected_steps = expected_steps + remaining.squeeze(-1)
                    remaining = remaining * (1.0 - p_halt)
                    if record_trace:
                        delta = float((h - h_prev).norm(dim=-1).mean().item())
                        trace.append(
                            LoopStepTrace(
                                loop_idx=step + 1,
                                halt_prob=round(float(p_halt[0, -1, 0].item()), 3),
                                state_delta=round(delta, 3),
                            )
                        )
            h = h.detach()
            acc_h = acc_h.detach()
            remaining = remaining.detach()
            expected_steps = expected_steps.detach()
            mid_h = h

        for step in range(grad_start, n_loops):
            h_prev = h
            # Unit-norm bounded step cue (norm=0.22 matching init): prevents L41..L50 gradient explosion under Truncated BPTT!
            step_vec = (0.22 * F.normalize(self.loop_step_emb.weight[step], dim=-1)).view(1, 1, -1)
            h = h + a_gate * anchor + step_vec

            if bus_tokens is not None:
                h = self.bus_cross_attn(h, bus_tokens)

            for blk in self.blocks:
                h = blk(h, cos=cos, sin=sin, attn_mask=attn_mask, residual_scale=res_scale)

            # Post-loop RMSNorm bounds state magnitude cleanly across arbitrarily deep loops
            h = self.loop_norm(h)
            if step == mid_idx:
                mid_h = h

            # Strictly causal per-token halting: adapts lower bound smoothly so deep loops (e.g. 50) get full gradient flow!
            p_halt = min_p + p_span * torch.sigmoid(self.halting_head(h))  # (B, L, 1)

            weight = remaining if step == n_loops - 1 else (remaining * p_halt)
            step_weights.append(weight)  # (B, L, 1)
            acc_h = acc_h + weight * h
            expected_steps = expected_steps + remaining.squeeze(-1)
            remaining = remaining * (1.0 - p_halt)

            if record_trace:
                with torch.no_grad():
                    delta = float((h - h_prev).norm(dim=-1).mean().item())
                    trace.append(
                        LoopStepTrace(
                            loop_idx=step + 1,
                            halt_prob=round(float(p_halt[0, -1, 0].item()), 3),
                            state_delta=round(delta, 3),
                        )
                    )

            # Dynamic Inference Early-Exit: stop looping early as soon as hidden state converges (dH < tol)!
            ee_tol = float(getattr(self, "early_exit_tol", 0.0))
            if (not self.training) and ee_tol > 0.0 and (step + 1) >= 6:
                with torch.no_grad():
                    cur_delta = float((h - h_prev).norm(dim=-1).mean().item())
                if cur_delta < ee_tol:
                    break

        halt_dist = torch.cat(step_weights, dim=-1)  # (B, L, n_loops), sums to 1
        halt_kl = self._pondernet_kl(halt_dist)

        gate = self.out_gate.view(1, 1, -1)
        # Use the final converged deep-loop state `h` directly (Huginn-style) so truncated BPTT
        # never dilutes the refined loop-50 output with detached shallow early loops!
        out_hidden = x_in + gate * (h - x_in)
        mid_out_hidden = x_in + gate * (mid_h - x_in)

        vis_summary = out_hidden[:, :num_visual_tokens, :].mean(dim=1)
        jepa_pred = self.jepa_predictor(vis_summary)
        # Strictly causal prompt-semantic + visual summary: averages ONLY tokens inside `[num_visual_tokens .. prompt_end]`
        # (ZERO future leakage, ZERO <PAD> pollution, and avoids being dominated by the shared trailing `|` delimiter!)
        if summary_token_idx is not None:
            pos = torch.arange(seqlen, device=out_hidden.device).unsqueeze(0)  # (1, L)
            end_pos = summary_token_idx.long().clamp(min=num_visual_tokens, max=seqlen - 1).unsqueeze(1)  # (B, 1)
            # Exclude final delimiter token when prompt has >= 2 tokens so content words drive the emergent message
            eff_end = torch.where(end_pos > num_visual_tokens, end_pos - 1, end_pos)
            p_mask = ((pos >= num_visual_tokens) & (pos <= eff_end)).to(out_hidden.dtype).unsqueeze(-1)  # (B, L, 1)
            prompt_mean = (out_hidden * p_mask).sum(dim=1) / p_mask.sum(dim=1).clamp(min=1.0)
            cell_summary = self.bus_out_proj(0.20 * vis_summary + 0.80 * prompt_mean)
        else:
            cell_summary = self.bus_out_proj(vis_summary)

        return CellOutput(
            hidden=out_hidden,
            mid_hidden=mid_out_hidden,
            jepa_pred=jepa_pred,
            halt_kl_loss=halt_kl,
            effective_loops=expected_steps.mean().detach(),
            cell_summary=cell_summary,
            loop_trace=trace,
        )
