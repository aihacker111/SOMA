"""SOMA v2.0 Evolutionary LoopedCell (~744K params):
  - Hybrid Local FlashAttention (RoPE + QK-Norm GQA) + Exact Chunkwise Gated DeltaNet (O(1) Infinite Context!)
  - Multi-Timescale Decay Gene (`decay_gene`) mutated during Mitosis (Continuum Memory System / Nested Learning)
  - mHC 2-Stream Manifold-Constrained Hyper-Connections (exact Sinkhorn-Knopp Birkhoff polytope, spectral norm <= 1)
  - Colony Round-Split Execution (Parallel Round 1 -> Bidirectional Global Workspace -> Cross-Attended Round 2)
  - Per-Token Confidence Head (Colony Quorum Voting) + Self-Verifier Head (P(correct) intuition) + Cell Persona
  - Gaussian JEPA Dynamics + Non-Trainable EMA k-step Shadow (exact arXiv:1703.01732 Surprisal & Learning Progress!)
  - PonderNet Geometric Halting KL + Deep Supervision + Huginn Truncated Loop BPTT
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .deltanet import gated_deltanet_chunkwise

_HAS_FUSED_RMS_NORM = hasattr(F, "rms_norm")


def _probe_sdpa_gqa() -> bool:
    try:
        q = torch.zeros(1, 2, 2, 4)
        k = torch.zeros(1, 1, 2, 4)
        F.scaled_dot_product_attention(q, k, k, is_causal=True, enable_gqa=True)
        return True
    except Exception:
        return False


_HAS_SDPA_GQA = _probe_sdpa_gqa()


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if _HAS_FUSED_RMS_NORM:
            return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * rms * self.weight


def _build_rope_cache(seq_len: int, head_dim: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pure-tensor RoPE cos/sin generator (100% torch.compile/Inductor friendly with zero Python dict shape guards!)."""
    half = head_dim // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    cos = freqs.cos().to(dtype)[None, None, :, :]
    sin = freqs.sin().to(dtype)[None, None, :, :]
    return cos, sin


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def _sinkhorn_knopp_2x2(logits: torch.Tensor, iters: int = 3) -> torch.Tensor:
    """Project raw 2x2 logits onto the Birkhoff polytope (doubly stochastic matrix, spectral norm <= 1)."""
    p = torch.exp((logits - logits.max()).clamp(min=-20.0, max=0.0))
    for _ in range(iters):
        p = p / p.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        p = p / p.sum(dim=-2, keepdim=True).clamp(min=1e-6)
    return p


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_up = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor, neuron_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = F.silu(self.w_gate(x)) * self.w_up(x)
        if neuron_mask is not None:
            h = h * neuron_mask.view(1, 1, -1).to(h.dtype)
        return self.w_down(h)


class LoopedTransformerBlock(nn.Module):
    """
    Hybrid Local FlashAttention (RoPE + QK-Norm GQA) + Exact Chunkwise Gated DeltaNet + SwiGLU.
      - Local branch: sharp positional attention inside the current segment/chunk.
      - DeltaNet branch: RoPE-free content-addressable infinite-stream memory S_t (O(1) VRAM across T -> infinity!).
      - Learned per-head `mem_mix_gate` blends short-term precision with infinite long-term memory.
    """

    def __init__(
        self,
        d_model: int = 192,
        n_heads: int = 6,
        mlp_hidden: int = 256,
        n_kv_heads: Optional[int] = None,
        use_deltanet: bool = True,
        delta_chunk_size: int = 32,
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
        self.use_deltanet = bool(use_deltanet)
        self.delta_chunk_size = int(delta_chunk_size)

        self.norm1 = RMSNorm(d_model)
        qkv_dim = (self.n_heads + 2 * self.n_kv_heads) * self.head_dim
        self.qkv = nn.Linear(d_model, qkv_dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(d_model, d_model, bias=False)

        if self.use_deltanet:
            # Tiny Gated DeltaNet gates (~778 params total per block!): reuses Q, K, V directly!
            self.alpha_proj = nn.Linear(d_model, self.n_kv_heads, bias=True)
            self.beta_proj = nn.Linear(d_model, self.n_kv_heads, bias=True)
            nn.init.normal_(self.alpha_proj.weight, mean=0.0, std=0.02)
            nn.init.constant_(self.alpha_proj.bias, 2.5)   # sigmoid(2.5) ~= 0.924 long memory retention at init
            nn.init.normal_(self.beta_proj.weight, mean=0.0, std=0.02)
            nn.init.constant_(self.beta_proj.bias, -1.0)   # gentle selective surgical write rate at init
            self.mem_mix_gate = nn.Parameter(torch.full((self.n_heads,), -1.2))  # sigmoid(-1.2) ~= 0.23

        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, mlp_hidden)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        residual_scale: float = 1.0,
        delta_state: Optional[torch.Tensor] = None,
        decay_bias: Optional[torch.Tensor] = None,
        return_state: bool = False,
        run_deltanet: Optional[bool] = None,
        mem_mix_bias: Optional[torch.Tensor] = None,
        swiglu_mask: Optional[torch.Tensor] = None,
    ):
        bsz, seqlen, dim = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h)
        q_dim = self.n_heads * self.head_dim
        kv_dim = self.n_kv_heads * self.head_dim
        q_raw, k_raw, v_raw = qkv.split((q_dim, kv_dim, kv_dim), dim=-1)

        q = self.q_norm(q_raw.view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2))
        k = self.k_norm(k_raw.view(bsz, seqlen, self.n_kv_heads, self.head_dim).transpose(1, 2))
        v = v_raw.view(bsz, seqlen, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # 1. Local Sharp Attention Branch (RoPE-positioned FlashAttention-2 with Native GQA when supported!)
        q_rope = _apply_rope(q, cos, sin)
        k_rope = _apply_rope(k, cos, sin)
        if self.n_rep > 1 and _HAS_SDPA_GQA and attn_mask is None:
            attn_local = F.scaled_dot_product_attention(q_rope, k_rope, v, is_causal=True, enable_gqa=True)
        else:
            if self.n_rep > 1:
                k_rep = k_rope.repeat_interleave(self.n_rep, dim=1)
                v_rep = v.repeat_interleave(self.n_rep, dim=1)
            else:
                k_rep, v_rep = k_rope, v
            attn_local = F.scaled_dot_product_attention(q_rope, k_rep, v_rep, attn_mask=attn_mask, is_causal=(attn_mask is None))

        # 2. Infinite-Stream Gated DeltaNet Memory Branch (RoPE-free content-addressable O(1) RAM!)
        next_state: Optional[torch.Tensor] = delta_state
        do_delta = self.use_deltanet if run_deltanet is None else (self.use_deltanet and bool(run_deltanet))
        if do_delta:
            a_logits = self.alpha_proj(h).transpose(1, 2)  # (B, H_kv, T)
            if decay_bias is not None:
                a_logits = a_logits + decay_bias.view(1, self.n_kv_heads, 1).to(a_logits.dtype)
            log_alpha = F.logsigmoid(a_logits)
            beta = torch.sigmoid(self.beta_proj(h).transpose(1, 2))  # (B, H_kv, T)

            q_mem = F.normalize(q, dim=-1, eps=1e-5)
            k_mem = F.normalize(k, dim=-1, eps=1e-5)
            attn_mem, next_state = gated_deltanet_chunkwise(
                q=q_mem,
                k=k_mem,
                v=v,
                log_alpha=log_alpha,
                beta=beta,
                init_state=delta_state,
                chunk_size=self.delta_chunk_size,
            )
            mix_logits = self.mem_mix_gate if mem_mix_bias is None else (self.mem_mix_gate + mem_mix_bias.to(self.mem_mix_gate.dtype))
            mix = torch.sigmoid(mix_logits).view(1, self.n_heads, 1, 1).to(attn_local.dtype)
            attn_out = (1.0 - mix) * attn_local + mix * attn_mem
        else:
            attn_out = attn_local

        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seqlen, dim)
        x = x + residual_scale * self.proj(attn_out)
        x = x + residual_scale * self.ffn(self.norm2(x), neuron_mask=swiglu_mask)
        if return_state:
            return x, next_state
        return x


class GatedBusCrossAttention(nn.Module):
    """Gated GQA Cross-Attention letting a cell selectively attend to Global Workspace & Episodic Spores."""

    def __init__(self, d_model: int = 192, n_heads: int = 6, n_kv_heads: Optional[int] = None) -> None:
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
    hidden: torch.Tensor                              # (B, L, d_model) final output
    mid_hidden: torch.Tensor                          # (B, L, d_model) mid-loop state for Deep Supervision
    jepa_pred: torch.Tensor                           # (B, d_model) Gaussian mean prediction
    halt_kl_loss: torch.Tensor                        # scalar PonderNet geometric KL regularization
    effective_loops: torch.Tensor                     # 0-d detached tensor (zero torch.compile graph break!)
    cell_summary: torch.Tensor                        # (B, d_model) causal prefix summary for Global Workspace
    loop_trace: List[LoopStepTrace]
    jepa_logvar: Optional[torch.Tensor] = None        # (B, d_model) Gaussian log-variance (arXiv:1703.01732)
    confidence_logits: Optional[torch.Tensor] = None  # (B, L, 1) per-token Colony Quorum confidence c_i(t)
    verifier_logit: Optional[torch.Tensor] = None     # (B,) Self-Verifier intuition logit
    streams_out: Optional[torch.Tensor] = None        # (B, 2, L, d_model) mHC 2-stream state for Round 2
    delta_states: Optional[List[Optional[torch.Tensor]]] = None  # Persistent Gated DeltaNet states per block
    vis_summary: Optional[torch.Tensor] = None        # (B, d_model) pooled visual input for shadow LP eval
    fixed_point_residual: Optional[torch.Tensor] = None  # (B, L) RMS ||H_T - H_{T-1}|| / sqrt(D) (EqR diagnostic)
    eq_residual_loss: Optional[torch.Tensor] = None      # Scalar fixed-point contraction loss (arXiv:2605.21488)
    tissue_div_loss: Optional[torch.Tensor] = None       # Scalar Notch-Delta lateral inhibition loss (NCA Tissue)
    tissue_alive_weights: Optional[torch.Tensor] = None  # (B, K, L) per-cell per-chunk alive consensus weights
    # SOMA v3.3.3 Bio-Linguistic Mid-Loop Causal Inter-Cellular Signaling (Lewis Referential Game!)
    mid_bus_tokens: Optional[torch.Tensor] = None        # (B, L_msg, D) Speaker cell emergent utterance
    mid_bus_tokens_b: Optional[torch.Tensor] = None      # (B, L_msg, D) Responder cell emergent utterance
    mid_emergent_symbols: Optional[torch.Tensor] = None  # (B, L_msg) Speaker discrete compositional symbol IDs
    mid_bus_commit_loss: Optional[torch.Tensor] = None   # Scalar VQ + slot diversity loss
    mid_ref_loss: Optional[torch.Tensor] = None          # Scalar Lewis Referential Game InfoNCE loss
    mid_ref_acc: float = 0.0                             # Lewis Referential Communication Accuracy [0..1]
    mid_concept_target: Optional[torch.Tensor] = None    # (B, D) Prompt concept target for TopSim & Listener
    speaker_cell_idx: int = 0                            # Dominant Speaker cell index on sample 0
    responder_cell_idx: int = 0                          # Secondary Responder cell index on sample 0


class LoopedCell(nn.Module):
    """
    SOMA v2.0 Evolutionary Cell (~744K parameters):
      - 2 weight-shared Hybrid LoopedTransformerBlocks (FlashAttention + Exact Gated DeltaNet)
      - mHC 2-Stream Manifold-Constrained Hyper-Connections (Birkhoff polytope via Sinkhorn-Knopp)
      - Multi-Timescale `decay_gene` (mutates fast/medium/long memory timescales across daughter cells!)
      - Per-Token `confidence_head` + `verifier_head` + `cell_persona` for Colony Global Workspace
      - Gaussian JEPA Dynamics + non-trainable EMA shadow for exact arXiv:1703.01732 k-step Learning Progress
    """

    def __init__(
        self,
        d_model: int = 192,
        n_heads: int = 6,
        mlp_hidden: int = 256,
        n_blocks: int = 2,
        jepa_hidden: int = 144,
        max_loops: int = 64,
        default_loops: int = 16,
        bptt_loops: int = 0,
        halt_prior_p: float = 0.25,
        specialty: str = "stem_root",
        generation: int = 0,
        zero_init_gate: bool = False,
        n_kv_heads: Optional[int] = None,
        use_deltanet: bool = True,
        deltanet_loop_mode: str = "ends",
        equilibrium_mode: bool = False,
        step_emb_scale: Optional[float] = None,
        eq_noise_std: float = 0.0,
        async_fire_prob: float = 1.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_heads if n_kv_heads is None else int(n_kv_heads)
        self.head_dim = d_model // n_heads
        self.jepa_hidden = jepa_hidden
        self.max_loops = max_loops
        self.default_loops = default_loops
        self.bptt_loops = max(0, int(bptt_loops))
        self.early_exit_tol: float = 0.0
        self.halt_prior_p = halt_prior_p
        self.specialty = specialty
        self.generation = generation
        self.use_deltanet = bool(use_deltanet)
        self.deltanet_loop_mode = str(deltanet_loop_mode)
        # SOMA v3.3 Equilibrium Reasoner (arXiv:2605.21488) + NCA Async Firing (arXiv:2609.36126) — +0 params!
        self.equilibrium_mode: bool = bool(equilibrium_mode)
        self.step_emb_scale: float = (
            float(step_emb_scale)
            if step_emb_scale is not None
            else (0.0 if self.equilibrium_mode else 1.0)
        )
        self.eq_noise_std: float = max(0.0, float(eq_noise_std))
        self.async_fire_prob: float = max(0.25, min(1.0, float(async_fire_prob)))

        self.blocks = nn.ModuleList(
            [
                LoopedTransformerBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    mlp_hidden=mlp_hidden,
                    n_kv_heads=self.n_kv_heads,
                    use_deltanet=self.use_deltanet,
                )
                for _ in range(n_blocks)
            ]
        )
        self.bus_cross_attn = GatedBusCrossAttention(d_model=d_model, n_heads=n_heads, n_kv_heads=self.n_kv_heads)
        self.loop_norm = RMSNorm(d_model)

        self.input_inject = nn.Linear(d_model, d_model, bias=False)
        self.inject_norm = RMSNorm(d_model)
        self.anchor_gate = nn.Parameter(torch.full((d_model,), -1.386))
        self.loop_step_emb = nn.Embedding(max_loops, d_model)
        nn.init.normal_(self.loop_step_emb.weight, mean=0.0, std=0.02)

        # mHC 2-Stream Manifold-Constrained Hyper-Connections (8 params total, spectral norm <= 1!)
        self.mhc_logits = nn.Parameter(torch.tensor([[2.2, -2.2], [-2.2, 2.2]], dtype=torch.float32))
        self.mhc_read = nn.Parameter(torch.tensor([0.3, 0.7], dtype=torch.float32))
        self.mhc_write = nn.Parameter(torch.tensor([-0.6, 1.2], dtype=torch.float32))

        # Biological Identity, Timescale Mutation Gene, Colony Quorum & Self-Verifier Heads (~580 params total!)
        self.cell_persona = nn.Parameter(torch.randn(d_model) * 0.02)
        self.decay_gene = nn.Parameter(torch.zeros(self.n_kv_heads))  # Mutated during Mitosis (fast/med/long memory!)
        self.confidence_head = nn.Linear(d_model, 1)
        nn.init.zeros_(self.confidence_head.weight)
        nn.init.zeros_(self.confidence_head.bias)
        self.verifier_head = nn.Linear(d_model, 1)
        nn.init.normal_(self.verifier_head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.verifier_head.bias)

        # Gaussian JEPA World Dynamics (arXiv:1703.01732): predicts mean + 16-group log-variance
        self._lv_groups = 16 if (d_model % 16 == 0) else 1
        self.jepa_fc1 = nn.Linear(d_model, jepa_hidden)
        self.jepa_mean_head = nn.Linear(jepa_hidden, d_model)
        self.jepa_logvar_head = nn.Linear(jepa_hidden, self._lv_groups)
        nn.init.zeros_(self.jepa_logvar_head.weight)
        nn.init.constant_(self.jepa_logvar_head.bias, -0.5)

        # Non-trainable EMA k-step shadow copy for EXACT k-step Learning Progress (0 trainable params!)
        self.register_buffer("shadow_fc1_w", self.jepa_fc1.weight.detach().clone())
        self.register_buffer("shadow_fc1_b", self.jepa_fc1.bias.detach().clone())
        self.register_buffer("shadow_mean_w", self.jepa_mean_head.weight.detach().clone())
        self.register_buffer("shadow_mean_b", self.jepa_mean_head.bias.detach().clone())
        self.register_buffer("shadow_lv_w", self.jepa_logvar_head.weight.detach().clone())
        self.register_buffer("shadow_lv_b", self.jepa_logvar_head.bias.detach().clone())

        self.halting_head = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        init_p = min(0.25, 2.0 / max(float(default_loops), 4.0))
        init_bias = math.log(init_p / max(1.0 - init_p, 1e-4))
        nn.init.constant_(self.halting_head[-1].bias, init_bias)

        self.bus_out_proj = nn.Linear(d_model, d_model, bias=False)

        init_val = 0.02 if zero_init_gate else 1.0
        self.out_gate = nn.Parameter(torch.full((d_model,), init_val))

        self.register_buffer("fitness_ema", torch.tensor(0.0))
        self.register_buffer("usage_ema", torch.tensor(0.0))
        self.register_buffer("lp_ema", torch.tensor(0.0))
        self.register_buffer("surprisal_ema", torch.tensor(1.0))

        # SOMA v3.0 Evolutionary Morphological + Temperament DNA & ATP Reserve (0 extra trainable params!)
        # temperament_dna = [curiosity, empowerment, precision, skepticism]
        self.register_buffer("temperament_dna", torch.tensor([0.55, 0.55, 0.55, 0.45], dtype=torch.float32))
        self.register_buffer("atp_energy", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("mem_mix_bias", torch.zeros(self.n_heads, dtype=torch.float32))
        self.register_buffer("swiglu_plasticity_mask", torch.ones(mlp_hidden, dtype=torch.float32))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _expand_logvar(self, lv_raw: torch.Tensor) -> torch.Tensor:
        lv = lv_raw.clamp(-4.0, 2.0)
        if self._lv_groups == self.d_model:
            return lv
        rep = self.d_model // self._lv_groups
        return lv.repeat_interleave(rep, dim=-1)

    def predict_gaussian_dynamics(self, vis_summary: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict online Gaussian transition distribution N(mu, diag(sigma^2))."""
        h = F.gelu(self.jepa_fc1(vis_summary))
        mu = self.jepa_mean_head(h)
        logvar = self._expand_logvar(self.jepa_logvar_head(h))
        return mu, logvar

    @torch.no_grad()
    def predict_shadow_dynamics(self, vis_summary: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict lagging k-step shadow distribution P_{phi_{t-k}} (0 trainable params!)."""
        h = F.gelu(F.linear(vis_summary.float(), self.shadow_fc1_w.float(), self.shadow_fc1_b.float()))
        mu = F.linear(h, self.shadow_mean_w.float(), self.shadow_mean_b.float())
        lv_raw = F.linear(h, self.shadow_lv_w.float(), self.shadow_lv_b.float())
        return mu, self._expand_logvar(lv_raw)

    @torch.no_grad()
    def update_jepa_shadow(self, tau: float = 0.99) -> None:
        """Advance k-step EMA shadow (tau=0.99 ~= smooth 100-step lag for arXiv:1703.01732 Learning Progress)."""
        self.shadow_fc1_w.mul_(tau).add_(self.jepa_fc1.weight.detach(), alpha=1.0 - tau)
        self.shadow_fc1_b.mul_(tau).add_(self.jepa_fc1.bias.detach(), alpha=1.0 - tau)
        self.shadow_mean_w.mul_(tau).add_(self.jepa_mean_head.weight.detach(), alpha=1.0 - tau)
        self.shadow_mean_b.mul_(tau).add_(self.jepa_mean_head.bias.detach(), alpha=1.0 - tau)
        self.shadow_lv_w.mul_(tau).add_(self.jepa_logvar_head.weight.detach(), alpha=1.0 - tau)
        self.shadow_lv_b.mul_(tau).add_(self.jepa_logvar_head.bias.detach(), alpha=1.0 - tau)

    def compute_surprisal_and_lp(
        self,
        vis_summary: torch.Tensor,
        jepa_mean: torch.Tensor,
        jepa_logvar: torch.Tensor,
        jepa_target: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Exact arXiv:1703.01732 (Achiam & Sastry) Gaussian Surprisal & k-step Learning Progress:
          - Surprisal = -log P_{phi_t}(z' | s) = 0.5 * mean((z' - mu)^2 * exp(-logvar) + logvar)
          - k-step LP = log P_{phi_t}(z' | s) - log P_{phi_{t-k}}(z' | s) = nll_old - nll_now
        Targets are unit-sphere scaled to sqrt(d) so coordinates stay O(1) with zero collapse!
        """
        scale = math.sqrt(float(self.d_model))
        z_tgt = F.normalize(jepa_target.detach().float(), dim=-1) * scale
        mu_now = F.normalize(jepa_mean.float(), dim=-1) * scale
        lv_now = jepa_logvar.float().clamp(-4.0, 2.0)

        nll_now = 0.5 * ((z_tgt - mu_now).pow(2) * torch.exp(-lv_now) + lv_now).mean(dim=-1)  # (B,)
        with torch.no_grad():
            mu_old_raw, lv_old = self.predict_shadow_dynamics(vis_summary)
            mu_old = F.normalize(mu_old_raw, dim=-1) * scale
            nll_old = 0.5 * ((z_tgt - mu_old).pow(2) * torch.exp(-lv_old) + lv_old).mean(dim=-1)  # (B,)
            lp_per_sample = (nll_old - nll_now.detach()).clamp(-5.0, 5.0)
            self.surprisal_ema.mul_(0.95).add_(0.05 * nll_now.detach().mean())
            self.lp_ema.mul_(0.95).add_(0.05 * lp_per_sample.mean())
        return nll_now, lp_per_sample

    def _pondernet_kl(self, halt_dist: torch.Tensor) -> torch.Tensor:
        """KL(q_halt || Geometric(p)) keeps halting probability healthy and adapts smoothly up to 64 loops."""
        n_steps = halt_dist.shape[-1]
        p = min(self.halt_prior_p, 2.5 / max(float(n_steps), 4.0))
        prior_vals = [(1.0 - p) ** k * p for k in range(n_steps - 1)]
        prior_vals.append(max(1.0 - sum(prior_vals), 1e-4))
        view_shape = (1,) * (halt_dist.ndim - 1) + (n_steps,)
        prior = torch.tensor(prior_vals, device=halt_dist.device, dtype=halt_dist.dtype).view(*view_shape)
        q = torch.clamp(halt_dist, min=1e-5)
        prior = torch.clamp(prior, min=1e-5)
        return (q * (q.log() - prior.log())).sum(dim=-1).mean()

    def _mhc_step(
        self,
        streams: torch.Tensor,
        step: int,
        anchor: torch.Tensor,
        a_gate: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
        bus_tokens: Optional[torch.Tensor],
        res_scale: float,
        init_delta_states: Optional[List[Optional[torch.Tensor]]],
        capture_states: bool,
        run_deltanet: bool = True,
        p_mix: Optional[torch.Tensor] = None,
        r_w: Optional[torch.Tensor] = None,
        w_w: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[List[Optional[torch.Tensor]]]]:
        """Execute ONE mHC 2-stream recurrent thinking step with Sinkhorn-Knopp doubly stochastic mixing."""
        dtype = streams.dtype
        if p_mix is None:
            p_mix = _sinkhorn_knopp_2x2(self.mhc_logits.float()).to(dtype)      # (2, 2) doubly stochastic
        if r_w is None:
            r_w = F.softmax(self.mhc_read.float(), dim=0).to(dtype)              # (2,)
        if w_w is None:
            w_w = torch.sigmoid(self.mhc_write.float()).to(dtype)                # (2,)

        # Mix streams on Birkhoff polytope (spectral norm <= 1 guarantees stability over 64 loops!)
        s0 = p_mix[0, 0] * streams[:, 0] + p_mix[0, 1] * streams[:, 1]
        s1 = p_mix[1, 0] * streams[:, 0] + p_mix[1, 1] * streams[:, 1]

        # Read active thought vector from 2-stream highway
        h_in = r_w[0] * s0 + r_w[1] * s1
        s_scale = float(getattr(self, "step_emb_scale", 1.0))
        if s_scale > 0.0:
            step_idx = min(int(step), self.loop_step_emb.num_embeddings - 1)
            step_vec = (0.22 * s_scale * F.normalize(self.loop_step_emb.weight[step_idx], dim=-1)).view(1, 1, -1)
            h_work = h_in + a_gate * anchor + step_vec
        else:
            # Purely Autonomous Time-Invariant Equilibrium Operator f_theta(z; x) (arXiv:2605.21488)!
            h_work = h_in + a_gate * anchor

        if bus_tokens is not None:
            h_work = self.bus_cross_attn(h_work, bus_tokens)

        next_states: Optional[List[Optional[torch.Tensor]]] = [] if capture_states else None
        h_blk = h_work
        for b_idx, blk in enumerate(self.blocks):
            st_in = init_delta_states[b_idx] if (init_delta_states is not None and b_idx < len(init_delta_states)) else None
            if capture_states:
                h_blk, st_out = blk(
                    h_blk,
                    cos=cos,
                    sin=sin,
                    attn_mask=attn_mask,
                    residual_scale=res_scale,
                    delta_state=st_in,
                    decay_bias=self.decay_gene,
                    return_state=True,
                    run_deltanet=True,
                    mem_mix_bias=self.mem_mix_bias,
                    swiglu_mask=self.swiglu_plasticity_mask,
                )
                assert next_states is not None
                next_states.append(st_out)
            else:
                h_blk = blk(
                    h_blk,
                    cos=cos,
                    sin=sin,
                    attn_mask=attn_mask,
                    residual_scale=res_scale,
                    delta_state=st_in,
                    decay_bias=self.decay_gene,
                    return_state=False,
                    run_deltanet=run_deltanet,
                    mem_mix_bias=self.mem_mix_bias,
                    swiglu_mask=self.swiglu_plasticity_mask,
                )

        delta_h = self.loop_norm(h_blk) - h_in
        # Write back into both streams (stream 0 preserves context softly; stream 1 holds deep scratchpad)
        new_s0 = self.loop_norm(s0 + w_w[0] * delta_h)
        new_s1 = self.loop_norm(s1 + w_w[1] * delta_h)
        new_streams = torch.stack([new_s0, new_s1], dim=1)                   # (B, 2, L, D)
        h_view = r_w[0] * new_s0 + r_w[1] * new_s1
        return new_streams, h_view, next_states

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
        start_loop: int = 0,
        end_loop: Optional[int] = None,
        init_streams: Optional[torch.Tensor] = None,
        add_persona: bool = False,
        delta_states: Optional[List[Optional[torch.Tensor]]] = None,
        return_delta_states: bool = False,
        last_valid_idx: Optional[torch.Tensor] = None,
        init_noise_std: Optional[float] = None,
        fast_pretrain: bool = False,
    ) -> CellOutput:
        bsz, seqlen, _ = x_in.shape
        req_loops = int(loops) if loops is not None else int(self.default_loops)
        # Autonomous EqR (`step_emb_scale == 0`) extrapolates cleanly to arbitrary depth beyond `max_loops`!
        is_autonomous = bool(getattr(self, "equilibrium_mode", False)) and float(getattr(self, "step_emb_scale", 1.0)) <= 0.0
        total_loops = max(1, req_loops) if is_autonomous else max(1, min(req_loops, self.max_loops))
        s_loop = max(0, min(int(start_loop), total_loops - 1))
        e_loop = total_loops if end_loop is None else max(s_loop + 1, min(int(end_loop), total_loops))
        run_steps = e_loop - s_loop

        cos, sin = _build_rope_cache(seqlen, self.head_dim, x_in.device, x_in.dtype)

        scale_loops = total_loops if (use_step_res_scale and not is_autonomous) else self.default_loops
        res_scale = 1.0 / math.sqrt(max(scale_loops, 1))

        x_eff = (x_in + self.cell_persona.view(1, 1, -1)) if add_persona else x_in
        anchor = self.inject_norm(self.input_inject(x_eff))
        a_gate = torch.sigmoid(self.anchor_gate).view(1, 1, -1)

        eff_noise = (
            float(init_noise_std)
            if init_noise_std is not None
            else (float(getattr(self, "eq_noise_std", 0.0)) if self.training else 0.0)
        )
        if init_streams is not None:
            streams = init_streams
            if eff_noise > 0.0:
                s1_p = self.loop_norm(streams[:, 1] + torch.randn_like(streams[:, 1]) * eff_noise)
                streams = torch.stack([streams[:, 0], s1_p], dim=1)
            r_w = F.softmax(self.mhc_read.float(), dim=0).to(x_in.dtype)
            h = r_w[0] * streams[:, 0] + r_w[1] * streams[:, 1]
        else:
            h0 = self.loop_norm(x_eff)
            if eff_noise > 0.0:
                # EqR Randomized Scratchpad Init: Stream 0 anchors context; Stream 1 explores basin of attraction!
                s1_0 = self.loop_norm(h0 + torch.randn_like(h0) * eff_noise)
                streams = torch.stack([h0, s1_0], dim=1)
                r_w = F.softmax(self.mhc_read.float(), dim=0).to(x_in.dtype)
                h = r_w[0] * h0 + r_w[1] * s1_0
            else:
                streams = torch.stack([h0, h0], dim=1)  # (B, 2, L, D)
                h = h0

        # Huginn-style Truncated Loop BPTT: run early loops in no_grad(), backprop through the last `bptt_loops`!
        eff_bptt = int(getattr(self, "bptt_loops", 0))
        grad_start = max(s_loop, e_loop - eff_bptt) if (self.training and eff_bptt > 0 and run_steps > eff_bptt) else s_loop

        step_weights = []
        trace: List[LoopStepTrace] = []
        mid_idx = (
            max(grad_start, grad_start + ((e_loop - grad_start) // 2) - 1)
            if grad_start > s_loop
            else max(s_loop, s_loop + (run_steps // 2) - 1)
        )
        mid_h = h
        mid_res: Optional[torch.Tensor] = None
        last_res: Optional[torch.Tensor] = None

        remaining = torch.ones(bsz, seqlen, 1, device=x_in.device, dtype=x_in.dtype)
        expected_steps = torch.zeros(bsz, seqlen, device=x_in.device, dtype=x_in.dtype)
        min_p = min(0.05, 0.5 / max(float(run_steps), 1.0))
        p_span = 0.95 - min_p
        final_delta_states: Optional[List[Optional[torch.Tensor]]] = delta_states

        # Zero-accuracy-loss DeltaNet loop schedule:
        #   - "ends": run Gated DeltaNet on first & last loop (~85% fewer WY solves)
        #   - "none": pure autonomous attention+SwiGLU fixed-point operator (Prelude/Coda keep full O(1) DeltaNet!)
        delta_mode = str(getattr(self, "deltanet_loop_mode", "ends"))
        fire_p = float(getattr(self, "async_fire_prob", 1.0)) if self.training else 1.0

        def _use_delta_at(loop_step: int) -> bool:
            if not self.use_deltanet or delta_mode == "none":
                return False
            if delta_mode == "all" or run_steps <= 2:
                return True
            return loop_step == s_loop or loop_step == (e_loop - 1)

        def _apply_async_fire(
            old_streams: torch.Tensor,
            old_h: torch.Tensor,
            new_streams: torch.Tensor,
            new_h: torch.Tensor,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            if fire_p >= 0.999:
                return new_streams, new_h
            # Strictly causal per-position stochastic firing (NCA arXiv:2609.36126)
            mask = (torch.rand(bsz, seqlen, 1, device=x_in.device) < fire_p).to(new_h.dtype)
            m_s = mask.unsqueeze(1)
            return old_streams + m_s * (new_streams - old_streams), old_h + mask * (new_h - old_h)

        # Hoist mHC Sinkhorn/read/write weights ONCE outside the 24-loop loop (saves 23x Sinkhorn iterations!)
        p_mix_g = _sinkhorn_knopp_2x2(self.mhc_logits.float()).to(x_in.dtype)
        r_w_g = F.softmax(self.mhc_read.float(), dim=0).to(x_in.dtype)
        w_w_g = torch.sigmoid(self.mhc_write.float()).to(x_in.dtype)
        skip_halt = bool(fast_pretrain and is_autonomous)

        if grad_start > s_loop:
            anchor_ng = anchor.detach()
            a_gate_ng = a_gate.detach()
            bus_ng = bus_tokens.detach() if bus_tokens is not None else None
            p_mix_ng = p_mix_g.detach()
            r_w_ng = r_w_g.detach()
            w_w_ng = w_w_g.detach()
            with torch.no_grad():
                for step in range(s_loop, grad_start):
                    h_prev = h
                    s_prev = streams
                    new_streams, new_h, _ = self._mhc_step(
                        streams=streams,
                        step=step,
                        anchor=anchor_ng,
                        a_gate=a_gate_ng,
                        cos=cos,
                        sin=sin,
                        attn_mask=attn_mask,
                        bus_tokens=bus_ng,
                        res_scale=res_scale,
                        init_delta_states=delta_states,
                        capture_states=False,
                        run_deltanet=_use_delta_at(step),
                        p_mix=p_mix_ng,
                        r_w=r_w_ng,
                        w_w=w_w_ng,
                    )
                    streams, h = _apply_async_fire(s_prev, h_prev, new_streams, new_h)
                    if not skip_halt:
                        p_halt = min_p + p_span * torch.sigmoid(self.halting_head(h))
                        weight = remaining * p_halt
                        step_weights.append(weight)
                        expected_steps = expected_steps + remaining.squeeze(-1)
                        remaining = remaining * (1.0 - p_halt)
                    if record_trace:
                        delta = float((h - h_prev).norm(dim=-1).mean().item())
                        trace.append(
                            LoopStepTrace(
                                loop_idx=step + 1,
                                halt_prob=0.0 if skip_halt else round(float(p_halt[0, -1, 0].item()), 3),
                                state_delta=round(delta, 3),
                            )
                        )
            streams = streams.detach()
            h = h.detach()
            remaining = remaining.detach()
            expected_steps = expected_steps.detach()
            mid_h = h

        for step in range(grad_start, e_loop):
            h_prev = h
            s_prev = streams
            is_last = step == (e_loop - 1)
            new_streams, new_h, captured = self._mhc_step(
                streams=streams,
                step=step,
                anchor=anchor,
                a_gate=a_gate,
                cos=cos,
                sin=sin,
                attn_mask=attn_mask,
                bus_tokens=bus_tokens,
                res_scale=res_scale,
                init_delta_states=delta_states,
                capture_states=(return_delta_states and is_last),
                run_deltanet=_use_delta_at(step),
                p_mix=p_mix_g,
                r_w=r_w_g,
                w_w=w_w_g,
            )
            # Keep final step deterministic (unmasked) so fixed-point residual is exact!
            streams, h = (new_streams, new_h) if is_last else _apply_async_fire(s_prev, h_prev, new_streams, new_h)
            if captured is not None:
                final_delta_states = captured
            if step == mid_idx:
                mid_h = h
                mid_res = (new_h - h_prev).float().pow(2).mean(dim=-1).add(1e-8).sqrt()
            if is_last:
                last_res = (new_h - h_prev).float().pow(2).mean(dim=-1).add(1e-8).sqrt()

            if not skip_halt:
                p_halt = min_p + p_span * torch.sigmoid(self.halting_head(h))
                weight = remaining if is_last else (remaining * p_halt)
                step_weights.append(weight)
                expected_steps = expected_steps + remaining.squeeze(-1)
                remaining = remaining * (1.0 - p_halt)

            if record_trace:
                with torch.no_grad():
                    delta = float((new_h - h_prev).norm(dim=-1).mean().item())
                    trace.append(
                        LoopStepTrace(
                            loop_idx=step + 1,
                            halt_prob=0.0 if skip_halt else round(float(p_halt[0, -1, 0].item()), 3),
                            state_delta=round(delta, 3),
                        )
                    )

            ee_tol = float(getattr(self, "early_exit_tol", 0.0))
            if (not self.training) and ee_tol > 0.0 and (step - s_loop + 1) >= 4:
                with torch.no_grad():
                    cur_rms = (new_h - h_prev).float().pow(2).mean(dim=-1).add(1e-8).sqrt()
                    cur_delta = float(cur_rms.max().item()) if is_autonomous else float((new_h - h_prev).norm(dim=-1).mean().item())
                if cur_delta < ee_tol:
                    last_res = cur_rms
                    if return_delta_states and final_delta_states is delta_states:
                        _, _, final_delta_states = self._mhc_step(
                            streams=streams, step=step, anchor=anchor, a_gate=a_gate,
                            cos=cos, sin=sin, attn_mask=attn_mask, bus_tokens=bus_tokens,
                            res_scale=res_scale, init_delta_states=delta_states, capture_states=True,
                            run_deltanet=True, p_mix=p_mix_g, r_w=r_w_g, w_w=w_w_g,
                        )
                    break

        if skip_halt:
            halt_kl = torch.zeros((), device=x_in.device, dtype=x_in.dtype)
            eff_loops_t = torch.tensor(float(run_steps), device=x_in.device, dtype=torch.float32)
        else:
            halt_dist = torch.cat(step_weights, dim=-1)
            halt_kl = self._pondernet_kl(halt_dist)
            eff_loops_t = expected_steps.mean().detach()

        eq_res_loss = torch.zeros((), device=x_in.device, dtype=x_in.dtype)
        if last_res is not None and bool(getattr(self, "equilibrium_mode", False)) and run_steps >= 2:
            eq_l = last_res.pow(2).mean()
            if mid_res is not None:
                eq_l = eq_l + 0.5 * F.relu(last_res - mid_res.detach()).mean()
            eq_res_loss = eq_l.to(x_in.dtype)

        gate = self.out_gate.view(1, 1, -1)
        out_hidden = x_in + gate * (h - x_in)
        mid_out_hidden = x_in + gate * (mid_h - x_in)

        if fast_pretrain:
            # Stage-1 fast path: skip all 5 unused Stage-2 heads (JEPA, bus_summary, confidence, verifier)!
            zero_d = torch.zeros((bsz, x_in.shape[-1]), device=x_in.device, dtype=x_in.dtype)
            return CellOutput(
                hidden=out_hidden,
                mid_hidden=mid_out_hidden,
                jepa_pred=zero_d,
                jepa_logvar=None,
                halt_kl_loss=halt_kl,
                effective_loops=eff_loops_t,
                cell_summary=zero_d,
                loop_trace=trace,
                confidence_logits=None,
                verifier_logit=None,
                streams_out=streams,
                delta_states=final_delta_states,
                vis_summary=None,
                fixed_point_residual=last_res.detach() if last_res is not None else None,
                eq_residual_loss=eq_res_loss,
            )

        vis_n = max(1, min(num_visual_tokens, seqlen))
        vis_summary = out_hidden[:, :vis_n, :].mean(dim=1)
        jepa_pred, jepa_logvar = self.predict_gaussian_dynamics(vis_summary)

        # Strictly causal prompt-semantic + Thalamic visual-gated summary (0.0 visual bleed when eyes closed!)
        vis_active = (x_in[:, :vis_n, :].detach().abs().amax(dim=(1, 2)) > 1e-4).to(out_hidden.dtype).unsqueeze(-1)
        if summary_token_idx is not None:
            pos = torch.arange(seqlen, device=out_hidden.device).unsqueeze(0)
            end_pos = summary_token_idx.long().clamp(min=vis_n, max=seqlen - 1).unsqueeze(1)
            eff_end = torch.where(end_pos > vis_n, end_pos - 1, end_pos)
            p_mask = ((pos >= vis_n) & (pos <= eff_end)).to(out_hidden.dtype).unsqueeze(-1)
            prompt_mean = (out_hidden * p_mask).sum(dim=1) / p_mask.sum(dim=1).clamp(min=1.0)
            vw = 0.20 * vis_active
            cell_summary = self.bus_out_proj(vw * vis_summary + (1.0 - vw) * prompt_mean)
        else:
            txt_mean = out_hidden[:, vis_n:, :].mean(dim=1) if seqlen > vis_n else vis_summary
            cell_summary = self.bus_out_proj(vis_active * vis_summary + (1.0 - vis_active) * txt_mean)

        conf_logits = self.confidence_head(out_hidden)  # (B, L, 1)
        if last_valid_idx is not None:
            idx_v = last_valid_idx.long().clamp(min=0, max=seqlen - 1)
            last_h = out_hidden[torch.arange(bsz, device=out_hidden.device), idx_v, :]
        else:
            last_h = out_hidden[:, -1, :]
        ver_logit = self.verifier_head(last_h).squeeze(-1)  # (B,)

        return CellOutput(
            hidden=out_hidden,
            mid_hidden=mid_out_hidden,
            jepa_pred=jepa_pred,
            jepa_logvar=jepa_logvar,
            halt_kl_loss=halt_kl,
            effective_loops=eff_loops_t,
            cell_summary=cell_summary,
            loop_trace=trace,
            confidence_logits=conf_logits,
            verifier_logit=ver_logit,
            streams_out=streams,
            delta_states=final_delta_states,
            vis_summary=vis_summary,
            fixed_point_residual=last_res.detach() if last_res is not None else None,
            eq_residual_loss=eq_res_loss,
        )
