"""Model configuration and forward-pass result types (SOMA v8.2 PA2: Orbiting Cortical Plasmids + Self-Calibration)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, List, Optional, Tuple

import torch

from .cortex import LayerCache
from .engram import EngramCache
from .memory import DeltaCache, EpisodicCache, SOMAState

_LEGACY_KEYS = {
    "emb_dim", "engram_head_dim", "use_ctm", "use_relational", "prelude_mlp", "coda_mlp",
    "niche_memories", "lens_rank", "morph_dim", "max_degree", "branch_loops",
}


@dataclass
class SOMAConfig:
    # 1. Thalamus Sensory Adapter & Monarch Cortical Column Anatomy (8 cols x 64d = 512d)
    vocab_size: int = 3072
    d_model: int = 512
    thalamus_dim: int = 256           # 0 = direct d_model embedding; >0 = Thalamus bottleneck (V <-> thalamus <-> d_model)
    n_columns: int = 8                # 1 = dense projections; >1 = G cortical columns + Monarch association fibers
    tract_rank: int = 20              # global white-matter tract rank for CorticalColumnLinear
    ffn_tract_rank: int = 40          # nonlinear white-matter tract rank for CorticalColumnSwiGLU
    use_column_mix: bool = True       # 0-param 50/50 Monarch association-fiber column mixing
    n_heads: int = 8
    n_kv_heads: int = 2
    motor_mlp: int = 1024             # Untied Coda readout FFN width

    # 2. Engram Static Conditional Memory (DeepSeek-AI, Jul 2026) — O(1) multi-head hashed 2/3-gram lookup
    use_engram: bool = True
    engram_table_size: int = 3137     # prime bucket count per hash head (PA2 K=6 + 12 plasmids + self-cal <= 5,000,000)
    engram_heads: int = 4             # half 2-gram heads, half 3-gram heads
    engram_dim_per_head: int = 32     # total engram_dim = engram_heads * engram_dim_per_head
    engram_dropout: float = 0.15      # training-time branch dropout so recurrent core never gets lazy
    engram_counts_toward_cap: bool = True  # set False for DeepSeek-style host-DRAM offloaded large static tables

    # 3. Dual-Tier Memory: O(d) Conv-DeltaNet + O(e^d) Temporal Asymmetric Zero-Bleed Sparsemax Episodic DAM
    mem_heads: int = 8
    mem_chunk_size: int = 64
    mem_min_halflife: float = 8.0
    mem_max_halflife: float = 1024.0
    ep_chunk_size: int = 16
    ep_capacity: int = 256
    ep_mode: str = "sparsemax"        # "sparsemax" (zero-bleed + null-slot) | "lsr2" (Epanechnikov ablation)
    ep_temporal: bool = True          # Decoupled Episode-RoPE + Multi-head Recency Bias + Asymmetric Chaining
    ep_heads: int = 4                 # Multi-scale temporal episodic heads (permanent -> recency overwrite)
    ep_write_source: str = "post_cortex"  # "post_cortex" (fixed-point latent DAM write) | "sensory" (raw ablation)
    ep_encode_loops: int = 0          # Loops for encode_memory() under post_cortex (0 = default_loops; e.g. 2 for fast train)
    mem_slots: int = 12               # legacy optional PBWM (disabled by default; replaced by Global Workspace)
    mem_slot_dim: int = 128

    # 4. Recurrent Cortex: H-LPT Shared-KV FoX + Kafraj Distributed Exponential DAM + InfiLoop + FPRM Scaling
    core_layers: int = 4
    core_arch: str = "all_fox"        # "all_fox" | "hybrid" | "all_selective" | "all_standard"
    core_mlp: int = 1536              # Monarch CorticalColumnSwiGLU hidden size
    core_memories: int = 256          # Kafraj 2026 Distributed DAM hidden basis N_h < D (2^256 compositional capacity!)
    ffn_type: str = "parallel_dist_dam"  # "parallel_dist_dam" | "dist_dam" | "hybrid_dam" | "swiglu"
    dam_mode: str = "hybrid"          # used only by legacy "hybrid_dam" ablation
    dam_target_sparsity: float = 0.20
    dam_sparsity_weight: float = 0.01
    fox_min_halflife: float = 16.0
    fox_max_halflife: float = 2048.0
    use_shared_kv: bool = True        # H-LPT: Loop 0 writes KV; Loops 1..R-1 read Loop 0's KV (-75% KV VRAM!)
    use_infiloop: bool = True         # InfiLoop: O(1)-memory online attention residual across loops (513 params!)
    fprm_res_scale: float = 0.70      # FPRM pre-norm residual scaling for deep test-time loop stability

    # 5. Endogenous Modularity: Strict-Dormancy RIM + Global Workspace + Orbiting Cortical Plasmids + GNG/HGT
    use_workspace: bool = True
    ws_slots: int = 4                 # Goyal et al. ICLR 2022: tight 4..6 slot bottleneck drives emergent specialization
    ws_dim: int = 64
    rim_top_k: int = 2                # Strict dormancy: only Top-k_A cells execute per token; others get exact 0.0
    cell_rank: int = 8                # Per-cell RIM workspace adapter rank (PA2: 8 + 2x rank-4 cortical plasmids!)
    max_cells: int = 6
    init_cells: int = 1
    gng_max_age: int = 50             # GNG CHL edge aging threshold for natural apoptosis
    plasmids_per_cell: int = 0        # 0 = off; 2 = two orbiting mobile plasmids per RIM cell inside core_layers
    plasmid_rank: int = 4             # Low-rank cortical LoRA per orbiting plasmid
    plasmid_div_weight: float = 0.02  # Gentle intra-cell orbit-key repulsion so M plasmids specialize cleanly

    # 6. Stochastic Equilibrium Recurrence (Stationary Distribution), Score Matching, Local EqProp & Halting
    max_seq_len: int = 1024
    rope_base: float = 50000.0
    default_loops: int = 4
    min_train_loops: int = 2
    max_train_loops: int = 6
    max_step_emb: int = 16
    bptt_loops: int = 6
    eq_bptt_mode: str = "full"        # "full" (BPTT up to bptt_loops) | "phantom_1step" (BPTT-free O(1) VRAM 1-step JFB)
    use_stochastic_loops: bool = True # Langevin SDE transition -> stationary distribution pi(z|x) instead of point!
    langevin_rank: int = 8            # Bottleneck rank for learned per-token diffusion scale sigma_theta(z)
    langevin_max_sigma: float = 0.08  # Upper bound on Langevin diffusion scale per loop
    langevin_eval_temp: float = 0.0   # 0.0 = deterministic MAP on breadth=1; breadth>1 samples from pi(z|x)
    stochastic_kl_weight: float = 0.01  # Heteroscedastic entropy-matching regularizer (v8.2) / variance KL (v8.1)
    dsm_weight: float = 0.05          # Denoising Score Matching on settled latent z* (1-step local attractor sculpting)
    dsm_noise_std: float = 0.15       # Perturbation scale for Denoising Score Matching
    eqprop_weight: float = 0.05       # Local Symmetric Centered EqProp (+beta/-beta) on Distributed Exponential DAM
    eqprop_beta: float = 0.15         # Nudging strength beta for Symmetric Centered EqProp (De 2026)
    eqprop_steps: int = 2             # Local DAM relaxation steps per phase (Free, +beta, -beta)
    async_fire_prob: float = 1.0
    knockout_prob: float = 0.20
    eq_noise_std: float = 0.0         # Optional extra unlearned path noise (superseded by learned Langevin sigma)
    deep_sup_weight: float = 0.30     # Deep Supervision across loops 1..R (TRM / Ouro)
    early_exit_tol: float = 0.0       # Fixed-point residual exit tolerance (FPRM)
    entropy_exit_tol: float = 0.0     # GNCA escalation score tau = H/log|V| + beta * ||dh|| exit tolerance
    halt_residual_beta: float = 0.50  # beta weight in GNCA escalation score tau
    grad_checkpoint: bool = True

    # 7. SOMA v8.2 Learned Self-Calibration Heads (replaces external hardcoded temp/breadth/verifier heuristics!)
    use_self_calibration: bool = False  # True enables temp_head (257) + meta_head (2,068) + value_head (513) = 2,838 params
    meta_loss_weight: float = 0.15      # BCE(think_gate) + CE(breadth_tier) at <ASST> boundary
    value_loss_weight: float = 0.10     # Self-supervised exp(-ce) in Stage 2; outcome/DPO verifier in Stage 3

    # Auxiliary loop loss weights
    ouro_weight: float = 0.0
    eq_loss_weight: float = 0.0
    exit_ent_weight: float = 0.0

    # Hard parameter budget at `max_cells` (0 disables the check)
    param_cap: int = 5_000_000

    # Component switches (used by `main.py ablate`)
    use_fast_weights: bool = True
    use_mem_conv: bool = True
    use_episodic: bool = True
    use_slots: bool = False
    use_step_emb: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: Dict[str, Any]) -> "SOMAConfig":
        """Build a config, rejecting unknown keys instead of silently building a different model."""
        unknown = sorted(set(values) - {f.name for f in fields(cls)})
        if unknown:
            hint = (
                " This looks like an earlier v4-v7 config; use configs/soma_v8_5m.yaml."
                if _LEGACY_KEYS & set(unknown)
                else ""
            )
            raise ValueError(f"Unknown model config keys: {', '.join(unknown)}.{hint}")
        return cls(**values)


@dataclass
class SOMACache:
    """Exact incremental inference cache: O(1) DeltaNet + Engram + Episodic + H-LPT Shared-KV (1x per layer!)."""

    seq_pos: int
    total_loops: int
    sensory_delta: Optional[DeltaCache]
    sensory_ep: Optional[EpisodicCache]
    engram: Optional[EngramCache]
    # Under H-LPT (`use_shared_kv=True`), length is 1 (only Loop 0 stores KV!); otherwise length is `total_loops`.
    loop_caches: List[List[Optional[LayerCache]]]
    # Incremental Post-Cortex Latent Episodic writer cache (matches full post-cortex write bit-for-bit!)
    post_ep: Optional[EpisodicCache] = None


@dataclass
class LoopTraceStep:
    loop_idx: int
    state_delta: float
    exit_prob: float
    infiloop_alpha: float = 1.0


@dataclass
class SOMAOutput:
    logits: torch.Tensor                                       # (B, T, V)
    mem_state: SOMAState                                       # cross-window memory after last token
    lm_loss: Optional[torch.Tensor] = None                     # training objective (incl. deep supervision)
    final_lm_loss: Optional[torch.Tensor] = None               # CE at the last loop
    mid_lm_loss: Optional[torch.Tensor] = None                 # CE at mid depth (evaluation only)
    eq_loss: Optional[torch.Tensor] = None
    diff_loss: Optional[torch.Tensor] = None                   # endogenous RIM load-balance + MI + key repulsion
    plasmid_div_loss: Optional[torch.Tensor] = None            # intra-cell orbiting plasmid diversity loss
    dam_sparsity_loss: Optional[torch.Tensor] = None           # Distributed DAM sparsity regularizer
    dsm_loss: Optional[torch.Tensor] = None                    # Denoising Score Matching loss on settled latent z*
    eqprop_loss: Optional[torch.Tensor] = None                 # Local Symmetric EqProp (+beta/-beta) energy loss on DAM
    stochastic_kl_loss: Optional[torch.Tensor] = None          # Heteroscedastic Langevin calibration / KL loss
    meta_loss: Optional[torch.Tensor] = None                   # Learned think-gate & compute-tier calibration loss
    value_loss: Optional[torch.Tensor] = None                  # Learned internal self-verifier value loss
    exit_ent_loss: Optional[torch.Tensor] = None
    per_token_ce: Optional[torch.Tensor] = None                # (B, T) detached CE for GNG & Plasmid ATP updates
    fp_residual_per_sample: Optional[torch.Tensor] = None      # (B,)
    atp_cost_per_sample: Optional[torch.Tensor] = None         # (B,) normalized metabolic loop effort
    alive_weights: Optional[torch.Tensor] = None               # (B, K, T) strict-dormancy RIM routing weights
    plasmid_weights: Optional[torch.Tensor] = None             # (B, K, M, T) orbiting plasmid routing weights
    null_weight: Optional[torch.Tensor] = None                 # (B, T) RIM abstention weight
    meta_logits: Optional[torch.Tensor] = None                 # (B, T, 4): [think_logit, b1_logit, b2_logit, b4_logit]
    value_pred: Optional[torch.Tensor] = None                  # (B, T) internal quality/correctness score
    streams_out: Optional[torch.Tensor] = None                 # (B, 1, T, D) latent z for replay / FPF
    latent_out: Optional[torch.Tensor] = None                  # (B, T, D) detached settled post-cortex latent
    cache: Optional[SOMACache] = None                          # exact incremental cache (when use_cache=True)
    loop_trace: List[LoopTraceStep] = field(default_factory=list)

    # Lazy host-side diagnostics: resolved in one GPU->CPU sync only when actually read
    _fp_residual: float = 0.0
    _eff_loops: float = 0.0
    _mi_xc: float = 0.0
    _surprise_lr: float = 0.0
    _slot_write: float = 0.0
    _engram_gate: float = 0.0
    _langevin_sigma: float = 0.0
    _metric_tensors: Optional[Tuple[torch.Tensor, ...]] = field(default=None, repr=False)

    def _resolve_metrics(self) -> None:
        if self._metric_tensors is not None:
            vals = torch.stack([t.detach().float() for t in self._metric_tensors]).tolist()
            (
                self._fp_residual,
                self._eff_loops,
                self._mi_xc,
                self._surprise_lr,
                self._slot_write,
                self._engram_gate,
                self._langevin_sigma,
            ) = vals
            self._metric_tensors = None

    @property
    def fp_residual(self) -> float:
        self._resolve_metrics()
        return self._fp_residual

    @fp_residual.setter
    def fp_residual(self, value: float) -> None:
        self._resolve_metrics()
        self._fp_residual = float(value)

    @property
    def eff_loops(self) -> float:
        self._resolve_metrics()
        return self._eff_loops

    @eff_loops.setter
    def eff_loops(self, value: float) -> None:
        self._resolve_metrics()
        self._eff_loops = float(value)

    @property
    def mi_xc(self) -> float:
        self._resolve_metrics()
        return self._mi_xc

    @mi_xc.setter
    def mi_xc(self, value: float) -> None:
        self._resolve_metrics()
        self._mi_xc = float(value)

    @property
    def surprise_lr(self) -> float:
        self._resolve_metrics()
        return self._surprise_lr

    @surprise_lr.setter
    def surprise_lr(self, value: float) -> None:
        self._resolve_metrics()
        self._surprise_lr = float(value)

    @property
    def slot_write(self) -> float:
        self._resolve_metrics()
        return self._slot_write

    @slot_write.setter
    def slot_write(self, value: float) -> None:
        self._resolve_metrics()
        self._slot_write = float(value)

    @property
    def engram_gate(self) -> float:
        self._resolve_metrics()
        return self._engram_gate

    @engram_gate.setter
    def engram_gate(self, value: float) -> None:
        self._resolve_metrics()
        self._engram_gate = float(value)

    @property
    def langevin_sigma(self) -> float:
        self._resolve_metrics()
        return self._langevin_sigma

    @langevin_sigma.setter
    def langevin_sigma(self, value: float) -> None:
        self._resolve_metrics()
        self._langevin_sigma = float(value)