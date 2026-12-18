"""Model configuration and forward-pass result types (SOMA v6: Unified Multi-Tier Associative Cortex)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, List, Optional, Tuple

import torch

from .cortex import LayerCache
from .memory import DeltaCache, EpisodicCache, SOMAState

_LEGACY_KEYS = {"emb_dim", "engram_head_dim", "use_engram", "use_ctm", "use_relational", "prelude_mlp", "coda_mlp"}


@dataclass
class SOMAConfig:
    # Thalamus sensory adapter & Monarch Cortical Column anatomy (8 columns x 64 neurons = 512d)
    vocab_size: int = 3072
    d_model: int = 512
    thalamus_dim: int = 256           # 0 = direct d_model embedding; >0 = Thalamus bottleneck (V <-> thalamus <-> d_model)
    n_columns: int = 8                # 1 = dense projections; >1 = G cortical columns + Monarch association fibers
    tract_rank: int = 16              # global white-matter tract rank for CorticalColumnLinear
    ffn_tract_rank: int = 32          # nonlinear white-matter tract rank for CorticalColumnSwiGLU
    use_column_mix: bool = True       # 0-param 50/50 Monarch cortico-cortical association-fiber column mixing
    n_heads: int = 8
    n_kv_heads: int = 2
    motor_mlp: int = 1024

    # Dual-tier sensory associative memory: Tier-1 O(d) Conv-DeltaNet + Tier-2 O(e^d) KV Episodic LSR2
    mem_heads: int = 8
    mem_chunk_size: int = 64
    mem_min_halflife: float = 8.0
    mem_max_halflife: float = 1024.0
    ep_chunk_size: int = 16
    ep_capacity: int = 256
    mem_slots: int = 12
    mem_slot_dim: int = 128

    # Unified Associative Cortex (looped): 4L Forgetting Attention (FoX) + Parallel SwiGLU/8-Col MH-GDAM + Episodic LSR2
    core_layers: int = 4
    core_arch: str = "all_fox"        # "all_fox" (4L FoX O(e^d)) | "hybrid" (DeltaNet + FoX) | "all_selective" | "all_standard"
    core_mlp: int = 2048              # Monarch CorticalColumnSwiGLU hidden size (8 cols x 256)
    core_memories: int = 1024         # Parallel 8-Col MH-GDAM prototypes at L2 (8 x 128 -> 128^8 combinatorial states)
    ffn_type: str = "parallel_mh"     # "parallel_mh" | "sandwich_mh" | "mh_gdam" | "sandwich" | "hetero_dam" | "hybrid_dam" | "swiglu"
    dam_mode: str = "hybrid"          # "hybrid" (LSE + Epanechnikov LSR2) | "lse" | "lsr"
    fox_min_halflife: float = 16.0
    fox_max_halflife: float = 2048.0
    niche_memories: int = 0           # legacy v6 field (unused in v7 self-partitioning cortical columns)
    lens_rank: int = 0                # legacy v6 field (unused in v7 self-partitioning cortical columns)
    morph_dim: int = 32
    max_cells: int = 4
    init_cells: int = 1
    max_degree: int = 3
    branch_loops: int = 0  # SOMA v7: 0 = all loops run 1x single-stream epigenetic column routing             # late-loop morphogenetic branching (0 = all loops multicellular)

    # Recurrence & Metabolic ATP
    max_seq_len: int = 1024
    rope_base: float = 50000.0
    default_loops: int = 4
    min_train_loops: int = 2
    max_train_loops: int = 6
    max_step_emb: int = 16
    bptt_loops: int = 6
    async_fire_prob: float = 1.0
    knockout_prob: float = 0.20
    eq_noise_std: float = 0.0
    early_exit_tol: float = 0.0
    entropy_exit_tol: float = 0.0
    grad_checkpoint: bool = True

    # Auxiliary loop loss weights (0.0 = clean final-loop supervision)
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
            hint = " This looks like an earlier v4/v5 config; use configs/soma_v6_5m.yaml." if _LEGACY_KEYS & set(unknown) else ""
            raise ValueError(f"Unknown model config keys: {', '.join(unknown)}.{hint}")
        return cls(**values)


@dataclass
class SOMACache:
    """Exact per-loop inference cache: O(1) DeltaNet states + single-layer FoX KV-cache + Episodic buffer."""

    seq_pos: int
    total_loops: int
    sensory_delta: Optional[DeltaCache]
    sensory_ep: Optional[EpisodicCache]
    loop_caches: List[List[Optional[LayerCache]]]


@dataclass
class LoopTraceStep:
    loop_idx: int
    state_delta: float
    exit_prob: float


@dataclass
class SOMAOutput:
    logits: torch.Tensor                                       # (B, T, V)
    mem_state: SOMAState                                       # cross-window memory after last token
    lm_loss: Optional[torch.Tensor] = None                     # training objective
    final_lm_loss: Optional[torch.Tensor] = None               # CE at the last loop
    mid_lm_loss: Optional[torch.Tensor] = None                 # CE at mid depth (evaluation only)
    eq_loss: Optional[torch.Tensor] = None
    diff_loss: Optional[torch.Tensor] = None
    niche_loss: Optional[torch.Tensor] = None
    exit_ent_loss: Optional[torch.Tensor] = None
    fp_residual_per_sample: Optional[torch.Tensor] = None      # (B,)
    atp_cost_per_sample: Optional[torch.Tensor] = None         # (B,) normalized metabolic loop effort
    alive_weights: Optional[torch.Tensor] = None               # (B, K, T)
    synaptic_affinity: Optional[torch.Tensor] = None           # (B, K, degree)
    streams_out: Optional[torch.Tensor] = None                 # latent z for the replay pool
    cache: Optional[SOMACache] = None                          # exact incremental cache (when use_cache=True)
    loop_trace: List[LoopTraceStep] = field(default_factory=list)

    # Lazy host-side diagnostics: resolved in one GPU->CPU sync only when actually read
    _fp_residual: float = 0.0
    _eff_loops: float = 0.0
    _mi_xc: float = 0.0
    _surprise_lr: float = 0.0
    _slot_write: float = 0.0
    _metric_tensors: Optional[Tuple[torch.Tensor, ...]] = field(default=None, repr=False)

    def _resolve_metrics(self) -> None:
        if self._metric_tensors is not None:
            vals = torch.stack([t.detach().float() for t in self._metric_tensors]).tolist()
            self._fp_residual, self._eff_loops, self._mi_xc, self._surprise_lr, self._slot_write = vals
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
