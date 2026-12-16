"""Model configuration and forward-pass result types (SOMA v5.2: Hybrid Loop-DAM + Selective Attention)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, List, Optional, Tuple

import torch

from .memory import SOMAState

_V45_KEYS = {"emb_dim", "engram_head_dim", "use_engram"}


@dataclass
class SOMAConfig:
    # Adapter & shell
    vocab_size: int = 3072
    d_model: int = 256
    n_heads: int = 8
    n_kv_heads: int = 2
    prelude_mlp: int = 256
    coda_mlp: int = 256

    # Plastic working memory + Episodic Epanechnikov LSR2 memory
    mem_heads: int = 8
    mem_slots: int = 12
    mem_slot_dim: int = 128
    mem_chunk_size: int = 64
    mem_min_halflife: float = 8.0
    mem_max_halflife: float = 512.0
    ep_capacity: int = 64

    # Cortical core (looped)
    core_layers: int = 3
    core_mlp: int = 960              # used when ffn_type == "swiglu"
    core_memories: int = 2816        # prototypes M per core layer when ffn_type == "hybrid_dam"
    ffn_type: str = "hybrid_dam"     # "hybrid_dam" | "swiglu"
    dam_mode: str = "hybrid"         # "hybrid" (LSE + Epanechnikov LSR2) | "lse" | "lsr"
    rel_heads: int = 2
    niche_mlp: int = 128             # legacy reference; daughter niche uses `niche_memories`
    niche_memories: int = 384        # 384 x 256 == 98,304 params (exact same budget as 128 SwiGLU, 3x slots)
    lens_rank: int = 16
    morph_dim: int = 32
    ctm_history: int = 6
    ctm_sync_pairs: int = 256
    max_cells: int = 4
    init_cells: int = 1
    max_degree: int = 3

    # Recurrence
    max_seq_len: int = 512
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

    # Auxiliary loop loss weights (0.0 = clean final-loop supervision like LoopViT / Huginn)
    ouro_weight: float = 0.0
    eq_loss_weight: float = 0.0
    exit_ent_weight: float = 0.0

    # Hard parameter budget at `max_cells` (0 disables the check)
    param_cap: int = 5_000_000

    # Component switches, used by `main.py ablate`
    use_selective_attn: bool = True
    use_fast_weights: bool = True
    use_mem_conv: bool = True
    use_episodic: bool = True
    use_slots: bool = False
    use_relational: bool = False
    use_ctm: bool = False
    use_step_emb: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: Dict[str, Any]) -> "SOMAConfig":
        """Build a config, rejecting unknown keys instead of silently building a different model."""
        unknown = sorted(set(values) - {f.name for f in fields(cls)})
        if unknown:
            hint = " This looks like a v4.5 config; use configs/soma_v5_5m.yaml." if _V45_KEYS & set(unknown) else ""
            raise ValueError(f"Unknown model config keys: {', '.join(unknown)}.{hint}")
        return cls(**values)


@dataclass
class LoopTraceStep:
    loop_idx: int
    state_delta: float
    exit_prob: float


@dataclass
class SOMAOutput:
    logits: torch.Tensor                                             # (B, T, V)
    mem_state: SOMAState                                             # memory after the last token
    lm_loss: Optional[torch.Tensor] = None                           # training objective
    final_lm_loss: Optional[torch.Tensor] = None                     # CE at the last loop
    mid_lm_loss: Optional[torch.Tensor] = None                       # CE at mid depth (evaluation only)
    eq_loss: Optional[torch.Tensor] = None
    diff_loss: Optional[torch.Tensor] = None
    exit_ent_loss: Optional[torch.Tensor] = None
    fp_residual_per_sample: Optional[torch.Tensor] = None            # (B,)
    alive_weights: Optional[torch.Tensor] = None                     # (B, K, T)
    synaptic_affinity: Optional[torch.Tensor] = None                 # (B, K, degree)
    streams_out: Optional[Tuple[torch.Tensor, torch.Tensor]] = None  # (z, y) for the replay pool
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