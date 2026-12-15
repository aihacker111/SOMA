"""Model configuration and forward-pass result types."""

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
    prelude_mlp: int = 512
    coda_mlp: int = 512

    # Plastic working memory
    mem_heads: int = 8
    mem_slots: int = 12
    mem_slot_dim: int = 128
    mem_chunk_size: int = 32

    # Cortical core
    core_layers: int = 2
    core_mlp: int = 768
    rel_heads: int = 2
    niche_mlp: int = 128
    lens_rank: int = 20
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
    bptt_loops: int = 6
    async_fire_prob: float = 0.85
    knockout_prob: float = 0.20
    eq_noise_std: float = 0.08
    early_exit_tol: float = 0.0
    grad_checkpoint: bool = True

    # Hard parameter budget at `max_cells` (0 disables the check)
    param_cap: int = 5_000_000

    # Component switches, used by `main.py ablate`
    use_fast_weights: bool = True
    use_slots: bool = True
    use_relational: bool = True
    use_ctm: bool = True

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
    lm_loss: Optional[torch.Tensor] = None                           # training objective (Ouro multi-depth CE)
    final_lm_loss: Optional[torch.Tensor] = None                     # CE at the last loop
    mid_lm_loss: Optional[torch.Tensor] = None                       # CE at mid depth (evaluation only)
    eq_loss: Optional[torch.Tensor] = None
    diff_loss: Optional[torch.Tensor] = None
    exit_ent_loss: Optional[torch.Tensor] = None
    fp_residual: float = 0.0
    fp_residual_per_sample: Optional[torch.Tensor] = None            # (B,)
    eff_loops: float = 0.0
    mi_xc: float = 0.0
    surprise_lr: float = 0.0                                         # mean fast-weight write rate
    slot_write: float = 0.0                                          # mean slot write gate
    alive_weights: Optional[torch.Tensor] = None                     # (B, K, T)
    synaptic_affinity: Optional[torch.Tensor] = None                 # (B, K, degree)
    streams_out: Optional[Tuple[torch.Tensor, torch.Tensor]] = None  # (z, y) for the replay pool
    loop_trace: List[LoopTraceStep] = field(default_factory=list)
