"""Training stages (SOMA v8): Stage 1 pretrain, Stage 2 attractor+GNG evolve, Stage 3 SGES/GRPO evolve-rl & align-rl."""

from .align import run_align_rl
from .evolve import run_evolution
from .evolve_rl import run_evolve_rl
from .pretrain import run_pretrain
from .sges import GuidedES, SelfGuidedES, select_evo_parameters

__all__ = [
    "GuidedES",
    "SelfGuidedES",
    "run_align_rl",
    "run_evolution",
    "run_evolve_rl",
    "run_pretrain",
    "select_evo_parameters",
]
