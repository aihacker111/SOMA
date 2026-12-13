"""Evolution, Optimal Arch Search, 8-Planet Proof-Guided Ecosystem, Endosymbiosis & Muon (SOMA v3.1)."""

from .arch_search import (
    ArchCandidate,
    ArchEvalResult,
    build_first_principles_candidates,
    run_optimal_architecture_search,
)
from .ecosystem import (
    SOLAR_PLANETS,
    MonsterSlot,
    PlanetSpec,
    ProofGuidedEcosystem,
    crossover_cell_states,
)
from .endosymbiosis import AssimilationReport, compute_mother_fisher, run_endosymbiotic_assimilation
from .evolution import CellularEvolutionEngine, EvolutionEvent
from .muon import HybridMuonAdamW, build_hybrid_muon_optimizer, set_hybrid_muon_lr, sync_hybrid_muon_optimizer
from .pretrain_lang import LanguagePretrainer

__all__ = [
    "ArchCandidate",
    "ArchEvalResult",
    "AssimilationReport",
    "CellularEvolutionEngine",
    "EvolutionEvent",
    "HybridMuonAdamW",
    "LanguagePretrainer",
    "MonsterSlot",
    "PlanetSpec",
    "ProofGuidedEcosystem",
    "SOLAR_PLANETS",
    "build_first_principles_candidates",
    "build_hybrid_muon_optimizer",
    "compute_mother_fisher",
    "crossover_cell_states",
    "run_endosymbiotic_assimilation",
    "run_optimal_architecture_search",
    "set_hybrid_muon_lr",
    "sync_hybrid_muon_optimizer",
]
