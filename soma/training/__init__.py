"""Evolution, Optimal Arch Search, 8-Planet Proof-Guided Ecosystem, Endosymbiosis & Muon (SOMA v3.1)."""

from .arch_search import (
    ArchCandidate,
    ArchEvalResult,
    build_first_principles_candidates,
    run_optimal_architecture_search,
)
from .baldwin_e3 import (
    PlasticityGenome,
    run_be3_lifetime_adaptation,
    run_be3_tissue_adaptation,
)
from .ecosystem import (
    LANGUAGE_SOLAR_PLANETS,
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
    "LANGUAGE_SOLAR_PLANETS",
    "LanguagePretrainer",
    "MonsterSlot",
    "PlanetSpec",
    "PlasticityGenome",
    "ProofGuidedEcosystem",
    "SOLAR_PLANETS",
    "build_first_principles_candidates",
    "build_hybrid_muon_optimizer",
    "compute_mother_fisher",
    "crossover_cell_states",
    "run_be3_lifetime_adaptation",
    "run_be3_tissue_adaptation",
    "run_endosymbiotic_assimilation",
    "run_optimal_architecture_search",
    "set_hybrid_muon_lr",
    "sync_hybrid_muon_optimizer",
]
