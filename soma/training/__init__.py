"""Evolution, Endosymbiosis, Hybrid Muon+AdamW & Tokenizer-Free Pretraining Engines (SOMA v3.0)."""

from .endosymbiosis import AssimilationReport, compute_mother_fisher, run_endosymbiotic_assimilation
from .evolution import CellularEvolutionEngine, EvolutionEvent
from .muon import HybridMuonAdamW, build_hybrid_muon_optimizer, set_hybrid_muon_lr, sync_hybrid_muon_optimizer
from .pretrain_lang import LanguagePretrainer

__all__ = [
    "AssimilationReport",
    "CellularEvolutionEngine",
    "EvolutionEvent",
    "HybridMuonAdamW",
    "LanguagePretrainer",
    "build_hybrid_muon_optimizer",
    "compute_mother_fisher",
    "run_endosymbiotic_assimilation",
    "set_hybrid_muon_lr",
    "sync_hybrid_muon_optimizer",
]
