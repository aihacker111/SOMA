"""Evolution, Hybrid Muon+AdamW & Tokenizer-Free Pretraining Engines (SOMA v2.0)."""

from .evolution import CellularEvolutionEngine, EvolutionEvent
from .muon import HybridMuonAdamW, build_hybrid_muon_optimizer, set_hybrid_muon_lr
from .pretrain_lang import LanguagePretrainer

__all__ = [
    "CellularEvolutionEngine",
    "EvolutionEvent",
    "HybridMuonAdamW",
    "LanguagePretrainer",
    "build_hybrid_muon_optimizer",
    "set_hybrid_muon_lr",
]
