"""Core neural architecture for SOMA v2.0 (Tokenizer-Free Living Organism <= 5M params)."""

from .bpe_tokenizer import EvoBPETokenizer, load_any_tokenizer
from .byte_codec import BYTE_OFFSET, BYTE_SPECIAL_TOKENS, BYTE_VOCAB_SIZE, RawByteCodec
from .cell import CellOutput, LoopedCell, LoopedTransformerBlock, LoopStepTrace, RMSNorm
from .checkpoint import (
    build_checkpoint_payload,
    build_organism_config,
    load_checkpoint_dict,
    load_organism_checkpoint,
    save_organism_checkpoint,
)
from .deltanet import gated_deltanet_chunkwise, gated_deltanet_step_exact
from .device import RuntimeDevice, autocast_context, resolve_device, set_seed
from .emergent_bus import EmergentLanguageBus
from .empowerment import VariationalEmpowermentOrgan
from .engram import EngramConditionalMemory
from .fsq_bus import FSQCommunicationBus
from .hnet_sensory import ChunkingPack, HNetByteRouter
from .organism import EvoOrganism, OrganismForwardOutput, TextPretrainOutput
from .surgeon import (
    SURGERY_ACTIONS,
    MetaSurgeonPolicy,
    SurgeryRecord,
    apply_merge_cells_surgery,
    apply_redo_neuron_surgery,
    apply_rewire_loops_surgery,
    build_brain_telemetry,
    measure_dormant_swiglu_ratio,
    restore_organism_snapshot,
    should_trigger_organic_mitosis,
    snapshot_organism_cells,
)
from .tokenizer import SymbolTokenizer

__all__ = [
    "BYTE_OFFSET",
    "BYTE_SPECIAL_TOKENS",
    "BYTE_VOCAB_SIZE",
    "CellOutput",
    "ChunkingPack",
    "EmergentLanguageBus",
    "EngramConditionalMemory",
    "EvoBPETokenizer",
    "EvoOrganism",
    "FSQCommunicationBus",
    "HNetByteRouter",
    "LoopStepTrace",
    "LoopedCell",
    "LoopedTransformerBlock",
    "MetaSurgeonPolicy",
    "OrganismForwardOutput",
    "RMSNorm",
    "RawByteCodec",
    "RuntimeDevice",
    "SURGERY_ACTIONS",
    "SurgeryRecord",
    "SymbolTokenizer",
    "TextPretrainOutput",
    "VariationalEmpowermentOrgan",
    "autocast_context",
    "build_checkpoint_payload",
    "build_organism_config",
    "gated_deltanet_chunkwise",
    "gated_deltanet_step_exact",
    "load_any_tokenizer",
    "load_checkpoint_dict",
    "load_organism_checkpoint",
    "resolve_device",
    "save_organism_checkpoint",
    "set_seed",
    "should_trigger_organic_mitosis",
]
