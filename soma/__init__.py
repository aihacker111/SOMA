"""SOMA v5: a multicellular, looped language model under 5M parameters that keeps learning while it runs."""

from .core import SOMAConfig, SOMAOrganism, SOMAOutput, SOMAState, load_checkpoint, save_checkpoint

__version__ = "5.0.0"

__all__ = ["SOMAConfig", "SOMAOrganism", "SOMAOutput", "SOMAState", "load_checkpoint", "save_checkpoint"]
