"""Modality adapters: the only part of SOMA that knows what kind of signal it is reading.

The memory and the cortex work on continuous streams `(B, T, D)`. To add vision or voice, implement
`BaseModalityAdapter` and pass it to `SOMAOrganism`; nothing inside the core has to change.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn as nn
import torch.nn.functional as F

from .primitives import RMSNorm


class BaseModalityAdapter(nn.Module, ABC):
    @abstractmethod
    def encode(self, raw_input: torch.Tensor) -> torch.Tensor:
        """Project raw input into the shared stream `(B, T, D)`."""

    @abstractmethod
    def decode(self, hidden: torch.Tensor) -> torch.Tensor:
        """Project cortical output `(B, T, D)` into predictions for this modality."""


class LanguageAdapter(BaseModalityAdapter):
    """Weight-tied token embedding with `emb_dim == d_model`, so there is no softmax bottleneck."""

    def __init__(self, vocab_size: int = 3072, d_model: int = 256, pad_id: int = 0) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.04)
        with torch.no_grad():
            self.tok_emb.weight[pad_id].zero_()
        self.final_norm = RMSNorm(d_model)

    def encode(self, raw_input: torch.Tensor) -> torch.Tensor:
        return self.tok_emb(raw_input)

    def decode(self, hidden: torch.Tensor) -> torch.Tensor:
        h = self.final_norm(hidden)
        return F.linear(h, self.tok_emb.weight.to(h.dtype))
