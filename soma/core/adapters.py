"""Modality adapters: the only part of SOMA that knows what kind of signal it is reading.

The memory and the cortex work on continuous streams `(B, T, D)`. To add vision or voice, implement
`BaseModalityAdapter` and pass it to `SOMAOrganism`; nothing inside the core has to change.

In Columnar SOMA v6 (`d_model=512`, `thalamus_dim=192..224`), `LanguageAdapter` acts as the biological
Thalamus: compact sensory embedding radiated upward across all cortical columns (`thalamus_up`) and
converged back from the cortex (`thalamus_down`) before weight-tied readout.
"""

from __future__ import annotations

import math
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
    """Weight-tied token embedding with optional Thalamus projection (`thalamus_dim -> d_model -> thalamus_dim`)."""

    def __init__(
        self, vocab_size: int = 3072, d_model: int = 512, pad_id: int = 0, thalamus_dim: int = 0
    ) -> None:
        super().__init__()
        self.d_model = d_model
        use_thalamus = 0 < thalamus_dim < d_model
        self.emb_dim = thalamus_dim if use_thalamus else d_model

        self.tok_emb = nn.Embedding(vocab_size, self.emb_dim, padding_idx=pad_id)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.04)
        with torch.no_grad():
            self.tok_emb.weight[pad_id].zero_()

        if use_thalamus:
            self.thalamus_up = nn.Linear(self.emb_dim, d_model, bias=False)
            self.thalamus_down = nn.Linear(d_model, self.emb_dim, bias=False)
            nn.init.normal_(self.thalamus_up.weight, std=1.0 / math.sqrt(self.emb_dim))
            nn.init.normal_(self.thalamus_down.weight, std=1.0 / math.sqrt(d_model))
        else:
            self.thalamus_up = self.thalamus_down = None

        self.final_norm = RMSNorm(self.emb_dim)

    def encode(self, raw_input: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(raw_input) * math.sqrt(self.emb_dim)
        return x if self.thalamus_up is None else self.thalamus_up(x)

    def decode(self, hidden: torch.Tensor) -> torch.Tensor:
        h = hidden if self.thalamus_down is None else self.thalamus_down(hidden)
        h = self.final_norm(h)
        return F.linear(h, self.tok_emb.weight.to(h.dtype))
