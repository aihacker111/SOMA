"""Modality adapters: the only part of SOMA that knows what kind of signal it is reading.

The memory and the cortex work on continuous streams `(B, T, D)`. To add vision or voice, implement
`BaseModalityAdapter` and pass it to `SOMAOrganism`; nothing inside the core has to change.

In Columnar SOMA v8.2 (`d_model=512`, `thalamus_dim=256`), `LanguageAdapter` acts as the biological
Thalamus: compact sensory embedding radiated upward across all cortical columns (`thalamus_up`),
converged back from the cortex (`thalamus_down`), and optionally calibrated by a learned per-token
inverse-temperature head (`temp_head`, 257 params) so logit sharpness is learned end-to-end.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Optional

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
    """Weight-tied token embedding with Thalamus projection and optional learned per-token temperature."""

    def __init__(
        self,
        vocab_size: int = 3072,
        d_model: int = 512,
        pad_id: int = 0,
        thalamus_dim: int = 0,
        use_temp_head: bool = False,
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

        if use_temp_head:
            # Zero-init => beta_t = exp(1.2 * tanh(0)) = 1.0000 exact identity at birth!
            self.temp_head: Optional[nn.Linear] = nn.Linear(self.emb_dim, 1)
            nn.init.zeros_(self.temp_head.weight)
            nn.init.zeros_(self.temp_head.bias)
        else:
            self.temp_head = None

    def encode(self, raw_input: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(raw_input)
        return x if self.thalamus_up is None else self.thalamus_up(x)

    def decode(self, hidden: torch.Tensor) -> torch.Tensor:
        h_raw = hidden if self.thalamus_down is None else self.thalamus_down(hidden)
        h = self.final_norm(h_raw)
        logits = F.linear(h, self.tok_emb.weight.to(h.dtype))
        if self.temp_head is not None:
            # Learned bounded inverse temperature beta_t in [exp(-1.2), exp(+1.2)] ~= [0.30, 3.32]
            beta = torch.exp(1.2 * torch.tanh(self.temp_head(h_raw).float())).to(logits.dtype)
            logits = logits * beta
        return logits