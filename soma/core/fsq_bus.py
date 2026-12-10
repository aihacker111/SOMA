"""FSQ Discrete Communication Bus emitting sequence of discrete tokens for Cross-Attention & Translation."""

from __future__ import annotations

from typing import List, Sequence, Tuple

import torch
import torch.nn as nn


class FSQCommunicationBus(nn.Module):
    """
    Finite Scalar Quantization (FSQ) discrete channel between cells.
    Emits BOTH:
      - msg_tokens: (B, msg_len, d_model) sequence for Gated Cross-Attention in receiving cells
      - symbol_ids: (B, msg_len) integer IDs in [0, vocab_size-1] for Emergent-to-English Translation
    """

    def __init__(self, d_model: int = 128, levels: Sequence[int] = (4, 4, 4), msg_len: int = 4) -> None:
        super().__init__()
        self.levels = list(levels)
        self.fsq_dim = len(self.levels)
        self.msg_len = msg_len
        self.vocab_size = 1
        for lv in self.levels:
            self.vocab_size *= lv

        levels_tensor = torch.tensor(self.levels, dtype=torch.float32)
        self.register_buffer("_levels", levels_tensor, persistent=False)
        basis = []
        acc = 1
        for lv in self.levels:
            basis.append(acc)
            acc *= lv
        self.register_buffer("_basis", torch.tensor(basis, dtype=torch.long), persistent=False)

        # Project normalized cell summary -> msg_len discrete FSQ coordinates with diverse slot init
        self.in_norm = nn.LayerNorm(d_model)
        self.to_bus = nn.Linear(d_model, self.msg_len * self.fsq_dim, bias=True)
        nn.init.normal_(self.to_bus.weight, mean=0.0, std=0.25)
        nn.init.uniform_(self.to_bus.bias, -0.5, 0.5)
        self.token_from_fsq = nn.Linear(self.fsq_dim, d_model, bias=False)
        self.msg_pos_emb = nn.Parameter(torch.randn(1, self.msg_len, d_model) * 0.02)
        self.norm = nn.LayerNorm(d_model)

    def _quantize(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        half_width = (self._levels - 1.0) / 2.0
        bounded = torch.tanh(z) * half_width
        quantized = bounded + (torch.round(bounded) - bounded).detach()

        shifted = torch.round(quantized + half_width).long()
        max_vals = (self._levels.long() - 1).view(1, 1, -1)
        shifted = torch.minimum(torch.clamp(shifted, min=0), max_vals)
        symbol_ids = (shifted * self._basis).sum(dim=-1)  # (B, msg_len)
        return quantized / torch.clamp(half_width, min=1.0), symbol_ids

    def forward(self, cell_summary: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            cell_summary: Pooled thought vector (B, d_model).
        Returns:
            msg_tokens: (B, msg_len, d_model) token sequence for receiving cell Cross-Attention.
            symbol_ids: (B, msg_len) discrete emergent language token IDs.
        """
        bsz = cell_summary.shape[0]
        raw = self.to_bus(self.in_norm(cell_summary)).view(bsz, self.msg_len, self.fsq_dim)
        q_norm, symbol_ids = self._quantize(raw)
        msg_tokens = self.norm(self.token_from_fsq(q_norm) + self.msg_pos_emb)
        return msg_tokens, symbol_ids

    @staticmethod
    def format_symbols(symbol_ids: torch.Tensor) -> List[List[int]]:
        return symbol_ids.detach().cpu().tolist()
