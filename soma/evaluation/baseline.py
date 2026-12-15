"""Plain transformer reference built from the same blocks as SOMA, for like-for-like comparisons."""

from __future__ import annotations

from typing import NamedTuple, Optional

import torch
import torch.nn as nn

from ..core.adapters import LanguageAdapter
from ..core.config import SOMAConfig
from ..core.cortex import ShellBlock
from ..core.losses import token_cross_entropy
from ..core.primitives import build_rope_cache, document_causal_mask, document_starts


class BaselineOutput(NamedTuple):
    logits: torch.Tensor
    final_lm_loss: Optional[torch.Tensor]


class TransformerBaseline(nn.Module):
    """Same tokenizer, width, attention and normalization as SOMA; no loops, memory or cells."""

    def __init__(self, cfg: SOMAConfig, n_layers: int, mlp_hidden: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.adapter = LanguageAdapter(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList(
            ShellBlock(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, mlp_hidden) for _ in range(n_layers)
        )

    @classmethod
    def matching(cls, cfg: SOMAConfig, target_params: int) -> "TransformerBaseline":
        """As deep as the budget allows at `mlp = core_mlp`, with the MLP width tuned to hit `target_params`."""
        d, kv = cfg.d_model, cfg.n_kv_heads * (cfg.d_model // cfg.n_heads)
        fixed = (cfg.vocab_size + 1) * d
        attention = 2 * d * d + 2 * d * kv + 4 * d + 2 * (d // cfg.n_heads)
        n_layers = max(1, round((target_params - fixed) / (attention + 3 * d * cfg.core_mlp)))
        mlp = round(((target_params - fixed) / n_layers - attention) / (3 * d))
        return cls(cfg, n_layers, max(8, mlp))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self, input_ids: torch.Tensor, target_ids: Optional[torch.Tensor] = None, use_doc_mask: bool = False
    ) -> BaselineOutput:
        mask = document_causal_mask(document_starts(input_ids)) if use_doc_mask else None
        x = self.adapter.encode(input_ids)
        cos, sin = build_rope_cache(
            x.shape[1], self.cfg.d_model // self.cfg.n_heads, x.device, x.dtype, base=self.cfg.rope_base
        )
        for layer in self.layers:
            x = layer(x, cos, sin, attn_mask=mask)
        logits = self.adapter.decode(x)
        loss = None
        if target_ids is not None:
            loss = token_cross_entropy(logits, target_ids).sum() / (target_ids != -100).sum().clamp(min=1)
        return BaselineOutput(logits, loss)
