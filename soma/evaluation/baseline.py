"""Plain transformer reference built from the same blocks as SOMA, for like-for-like comparisons."""

from __future__ import annotations

from typing import NamedTuple, Optional, Tuple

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
        self.head_dim = cfg.d_model // cfg.n_heads
        self.adapter = LanguageAdapter(cfg.vocab_size, cfg.d_model, thalamus_dim=cfg.thalamus_dim)
        self.layers = nn.ModuleList(
            ShellBlock(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, mlp_hidden) for _ in range(n_layers)
        )
        self._rope_cache: Optional[Tuple[int, torch.device, torch.dtype, torch.Tensor, torch.Tensor]] = None

    @classmethod
    def matching(cls, cfg: SOMAConfig, target_params: int) -> "TransformerBaseline":
        """As deep as the budget allows at `mlp = core_mlp`, with the MLP width tuned to hit `target_params`."""
        d, kv = cfg.d_model, cfg.n_kv_heads * (cfg.d_model // cfg.n_heads)
        use_thalamus = 0 < cfg.thalamus_dim < d
        emb = cfg.thalamus_dim if use_thalamus else d
        fixed = (cfg.vocab_size + 1) * emb + (2 * emb * d if use_thalamus else 0)
        attention = 2 * d * d + 2 * d * kv + 4 * d + 2 * (d // cfg.n_heads)
        ref_mlp = min(cfg.core_mlp, max(d, int(1.5 * d)))
        n_layers = max(1, round((target_params - fixed) / (attention + 3 * d * ref_mlp)))
        mlp = round(((target_params - fixed) / n_layers - attention) / (3 * d))
        return cls(cfg, n_layers, max(8, mlp))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _get_rope(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        cache = self._rope_cache
        if cache is None or cache[0] < seq_len or cache[1] != device or cache[2] != dtype:
            size = max(seq_len, self.cfg.max_seq_len)
            cos, sin = build_rope_cache(size, self.head_dim, device, dtype, base=self.cfg.rope_base)
            self._rope_cache = (size, device, dtype, cos, sin)
            return cos[:, :, :seq_len], sin[:, :, :seq_len]
        return cache[3][:, :, :seq_len], cache[4][:, :, :seq_len]

    def forward(
        self, input_ids: torch.Tensor, target_ids: Optional[torch.Tensor] = None, use_doc_mask: bool = False
    ) -> BaselineOutput:
        mask = document_causal_mask(document_starts(input_ids)) if use_doc_mask else None
        x = self.adapter.encode(input_ids)
        cos, sin = self._get_rope(x.shape[1], x.device, x.dtype)
        for layer in self.layers:
            x = layer(x, cos, sin, attn_mask=mask)
        logits = self.adapter.decode(x)
        loss = None
        if target_ids is not None:
            loss = token_cross_entropy(logits, target_ids).sum() / (target_ids != -100).sum().clamp(min=1)
        return BaselineOutput(logits, loss)