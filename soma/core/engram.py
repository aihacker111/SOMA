"""Engram Conditional Memory (RAM Tier — O(1) Hashed N-gram Lookup with Context-Aware Gating).

Inspired by conditional memory architectures (CPU = Looped Transformer, RAM = Engram, ROM = Mini-RAG):
  - Looks up 2-gram and 3-gram local token patterns in O(1) time with virtually zero FLOPs.
  - Uses a context-aware dot-product gate so hash collisions are suppressed while familiar patterns fire strongly.
  - Keeps total memory footprint tiny (~148K params) so the full 10-cell organism stays strictly <= 5M params.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .cell import RMSNorm


class EngramConditionalMemory(nn.Module):
    """Fast O(1) 2-gram + 3-gram hashed conditional memory table (RAM tier)."""

    def __init__(
        self,
        d_model: int = 128,
        num_buckets: int = 2048,
        engram_dim: int = 32,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_buckets = num_buckets
        self.engram_dim = engram_dim

        # Two O(1) hashed lookup tables: 2-gram table + 3-gram table (~131K params total, sparse lookup)
        self.table_2gram = nn.Embedding(num_buckets, engram_dim)
        self.table_3gram = nn.Embedding(num_buckets, engram_dim)
        nn.init.normal_(self.table_2gram.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.table_3gram.weight, mean=0.0, std=0.02)

        # Context-aware gating projections (~16.8K params)
        concat_dim = 2 * engram_dim
        self.key_proj = nn.Linear(concat_dim, d_model, bias=False)
        self.val_proj = nn.Linear(concat_dim, d_model, bias=False)
        self.norm_h = RMSNorm(d_model)
        self.norm_k = RMSNorm(d_model)
        self.out_scale = nn.Parameter(torch.full((d_model,), 0.2))

    def _compute_ngram_hashes(self, token_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Deterministic fast polynomial rolling hashes for 2-grams and 3-grams."""
        # Shift right with 0 padding to obtain t-1 and t-2 token IDs
        t0 = token_ids.long()
        t1 = torch.zeros_like(t0)
        t2 = torch.zeros_like(t0)
        if t0.shape[1] > 1:
            t1[:, 1:] = t0[:, :-1]
        if t0.shape[1] > 2:
            t2[:, 2:] = t0[:, :-2]

        # Prime multipliers for clean uniform bucket distribution
        h2 = ((t1 * 131) ^ (t0 * 31) ^ 17) % self.num_buckets
        h3 = ((t2 * 997) ^ (t1 * 131) ^ (t0 * 31) ^ 53) % self.num_buckets
        return h2.abs(), h3.abs()

    def forward(self, token_ids: torch.Tensor, hidden_context: torch.Tensor) -> torch.Tensor:
        """
        Args:
            token_ids: (B, L) discrete input token IDs.
            hidden_context: (B, L, d_model) token embeddings / contextual states.
        Returns:
            Gated conditional memory residual of shape (B, L, d_model).
        """
        h2, h3 = self._compute_ngram_hashes(token_ids)
        e2 = self.table_2gram(h2)  # (B, L, engram_dim)
        e3 = self.table_3gram(h3)  # (B, L, engram_dim)
        raw_mem = torch.cat([e2, e3], dim=-1)  # (B, L, 2*engram_dim)

        k = self.norm_k(self.key_proj(raw_mem))
        h = self.norm_h(hidden_context)
        v = self.val_proj(raw_mem)

        # Context-aware scalar gate per token position suppresses unrelated hash collisions
        gate_logit = (h * k).sum(dim=-1, keepdim=True) / (self.d_model ** 0.5)
        alpha = torch.sigmoid(gate_logit)  # (B, L, 1)
        return self.out_scale.view(1, 1, -1) * (alpha * v)
