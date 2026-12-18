"""Engram Conditional Memory (DeepSeek-AI, arXiv:2601.07372v2, Jul 2026).

Decouples static local N-gram pattern lookup (O(1) multi-head hashed 2-gram & 3-gram embeddings) from dynamic
recurrent computation in the cortex:
  1. Multi-head deterministic prime hashing over causal (t_i, t_{i-1}) and (t_i, t_{i-1}, t_{i-2}) token tuples,
     strictly isolated across `<BOS>` packed document boundaries and padding tokens.
  2. Context-aware RMSNorm dot-product gating:
         alpha_t = sigmoid(<RMSNorm(h_t), RMSNorm(W_K e_t)> / sqrt(D) + b_gate)
         v_tilde = alpha_t * (W_V e_t)
  3. Lightweight causal 3-tap depthwise Conv + SiLU residual with exact O(1) incremental decoding cache.
  4. Training-time branch dropout so the recurrent cortex still learns full compositional reasoning.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .primitives import RMSNorm, causal_conv3

# Distinct large odd multipliers per hash head (good bit dispersion across vocab_size up to 64k)
_HASH_PRIMES: Tuple[Tuple[int, int, int], ...] = (
    (1_000_003, 1_000_033, 1_000_037),
    (1_000_039, 1_000_081, 1_000_099),
    (1_000_117, 1_000_121, 1_000_133),
    (1_000_151, 1_000_159, 1_000_171),
    (1_000_183, 1_000_187, 1_000_193),
    (1_000_199, 1_000_211, 1_000_213),
    (1_000_231, 1_000_249, 1_000_253),
    (1_000_273, 1_000_289, 1_000_291),
)


@dataclass
class EngramCache:
    """Exact O(1) incremental decode cache for Engram: previous 2 token IDs and 2-token conv state."""

    prev_ids: torch.Tensor       # (B, 2) long: [id_{t-2}, id_{t-1}], 0 = unavailable / doc start
    conv_state: torch.Tensor     # (B, 2, D)


class EngramConditionalMemory(nn.Module):
    """O(1) multi-head hashed 2/3-gram conditional memory with context-aware RMSNorm gating."""

    def __init__(
        self,
        d_model: int = 512,
        table_size: int = 3571,
        n_heads: int = 4,
        head_dim: int = 32,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        if n_heads < 2 or n_heads > len(_HASH_PRIMES):
            raise ValueError(f"engram_heads must be in [2, {len(_HASH_PRIMES)}], got {n_heads}.")
        self.d_model = d_model
        self.table_size = int(table_size)
        self.n_heads = int(n_heads)
        self.head_dim = int(head_dim)
        self.engram_dim = self.n_heads * self.head_dim
        self.n_bigram_heads = self.n_heads // 2
        self.dropout = float(dropout)
        self.scale = 1.0 / math.sqrt(d_model)

        # Single contiguous table (H * M, head_dim) for one fused GPU gather per forward pass
        self.table = nn.Embedding(self.n_heads * self.table_size, self.head_dim)
        nn.init.normal_(self.table.weight, mean=0.0, std=0.02)

        self.w_k = nn.Linear(self.engram_dim, d_model, bias=False)
        self.w_v = nn.Linear(self.engram_dim, d_model, bias=False)
        nn.init.normal_(self.w_k.weight, std=1.0 / math.sqrt(self.engram_dim))
        nn.init.normal_(self.w_v.weight, std=1.0 / math.sqrt(self.engram_dim))

        self.h_norm = RMSNorm(d_model)
        self.k_norm = RMSNorm(d_model)
        self.v_norm = RMSNorm(d_model)
        self.gate_bias = nn.Parameter(torch.full((1,), -0.5))

        # Causal depthwise 3-tap filter initialized near identity [1, 0, 0]
        self.conv_kernel = nn.Parameter(torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32))
        self.out_gate = nn.Parameter(torch.full((d_model,), 0.25))

        # Register head prime multipliers and table offsets as non-persistent buffers
        p0 = torch.tensor([_HASH_PRIMES[i][0] for i in range(self.n_heads)], dtype=torch.long)
        p1 = torch.tensor([_HASH_PRIMES[i][1] for i in range(self.n_heads)], dtype=torch.long)
        p2 = torch.tensor([_HASH_PRIMES[i][2] for i in range(self.n_heads)], dtype=torch.long)
        offsets = torch.arange(self.n_heads, dtype=torch.long) * self.table_size
        self.register_buffer("_p0", p0, persistent=False)
        self.register_buffer("_p1", p1, persistent=False)
        self.register_buffer("_p2", p2, persistent=False)
        self.register_buffer("_offsets", offsets, persistent=False)

    def _ngram_lookup(
        self,
        input_ids: torch.Tensor,
        tok_valid: Optional[torch.Tensor],
        doc_starts: Optional[torch.Tensor],
        prev_ids: Optional[torch.Tensor],
        need_next_ids: bool,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Compute strictly causal 2-gram & 3-gram embeddings `(B, T, engram_dim)` and optional `next_prev_ids`."""
        bsz, seq_len = input_ids.shape
        device = input_ids.device
        valid = torch.ones((bsz, seq_len), device=device, dtype=torch.bool) if tok_valid is None else (tok_valid > 0.5)
        ids = torch.where(valid, input_ids.to(torch.long), torch.zeros_like(input_ids, dtype=torch.long))
        prev = torch.zeros((bsz, 2), device=device, dtype=torch.long) if prev_ids is None else prev_ids.to(device=device, dtype=torch.long)

        if seq_len == 1 and doc_starts is None:
            t0 = ids                                     # (B, 1)
            t1 = prev[:, 1:2]                            # (B, 1)
            t2 = prev[:, 0:1]                            # (B, 1)
            next_prev: Optional[torch.Tensor] = None
            if need_next_ids:
                cand = torch.cat([prev[:, 1:2], t0], dim=1)
                next_prev = torch.where(valid[:, :1], cand, prev)
        else:
            full = torch.cat([prev, ids], dim=1)         # (B, T + 2)
            t0 = ids                                     # (B, T)
            t1 = full[:, 1 : seq_len + 1]                # (B, T)
            t2 = full[:, 0:seq_len]                      # (B, T)
            if doc_starts is not None:
                s0 = doc_starts
                s1 = F.pad(doc_starts[:, :-1], (1, 0), value=False)
                t1 = t1.masked_fill(s0, 0)
                t2 = t2.masked_fill(s0 | s1, 0)
            next_prev = None
            if need_next_ids:
                if tok_valid is None:
                    next_prev = full[:, -2:].clone()
                else:
                    next_prev = prev.clone()
                    for t in range(seq_len):
                        vt = valid[:, t : t + 1]
                        cand = torch.cat([next_prev[:, 1:2], ids[:, t : t + 1]], dim=1)
                        next_prev = torch.where(vt, cand, next_prev)

        # Head-wise multiplicative XOR hash into [0, table_size)
        # First `n_bigram_heads` hash (t0, t1); remaining heads hash (t0, t1, t2)
        h_bi = (t0.unsqueeze(-1) * self._p0[: self.n_bigram_heads]) ^ (t1.unsqueeze(-1) * self._p1[: self.n_bigram_heads])
        h_tri = (
            (t0.unsqueeze(-1) * self._p0[self.n_bigram_heads :])
            ^ (t1.unsqueeze(-1) * self._p1[self.n_bigram_heads :])
            ^ (t2.unsqueeze(-1) * self._p2[self.n_bigram_heads :])
        )
        hashes = torch.cat([h_bi, h_tri], dim=-1) % self.table_size  # (B, T, H)
        indices = hashes + self._offsets                              # (B, T, H)

        emb = self.table(indices)                                     # (B, T, H, head_dim)
        # Mask out positions where the causal prefix n-gram does not yet exist (or token is pad)
        bi_ok = valid & (t1 > 0)
        tri_ok = bi_ok & (t2 > 0)
        head_ok = torch.cat(
            [
                bi_ok.unsqueeze(-1).expand(-1, -1, self.n_bigram_heads),
                tri_ok.unsqueeze(-1).expand(-1, -1, self.n_heads - self.n_bigram_heads),
            ],
            dim=-1,
        )
        emb = emb * head_ok.unsqueeze(-1).to(emb.dtype)
        return emb.flatten(-2), next_prev

    def forward(
        self,
        h: torch.Tensor,
        input_ids: torch.Tensor,
        tok_valid: Optional[torch.Tensor] = None,
        doc_starts: Optional[torch.Tensor] = None,
        cache: Optional[EngramCache] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[EngramCache], torch.Tensor]:
        """Inject context-gated static N-gram memory into `h: (B, T, D)`.

        Returns `(h_out, next_cache or None, mean_gate_alpha)`.
        """
        need_cache = use_cache or (cache is not None)
        prev_ids = None if cache is None else cache.prev_ids
        conv_state = None if cache is None else cache.conv_state

        e_raw, next_prev = self._ngram_lookup(input_ids, tok_valid, doc_starts, prev_ids, need_cache)
        e_t = e_raw.to(h.dtype)

        k_t = self.w_k(e_t)
        v_t = self.w_v(e_t)
        # Context-aware RMSNorm dot-product gate (DeepSeek Engram Eq. 4)
        score = (self.h_norm(h).float() * self.k_norm(k_t).float()).sum(dim=-1, keepdim=True) * self.scale
        alpha = torch.sigmoid(score + self.gate_bias.float()).to(h.dtype)
        if tok_valid is not None:
            alpha = alpha * tok_valid.to(h.dtype).unsqueeze(-1)

        v_gated = alpha * v_t
        if self.training and self.dropout > 0.0:
            # Per-token branch dropout so the recurrent cortex never becomes over-reliant on static lookup
            keep = (torch.rand(alpha.shape, device=h.device) >= self.dropout).to(h.dtype) / (1.0 - self.dropout)
            v_gated = v_gated * keep

        conv_in = self.v_norm(v_gated)
        conv_out, next_conv = causal_conv3(
            conv_in, self.conv_kernel, doc_starts=doc_starts, conv_state=conv_state,
            tok_valid=tok_valid, need_state=need_cache,
        )
        y_t = F.silu(conv_out) + v_gated
        if tok_valid is not None:
            y_t = y_t * tok_valid.to(h.dtype).unsqueeze(-1)
        h_out = h + torch.tanh(self.out_gate).to(h.dtype) * y_t

        next_cache = EngramCache(next_prev, next_conv) if (need_cache and next_prev is not None and next_conv is not None) else None
        if tok_valid is not None:
            mean_alpha = (alpha.detach().float().squeeze(-1) * tok_valid.float()).sum() / tok_valid.float().sum().clamp(min=1.0)
        else:
            mean_alpha = alpha.detach().float().mean()
        return h_out, next_cache, mean_alpha
