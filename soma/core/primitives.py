"""Shared tensor primitives: RMSNorm, rotary positions, causal masks, causal short conv and GQA."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (unit_rms(x.float(), self.eps) * self.weight.float()).to(x.dtype)


def unit_rms(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Scale the last dimension to unit RMS (i.e. norm sqrt(dim)) without learnable parameters."""
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


def build_rope_cache(
    seq_len: int,
    head_dim: int,
    device: torch.device,
    dtype: torch.dtype,
    base: float = 50000.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(half, device=device, dtype=torch.float32) / max(half, 1)))
    freqs = torch.outer(torch.arange(seq_len, device=device, dtype=torch.float32), inv_freq)
    return freqs.cos().to(dtype)[None, None], freqs.sin().to(dtype)[None, None]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def document_starts(input_ids: torch.Tensor, bos_id: int = 1) -> torch.Tensor:
    """Boolean `(B, T)` mask of `<BOS>` positions in packed text, without CPU-GPU sync."""
    return input_ids == bos_id


def document_causal_mask(doc_starts: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    """Causal mask `(B, 1, T, T)` blocking attention across packed documents, without CPU-GPU sync."""
    if doc_starts is None:
        return None
    doc_ids = doc_starts.to(torch.int32).cumsum(dim=1)
    same_doc = doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)
    seq_len = doc_starts.shape[1]
    causal = torch.ones((seq_len, seq_len), device=doc_starts.device, dtype=torch.bool).tril()
    return (same_doc & causal).unsqueeze(1)


def causal_conv3(
    x: torch.Tensor,
    kernel: torch.Tensor,
    doc_starts: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Strictly causal 3-tap depthwise filter on `(B, T, D)` that resets cleanly at `<BOS>` boundaries."""
    starts = None if doc_starts is None else doc_starts.unsqueeze(-1)

    def shift(t: torch.Tensor) -> torch.Tensor:
        s = F.pad(t[:, :-1], (0, 0, 1, 0))
        return s if starts is None else s.masked_fill(starts, 0.0)

    back1 = shift(x)
    back2 = shift(back1)
    k0, k1, k2 = kernel.to(x.dtype)
    return k0 * x + k1 * back1 + k2 * back2


def split_heads(x: torch.Tensor, n_heads: int) -> torch.Tensor:
    """`(N, T, H * D)` -> `(N, H, T, D)`."""
    return x.reshape(x.shape[0], x.shape[1], n_heads, -1).transpose(1, 2)


def merge_heads(x: torch.Tensor) -> torch.Tensor:
    """`(N, H, T, D)` -> `(N, T, H * D)`."""
    return x.transpose(1, 2).flatten(2)


def causal_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Scaled dot-product attention; repeats grouped key/value heads to match the query heads."""
    repeat = q.shape[1] // k.shape[1]
    if repeat > 1:
        k = k.repeat_interleave(repeat, dim=1)
        v = v.repeat_interleave(repeat, dim=1)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=attn_mask is None)