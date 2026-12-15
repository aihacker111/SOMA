"""Cortical computation blocks: shell transformer block, recurrent mother layer and CTM synchronization."""

from __future__ import annotations

import math
from typing import NamedTuple, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .primitives import RMSNorm, apply_rope, causal_attention, merge_heads, split_heads, unit_rms


class DaughterWeights(NamedTuple):
    """Private weights of daughter cells `1..K-1` for one layer. The leading dimension is the daughter."""

    q_lens: Tuple[torch.Tensor, torch.Tensor]
    v_lens: Tuple[torch.Tensor, torch.Tensor]
    lens_gain: torch.Tensor
    niche: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
    niche_gain: torch.Tensor


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(d_model, hidden, bias=False)
        self.w3 = nn.Linear(d_model, hidden, bias=False)
        self.w2 = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class ShellBlock(nn.Module):
    """Sandwich-norm transformer block with QK-norm grouped-query attention (prelude and coda)."""

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, mlp_hidden: int) -> None:
        super().__init__()
        if d_model % n_heads or n_heads % n_kv_heads:
            raise ValueError("d_model must be divisible by n_heads, and n_heads by n_kv_heads")
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        head_dim = d_model // n_heads
        kv_dim = n_kv_heads * head_dim
        self.split_sizes = [d_model, kv_dim, kv_dim]

        self.attn_pre_norm = RMSNorm(d_model)
        self.q_norm = RMSNorm(head_dim)
        self.k_norm = RMSNorm(head_dim)
        self.qkv_proj = nn.Linear(d_model, sum(self.split_sizes), bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_post_norm = RMSNorm(d_model)
        self.ffn_pre_norm = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, mlp_hidden)
        self.ffn_post_norm = RMSNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q, k, v = self.qkv_proj(self.attn_pre_norm(x)).split(self.split_sizes, dim=-1)
        q = apply_rope(self.q_norm(split_heads(q, self.n_heads)), cos, sin)
        k = apply_rope(self.k_norm(split_heads(k, self.n_kv_heads)), cos, sin)
        attn = causal_attention(q, k, split_heads(v, self.n_kv_heads), attn_mask)
        x = x + self.attn_post_norm(self.o_proj(merge_heads(attn)))
        return x + self.ffn_post_norm(self.ffn(self.ffn_pre_norm(x)))


class RelationalAttention(nn.Module):
    """Attention whose values carry position only: it reports *where* a match is, never *what* it was.

    Queries and keys still depend on content (that is how the match is found), so the branch separates the
    role a token plays from the name that fills the role.
    """

    def __init__(self, d_model: int, rel_heads: int, head_dim: int) -> None:
        super().__init__()
        self.rel_heads = rel_heads
        rel_dim = rel_heads * head_dim
        self.q_proj = nn.Linear(d_model, rel_dim, bias=False)
        self.k_proj = nn.Linear(d_model, rel_dim, bias=False)
        self.role_proj = nn.Linear(head_dim, rel_dim, bias=False)
        self.o_proj = nn.Linear(rel_dim, d_model, bias=False)
        self.gate = nn.Parameter(torch.full((d_model,), 0.15))

    def forward(
        self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attn_mask: Optional[torch.Tensor]
    ) -> torch.Tensor:
        # Unit RMS, not unit length: with ||q|| = ||k|| = 1 the logits stay within +-1/sqrt(head_dim),
        # and the softmax could never move away from a uniform average.
        q = apply_rope(unit_rms(split_heads(self.q_proj(h), self.rel_heads).float()).to(h.dtype), cos, sin)
        k = apply_rope(unit_rms(split_heads(self.k_proj(h), self.rel_heads).float()).to(h.dtype), cos, sin)
        position = torch.cat([cos, sin], dim=-1).squeeze(1)  # (1, T, head_dim)
        roles = split_heads(self.role_proj(position), self.rel_heads).expand(h.shape[0], -1, -1, -1)
        out = self.o_proj(merge_heads(causal_attention(q, k, roles.to(h.dtype), attn_mask)))
        return torch.tanh(self.gate).to(h.dtype) * out


class RelationalCorticalLayer(nn.Module):
    """Mother-cell layer shared by all cells: local causal perception, attention, relational branch, SwiGLU."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        mlp_hidden: int,
        rel_heads: int = 2,
        use_relational: bool = True,
    ) -> None:
        super().__init__()
        if d_model % n_heads or n_heads % n_kv_heads:
            raise ValueError("d_model must be divisible by n_heads, and n_heads by n_kv_heads")
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        head_dim = d_model // n_heads
        kv_dim = n_kv_heads * head_dim
        self.split_sizes = [d_model, kv_dim, kv_dim]

        self.nca_norm = RMSNorm(d_model)
        self.nca_kernel = nn.Parameter(torch.zeros(3, d_model))  # weights of tokens t, t-1 and t-2
        with torch.no_grad():
            self.nca_kernel[0] = 0.25  # start as a gentle identity
        self.grad_gate = nn.Parameter(torch.zeros(d_model))
        self.nca_gate = nn.Parameter(torch.full((d_model,), 0.20))

        self.attn_pre_norm = RMSNorm(d_model)
        self.q_norm = RMSNorm(head_dim)
        self.k_norm = RMSNorm(head_dim)
        self.qkv_proj = nn.Linear(d_model, sum(self.split_sizes), bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.relational = RelationalAttention(d_model, rel_heads, head_dim) if use_relational else None
        self.attn_post_norm = RMSNorm(d_model)

        self.ffn_pre_norm = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, mlp_hidden)
        self.ffn_post_norm = RMSNorm(d_model)

    def _local_perception(self, z: torch.Tensor, doc_starts: Optional[torch.Tensor]) -> torch.Tensor:
        """Causal depthwise filter over three tokens plus the change since the previous one. `z`: (B, K, T, D).

        Written as explicit shifts rather than a convolution, so it can stop at document boundaries.
        """
        starts = None if doc_starts is None else doc_starts[:, None, :, None]

        def shift(x: torch.Tensor) -> torch.Tensor:
            x = F.pad(x[:, :, :-1], (0, 0, 1, 0))
            return x if starts is None else x.masked_fill(starts, 0.0)

        zn = self.nca_norm(z)
        back1 = shift(zn)
        k0, k1, k2 = self.nca_kernel.to(z.dtype)
        local = k0 * zn + k1 * back1 + k2 * shift(back1)

        change = zn - back1
        is_first = torch.zeros(z.shape[2], dtype=torch.bool, device=z.device)
        is_first[0] = True
        is_first = is_first[None, None, :, None] if starts is None else is_first[None, None, :, None] | starts
        change = change.masked_fill(is_first, 0.0)  # the first token of a text has nothing to differ from
        return torch.tanh(self.nca_gate).to(z.dtype) * (local + torch.tanh(self.grad_gate).to(z.dtype) * change)

    @staticmethod
    def _add_to_daughters(x: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        """`x`: (B, K, T, *), `delta`: (K-1, B*T, *). The mother cell (index 0) is left untouched."""
        bsz, k_cells, seq_len, dim = x.shape
        delta = delta.view(k_cells - 1, bsz, seq_len, dim).transpose(0, 1)
        return torch.cat([x[:, :1], x[:, 1:] + delta], dim=1)

    def forward(
        self,
        z: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        daughters: Optional[DaughterWeights] = None,
        attn_mask: Optional[torch.Tensor] = None,
        doc_starts: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """`z`: (B, K, T, D). `attn_mask`: (B, 1, T, T) or None for a plain causal mask. `doc_starts`: (B, T)."""
        bsz, k_cells, seq_len, dim = z.shape
        dtype = z.dtype
        if attn_mask is not None:
            attn_mask = attn_mask.repeat_interleave(k_cells, dim=0)

        z = z + self._local_perception(z, doc_starts)

        h = self.attn_pre_norm(z)
        q, k, v = self.qkv_proj(h).split(self.split_sizes, dim=-1)
        if daughters is not None:
            h_d = h[:, 1:].transpose(0, 1).flatten(1, 2)  # (K-1, B*T, D)

            def lens(weights: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
                down, up = (w.to(dtype) for w in weights)
                return F.gelu(h_d @ down) @ up * daughters.lens_gain.to(dtype)

            q = self._add_to_daughters(q, lens(daughters.q_lens))
            v = self._add_to_daughters(v, lens(daughters.v_lens))

        q = apply_rope(self.q_norm(split_heads(q.flatten(0, 1), self.n_heads)), cos, sin)
        k = apply_rope(self.k_norm(split_heads(k.flatten(0, 1), self.n_kv_heads)), cos, sin)
        attn = causal_attention(q, k, split_heads(v.flatten(0, 1), self.n_kv_heads), attn_mask)
        mixed = self.o_proj(merge_heads(attn))
        if self.relational is not None:
            mixed = mixed + self.relational(h.flatten(0, 1), cos, sin, attn_mask)
        z = z + self.attn_post_norm(mixed).view(bsz, k_cells, seq_len, dim)

        h = self.ffn_pre_norm(z)
        ffn = self.ffn(h)
        if daughters is not None and daughters.niche is not None:
            h_d = h[:, 1:].transpose(0, 1).flatten(1, 2)
            w1, w3, w2 = (w.to(dtype) for w in daughters.niche)
            niche = (F.silu(h_d @ w1) * (h_d @ w3)) @ w2 * daughters.niche_gain.to(dtype)
            ffn = self._add_to_daughters(ffn, niche)
        return z + self.ffn_post_norm(ffn)


class CTMSynchronization(nn.Module):
    """Continuous-Thought-Machine readout: what matters is how neurons co-vary over loops, not one snapshot.

    * `temporal_filter`: a private MLP per neuron over its last `history_len` loop states.
    * `update` / `readout`: decayed correlation of fixed neuron pairs, `S_ij = num / sqrt(den)`, in O(1) memory.
    """

    def __init__(self, d_model: int = 256, history_len: int = 6, n_sync_pairs: int = 256, seed: int = 2026) -> None:
        super().__init__()
        self.history_len = max(2, int(history_len))
        self.n_sync_pairs = int(n_sync_pairs)

        self.nlm_w1 = nn.Parameter(torch.randn(d_model, self.history_len, 8) * (0.08 / math.sqrt(self.history_len)))
        self.nlm_w2 = nn.Parameter(torch.randn(d_model, 8, 1) * 0.02)
        self.nlm_gate = nn.Parameter(torch.full((d_model,), 0.15))

        gen = torch.Generator().manual_seed(seed)
        first = torch.arange(self.n_sync_pairs) % d_model
        offset = torch.randint(1, d_model, (self.n_sync_pairs,), generator=gen)
        self.register_buffer("pair_a", first)
        self.register_buffer("pair_b", (first + offset) % d_model)

        self.r_decay = nn.Parameter(torch.zeros(self.n_sync_pairs))
        self.sync_proj = nn.Linear(self.n_sync_pairs, d_model, bias=False)
        nn.init.normal_(self.sync_proj.weight, mean=0.0, std=0.02)
        self.sync_norm = RMSNorm(d_model)
        self.sync_gate = nn.Parameter(torch.full((d_model,), 0.15))

    def temporal_filter(self, history: Tuple[torch.Tensor, ...]) -> torch.Tensor:
        """`history`: the last `history_len` states, each (B, K, T, D), oldest first."""
        stacked = torch.stack(history, dim=-1)
        dtype = stacked.dtype
        hidden = F.silu(torch.einsum("...dh,dhr->...dr", stacked, self.nlm_w1.to(dtype)))
        delta = torch.einsum("...dr,dro->...do", hidden, self.nlm_w2.to(dtype)).squeeze(-1)
        return torch.tanh(self.nlm_gate).to(dtype) * delta

    def init_sync(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        num = z.new_zeros((*z.shape[:-1], self.n_sync_pairs), dtype=torch.float32)
        return num, z.new_zeros((self.n_sync_pairs,), dtype=torch.float32)

    def update(self, z: torch.Tensor, num: torch.Tensor, den: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        decay = torch.exp(-0.25 * F.softplus(self.r_decay.float()))
        zf = z.float()
        return decay * num + zf[..., self.pair_a] * zf[..., self.pair_b], decay * den + 1.0

    def readout(
        self, y: torch.Tensor, num: torch.Tensor, den: torch.Tensor, sync_gain: torch.Tensor
    ) -> torch.Tensor:
        sync = (num / den.clamp(min=1e-4).sqrt()).to(y.dtype)
        gate = torch.tanh(self.sync_gate).to(y.dtype)
        return y + sync_gain.to(y.dtype) * gate * self.sync_norm(self.sync_proj(sync))
