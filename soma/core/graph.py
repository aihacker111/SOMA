"""Inter-cell communication: cortical graph, reaction-diffusion and energy-guided alive consensus."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .primitives import RMSNorm

_BLOCKED = -1e4


def build_cortical_graph(num_cells: int, max_degree: int = 3) -> Tuple[torch.Tensor, torch.Tensor]:
    """Vertex-symmetric undirected graph as `(neighbor_idx, neighbor_mask)`, both (K, degree)."""
    k = max(1, int(num_cells))
    degree = max(1, int(max_degree))
    idx = torch.zeros((k, degree), dtype=torch.long)
    mask = torch.zeros((k, degree), dtype=torch.bool)
    if k == 1:
        return idx, mask

    if k - 1 <= degree:
        offsets = list(range(1, k))
    else:
        far = max(2, k // 2 - 1) if k >= 6 else 2
        offsets = list(dict.fromkeys(off % k for off in (-1, 1, -far, far, *range(2, k))))[:degree]
    for cell in range(k):
        for slot, off in enumerate(offsets):
            idx[cell, slot] = (cell + off) % k
            mask[cell, slot] = True
    return idx, mask


def make_orthogonal_dna(k: int, dim: int, seed: int = 1337) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(max(k, dim), dim, generator=gen))
    return F.normalize(q[:k], dim=-1) * 0.5


class CorticalEngine(nn.Module):
    """Weights shared by all cells for nonlinear reaction-diffusion and energy-guided voting."""

    def __init__(self, d_model: int, morph_dim: int, use_energy_vote: bool = True) -> None:
        super().__init__()
        self.d_model = d_model
        self.scale = 1.0 / math.sqrt(morph_dim)
        perc_hidden = min(d_model, max(64, 2 * morph_dim))
        self.morph_proj = nn.Linear(d_model, morph_dim, bias=False)
        self.morph_q = nn.Linear(morph_dim, morph_dim, bias=False)
        self.morph_k = nn.Linear(morph_dim, morph_dim, bias=False)
        self.perc_norm = RMSNorm(d_model)
        self.perc_down = nn.Linear(2 * d_model, perc_hidden, bias=False)
        self.perc_up = nn.Linear(perc_hidden, d_model, bias=False)
        self.alive_head = nn.Linear(d_model + morph_dim, 1)
        # Learnable weight on negative cell energy (-E_k): starts at 0.0 for exact newborn invariance
        self.energy_vote_scale = nn.Parameter(torch.zeros(())) if use_energy_vote else None

        nn.init.normal_(self.morph_proj.weight, mean=0.0, std=0.02)
        nn.init.orthogonal_(self.morph_q.weight)
        nn.init.orthogonal_(self.morph_k.weight)
        nn.init.normal_(self.perc_down.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.perc_up.weight)
        nn.init.normal_(self.alive_head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.alive_head.bias)

    def _identity(self, x: torch.Tensor, dna: torch.Tensor) -> torch.Tensor:
        return self.morph_proj(x) + dna.to(x.dtype)[None, :, None, :]

    def diffuse(
        self,
        z: torch.Tensor,
        dna: torch.Tensor,
        diff_gain: torch.Tensor,
        neighbor_idx: torch.Tensor,
        neighbor_mask: torch.Tensor,
        live_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if live_mask is not None:
            neighbor_mask = neighbor_mask & live_mask[neighbor_idx] & live_mask.unsqueeze(1)
        edge_mask = neighbor_mask[None, :, :, None]

        u = self._identity(z, dna)
        key_nb = self.morph_k(u)[:, neighbor_idx]
        z_nb = z[:, neighbor_idx]
        scores = (self.morph_q(u).unsqueeze(2) * key_nb).sum(dim=-1) * self.scale
        affinity = F.softmax(scores.float().masked_fill(~edge_mask, _BLOCKED), dim=2).to(z.dtype) * edge_mask

        laplacian = (affinity.unsqueeze(-1) * (z_nb - z.unsqueeze(2))).sum(dim=2)
        reaction = F.silu(self.perc_down(torch.cat([self.perc_norm(z), self.perc_norm(laplacian)], dim=-1)))
        message = self.perc_up(reaction)
        if live_mask is not None:
            message = message * live_mask[None, :, None, None]
        return z + diff_gain.to(z.dtype) * message, affinity.mean(dim=-1).detach()

    def consensus(
        self,
        y: torch.Tensor,
        dna: torch.Tensor,
        alive_bias: torch.Tensor,
        forced_cell: Optional[int] = None,
        live_mask: Optional[torch.Tensor] = None,
        cell_energy: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Per-token weighted vote over cells, optionally guided by lower DenseAM energy (-E_k)."""
        bsz, k_cells, seq_len, _ = y.shape
        if k_cells == 1:
            return y[:, 0], y.new_ones((bsz, 1, seq_len))
        if forced_cell is not None:
            weights = y.new_zeros((bsz, k_cells, seq_len))
            weights[:, forced_cell] = 1.0
        else:
            proj = self.morph_proj(y)
            ident = proj + dna.to(y.dtype)[None, :, None, :]
            logits = self.alive_head(torch.cat([y, ident], dim=-1)).squeeze(-1).float()
            # Bilinear token-to-DNA routing (+0 params, exact newborn invariance): breaks linear cancellation so
            # tokens immediately route to distinct cells after mitosis (`I(X;C) > 0`) instead of constant weights.
            logits = logits + (proj.float() * dna.float()[None, :, None, :]).sum(dim=-1)
            logits = logits + alive_bias.float()[None, :, None]
            if cell_energy is not None and self.energy_vote_scale is not None:
                # Lower energy -> deeper attractor basin -> higher specialist confidence.
                # Scale by d_model (not across-cell std) so exact cloning preserves vote splitting
                # and near-identical cells do not amplify numerical noise into O(1) logit swings.
                e = cell_energy.float()
                e_scaled = (e - e.mean(dim=1, keepdim=True)) / float(self.d_model)
                logits = logits - torch.tanh(self.energy_vote_scale.float()) * e_scaled
            if live_mask is not None:
                logits = logits.masked_fill(~live_mask[None, :, None], _BLOCKED)
            weights = F.softmax(logits, dim=1).to(y.dtype)
        return (weights.unsqueeze(-1) * y).sum(dim=1), weights