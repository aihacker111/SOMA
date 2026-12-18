"""Auxiliary objectives for SOMA v8.1: Deep Supervision, RIM Load Balance, DAM Sparsity, DSM, Langevin KL & Contraction.

Every statistic is averaged over real tokens only (`tok_valid > 0.5`), never over padding.
Hand-coded domain/niche losses from v7 are removed in favor of purely endogenous specialization.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F


def token_cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Per-token cross entropy `(B, T)`; ignored targets (-100) contribute zero."""
    return F.cross_entropy(logits.flatten(0, 1).float(), targets.flatten(), ignore_index=-100, reduction="none").view(
        targets.shape
    )


def contraction_loss(
    last_residual: torch.Tensor, mid_residual: Optional[torch.Tensor], tok_valid: torch.Tensor
) -> torch.Tensor:
    """Pull the recurrence towards a fixed point. Residuals are `(B, 1, T)` or `(B, K, T)`."""
    valid = tok_valid.unsqueeze(1)
    denom = (valid.sum() * last_residual.shape[1]).clamp(min=1.0)
    loss = (last_residual.pow(2) * valid).sum() / denom
    if mid_residual is not None:
        loss = loss + 0.5 * (F.relu(last_residual - mid_residual.detach()) * valid).sum() / denom
    return loss


def exit_entropy_loss(exit_probs: List[torch.Tensor], tok_valid: torch.Tensor) -> torch.Tensor:
    """Keep the Ouro exit distribution from collapsing onto a single loop."""
    if len(exit_probs) < 2:
        return tok_valid.new_zeros(())
    p = torch.stack(exit_probs, dim=-1).clamp(min=1e-6)
    entropy = (-(p * p.log()).sum(dim=-1) * tok_valid).sum() / tok_valid.sum().clamp(min=1.0)
    return (0.55 * math.log(len(exit_probs)) - entropy).clamp(min=0.0)


def dam_sparsity_loss(firing_rate: Optional[torch.Tensor], target_rate: float = 0.20) -> torch.Tensor:
    """Encourage Kafraj 2026 Distributed Exponential DAM to stay in the ~20% sparse compositional regime."""
    if firing_rate is None:
        return torch.tensor(0.0)
    return (firing_rate.float() - float(target_rate)).pow(2)


def denoising_score_loss(
    z_denoised: torch.Tensor, z_target: torch.Tensor, tok_valid: torch.Tensor
) -> torch.Tensor:
    """Denoising Score Matching (Vincent 2011 / Diffusion Curriculum 2026) on settled latent attractor `z_target`.

    Trains the 1-step score/drift from perturbed `z_tilde = norm(z* + sigma*eps)` to pull cleanly back to `z*`
    without BPTT across loops. Strictly masked over valid tokens (`tok_valid > 0.5`).
    """
    err = (z_denoised.float() - z_target.detach().float()).pow(2).mean(dim=-1)  # (B, 1, T) or (B, T)
    valid = tok_valid.unsqueeze(1) if err.ndim == 3 else tok_valid
    return (err * valid).sum() / valid.sum().clamp(min=1.0)


def stochastic_kl_loss(
    sigma: torch.Tensor, max_sigma: float, tok_valid: torch.Tensor
) -> torch.Tensor:
    """Gaussian variance KL regularizer for the Langevin stationary transition `sigma_theta(z)`.

    Encourages confident tokens to collapse toward a sharp point (`sigma -> 0`) while letting ambiguous /
    multi-modal states retain stochasticity (`sigma > 0`) when supported by LM / DSM reward.
    """
    scale = max(float(max_sigma), 1e-4)
    norm_var = (sigma.float() / scale).pow(2).mean(dim=-1)  # (B, 1, T) or (B, T)
    valid = tok_valid.unsqueeze(1) if norm_var.ndim == 3 else tok_valid
    return (norm_var * valid).sum() / valid.sum().clamp(min=1.0)


def differentiation_loss(
    alive_weights: torch.Tensor,
    cell_keys: Optional[torch.Tensor],
    tok_valid: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Endogenous RIM specialization & load-balance objective. Returns `(loss, I(X; C))`.

    0.50 * homeostatic log-barrier + 0.30 * context-cell mutual information + 0.20 * prototype key repulsion.
    Encourages born cells to share workload and carve distinct regions of the workspace without hand-coded roles.
    """
    k_cells = alive_weights.shape[1]
    if k_cells < 2:
        zero = tok_valid.new_zeros(())
        return zero, zero

    # Renormalize active cell weights excluding null-slot abstention for clean cell-vs-cell MI
    w_raw = alive_weights.float()
    w_sum = w_raw.sum(dim=1, keepdim=True)
    w = torch.where(w_sum > 1e-5, w_raw / w_sum.clamp(min=1e-5), torch.full_like(w_raw, 1.0 / k_cells))

    n_tok = tok_valid.sum().clamp(min=1.0)
    mean_w = ((w * tok_valid.unsqueeze(1)).sum(dim=(0, 2)) / n_tok).clamp(min=1e-6)
    log_barrier = (-torch.log((k_cells * mean_w).clamp(min=1e-4)).mean()).clamp(min=0.0)

    w_safe = w.clamp(min=1e-6)
    marginal = -(mean_w * mean_w.log()).sum()
    conditional = (-(w_safe * w_safe.log()).sum(dim=1) * tok_valid).sum() / n_tok
    mutual_info = (marginal - conditional).clamp(min=0.0)
    mi_loss = (0.55 * math.log(k_cells) - mutual_info).clamp(min=0.0)

    repulsion = tok_valid.new_zeros(())
    if cell_keys is not None:
        if cell_keys.ndim == 2 and cell_keys.shape[0] == k_cells:
            norm_k = F.normalize(cell_keys.float(), dim=-1)
            cos = norm_k @ norm_k.t()
            off_diag = ~torch.eye(k_cells, dtype=torch.bool, device=cos.device)
            repulsion = F.relu(cos[off_diag] - 0.50).pow(2).mean()
        elif cell_keys.ndim == 4 and cell_keys.shape[1] == k_cells:
            # Backward-compatible profile repulsion for `(B, K, T, D)` cell states
            weight = tok_valid[:, None, :, None]
            profile = (cell_keys.float() * weight).sum(dim=2) / tok_valid.sum(dim=1).clamp(min=1.0)[:, None, None]
            profile = F.normalize(profile, dim=-1)
            cos = profile @ profile.transpose(1, 2)
            off_diag = ~torch.eye(k_cells, dtype=torch.bool, device=w.device)
            repulsion = F.relu(cos - 0.80).pow(2)[:, off_diag].mean()

    return 0.50 * log_barrier + 0.30 * mi_loss + 0.20 * repulsion, mutual_info.detach()
