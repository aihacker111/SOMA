"""Auxiliary objectives for SOMA v8.2: Deep Supervision, RIM Load Balance, DAM Sparsity, DSM, Heteroscedastic Langevin,
Metacognitive Think/Breadth Calibration & Internal Self-Verifier Value Loss.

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
    """Denoising Score Matching (Vincent 2011 / Diffusion Curriculum 2026) on settled latent attractor `z_target`."""
    err = (z_denoised.float() - z_target.detach().float()).pow(2).mean(dim=-1)
    valid = tok_valid.unsqueeze(1) if err.ndim == 3 else tok_valid
    return (err * valid).sum() / valid.sum().clamp(min=1.0)


def stochastic_kl_loss(
    sigma: torch.Tensor,
    max_sigma: float,
    tok_valid: torch.Tensor,
    target_entropy: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Langevin diffusion calibration: heteroscedastic entropy matching (v8.2) or variance regularizer (v8.1).

    When `target_entropy` (`h_norm` in `[0, 1]`) is supplied, calibrates `sigma_theta(z) / max_sigma` directly
    toward each token's own predictive uncertainty so confident tokens stay sharp (`sigma -> 0`) while genuinely
    ambiguous states preserve multi-modal Langevin exploration (`sigma > 0`), replacing hardcoded branch noise.
    """
    scale = max(float(max_sigma), 1e-4)
    ratio = sigma.float() / scale
    if target_entropy is not None:
        tgt = target_entropy.detach().float().clamp(0.0, 1.0)
        if ratio.ndim == 4 and tgt.ndim == 2:
            tgt = tgt[:, None, :, None]
        elif ratio.ndim == 3 and tgt.ndim == 2:
            tgt = tgt.unsqueeze(-1)
        err = (ratio - tgt).pow(2).mean(dim=-1)
    else:
        err = ratio.pow(2).mean(dim=-1)
    valid = tok_valid.unsqueeze(1) if err.ndim == 3 else tok_valid
    return (err * valid).sum() / valid.sum().clamp(min=1.0)


def metacog_calibration_loss(
    meta_logits: torch.Tensor,
    input_ids: torch.Tensor,
    target_ids: torch.Tensor,
    per_token_ce: torch.Tensor,
    turn_ce_ema: torch.Tensor,
    asst_id: int = 6,
    think_id: int = 8,
    end_id: int = 7,
    eos_id: int = 2,
    pad_id: int = 0,
) -> torch.Tensor:
    """Self-supervised calibration for `meta_head` (`[think_logit, b1_logit, b2_logit, b4_logit]`) at `<ASST>` positions.

    - Channel 0 (`think_logit`): exact binary cross-entropy against whether this reply starts with `<THINK>`.
    - Channels 1..3 (`breadth_logits` over `{1, 2, 4}`): calibrated against each turn's own detached CE relative
      to SOMA's online EMA (`turn_ce_ema`), requiring zero external labels and zero magic inference thresholds.
    """
    del end_id, eos_id  # turn boundaries are marked exactly by `asst_id` and non-ignored assistant `target_ids`
    asst_mask = (input_ids == asst_id) & (target_ids != -100) & (target_ids != pad_id)
    if not bool(asst_mask.any()):
        return meta_logits.new_zeros(())

    bsz = input_ids.shape[0]
    device = input_ids.device
    turn_id = (input_ids == asst_id).cumsum(dim=1)
    max_turns = int(turn_id.max().item())
    n_slots = max_turns + 1

    valid_resp = (target_ids != -100) & (target_ids != pad_id)
    v_f = valid_resp.float().reshape(-1)
    flat_idx = (torch.arange(bsz, device=device).unsqueeze(1) * n_slots + turn_id).reshape(-1)

    ce_sum = torch.zeros(bsz * n_slots, device=device, dtype=torch.float32)
    tok_cnt = torch.zeros(bsz * n_slots, device=device, dtype=torch.float32)
    ce_sum.scatter_add_(0, flat_idx, per_token_ce.detach().float().reshape(-1) * v_f)
    tok_cnt.scatter_add_(0, flat_idx, v_f)
    turn_mean_ce = (ce_sum / tok_cnt.clamp(min=1.0)).view(bsz, n_slots)
    turn_ce_at_asst = turn_mean_ce.gather(1, turn_id)

    sel_think = meta_logits[..., 0][asst_mask].float()
    sel_breadth = meta_logits[..., 1:4][asst_mask].float()
    y_think = (target_ids[asst_mask] == think_id).float()
    sel_ce = turn_ce_at_asst[asst_mask].detach()

    with torch.no_grad():
        turn_ce_ema.mul_(0.98).add_(0.02 * sel_ce.mean().clamp(0.1, 6.0))
    ema = turn_ce_ema.detach().clamp(min=0.2)

    # Self-supervised tier labels: 0 -> breadth=1, 1 -> breadth=2, 2 -> breadth=4
    y_tier = torch.zeros_like(y_think, dtype=torch.long)
    hard_direct = (y_think < 0.5) & (sel_ce > 1.25 * ema)
    easy_think = (y_think >= 0.5) & (sel_ce <= 0.85 * ema)
    hard_think = (y_think >= 0.5) & (sel_ce > 0.85 * ema)
    y_tier = torch.where(hard_direct | easy_think, torch.ones_like(y_tier), y_tier)
    y_tier = torch.where(hard_think, torch.full_like(y_tier, 2), y_tier)

    loss_think = F.binary_cross_entropy_with_logits(sel_think, y_think)
    loss_breadth = F.cross_entropy(sel_breadth, y_tier)
    return loss_think + 0.75 * loss_breadth


def value_calibration_loss(
    value_pred: torch.Tensor,
    target_ids: torch.Tensor,
    per_token_ce: torch.Tensor,
    pad_id: int = 0,
) -> torch.Tensor:
    """Self-supervised warm-up for internal `value_head` in Stage 2: predict expected token accuracy `exp(-ce)`."""
    valid = (target_ids != -100) & (target_ids != pad_id)
    if not bool(valid.any()):
        return value_pred.new_zeros(())
    y_val = torch.exp(-per_token_ce.detach().float().clamp(0.0, 6.0))
    bce = F.binary_cross_entropy_with_logits(value_pred.float(), y_val, reduction="none")
    v_f = valid.float()
    return (bce * v_f).sum() / v_f.sum().clamp(min=1.0)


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
            weight = tok_valid[:, None, :, None]
            profile = (cell_keys.float() * weight).sum(dim=2) / tok_valid.sum(dim=1).clamp(min=1.0)[:, None, None]
            profile = F.normalize(profile, dim=-1)
            cos = profile @ profile.transpose(1, 2)
            off_diag = ~torch.eye(k_cells, dtype=torch.bool, device=w.device)
            repulsion = F.relu(cos - 0.80).pow(2)[:, off_diag].mean()

    return 0.50 * log_barrier + 0.30 * mi_loss + 0.20 * repulsion, mutual_info.detach()