"""Auxiliary objectives. Every statistic is averaged over real tokens only, never over padding."""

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
    """Pull the recurrence towards a fixed point. Residuals are `(B, K, T)`."""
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


def differentiation_loss(
    alive_weights: torch.Tensor, y_cells: torch.Tensor, tok_valid: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Encourage cells to share the work while specializing. Returns `(loss, I(X; C))`.

    0.5 * homeostatic log-barrier + 0.3 * context-cell mutual information + 0.2 * Notch-Delta repulsion.
    """
    k_cells = alive_weights.shape[1]
    if k_cells < 2:
        zero = tok_valid.new_zeros(())
        return zero, zero

    w = alive_weights.float()
    n_tok = tok_valid.sum().clamp(min=1.0)
    mean_w = ((w * tok_valid.unsqueeze(1)).sum(dim=(0, 2)) / n_tok).clamp(min=1e-6)
    log_barrier = (-torch.log((k_cells * mean_w).clamp(min=1e-4)).mean()).clamp(min=0.0)

    w_safe = w.clamp(min=1e-6)
    marginal = -(mean_w * mean_w.log()).sum()
    conditional = (-(w_safe * w_safe.log()).sum(dim=1) * tok_valid).sum() / n_tok
    mutual_info = (marginal - conditional).clamp(min=0.0)
    mi_loss = (0.55 * math.log(k_cells) - mutual_info).clamp(min=0.0)

    weight = tok_valid[:, None, :, None]
    profile = (y_cells.float() * weight).sum(dim=2) / tok_valid.sum(dim=1).clamp(min=1.0)[:, None, None]
    profile = F.normalize(profile, dim=-1)
    cosine = profile @ profile.transpose(1, 2)
    off_diag = ~torch.eye(k_cells, dtype=torch.bool, device=w.device)
    notch = F.relu(cosine - 0.80).pow(2)[:, off_diag].mean()

    return 0.50 * log_barrier + 0.30 * mi_loss + 0.20 * notch, mutual_info.detach()


def math_think_niche_mask(
    input_ids: torch.Tensor, target_niche: torch.Tensor, end_think_id: int
) -> torch.Tensor:
    """For math-niche tokens (`target_niche == 1`) with `</THINK>`, focus niche pull on prompt + `<THINK>`
    so `C1` drives calculation while tokens strictly after `</THINK>` remain free for `C0`/`C1` phrasing.
    Supports both 1D `(B,)` sample niches and 2D `(B, T)` per-turn token niches."""
    after_close = (input_ids == end_think_id).cumsum(dim=1) > 0
    strictly_after = torch.zeros_like(after_close)
    strictly_after[:, 1:] = after_close[:, :-1]
    niche = target_niche.to(device=input_ids.device)
    is_math = (niche == 1) if niche.ndim == 2 else (niche == 1).unsqueeze(1)
    return (~(is_math & strictly_after)).float()


def morphogen_niche_loss(
    alive_weights: torch.Tensor,
    target_niche: torch.Tensor,
    tok_valid: torch.Tensor,
    niche_strength: float = 0.65,
    token_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Soft developmental niche attraction KL(q || p) on cortical consensus weights `(B, K, T)`.

    Supports both:
      - 1D `target_niche: (B,)` — pulls each active sample's mean routing distribution toward its niche cell.
      - 2D `target_niche: (B, T)` — per-turn token-level niche routing so a single multi-turn conversation can
        switch cleanly between `C0` (chat), `C1` (math), `C2` (logic), and `C3` (memory) from turn to turn!
    Normalizes by total batch size `B` so micro-batching stays bit-exact even when some niches are unborn.
    """
    bsz, k_cells, seq_len = alive_weights.shape
    if bsz == 0 or k_cells < 2 or target_niche.numel() == 0:
        return tok_valid.new_zeros(())

    niche = target_niche.to(device=alive_weights.device, dtype=torch.long)
    mask = (
        tok_valid.float()
        if token_mask is None
        else (tok_valid.float() * token_mask.to(device=tok_valid.device, dtype=torch.float32))
    )
    s = max(1.0 / k_cells, min(0.95, float(niche_strength)))
    off = (1.0 - s) / float(k_cells - 1)

    if niche.ndim == 2:
        if niche.shape != (bsz, seq_len):
            raise ValueError(f"2D target_niche shape {tuple(niche.shape)} does not match {(bsz, seq_len)}.")
        valid_tok = (niche >= 0) & (niche < k_cells) & (mask > 0.5)
        if not bool(valid_tok.any()):
            return tok_valid.new_zeros(())
        w = alive_weights.float().clamp(min=1e-6)  # (B, K, T)
        safe_idx = niche.clamp(min=0, max=k_cells - 1).unsqueeze(1)  # (B, 1, T)
        q = torch.full_like(w, off)
        q.scatter_(1, safe_idx, s)
        kl_bt = (q * (q.clamp(min=1e-6).log() - w.log())).sum(dim=1)  # (B, T)
        tok_m = valid_tok.float()
        row_cnt = tok_m.sum(dim=-1)
        row_kl = torch.where(row_cnt > 0.5, (kl_bt * tok_m).sum(dim=-1) / row_cnt.clamp(min=1.0), torch.zeros_like(row_cnt))
        return row_kl.sum() / float(bsz)

    row_tok = mask.sum(dim=-1)
    active = (niche >= 0) & (niche < k_cells) & (row_tok > 0.5)
    if not bool(active.any()):
        return tok_valid.new_zeros(())

    w = alive_weights.float()[active]
    m = mask[active]
    p = ((w * m.unsqueeze(1)).sum(dim=-1) / m.sum(dim=-1, keepdim=True).clamp(min=1.0)).clamp(min=1e-6)

    q = torch.full_like(p, off)
    q.scatter_(1, niche[active].unsqueeze(1), s)

    kl = (q * (q.clamp(min=1e-6).log() - p.log())).sum(dim=-1)
    return kl.sum() / float(bsz)


def column_partition_loss(
    cell_col_delta: torch.Tensor,
    max_cells: int,
    active_boost: float = 0.85,
    suppress_val: float = -0.75,
) -> torch.Tensor:
    """Soft, zero-lobotomy epigenetic column ownership prior on `cell_col_delta: (K, L, G)`.

    Splits the `G` cortical columns into:
      - `n_shared = max(0, G - max_cells)` shared trunk columns (`target = 0.0`, always active at gate 1.0),
      - `min(max_cells, G)` specialist columns where born cell `c` amplifies its home column `n_shared + c`
        (`tanh(delta) -> +active_boost`, gate ~1.55) and gently attenuates other born cells' specialist
        columns (`tanh(delta) -> suppress_val`, gate ~0.51 — ~3x gradient isolation while preserving >50%
        of pretrained features at K=3..4 so language fluency never collapses).
    """
    k_cells, _, g_cols = cell_col_delta.shape
    if k_cells < 2 or g_cols < 2:
        return cell_col_delta.new_zeros(())
    n_shared = max(0, g_cols - max_cells)
    target = torch.zeros((k_cells, g_cols), device=cell_col_delta.device, dtype=torch.float32)
    n_born_spec = min(k_cells, g_cols - n_shared)
    for c in range(n_born_spec):
        for j in range(n_born_spec):
            target[c, n_shared + j] = active_boost if j == c else suppress_val
    pred = torch.tanh(cell_col_delta.float())
    return F.mse_loss(pred, target.unsqueeze(1).expand_as(pred))
