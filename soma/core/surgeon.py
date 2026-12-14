"""Level 1 + Level 2 Self-Directed Brain Surgery for SOMA v2.0 (Empowerment + Ecological Protection):
  - MetaSurgeonPolicy (~3.5K params): Actor-Critic RL policy reading 14-dim live brain telemetry
    (including arXiv:1703.01732 Learning Progress & Variational Empowerment!) and choosing among 6 surgical ops:
      0: KEEP               (continue learning, no surgery)
      1: MITOSIS            (clone & mutate fittest mother cell + mutate timescale decay_gene!)
      2: REDO_NEURONS       (Level-2 Continual Backprop / ReDo: reset dormant SwiGLU channels, protects Cell 0)
      3: MERGE_CELLS        (ECOLOGICAL SAME-NICHE GUARD: only merges non-root cells of SAME domain AND sim >= 0.98!)
      4: REWIRE_LOOPS       (dynamically adjust recurrent thinking depth of active cell)
      5: APOPTOSIS_REBIRTH  (prune weakest non-root cell & rebirth from strongest mother)
  - Evolutionary Empowerment Gate: any surgery that degrades dual-domain validation OR collapses
    causal Empowerment automatically ROLLS BACK atomically!
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


SURGERY_ACTIONS: Tuple[str, ...] = (
    "KEEP",
    "MITOSIS",
    "REDO_NEURONS",
    "MERGE_CELLS",
    "REWIRE_LOOPS",
    "APOPTOSIS_REBIRTH",
)


@dataclass
class SurgeryRecord:
    step: int
    epoch: str
    action: str
    details: str
    val_loss_before: float
    val_loss_after: float
    reward: float
    committed: bool
    num_cells_after: int
    total_params_after: int


class MetaSurgeonPolicy(nn.Module):
    """Tiny Actor-Critic RL Meta-Controller (~3.5K params) deciding when & how to operate on SOMA's brain."""

    STATE_DIM = 14

    def __init__(self, hidden_dim: int = 48) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(self.STATE_DIM, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.policy_head = nn.Linear(hidden_dim, len(SURGERY_ACTIONS))
        self.value_head = nn.Linear(hidden_dim, 1)

    def forward(self, telemetry: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(telemetry)
        return self.policy_head(h), self.value_head(h).squeeze(-1)


def _cell_flat_signature(cell: nn.Module) -> torch.Tensor:
    """Compact parameter signature vector for measuring functional redundancy between two cells."""
    parts = [p.detach().float().flatten()[:512] for p in cell.parameters() if p.numel() > 0]
    return torch.cat(parts, dim=0)


def _root_niche(specialty: str) -> str:
    """Extract canonical domain niche (e.g., 'math_gen2' -> 'math', 'broca_language' -> 'language')."""
    s = (specialty or "").lower().strip()
    for dom in ("language", "broca", "math", "proof", "physics", "biology", "cs", "voice"):
        if dom in s:
            return "language" if dom == "broca" else dom
    return s.split("_")[0] if s else "general"


def measure_dormant_swiglu_ratio(organism: nn.Module, threshold_quantile: float = 0.12) -> float:
    """Estimate fraction of low-magnitude dormant SwiGLU channels across all cells & NCA tissue daughters."""
    dormant = 0
    total = 0
    with torch.no_grad():
        tissue = getattr(organism, "nca_tissue", None)
        if tissue is not None and tissue.num_tissue_cells > 1 and tissue.d_w_down.shape[0] > 0:
            for d_i in range(tissue.d_w_down.shape[0]):
                w_dn = tissue.d_w_down.data[d_i]  # (H, D)
                ch_norms = w_dn.norm(dim=1)
                mean_norm = ch_norms.mean().clamp(min=1e-6)
                dormant += int((ch_norms < (mean_norm * 0.65)).sum().item())
                total += int(ch_norms.numel())
        for cell in organism.cells:  # type: ignore[attr-defined]
            for blk in cell.blocks:
                w_down = blk.ffn.w_down.weight
                col_norms = w_down.norm(dim=0)
                mean_norm = col_norms.mean().clamp(min=1e-6)
                dormant += int((col_norms < (mean_norm * 0.65)).sum().item())
                total += int(col_norms.numel())
    return dormant / max(total, 1)


def find_most_redundant_cell_pair(
    organism: nn.Module,
    exclude_root: bool = False,
    same_niche_only: bool = False,
) -> Tuple[int, int, float]:
    """Return `(idx_a, idx_b, cosine_similarity)` of the two most redundant eligible cells."""
    n = len(organism.cells)  # type: ignore[attr-defined]
    start = 1 if exclude_root else 0
    if n - start < 2:
        return (start, start, 0.0)
    sigs = [_cell_flat_signature(c) for c in organism.cells]  # type: ignore[attr-defined]
    best_pair = (start, start)
    best_sim = -1.0
    for i in range(start, n):
        for j in range(i + 1, n):
            if same_niche_only:
                ni = _root_niche(getattr(organism.cells[i], "specialty", ""))  # type: ignore[attr-defined]
                nj = _root_niche(getattr(organism.cells[j], "specialty", ""))  # type: ignore[attr-defined]
                if ni != nj:
                    continue
            sim = float(F.cosine_similarity(sigs[i].unsqueeze(0), sigs[j].unsqueeze(0)).item())
            if sim > best_sim:
                best_sim = sim
                best_pair = (i, j)
    if best_sim < 0.0:
        return (start, start, 0.0)
    return (best_pair[0], best_pair[1], best_sim)


def should_trigger_organic_mitosis(
    organism: nn.Module,
    surprisal_thresh: float = 0.85,
    lp_plateau_thresh: float = 0.015,
) -> bool:
    """
    arXiv:1703.01732 Biological Mitosis Trigger:
    When world Surprisal remains HIGH (unsolved territory) YET existing cells' k-step Learning Progress
    plateaus near 0 (capacity saturated), organically trigger Mitosis to spawn a fresh specialist cell!
    """
    if len(organism.cells) >= int(organism.max_cells):  # type: ignore[attr-defined]
        return False
    surps = [float(getattr(c, "surprisal_ema", torch.tensor(0.0)).item()) for c in organism.cells]  # type: ignore[attr-defined]
    lps = [float(getattr(c, "lp_ema", torch.tensor(0.0)).item()) for c in organism.cells]  # type: ignore[attr-defined]
    mean_surp = sum(surps) / max(len(surps), 1)
    mean_lp = sum(lps) / max(len(lps), 1)
    return (mean_surp >= surprisal_thresh) and (abs(mean_lp) <= lp_plateau_thresh)


def build_brain_telemetry(
    organism: nn.Module,
    recent_losses: List[float],
    jepa_surprise: float,
    hippocampus_fill: float,
    device: torch.device,
    learning_progress: float = 0.0,
    empowerment_mi: float = 0.0,
) -> torch.Tensor:
    """Build normalized 14-dim internal health/plasticity/LP/Empowerment vector for MetaSurgeonPolicy."""
    n_cells = len(organism.cells)  # type: ignore[attr-defined]
    max_cells = max(1, int(organism.max_cells))  # type: ignore[attr-defined]
    fits = [float(c.fitness_ema.item()) for c in organism.cells]  # type: ignore[attr-defined]
    usages = [float(c.usage_ema.item()) for c in organism.cells]  # type: ignore[attr-defined]
    loops_list = [float(c.default_loops) for c in organism.cells]  # type: ignore[attr-defined]

    cur_loss = recent_losses[-1] if recent_losses else 5.0
    if len(recent_losses) >= 6:
        slope = (sum(recent_losses[-3:]) / 3.0) - (sum(recent_losses[-6:-3]) / 3.0)
    else:
        slope = -0.1

    _, _, max_sim = find_most_redundant_cell_pair(organism, exclude_root=True, same_niche_only=True)
    dormant_ratio = measure_dormant_swiglu_ratio(organism)

    vec = [
        n_cells / float(max_cells),
        min(cur_loss / 8.0, 1.5),
        max(-1.0, min(1.0, slope)),
        min(jepa_surprise * 2.0, 1.5),
        min(hippocampus_fill, 1.0),
        min(fits) if fits else 0.0,
        max(fits) if fits else 0.0,
        min(usages) if usages else 0.0,
        max(usages) if usages else 0.0,
        max(0.0, max_sim),
        dormant_ratio,
        (sum(loops_list) / max(len(loops_list), 1)) / max(float(organism.max_loops), 1.0),  # type: ignore[attr-defined]
        max(-1.0, min(1.0, float(learning_progress))),
        max(0.0, min(2.0, float(empowerment_mi))),
    ]
    return torch.tensor(vec, dtype=torch.float32, device=device)


@torch.no_grad()
def apply_redo_neuron_surgery(organism: nn.Module, frac: float = 0.12) -> str:
    """
    Level-2 Micro-Surgery (Continual Backprop / ReDo):
    Re-initializes the bottom `frac` dormant SwiGLU hidden channels inside non-root cells with
    fresh incoming weights and zeroed outgoing weights (function-preserving plasticity restoration!).
    """
    reset_total = 0
    tissue = getattr(organism, "nca_tissue", None)
    if tissue is not None and tissue.num_tissue_cells > 1 and tissue.d_w_down.shape[0] > 0:
        # In NCA Tissue mode, keep Mother Cell 0 untouched and regenerate dormant daughter SwiGLU channels!
        n_d, h_dim, _ = tissue.d_w_down.shape
        k = max(1, int(round(h_dim * frac)))
        for d_i in range(n_d):
            w_g = tissue.d_w_gate.data[d_i]   # (D, H)
            w_u = tissue.d_w_up.data[d_i]     # (D, H)
            w_dn = tissue.d_w_down.data[d_i]  # (H, D)
            col_scores = w_dn.norm(dim=1) * (w_g.norm(dim=0) + w_u.norm(dim=0))
            dormant_idx = torch.topk(col_scores, k=k, largest=False).indices
            w_g[:, dormant_idx] = torch.randn_like(w_g[:, dormant_idx]) * 0.02
            w_u[:, dormant_idx] = torch.randn_like(w_u[:, dormant_idx]) * 0.02
            w_dn[dormant_idx, :] = 0.0
            reset_total += k
        return f"regenerated {reset_total} dormant SwiGLU channels across {n_d} NCA tissue daughter(s)"

    cells = organism.cells  # type: ignore[attr-defined]
    for c_idx, cell in enumerate(cells):
        if c_idx == 0 and len(cells) > 1:
            continue
        for blk in cell.blocks:
            w_gate = blk.ffn.w_gate.weight
            w_up = blk.ffn.w_up.weight
            w_down = blk.ffn.w_down.weight
            h_dim = w_down.shape[1]
            k = max(1, int(round(h_dim * frac)))
            col_scores = w_down.norm(dim=0) * (w_gate.norm(dim=1) + w_up.norm(dim=1))
            dormant_idx = torch.topk(col_scores, k=k, largest=False).indices

            w_gate[dormant_idx] = torch.randn_like(w_gate[dormant_idx]) * 0.02
            w_up[dormant_idx] = torch.randn_like(w_up[dormant_idx]) * 0.02
            w_down[:, dormant_idx] = 0.0
            reset_total += k
    return f"regenerated {reset_total} dormant SwiGLU channels across {len(organism.cells)} cell(s)"  # type: ignore[attr-defined]


@torch.no_grad()
def apply_merge_cells_surgery(organism: nn.Module, min_sim: float = 0.98) -> Tuple[bool, str]:
    """
    Ecological Same-Niche Merge Guard (SOMA v2.0 Colony Ecology):
      - NEVER touches Cell 0 (Broca Language root).
      - ONLY merges two non-root cells when they belong to the SAME ecological niche (same domain!)
        AND their parameter cosine similarity exceeds `min_sim` (default 0.98)!
    """
    n = len(organism.cells)  # type: ignore[attr-defined]
    if n < 4:
        return False, "skipped merge (preserving Colony niches; need >= 4 cells)"

    i, j, sim = find_most_redundant_cell_pair(organism, exclude_root=True, same_niche_only=True)
    if i == 0 or j == 0 or i == j or sim < min_sim:
        return False, f"skipped merge (no same-niche redundant pair >= {min_sim:.2f}; max_same_niche_sim={sim:.2f})"

    keep_idx, drop_idx = (i, j) if i < j else (j, i)
    cell_a = organism.cells[keep_idx]  # type: ignore[attr-defined]
    cell_b = organism.cells[drop_idx]  # type: ignore[attr-defined]

    fa = max(float(cell_a.fitness_ema.item()), 1e-3)
    fb = max(float(cell_b.fitness_ema.item()), 1e-3)
    wa = fa / (fa + fb)
    wb = fb / (fa + fb)

    for pa, pb in zip(cell_a.parameters(), cell_b.parameters()):
        pa.data.mul_(wa).add_(pb.data, alpha=wb)
    cell_a.specialty = f"{cell_a.specialty}+{cell_b.specialty[:6]}"
    organism.cells.pop(drop_idx)  # type: ignore[attr-defined]
    return True, f"merged same-niche Cell {drop_idx} -> Cell {keep_idx} (sim={sim:.3f}, weights={wa:.2f}/{wb:.2f})"


def apply_rewire_loops_surgery(organism: nn.Module, recent_loss: float) -> str:
    """Dynamically increase thinking depth for struggling cells or tighten loops when converged."""
    target_idx = len(organism.cells) - 1  # type: ignore[attr-defined]
    cell = organism.cells[target_idx]  # type: ignore[attr-defined]
    old_loops = cell.default_loops
    if recent_loss > 2.0 and old_loops < organism.max_loops:  # type: ignore[attr-defined]
        cell.default_loops = min(int(organism.max_loops), old_loops + 1)  # type: ignore[attr-defined]
    elif recent_loss < 0.8 and old_loops > 2:
        cell.default_loops = max(2, old_loops - 1)
    else:
        cell.default_loops = min(int(organism.max_loops), old_loops + 1) if old_loops < 8 else max(2, old_loops - 1)  # type: ignore[attr-defined]
    return f"rewired Cell {target_idx} loops: {old_loops} -> {cell.default_loops}"


def snapshot_organism_cells(organism: nn.Module) -> Dict[str, object]:
    """Lightweight in-memory backup of all cells, router & NCA tissue state before attempting brain surgery."""
    tissue = getattr(organism, "nca_tissue", None)
    return {
        "cells": copy.deepcopy(organism.cells),  # type: ignore[attr-defined]
        "router_state": copy.deepcopy(organism.router.state_dict()),  # type: ignore[attr-defined]
        "nca_tissue_state": copy.deepcopy(tissue.state_dict()) if tissue is not None else None,
    }


def restore_organism_snapshot(organism: nn.Module, snap: Dict[str, object], device: torch.device) -> None:
    """Instant atomic rollback if a self-surgery operation degrades validation or Empowerment."""
    organism.cells = snap["cells"].to(device)  # type: ignore[attr-defined,assignment]
    organism.router.load_state_dict(snap["router_state"])  # type: ignore[attr-defined]
    tissue = getattr(organism, "nca_tissue", None)
    if tissue is not None and snap.get("nca_tissue_state") is not None:
        tissue.load_state_dict({k: v.to(device) for k, v in snap["nca_tissue_state"].items()}, strict=True)  # type: ignore[union-attr]
