"""SOMA v8 Outer Evolutionary Loop: GNG Error-Driven Mitosis, Self-Guided ES (SGES), Metabolism & Age-Based Apoptosis."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch

from ..core import SOMAOrganism
from ..core.morphogenesis import GENOME_TENSORS, ParamRemap, bud_cell, make_child, read_cell, rebirth_cell, write_cell
from ..core.workspace import select_gng_parent_and_neighbor
from ..corpus.loaders import Batch
from ..utils import RuntimeDevice, autocast_context
from .sges import SelfGuidedES

# A daughter starves when its long-run share falls below this fraction of a fair share
STARVATION_LEVEL = 0.16


@dataclass
class EvolutionReport:
    details: str
    fitness_before: float = 0.0
    fitness_after: float = 0.0
    committed: bool = True
    cell: Optional[int] = None


class CorticalEvolutionEngine:
    def __init__(self, runtime: RuntimeDevice, seed: int = 42) -> None:
        self.runtime = runtime
        self.rng = random.Random(seed)
        self._seed = seed
        self._sges: Optional[SelfGuidedES] = None

    @staticmethod
    def _fitness_from_metrics(lm: float, fp: float, mi: float, diff: float) -> float:
        return -lm - 0.15 * fp + 0.12 * mi - 0.15 * diff

    @staticmethod
    def _chunk_size(model: SOMAOrganism, batch: Batch) -> int:
        bsz, seq_len = batch.inputs.shape
        if seq_len >= 512:
            return min(bsz, 4)
        return bsz

    @staticmethod
    def _slice_batch(batch: Batch, start: int, end: int) -> Batch:
        return Batch(
            batch.inputs[start:end],
            batch.targets[start:end],
            None if batch.context is None else batch.context[start:end],
            None if batch.domains is None else batch.domains[start:end],
        )

    @torch.no_grad()
    def fitness(self, model: SOMAOrganism, batch: Batch) -> float:
        """Deterministic multi-objective score (chunked on long seq to stay low-VRAM), higher is better."""
        was_training = model.training
        model.eval()
        bsz = batch.inputs.shape[0]
        mb = self._chunk_size(model, batch)
        lm_acc = fp_acc = mi_acc = diff_acc = 0.0
        try:
            for s in range(0, bsz, mb):
                e = min(bsz, s + mb)
                w = (e - s) / float(bsz)
                sub = self._slice_batch(batch, s, e)
                with autocast_context(self.runtime):
                    state = None if sub.context is None else model.encode_memory(sub.context)
                    out = model(sub.inputs, target_ids=sub.targets, mem_state=state, enable_knockout=False)
                lm_acc += w * float(out.final_lm_loss)
                fp_acc += w * out.fp_residual
                mi_acc += w * out.mi_xc
                diff_acc += w * float(out.diff_loss)
            return self._fitness_from_metrics(lm_acc, fp_acc, mi_acc, diff_acc)
        finally:
            model.train(was_training)

    def _score_newborn_gradmax(self, model: SOMAOrganism, cell: int, batch: Batch) -> Tuple[float, float]:
        """Score newborn candidate via fitness + GradMax RMS w.r.t. newborn RIM specialist weights `(cell_up, cell_ws_proj)`."""
        was_training = model.training
        model.eval()
        bsz = batch.inputs.shape[0]
        mb = self._chunk_size(model, batch)
        lm_acc = fp_acc = mi_acc = diff_acc = 0.0
        targets = (model.cell_up, model.cell_ws_proj)
        grad_acc: List[Optional[torch.Tensor]] = [None] * len(targets)
        try:
            for s in range(0, bsz, mb):
                e = min(bsz, s + mb)
                w = (e - s) / float(bsz)
                sub = self._slice_batch(batch, s, e)
                with torch.enable_grad(), autocast_context(self.runtime):
                    state = None if sub.context is None else model.encode_memory(sub.context)
                    out = model(sub.inputs, target_ids=sub.targets, mem_state=state, enable_knockout=False)
                    grads = torch.autograd.grad(out.final_lm_loss, targets, allow_unused=True)
                lm_acc += w * float(out.final_lm_loss.detach())
                fp_acc += w * out.fp_residual
                mi_acc += w * out.mi_xc
                diff_acc += w * float(out.diff_loss.detach())
                for i, g in enumerate(grads):
                    if g is not None:
                        piece = g[cell].detach().float() * w
                        grad_acc[i] = piece if grad_acc[i] is None else (grad_acc[i] + piece)
            fit = self._fitness_from_metrics(lm_acc, fp_acc, mi_acc, diff_acc)
            gradmax = sum(float(g.pow(2).mean().sqrt()) for g in grad_acc if g is not None)
            return fit + 0.10 * gradmax, fit
        finally:
            model.train(was_training)

    @torch.no_grad()
    def tournament_mitosis(
        self, model: SOMAOrganism, batch: Batch, candidates: int = 4, mutation_std: float = 0.025,
        parent: Optional[int] = None, label: Optional[str] = None,
    ) -> Tuple[EvolutionReport, ParamRemap]:
        """GNG Error-Driven Mitosis: split the most overloaded cell `q = argmax gng_error` and keep the best candidate."""
        q, f_nb = select_gng_parent_and_neighbor(model.gng_error, model.gng_edges, forced_parent=parent)
        before = self.fitness(model, batch)
        existing_keys = model.cell_key.detach().clone()
        seed = self.rng.randrange(1 << 30)
        cell, remap = bud_cell(model, parent=q, label=label, mutation_std=mutation_std, seed=seed)

        def score_candidate() -> Tuple[float, float]:
            if mutation_std > 0.0 and float(model.cell_up[cell].abs().max().item()) == 0.0:
                return self._score_newborn_gradmax(model, cell, batch)
            fit = self.fitness(model, batch)
            return fit, fit

        best = read_cell(model, cell)
        best_rank, best_fitness = score_candidate()
        scores = [best_fitness]
        for i in range(1, max(1, candidates)):
            child = make_child(
                model, q, mutation_std, seed=seed + i, neighbor=f_nb, existing_keys=existing_keys
            )
            child.cell_bias = best.cell_bias.clone()
            write_cell(model, cell, child)
            rank, fit = score_candidate()
            scores.append(fit)
            if rank > best_rank:
                best, best_rank, best_fitness = child, rank, fit
        write_cell(model, cell, best)
        nb_tag = f"+C{f_nb}" if f_nb is not None else ""
        tag = f"({label})" if label else ""
        details = f"GNG C{q}{nb_tag} -> C{cell}{tag} | candidates: {', '.join(f'{s:.4f}' for s in scores)}"
        return EvolutionReport(details, before, best_fitness, cell=cell), remap

    @torch.no_grad()
    def evolve_genome(
        self, model: SOMAOrganism, batch: Batch, population: int = 6, sigma: float = 0.04, step_size: float = 0.25
    ) -> EvolutionReport:
        """One forward-only Self-Guided ES (SGES) step on the regulatory RIM genome (`cell_key/bias/epigenetic_genes`)."""
        if model.num_cells < 2:
            return EvolutionReport("skipped: a single cell has nothing to regulate", committed=False)
        genome_params = [getattr(model, name) for name in GENOME_TENSORS]
        if self._sges is None:
            self._sges = SelfGuidedES(
                genome_params, sigma=sigma, lr=step_size * sigma, weight_decay=1e-3, seed=self._seed
            )
        else:
            self._sges.reset_params(genome_params)
            self._sges.sigma = sigma
            self._sges.lr = step_size * sigma

        res = self._sges.step(lambda: self.fitness(model, batch), n_pairs=max(1, population // 2), verify_commit=True)
        if res.committed:
            return EvolutionReport(
                f"SGES committed (alpha={res.alpha:.2f}, sub={res.subspace_dim})",
                res.base_fitness,
                res.after_fitness,
                committed=True,
            )
        return EvolutionReport(
            f"SGES no improvement, rolled back (alpha={res.alpha:.2f})",
            res.base_fitness,
            res.base_fitness,
            committed=False,
        )

    @torch.no_grad()
    def metabolize(self, model: SOMAOrganism, shares: torch.Tensor) -> None:
        """Update usage statistics from the current shares `(K,)`."""
        shares = shares.to(model.cell_alive_ema)
        model.cell_alive_ema.mul_(0.96).add_(0.04 * shares)
        target = (shares * model.num_cells).clamp(0.10, 2.50)
        model.cell_atp.add_(0.01 * (target - model.cell_atp))

    @torch.no_grad()
    def metabolize_rl(
        self,
        model: SOMAOrganism,
        alive_weights: Optional[torch.Tensor],
        advantages: torch.Tensor,
        response_mask: torch.Tensor,
    ) -> None:
        """Counterfactual RL ATP metabolism: cells earn ATP when participating in winning rollouts (`adv > 0`)."""
        if model.num_cells < 2 or alive_weights is None:
            return
        w = alive_weights.detach().float()
        mask = response_mask.detach().float().unsqueeze(1)
        cell_part = (w * mask).sum(dim=-1) / mask.sum(dim=-1).clamp(min=1.0)
        shares = cell_part.mean(dim=0).to(model.cell_alive_ema)
        adv = advantages.detach().float().unsqueeze(1)
        rl_credit = (adv * cell_part).mean(dim=0).to(model.cell_atp)

        model.cell_alive_ema.mul_(0.94).add_(0.06 * shares)
        target = (shares * model.num_cells + 0.60 * model.num_cells * rl_credit).clamp(0.05, 2.50)
        model.cell_atp.add_(0.05 * (target - model.cell_atp))

    @torch.no_grad()
    def apoptosis(self, model: SOMAOrganism) -> Optional[EvolutionReport]:
        """Prune/rebirth a daughter that is starved in usage/RL-ATP OR topologically isolated by GNG edge aging."""
        if model.num_cells < 3:
            return None
        relative = model.cell_alive_ema[1:] * model.num_cells
        atp = model.cell_atp[1:]
        degrees = model.gng_edges[1:].sum(dim=-1)  # (K-1,)

        # A daughter dies if (a) starved in usage/ATP, or (b) completely disconnected (degree=0) with low share
        health = torch.minimum(relative, atp)
        isolated = (degrees == 0) & (relative < 0.50)
        if bool(isolated.any()):
            iso_scores = torch.where(isolated, health, torch.full_like(health, 1e6))
            victim = int(iso_scores.argmin()) + 1
            reason = f"GNG-isolated (deg=0, share={float(relative[victim - 1]):.0%})"
        else:
            victim = int(health.argmin()) + 1
            rel_level = float(relative[victim - 1])
            atp_level = float(atp[victim - 1])
            if rel_level >= STARVATION_LEVEL and atp_level >= 0.25:
                return None
            reason = f"starved (share={rel_level:.0%}, atp={atp_level:.2f})"

        # Prefer highest-error or highest-ATP living donor
        donor_scores = model.cell_atp.clone()
        donor_scores[victim] = -1e9
        donor = int(donor_scores.argmax())
        rebirth_cell(model, victim, donor, seed=self.rng.randrange(1 << 30))
        return EvolutionReport(f"C{victim} {reason} -> reborn from C{donor}", cell=victim)
