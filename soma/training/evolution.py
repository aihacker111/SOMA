"""Outer evolutionary loop: tournament mitosis, antithetic evolution strategies, metabolism and apoptosis."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch

from ..core import SOMAOrganism
from ..core.morphogenesis import GENOME_TENSORS, ParamRemap, bud_cell, make_child, read_cell, rebirth_cell, write_cell
from ..corpus.loaders import Batch
from ..utils import RuntimeDevice, autocast_context

Genome = List[torch.Tensor]

# A daughter starves when its long-run share falls below this fraction of a fair share (4% at K=4)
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
        self._torch_rng = torch.Generator().manual_seed(seed)

    @staticmethod
    def _fitness_from_metrics(lm: float, fp: float, mi: float, diff: float) -> float:
        return -lm - 0.15 * fp + 0.12 * mi - 0.15 * diff

    @staticmethod
    def _fitness_from_output(out) -> float:
        return CorticalEvolutionEngine._fitness_from_metrics(
            float(out.final_lm_loss), out.fp_residual, out.mi_xc, float(out.diff_loss)
        )

    @staticmethod
    def _chunk_size(model: SOMAOrganism, batch: Batch) -> int:
        bsz, seq_len = batch.inputs.shape
        if model.num_cells > 1 or seq_len >= 512:
            return min(bsz, 2)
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
        """Deterministic multi-objective score (chunked at K>1 / long seq to stay low-VRAM), higher is better."""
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

    def _score_mother_newborn(self, model: SOMAOrganism, cell: int, batch: Batch) -> Tuple[float, float]:
        """Compute `(rank_score, fitness)` in chunked low-VRAM passes for a newborn budding from Mother.

        Because `cell_col_delta[cell]` and `cell_persona[cell]` start cloned from Mother for exact newborn
        invariance, forward logits are identical across candidates. Adding the GradMax RMS w.r.t. those
        newborn epigenetic parameters measures how strongly each candidate's orthogonal `morphogen_dna`
        routes high-signal niche tokens onto the 8 cortical columns on `batch`.
        """
        was_training = model.training
        model.eval()
        bsz = batch.inputs.shape[0]
        mb = self._chunk_size(model, batch)
        lm_acc = fp_acc = mi_acc = diff_acc = 0.0
        targets = (model.cell_col_delta, model.cell_persona)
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
        """Grow one cell and keep the fittest of several mutated newborns."""
        if parent is None:
            parent = int(model.cell_atp.argmax())
        before = self.fitness(model, batch)
        existing_dna = model.morphogen_dna.detach().clone()
        seed = self.rng.randrange(1 << 30)
        cell, remap = bud_cell(model, parent, label=label, mutation_std=mutation_std, seed=seed)

        def score_candidate() -> Tuple[float, float]:
            if parent == 0 and mutation_std > 0.0:
                return self._score_mother_newborn(model, cell, batch)
            fit = self.fitness(model, batch)
            return fit, fit

        best = read_cell(model, cell)
        best_rank, best_fitness = score_candidate()
        scores = [best_fitness]
        for i in range(1, max(1, candidates)):
            child = make_child(model, parent, mutation_std, seed=seed + i, existing_dna=existing_dna)
            write_cell(model, cell, child)
            rank, fit = score_candidate()
            scores.append(fit)
            if rank > best_rank:
                best, best_rank, best_fitness = child, rank, fit
        write_cell(model, cell, best)
        tag = f"({label})" if label else ""
        details = f"C{parent} -> C{cell}{tag} | candidates: {', '.join(f'{s:.4f}' for s in scores)}"
        return EvolutionReport(details, before, best_fitness, cell=cell), remap

    @torch.no_grad()
    def evolve_genome(
        self, model: SOMAOrganism, batch: Batch, population: int = 6, sigma: float = 0.04, step_size: float = 0.25
    ) -> EvolutionReport:
        """One antithetic NES step on the regulatory genome, committed only if fitness improves on `batch`."""
        if model.num_cells < 2:
            return EvolutionReport("skipped: a single cell has nothing to regulate", committed=False)
        base: Genome = [getattr(model, name).detach().clone() for name in GENOME_TENSORS]

        def load(genome: Genome) -> None:
            for name, value in zip(GENOME_TENSORS, genome):
                getattr(model, name).copy_(value)

        def evaluate(genome: Genome) -> float:
            load(genome)
            return self.fitness(model, batch)

        base_fitness = evaluate(base)
        trials: List[Tuple[float, Genome, Genome]] = []  # (fitness, noise, genome)
        for _ in range(max(1, population // 2)):
            noise = [torch.randn(t.shape, generator=self._torch_rng).to(t) for t in base]
            for sign in (1.0, -1.0):
                signed = [sign * n for n in noise]
                genome = [b + sigma * n for b, n in zip(base, signed)]
                trials.append((evaluate(genome), signed, genome))

        options: Dict[str, Tuple[float, Genome]] = {"best individual": max(((f, g) for f, _, g in trials), key=lambda t: t[0])}
        scores = torch.tensor([f for f, _, _ in trials])
        spread = float(scores.std(unbiased=False))
        if spread > 1e-6:
            advantage = ((scores - scores.mean()) / spread).tolist()
            scale = step_size / (len(trials) * sigma)
            step = [
                sum(a * noise[i] for a, (_, noise, _) in zip(advantage, trials)) * scale for i in range(len(base))
            ]
            genome = [b + s.clamp(-0.25, 0.25) for b, s in zip(base, step)]
            options["gradient step"] = (evaluate(genome), genome)

        name, (fitness, genome) = max(options.items(), key=lambda kv: kv[1][0])
        if fitness > base_fitness + 1e-5:
            load(genome)
            return EvolutionReport(f"{name} committed", base_fitness, fitness)
        load(base)
        return EvolutionReport("no improvement, rolled back", base_fitness, base_fitness, committed=False)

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
        w = alive_weights.detach().float()                                  # (B, K, T)
        mask = response_mask.detach().float().unsqueeze(1)                  # (B, 1, T)
        cell_part = (w * mask).sum(dim=-1) / mask.sum(dim=-1).clamp(min=1.0)  # (B, K)
        shares = cell_part.mean(dim=0).to(model.cell_alive_ema)
        adv = advantages.detach().float().unsqueeze(1)                      # (B, 1)
        rl_credit = (adv * cell_part).mean(dim=0).to(model.cell_atp)        # (K,)

        model.cell_alive_ema.mul_(0.94).add_(0.06 * shares)
        target = (shares * model.num_cells + 0.60 * model.num_cells * rl_credit).clamp(0.05, 2.50)
        model.cell_atp.add_(0.05 * (target - model.cell_atp))

    @torch.no_grad()
    def apoptosis(self, model: SOMAOrganism) -> Optional[EvolutionReport]:
        """Replace the weakest daughter if it starves in usage or RL ATP. The mother cell is protected."""
        if model.num_cells < 3:
            return None
        relative = model.cell_alive_ema[1:] * model.num_cells
        atp = model.cell_atp[1:]
        # Pick the daughter with lowest health = min(relative_share, atp)
        health = torch.minimum(relative, atp)
        victim = int(health.argmin()) + 1
        rel_level = float(relative[victim - 1])
        atp_level = float(atp[victim - 1])
        if rel_level >= STARVATION_LEVEL and atp_level >= 0.25:
            return None
        donor = int(model.cell_atp.argmax())
        donor = 0 if donor == victim else donor
        rebirth_cell(model, victim, donor, seed=self.rng.randrange(1 << 30))
        return EvolutionReport(
            f"C{victim} starved (share={rel_level:.0%}, atp={atp_level:.2f}) -> reborn from C{donor}", cell=victim
        )
