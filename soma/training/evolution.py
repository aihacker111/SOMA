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

    @torch.no_grad()
    def fitness(self, model: SOMAOrganism, batch: Batch) -> float:
        """Deterministic multi-objective score, higher is better."""
        was_training = model.training
        model.eval()
        try:
            with autocast_context(self.runtime):
                out = model(batch.inputs, target_ids=batch.targets, enable_knockout=False)
            return (
                -float(out.final_lm_loss) - 0.15 * out.fp_residual + 0.12 * out.mi_xc - 0.15 * float(out.diff_loss)
            )
        finally:
            model.train(was_training)

    @torch.no_grad()
    def tournament_mitosis(
        self, model: SOMAOrganism, batch: Batch, candidates: int = 4, mutation_std: float = 0.025,
        parent: Optional[int] = None,
    ) -> Tuple[EvolutionReport, ParamRemap]:
        """Grow one cell and keep the fittest of several mutated newborns."""
        if parent is None:
            parent = int(model.cell_atp.argmax())
        before = self.fitness(model, batch)
        seed = self.rng.randrange(1 << 30)
        cell, remap = bud_cell(model, parent, mutation_std=mutation_std, seed=seed)

        best, best_fitness = read_cell(model, cell), self.fitness(model, batch)
        scores = [best_fitness]
        for i in range(1, max(1, candidates)):
            child = make_child(model, parent, mutation_std, seed=seed + i)
            write_cell(model, cell, child)
            scores.append(self.fitness(model, batch))
            if scores[-1] > best_fitness:
                best, best_fitness = child, scores[-1]
        write_cell(model, cell, best)
        details = f"C{parent} -> C{cell} | candidates: {', '.join(f'{s:.4f}' for s in scores)}"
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
        """Update usage statistics from the current shares `(K,)`.

        ATP drifts towards each cell's share relative to a fair one: 1.0 means it pulls its weight. It does not
        depend on the loss, which is common to all cells and says nothing about any of them.
        """
        shares = shares.to(model.cell_alive_ema)
        model.cell_alive_ema.mul_(0.96).add_(0.04 * shares)
        target = (shares * model.num_cells).clamp(0.10, 2.50)
        model.cell_atp.add_(0.01 * (target - model.cell_atp))

    @torch.no_grad()
    def apoptosis(self, model: SOMAOrganism) -> Optional[EvolutionReport]:
        """Replace the weakest daughter if it starves. The mother cell is protected."""
        if model.num_cells < 3:
            return None
        relative = model.cell_alive_ema[1:] * model.num_cells
        victim = int(relative.argmin()) + 1
        level = float(relative[victim - 1])
        if level >= STARVATION_LEVEL:
            return None
        donor = int(model.cell_atp.argmax())
        donor = 0 if donor == victim else donor
        rebirth_cell(model, victim, donor, seed=self.rng.randrange(1 << 30))
        return EvolutionReport(f"C{victim} starved at {level:.0%} of a fair share -> reborn from C{donor}", cell=victim)
