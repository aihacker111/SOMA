"""SOMA v8.2 PA2 Outer Evolutionary Loop: GNG Mitosis, SGES, Metabolism, Apoptosis & Plasmid Horizontal Gene Transfer.

Orbiting Cortical Plasmid economy (PA2):
  - `plasmid_taylor_credit`: first-order counterfactual "how much loss would rise if plasmid (c, p) vanished"
    `L(U_cp = 0) - L ~= -<dL/dU_cp, U_cp>` (Molchanov et al. 2017), read for free from the backward pass.
  - Stage 2 `metabolize_plasmids`: ATP from usage share + normalized Taylor loss-reduction credit.
  - Stage 3 `metabolize_plasmids_rl`: Counterfactual RL ATP from advantage-weighted participation
    (+ Taylor credit of the policy loss when gradients exist).
  - Forward-only (SGES) `score_plasmids_counterfactual`: exact knock-out fitness deltas per plasmid.
  - `horizontal_gene_transfer`: weakest plasmid `(c_dst, p_weak)` receives a mutated copy of the strongest plasmid
    `(c_src, p_star)` of a GNG neighbor, guarded by an Anti-Clone cosine check and a no-regression tournament.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F

from ..core import SOMAOrganism
from ..core.morphogenesis import (
    GENOME_TENSORS,
    ParamRemap,
    PlasmidGenes,
    bud_cell,
    has_plasmids,
    make_child,
    read_cell,
    read_plasmid,
    rebirth_cell,
    transfer_plasmid,
    write_cell,
    write_plasmid,
)
from ..core.workspace import select_gng_parent_and_neighbor
from ..corpus.loaders import Batch
from ..utils import RuntimeDevice, autocast_context
from .sges import SelfGuidedES

# A daughter starves when its long-run share falls below this fraction of a fair share
STARVATION_LEVEL = 0.16
# Orbiting plasmid economy
PLASMID_ATP_RATE = 0.05        # EMA rate of plasmid ATP towards its per-step target
PLASMID_ATP_RANGE = (0.05, 2.50)
HGT_WEAK_LEVEL = 0.85          # only a plasmid below this ATP (1.0 = fair) is replaced by HGT
HGT_DONOR_MARGIN = 0.10        # a donor plasmid must beat the weak one by at least this much ATP
HGT_ANTI_CLONE_COS = 0.80      # skip a donor whose orbit key is this close to a resident plasmid of the host


@dataclass
class EvolutionReport:
    details: str
    fitness_before: float = 0.0
    fitness_after: float = 0.0
    committed: bool = True
    cell: Optional[int] = None
    plasmid: Optional[int] = None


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

    # ------------------------------------------------------------------ PA2 Orbiting Plasmid economy & HGT

    @staticmethod
    @torch.no_grad()
    def plasmid_taylor_credit(model: SOMAOrganism) -> Optional[torch.Tensor]:
        """`(K, M)` first-order counterfactual loss reduction of every plasmid, from the CURRENT `.grad`.

        Removing plasmid `(c, p)` means `U_cp -> 0`, so `L(U=0) - L(U) ~= -<dL/dU_cp, U_cp>`: positive values mean
        the plasmid lowers the loss. Call it after `scaler.unscale_` and before `optimizer.step()` / `zero_grad`.
        Returns `None` when there are no plasmids, no gradient yet, or a non-finite gradient (skipped AMP step).
        """
        if not has_plasmids(model) or model.plasmid_up.grad is None:
            return None
        credit = -(model.plasmid_up.grad.detach().float() * model.plasmid_up.detach().float()).sum(dim=(-1, -2))
        if not bool(torch.isfinite(credit).all()):
            return None
        return credit

    @staticmethod
    @torch.no_grad()
    def plasmid_shares(plasmid_weights: Optional[torch.Tensor], token_mask: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        """`(K, M)` share of routing mass per plasmid over valid tokens (sums to <= 1: RIM null-slot abstains)."""
        if plasmid_weights is None or plasmid_weights.ndim != 4:
            return None
        w = plasmid_weights.detach().float()
        if token_mask is None:
            mask = torch.ones((w.shape[0], w.shape[-1]), device=w.device, dtype=torch.float32)
        else:
            mask = token_mask.detach().float()[:, : w.shape[-1]]
        n_tok = mask.sum().clamp(min=1.0)
        return (w * mask[:, None, None, :]).sum(dim=(0, 3)) / n_tok

    @staticmethod
    def _normalized_credit(credit: torch.Tensor) -> torch.Tensor:
        return (credit / credit.abs().mean().clamp(min=1e-12)).clamp(-3.0, 3.0)

    @torch.no_grad()
    def metabolize_plasmids(
        self,
        model: SOMAOrganism,
        shares: Optional[torch.Tensor],
        credit: Optional[torch.Tensor] = None,
    ) -> None:
        """Stage 2 plasmid ATP: `target = 0.3 * min(rel_use, 1.5) + 0.7 * (1 + 0.6 * z_credit)`.

        `rel_use = share * K * M` (1.0 = fair share) and `z_credit` is the Taylor loss-reduction credit normalized
        by its mean magnitude, so a heavily used but harmful plasmid sinks fastest and a silent one drifts to ~0.7.
        """
        if not has_plasmids(model):
            return
        n = float(model.plasmid_atp.numel())
        if shares is not None:
            shares = shares.to(model.plasmid_usage_ema)
            model.plasmid_usage_ema.mul_(0.96).add_(0.04 * shares)
        else:
            shares = model.plasmid_usage_ema
        rel_use = (shares * n).clamp(0.0, 1.5)
        if credit is not None and credit.shape == model.plasmid_atp.shape:
            z = self._normalized_credit(credit.to(model.plasmid_atp))
            target = 0.3 * rel_use + 0.7 * (1.0 + 0.6 * z)
        else:
            target = rel_use
        target = target.clamp(*PLASMID_ATP_RANGE)
        model.plasmid_atp.add_(PLASMID_ATP_RATE * (target - model.plasmid_atp))

    @torch.no_grad()
    def metabolize_plasmids_rl(
        self,
        model: SOMAOrganism,
        plasmid_weights: Optional[torch.Tensor],
        advantages: torch.Tensor,
        response_mask: torch.Tensor,
        credit: Optional[torch.Tensor] = None,
    ) -> None:
        """Stage 3 Counterfactual RL ATP for plasmids (one level below `metabolize_rl`).

        `z_rl = K * M * mean_b(adv_b * part_bcp)` is the fair-share-normalized correlation between a plasmid's
        participation and the (group-standardized) GRPO advantage. Same scale as Stage 2:
        `target = 0.3 * min(rel_use, 1.5) + 0.7 * (1 + 0.6 * z_rl) [+ 0.3 * z_taylor]`, so a plasmid that carries
        losing rollouts sinks below an idle one, and one that carries winners rises above it. `credit` is the
        Taylor credit of the policy loss (causal first-order term), when gradients exist.
        """
        if not has_plasmids(model) or plasmid_weights is None:
            return
        w = plasmid_weights.detach().float()                                   # (B, K, M, T)
        mask = response_mask.detach().float()[:, : w.shape[-1]]
        part = (w * mask[:, None, None, :]).sum(dim=-1) / mask.sum(dim=-1).clamp(min=1.0)[:, None, None]
        shares = part.mean(dim=0).to(model.plasmid_usage_ema)
        adv = advantages.detach().float().to(part.device)[:, None, None]
        rl_credit = (adv * part).mean(dim=0).to(model.plasmid_atp)
        n = float(model.plasmid_atp.numel())

        model.plasmid_usage_ema.mul_(0.94).add_(0.06 * shares)
        rel_use = (shares.to(model.plasmid_atp) * n).clamp(0.0, 1.5)
        z_rl = (n * rl_credit).clamp(-3.0, 3.0)
        target = 0.3 * rel_use + 0.7 * (1.0 + 0.6 * z_rl)
        if credit is not None and credit.shape == model.plasmid_atp.shape:
            target = target + 0.30 * self._normalized_credit(credit.to(model.plasmid_atp))
        target = target.clamp(*PLASMID_ATP_RANGE)
        model.plasmid_atp.add_(PLASMID_ATP_RATE * (target - model.plasmid_atp))

    @torch.no_grad()
    def score_plasmids_counterfactual(self, model: SOMAOrganism, batch: Batch) -> Optional[torch.Tensor]:
        """Exact knock-out credit `(K, M)`: `fitness(all) - fitness(without plasmid c,p)` (forward-only, for SGES).

        Silent plasmids (`U_cp == 0`) contribute exactly nothing and are skipped (credit 0) to save forwards.
        """
        if not has_plasmids(model):
            return None
        base = self.fitness(model, batch)
        k_cells, m_pl = model.plasmid_atp.shape
        credit = torch.zeros((k_cells, m_pl), dtype=torch.float32)
        for c in range(k_cells):
            for p in range(m_pl):
                saved = model.plasmid_up[c, p].detach().clone()
                if float(saved.abs().max().item()) == 0.0:
                    continue
                model.plasmid_up[c, p] = 0.0
                try:
                    credit[c, p] = base - self.fitness(model, batch)
                finally:
                    model.plasmid_up[c, p] = saved
        return credit.to(model.plasmid_atp.device)

    @torch.no_grad()
    def metabolize_plasmids_counterfactual(self, model: SOMAOrganism, credit: Optional[torch.Tensor]) -> None:
        """Blend exact knock-out credit into plasmid ATP (one strong update: this is measured rarely)."""
        if not has_plasmids(model) or credit is None:
            return
        rel_use = (model.plasmid_usage_ema * float(model.plasmid_atp.numel())).clamp(0.0, 1.5)
        target = (0.3 * rel_use + 0.7 * (1.0 + 0.6 * self._normalized_credit(credit.to(model.plasmid_atp))))
        model.plasmid_atp.lerp_(target.clamp(*PLASMID_ATP_RANGE), 0.5)

    @torch.no_grad()
    def horizontal_gene_transfer(
        self,
        model: SOMAOrganism,
        batch: Batch,
        candidates: int = 2,
        mutation_std: float = 0.02,
        anti_clone_cos: float = HGT_ANTI_CLONE_COS,
        weak_level: float = HGT_WEAK_LEVEL,
        donor_margin: float = HGT_DONOR_MARGIN,
    ) -> Optional[EvolutionReport]:
        """Horizontal Gene Transfer of orbiting plasmids along GNG edges with Anti-Clone Guard + Tournament Verify.

        1. Weakest plasmid `(c_dst, p_weak) = argmin plasmid_atp` (must be below `weak_level`).
        2. Donors: plasmids of the GNG neighbors of `c_dst`, strongest ATP first (must beat the weak one by
           `donor_margin`). Anti-Clone Guard: skip a donor whose key has `cos > anti_clone_cos` with any OTHER
           resident plasmid of `c_dst`, so cells never collapse into copies of each other.
        3. Tournament Verify: `candidates` mutated copies (`mutation_std`) are scored on `batch`; the best one is
           committed only if fitness does not drop (`fitness_after >= fitness_before`), otherwise rolled back.
        Returns `None` only without plasmids or with K < 2 (skips are reported, uncommitted). On a commit, the caller clears the AdamW moments of
        `(report.cell, report.plasmid)` via `forget_plasmid` and the decode graphs.
        """
        if not has_plasmids(model) or model.num_cells < 2:
            return None
        atp = model.plasmid_atp.detach().float()
        k_cells, m_pl = atp.shape
        flat = int(atp.argmin().item())
        c_dst, p_weak = divmod(flat, m_pl)
        weak_atp = float(atp[c_dst, p_weak].item())
        if weak_atp >= weak_level:
            return EvolutionReport(
                f"HGT skipped: every plasmid is healthy (weakest P{c_dst}.{p_weak} atp={weak_atp:.2f} >= {weak_level:.2f})",
                committed=False, cell=c_dst, plasmid=p_weak,
            )
        neighbors = model.gng_edges[c_dst].nonzero(as_tuple=False).flatten().tolist()
        if not neighbors:
            return EvolutionReport(
                f"HGT skipped: weakest P{c_dst}.{p_weak} (atp={weak_atp:.2f}) has no GNG neighbor",
                committed=False, cell=c_dst, plasmid=p_weak,
            )

        donors: List[Tuple[float, int, int]] = sorted(
            (
                (float(atp[c, p].item()), int(c), p)
                for c in neighbors
                for p in range(m_pl)
                if float(atp[c, p].item()) >= weak_atp + donor_margin
            ),
            reverse=True,
        )
        others = [p for p in range(m_pl) if p != p_weak]
        resident = F.normalize(model.plasmid_key[c_dst, others].detach().float(), dim=-1) if others else None
        chosen: Optional[Tuple[float, int, int]] = None
        guarded = 0
        for cand in donors:
            _, c_src, p_src = cand
            if resident is not None:
                k_src = F.normalize(model.plasmid_key[c_src, p_src].detach().float(), dim=-1)
                if float((resident @ k_src).max().item()) > anti_clone_cos:
                    guarded += 1
                    continue
            chosen = cand
            break
        if chosen is None:
            why = f"anti-clone guard rejected {guarded} donor(s)" if guarded else "no stronger GNG-neighbor donor"
            return EvolutionReport(
                f"HGT skipped: weakest P{c_dst}.{p_weak} (atp={weak_atp:.2f}): {why}",
                committed=False, cell=c_dst, plasmid=p_weak,
            )

        src_atp, c_src, p_src = chosen
        before = self.fitness(model, batch)
        backup: Optional[PlasmidGenes] = None
        best: Optional[PlasmidGenes] = None
        best_fit = float("-inf")
        scores: List[float] = []
        base_seed = self.rng.randrange(1 << 30)
        for i in range(max(1, candidates)):
            prev = transfer_plasmid(model, c_src, p_src, c_dst, p_weak, mutation_std, seed=base_seed + i)
            if backup is None:
                backup = prev
            fit = self.fitness(model, batch)
            scores.append(fit)
            if fit > best_fit:
                best, best_fit = read_plasmid(model, c_dst, p_weak), fit
        assert backup is not None and best is not None

        tag = (
            f"P{c_src}.{p_src}(atp={src_atp:.2f}) -> P{c_dst}.{p_weak}(atp={weak_atp:.2f}) | "
            f"candidates: {', '.join(f'{s:.4f}' for s in scores)}"
        )
        if best_fit >= before:
            write_plasmid(model, c_dst, p_weak, best)
            return EvolutionReport(f"HGT {tag}", before, best_fit, committed=True, cell=c_dst, plasmid=p_weak)
        write_plasmid(model, c_dst, p_weak, backup)
        return EvolutionReport(f"HGT rolled back {tag}", before, before, committed=False, cell=c_dst, plasmid=p_weak)
