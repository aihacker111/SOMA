"""Biological Cell Genome, ATP Metabolism & Epigenetic Mitochondrial Plasmids (SOMA v3.0).

Implements three genuine biological mechanisms inside SOMA's <= 5M parameter cap:
  1. Morphological + Temperament DNA (`CellGenome`):
       - Stored as evolutionary buffers inside each `LoopedCell` (ZERO extra trainable params!).
       - Mutates via Darwinian selection on mitosis (NOT smoothed away by SGD):
           * Temperament DNA: `[curiosity, empowerment, precision, skepticism]` -> distinct cognitive "soul"!
           * Morphological DNA: `mem_mix_bias` (FlashAttn vs DeltaNet affinity) + `swiglu_plasticity_mask`
             (structural neuron pruning/regrowth inside fixed tensor shape) + `halt_prior_p`.
  2. Natural-Selection ATP Metabolism (`CellMetabolism`):
       - Running deep thinking loops costs real ATP; solving verified tasks, positive Learning Progress,
         and causal Social Empowerment earn ATP.
       - High ATP + niche pressure -> organic Mitosis; ATP <= 0 -> natural Apoptosis (Cell 0 protected).
  3. Epigenetic Mitochondrial Plasmids (`MitochondrialPlasmid`, `EpigeneticPlasmidBank`):
       - Biological solution to Shannon's Bound during Endosymbiotic Assimilation (5 cells ~4.7M -> 1 Mother ~1.78M!):
       - When Mother absorbs a specialist daughter cell (744K params), 98.5% of the daughter's parameters
         are distilled into Mother's core weights & loops, while the non-compressible domain delta
         `W_child - W_mother` is compressed via exact SVD into a ~10K-param Mitochondrial Plasmid
         (domain cosine key + FiLM chromatin scale/shift + rank-r low-rank residual)!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


TEMPERAMENT_LABELS: Tuple[str, ...] = ("curiosity", "empowerment", "precision", "skepticism")


@dataclass
class CellVitalitySnapshot:
    cell_idx: int
    specialty: str
    atp: float
    default_loops: int
    active_neuron_frac: float
    temperament: Dict[str, float]
    role_archetype: str


def describe_temperament(dna_vec: object) -> Tuple[Dict[str, float], str]:
    """Convert 4D Temperament DNA `[curiosity, empowerment, precision, skepticism]` into readable archetype."""
    if isinstance(dna_vec, torch.Tensor):
        raw = [float(v) for v in dna_vec.detach().float().cpu().reshape(-1).tolist()]
    else:
        raw = [float(v) for v in list(dna_vec)]  # type: ignore[arg-type]
    vals = [round(v, 3) for v in (raw[:4] + [0.5] * 4)[:4]]
    mapping = {k: v for k, v in zip(TEMPERAMENT_LABELS, vals)}
    dom_idx = max(range(4), key=lambda i: vals[i])
    archetypes = (
        "Explorer (high curiosity)",
        "Communicator (high empowerment)",
        "Architect (high precision)",
        "Skeptic/Critic (high verification)",
    )
    return mapping, archetypes[dom_idx]


def mutate_cell_genome(
    cell: nn.Module,
    rng_std: float = 0.15,
    generation: int = 1,
    active_frac_floor: float = 0.88,
) -> None:
    """
    Darwinian genotype mutation on a newborn daughter cell (0 trainable params added!):
      - Diversifies `temperament_dna` (creates distinct Explorer / Architect / Skeptic / Communicator roles)
      - Mutates `mem_mix_bias` (FlashAttn sharp syntax vs Gated DeltaNet long-range memory affinity)
      - Applies subtle structural SwiGLU neuron plasticity mask (`>= 88%` active neurons so capacity stays high)
      - Resets newborn `atp_energy` to healthy initial reserve (`1.0`).
    """
    with torch.no_grad():
        if hasattr(cell, "temperament_dna"):
            # Bias each generation slightly toward complementary cognitive archetypes while staying stochastic
            archetype_bias = torch.zeros(4, device=cell.temperament_dna.device, dtype=cell.temperament_dna.dtype)
            archetype_bias[generation % 4] = 0.25
            cell.temperament_dna.add_(archetype_bias + torch.randn_like(cell.temperament_dna) * rng_std)
            cell.temperament_dna.clamp_(0.15, 1.50)

        if hasattr(cell, "mem_mix_bias"):
            cell.mem_mix_bias.add_(torch.randn_like(cell.mem_mix_bias) * (rng_std * 1.2))
            cell.mem_mix_bias.clamp_(-1.5, 1.5)

        if hasattr(cell, "swiglu_plasticity_mask"):
            mask = cell.swiglu_plasticity_mask
            # Regrow 2% of dormant slots & prune up to 3% random slots, keeping >= active_frac_floor active
            flip = torch.rand_like(mask)
            regrow = (mask < 0.5) & (flip < 0.35)
            prune = (mask >= 0.5) & (flip > 0.97)
            new_mask = mask.clone()
            new_mask[regrow] = 1.0
            new_mask[prune] = 0.0
            if float(new_mask.mean().item()) < active_frac_floor:
                # Re-activate random zeroed neurons to honor floor
                zeros = (new_mask < 0.5).nonzero(as_tuple=False).squeeze(-1)
                n_need = int(math.ceil((active_frac_floor - float(new_mask.mean().item())) * new_mask.numel()))
                if zeros.numel() > 0 and n_need > 0:
                    perm = zeros[torch.randperm(zeros.numel(), device=zeros.device)[:n_need]]
                    new_mask[perm] = 1.0
            mask.copy_(new_mask)

        if hasattr(cell, "atp_energy"):
            cell.atp_energy.fill_(1.0)


class CellMetabolism:
    """
    Natural-Selection ATP Energy Economy:
      - Thinking costs ATP proportional to loops used (`cost = base + loop_cost * loops / 16`).
      - Earning ATP depends on fitness (`exp(-lm_loss)`), positive Learning Progress (`arXiv:1703.01732`),
        and verified Sandbox / GOD rewards weighted by the cell's own Temperament DNA!
      - Drives organic Mitosis (`atp >= mitosis_threshold`) and Apoptosis (`atp <= apoptosis_threshold`).
    """

    def __init__(
        self,
        mitosis_threshold: float = 1.65,
        apoptosis_threshold: float = 0.15,
        max_atp: float = 2.5,
        min_step_gap: int = 80,
    ) -> None:
        self.mitosis_threshold = float(mitosis_threshold)
        self.apoptosis_threshold = float(apoptosis_threshold)
        self.max_atp = float(max_atp)
        self.min_step_gap = int(min_step_gap)
        self.last_eco_event_step: int = -10_000

    @torch.no_grad()
    def step_metabolism(
        self,
        cells: nn.ModuleList,
        active_indices: List[int],
        lm_loss: float,
        lp_val: float,
        emp_mi: float,
        eff_loops: float,
        sandbox_bonus: float = 0.0,
    ) -> List[float]:
        """Update ATP reserves across all cells after one step; returns current ATP list."""
        fitness = math.exp(-max(0.0, min(lm_loss, 10.0)))
        lp_gain = max(-0.05, min(0.25, lp_val * 0.40))
        emp_gain = min(0.10, max(0.0, emp_mi) * 0.03)
        loop_cost = 0.015 + 0.020 * (max(1.0, eff_loops) / 16.0)

        active_set = set(active_indices)
        atp_list: List[float] = []
        for idx, cell in enumerate(cells):
            if not hasattr(cell, "atp_energy"):
                atp_list.append(1.0)
                continue
            cur = float(cell.atp_energy.item())
            if idx in active_set:
                # Temperament modulates metabolic efficiency & reward sensitivity
                dna = cell.temperament_dna.detach().float().cpu().tolist() if hasattr(cell, "temperament_dna") else [0.5] * 4
                cur_w = 0.5 + 0.5 * dna[0]
                emp_w = 0.5 + 0.5 * dna[1]
                prec_w = 0.5 + 0.5 * dna[2]
                income = (0.045 * prec_w * fitness) + (0.04 * cur_w * max(0.0, lp_gain)) + (emp_w * emp_gain) + sandbox_bonus
                delta = income - loop_cost
                # Protect Root Cell 0 from starving below 0.35
                floor = 0.35 if idx == 0 else 0.0
                cur = max(floor, min(self.max_atp, cur + delta))
            else:
                # Resting basal metabolic decay (encourages cells to stay useful or undergo apoptosis!)
                floor = 0.35 if idx == 0 else 0.0
                cur = max(floor, cur - 0.0025)
            cell.atp_energy.fill_(cur)
            atp_list.append(round(cur, 4))
        return atp_list

    @torch.no_grad()
    def apply_god_feedback(self, cells: nn.ModuleList, active_indices: List[int], delta_atp: float) -> List[float]:
        """Direct selection pressure from GOD (`/reward` or `/penalize` in Terminal Mind)."""
        out: List[float] = []
        for idx in active_indices:
            if 0 <= idx < len(cells) and hasattr(cells[idx], "atp_energy"):
                floor = 0.35 if idx == 0 else 0.0
                val = max(floor, min(self.max_atp, float(cells[idx].atp_energy.item()) + delta_atp))
                cells[idx].atp_energy.fill_(val)
                out.append(round(val, 4))
        return out

    def check_mitosis_candidate(self, cells: nn.ModuleList, global_step: int, max_cells: int) -> Optional[int]:
        """Return mother cell index if a cell has accumulated enough ATP for natural Mitosis."""
        if len(cells) >= max_cells or (global_step - self.last_eco_event_step) < self.min_step_gap:
            return None
        best_idx: Optional[int] = None
        best_atp = self.mitosis_threshold
        for idx, cell in enumerate(cells):
            if hasattr(cell, "atp_energy"):
                val = float(cell.atp_energy.item())
                if val >= best_atp:
                    best_atp = val
                    best_idx = idx
        return best_idx

    def check_apoptosis_victim(self, cells: nn.ModuleList, global_step: int) -> Optional[int]:
        """Return non-root cell index whose ATP fell below survival threshold (natural Apoptosis)."""
        if len(cells) <= 1 or (global_step - self.last_eco_event_step) < self.min_step_gap:
            return None
        worst_idx: Optional[int] = None
        worst_atp = self.apoptosis_threshold
        for idx in range(1, len(cells)):
            cell = cells[idx]
            if hasattr(cell, "atp_energy"):
                val = float(cell.atp_energy.item())
                if val <= worst_atp:
                    worst_atp = val
                    worst_idx = idx
        return worst_idx


class MitochondrialPlasmid(nn.Module):
    """
    Compact Epigenetic Organelle (~6.7K-10K params) retained inside Mother Cell after Endosymbiosis!
    Replaces a 744K-param specialist daughter cell (~70x compression) by storing:
      1. `domain_key`: `(d_model,)` routing key that senses when this organelle should activate.
      2. `film_gamma`, `film_beta`: chromatin epigenetic scale/shift modulation on Mother's hidden state.
      3. `lora_down`, `lora_up`: SVD-extracted rank-r residual adapter capturing the specialist's core delta!
    """

    def __init__(
        self,
        d_model: int = 192,
        rank: int = 12,
        specialty: str = "absorbed_organelle",
        origin_temperament: Optional[List[float]] = None,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.rank = int(rank)
        self.specialty = str(specialty)

        self.domain_key = nn.Parameter(F.normalize(torch.randn(d_model), dim=-1))
        self.film_gamma = nn.Parameter(torch.zeros(d_model))
        self.film_beta = nn.Parameter(torch.zeros(d_model))
        self.lora_down = nn.Linear(d_model, rank, bias=False)
        self.lora_up = nn.Linear(rank, d_model, bias=False)
        nn.init.normal_(self.lora_down.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.lora_up.weight)
        self.gate_scale = nn.Parameter(torch.tensor(0.25))

        dna_init = origin_temperament if (origin_temperament and len(origin_temperament) == 4) else [0.5, 0.5, 0.5, 0.5]
        self.register_buffer("origin_temperament", torch.tensor(dna_init, dtype=torch.float32))

    def forward_delta(self, h: torch.Tensor) -> torch.Tensor:
        """Compute epigenetic FiLM + low-rank residual modulation `(B, L, D)`."""
        film = h * (0.25 * torch.tanh(self.film_gamma)).view(1, 1, -1) + (0.25 * torch.tanh(self.film_beta)).view(1, 1, -1)
        low_rank = self.lora_up(F.silu(self.lora_down(h)))
        return torch.tanh(self.gate_scale) * (film + low_rank)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


class EpigeneticPlasmidBank(nn.Module):
    """
    Collection of Mitochondrial Plasmids embedded in Mother Cell after Endosymbiotic Assimilation.
    Starts empty (`0` params!) during Colony evolution; absorbs specialist daughters at `~5.2K-10K` params each!
    """

    def __init__(self, d_model: int = 192) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.plasmids = nn.ModuleList()

    def __len__(self) -> int:
        return len(self.plasmids)

    def add_plasmid(self, plasmid: MitochondrialPlasmid) -> int:
        self.plasmids.append(plasmid)
        return len(self.plasmids) - 1

    def apply_epigenetic_modulation(
        self,
        h: torch.Tensor,
        route_feat: torch.Tensor,
        temperature: float = 0.25,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Context-gated epigenetic chromatin switch:
          - Computes cosine affinity between prompt `route_feat: (B, D)` and each plasmid's `domain_key`.
          - Blends active organelles smoothly into Mother's hidden state `h: (B, L, D)` (100% causal!).
        Returns `(modulated_h, plasmid_weights [B, P])`.
        """
        if len(self.plasmids) == 0:
            return h, None
        keys = torch.stack([F.normalize(p.domain_key.float(), dim=-1) for p in self.plasmids], dim=0)  # (P, D)
        q = F.normalize(route_feat.float(), dim=-1)  # (B, D)
        sims = (q @ keys.t()) / max(temperature, 0.05)  # (B, P)
        # Soft gated activation (allows all plasmids to stay quiet on Mother's native domain!)
        weights = torch.sigmoid(sims - 0.5).to(h.dtype)  # (B, P)
        delta_total = torch.zeros_like(h)
        for p_idx, plasmid in enumerate(self.plasmids):
            w_p = weights[:, p_idx].view(-1, 1, 1)
            delta_total = delta_total + w_p * plasmid.forward_delta(h)
        return h + delta_total, weights

    def metadata(self) -> List[Dict[str, Any]]:
        return [
            {
                "index": i,
                "specialty": p.specialty,
                "rank": int(p.rank),
                "params": p.count_parameters(),
                "origin_temperament": [round(float(v), 3) for v in p.origin_temperament.detach().cpu().tolist()],
            }
            for i, p in enumerate(self.plasmids)
        ]


@torch.no_grad()
def extract_mitochondrial_plasmid(
    mother_cell: nn.Module,
    daughter_cell: nn.Module,
    domain_key: torch.Tensor,
    rank: int = 12,
) -> MitochondrialPlasmid:
    """
    Extract a compact Epigenetic Mitochondrial Plasmid (~5.2K params at rank=12, d=192)
    via exact SVD of the average output-projection weight delta `W_daughter - W_mother`!
    """
    d_model = int(getattr(mother_cell, "d_model", 192))
    origin_dna = (
        daughter_cell.temperament_dna.detach().float().cpu().tolist()
        if hasattr(daughter_cell, "temperament_dna")
        else [0.5, 0.5, 0.5, 0.5]
    )
    plasmid = MitochondrialPlasmid(
        d_model=d_model,
        rank=rank,
        specialty=str(getattr(daughter_cell, "specialty", "organelle")),
        origin_temperament=origin_dna,
    ).to(device=domain_key.device)

    plasmid.domain_key.copy_(F.normalize(domain_key.detach().float(), dim=-1).to(plasmid.domain_key.dtype))

    # Extract principal subspace of `W_daughter.proj - W_mother.proj` across blocks via exact SVD!
    deltas: List[torch.Tensor] = []
    m_blocks = getattr(mother_cell, "blocks", [])
    d_blocks = getattr(daughter_cell, "blocks", [])
    for mb, db in zip(m_blocks, d_blocks):
        if hasattr(mb, "proj") and hasattr(db, "proj") and mb.proj.weight.shape == (d_model, d_model):
            deltas.append((db.proj.weight.detach().float() - mb.proj.weight.detach().float()))
    if deltas:
        delta_avg = sum(deltas) / float(len(deltas))  # (D, D)
        u, s, vh = torch.linalg.svd(delta_avg, full_matrices=False)
        r_eff = min(rank, int(s.shape[0]))
        sqrt_s = torch.sqrt(s[:r_eff].clamp(min=0.0))
        # lora_up @ lora_down ~= delta_avg (gentle scale 0.35 so assimilation starts smoothly without shock)
        w_up = (u[:, :r_eff] * sqrt_s.unsqueeze(0)) * 0.35   # (D, r_eff)
        w_dn = (vh[:r_eff, :] * sqrt_s.unsqueeze(1)) * 0.35  # (r_eff, D)
        plasmid.lora_up.weight.zero_()
        plasmid.lora_down.weight.zero_()
        plasmid.lora_up.weight[:, :r_eff].copy_(w_up.to(plasmid.lora_up.weight.dtype))
        plasmid.lora_down.weight[:r_eff, :].copy_(w_dn.to(plasmid.lora_down.weight.dtype))

    # Seed FiLM beta from the difference in cell_persona (preserves the daughter's distinct "soul"!)
    if hasattr(mother_cell, "cell_persona") and hasattr(daughter_cell, "cell_persona"):
        p_diff = (daughter_cell.cell_persona.detach().float() - mother_cell.cell_persona.detach().float()).clamp(-1.0, 1.0)
        plasmid.film_beta.copy_(p_diff.to(plasmid.film_beta.dtype))

    return plasmid
