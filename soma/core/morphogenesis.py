"""Structural growth: mitosis (`K -> K+1`) and apoptosis/rebirth of DenseAM specialist daughter cells."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .graph import build_cortical_graph
from .organism import SOMAOrganism

ParamRemap = List[Tuple[nn.Parameter, nn.Parameter]]

GENOME_TENSORS = ("morphogen_dna", "epigenetic_genes", "alive_bias")
DAUGHTER_TENSORS = (
    "d_q_down", "d_q_up", "d_v_down", "d_v_up",
    "d_niche_xi", "d_niche_gate", "d_niche_beta", "d_persona",
)
_INPUT_SIDE = ("d_q_down", "d_v_down")


@dataclass
class CellGenes:
    morphogen_dna: torch.Tensor
    epigenetic_genes: torch.Tensor
    alive_bias: torch.Tensor
    d_q_down: torch.Tensor
    d_q_up: torch.Tensor
    d_v_down: torch.Tensor
    d_v_up: torch.Tensor
    d_niche_xi: torch.Tensor
    d_niche_gate: torch.Tensor
    d_niche_beta: torch.Tensor
    d_persona: torch.Tensor


def _slice_index(name: str, cell: int) -> int:
    return cell if name in GENOME_TENSORS else cell - 1


@torch.no_grad()
def read_cell(model: SOMAOrganism, cell: int) -> CellGenes:
    return CellGenes(
        **{f.name: getattr(model, f.name)[_slice_index(f.name, cell)].detach().clone() for f in fields(CellGenes)}
    )


@torch.no_grad()
def write_cell(model: SOMAOrganism, cell: int, genes: CellGenes) -> None:
    for f in fields(CellGenes):
        getattr(model, f.name)[_slice_index(f.name, cell)] = getattr(genes, f.name)


def _noise(gen: torch.Generator, like: torch.Tensor, std: float) -> torch.Tensor:
    return torch.randn(like.shape, generator=gen).to(like) * std


def _orthogonal_candidate_dna(existing: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Sample a random DNA vector orthogonal to every row in `existing`, scaled to norm 0.5."""
    dim = existing.shape[-1]
    vec = torch.randn(dim, generator=gen, dtype=torch.float32)
    if existing.numel() > 0 and existing.shape[0] < dim:
        basis, _ = torch.linalg.qr(existing.detach().float().cpu().T, mode="reduced")
        vec = vec - basis @ (basis.T @ vec)
    if vec.norm().item() < 1e-6:
        vec = torch.randn(dim, generator=gen, dtype=torch.float32)
    return (F.normalize(vec, dim=-1) * 0.5).to(existing)


@torch.no_grad()
def make_child(
    model: SOMAOrganism,
    parent: int,
    mutation_std: float,
    seed: int,
    output_scale: float = 1.0,
    existing_dna: Optional[torch.Tensor] = None,
) -> CellGenes:
    """Genes of a child of `parent` preserving exact newborn invariance when budding from Mother."""
    gen = torch.Generator().manual_seed(seed)
    dna = model.morphogen_dna[parent].detach().clone()
    genes = model.epigenetic_genes[parent].detach().clone()
    bias = model.alive_bias[parent].detach().clone()
    d = model.d_model
    d_niche_dim = model.d_niche_xi.shape[-1]

    if parent > 0:
        private = {name: getattr(model, name)[parent - 1].detach().clone() for name in DAUGHTER_TENSORS}
        if mutation_std > 0.0:
            dna = F.normalize(dna + _noise(gen, dna, 4.0 * mutation_std), dim=-1) * 0.5
            for name in _INPUT_SIDE:
                private[name] += _noise(gen, private[name], mutation_std)
            # Mutate prototypes at standard 1/sqrt(col_dim) scale (unit_rms is applied in forward)
            xi_mut = private["d_niche_xi"] + _noise(gen, private["d_niche_xi"], 2.0 * mutation_std / math.sqrt(d_niche_dim))
            private["d_niche_xi"] = F.normalize(xi_mut, dim=-1)
            private["d_niche_beta"] = private["d_niche_beta"] + _noise(gen, private["d_niche_beta"], mutation_std)
        for name in ("d_q_up", "d_v_up", "d_niche_gate"):
            private[name] *= output_scale
    else:
        # Standard 1/sqrt(d) fan-in scale while output projections (d_q_up, d_v_up, d_niche_gate, d_persona)
        # start at exact 0.0: preserves exact newborn invariance while giving 25x stronger initial gradients.
        init_std = 1.0 / math.sqrt(d)
        inv_sp = lambda v: math.log(math.expm1(max(v, 1e-4)))
        if model.cfg.dam_mode == "hybrid":
            b0 = [inv_sp(4.0), inv_sp(1.15)]
        elif model.cfg.dam_mode == "lse":
            b0 = [inv_sp(4.0)]
        else:
            b0 = [inv_sp(1.15)]
        private = {}
        for name in DAUGHTER_TENSORS:
            blank = getattr(model, name).new_zeros(getattr(model, name).shape[1:])
            if name in _INPUT_SIDE:
                private[name] = _noise(gen, blank, init_std)
            elif name == "d_niche_xi":
                private[name] = _noise(gen, blank, 1.0 / math.sqrt(d_niche_dim))
            elif name == "d_niche_beta":
                private[name] = torch.tensor(b0, dtype=torch.float32).to(blank)
            else:
                private[name] = blank  # d_q_up, d_v_up, d_niche_gate, d_persona == 0 -> exact mother clone!
        if mutation_std > 0.0:
            dna = _orthogonal_candidate_dna(
                model.morphogen_dna if existing_dna is None else existing_dna, gen
            )
    if mutation_std > 0.0:
        if parent == 0:
            # Preserve exact newborn invariance on shared DAM temp & episodic genes (indices 3, 4);
            # mutate only daughter-gated genes (lens, niche, diffusion) at birth.
            delta = _noise(gen, genes, mutation_std)
            delta[3:] = 0.0
            genes = genes + delta
        else:
            genes = genes + _noise(gen, genes, mutation_std)
    return CellGenes(morphogen_dna=dna, epigenetic_genes=genes, alive_bias=bias, **private)


@torch.no_grad()
def bud_cell(
    model: SOMAOrganism,
    parent: int = 0,
    label: Optional[str] = None,
    mutation_std: float = 0.02,
    seed: Optional[int] = None,
) -> Tuple[int, ParamRemap]:
    k = model.num_cells
    if k >= model.cfg.max_cells:
        raise RuntimeError(f"The organism already has max_cells={model.cfg.max_cells} cells.")
    if not 0 <= parent < k:
        raise ValueError(f"parent={parent} but the organism has {k} cells.")

    child = make_child(model, parent, mutation_std, seed=1337 + (k + 1) * 97 if seed is None else seed)
    if k > 1:
        model.alive_bias[parent] -= math.log(2.0)
        child.alive_bias = model.alive_bias[parent].detach().clone()

    remap: ParamRemap = []
    for f in fields(CellGenes):
        old = getattr(model, f.name)
        new = nn.Parameter(torch.cat([old.detach(), getattr(child, f.name).unsqueeze(0)], dim=0))
        setattr(model, f.name, new)
        remap.append((old, new))

    model.num_cells = k + 1
    model.cell_labels.append(label or f"cortex_c{k}")
    device = model.morphogen_dna.device
    neighbor_idx, neighbor_mask = build_cortical_graph(k + 1, model.cfg.max_degree)
    model.neighbor_idx, model.neighbor_mask = neighbor_idx.to(device), neighbor_mask.to(device)

    ema = model.cell_alive_ema.clone()
    ema[parent] *= 0.5
    model.cell_alive_ema = torch.cat([ema, ema[parent : parent + 1]])
    model.cell_atp = torch.cat([model.cell_atp, model.cell_atp.new_ones(1)])
    return k, remap


@torch.no_grad()
def rebirth_cell(
    model: SOMAOrganism, victim: int, donor: int = 0, mutation_std: float = 0.04, seed: Optional[int] = None
) -> None:
    if not 1 <= victim < model.num_cells:
        raise ValueError(f"Only daughters 1..{model.num_cells - 1} can be reborn, got {victim}.")
    if donor == victim:
        donor = 0
    existing = torch.cat([model.morphogen_dna[:victim], model.morphogen_dna[victim + 1 :]], dim=0)
    child = make_child(
        model, donor, mutation_std, seed=7919 + victim * 53 if seed is None else seed,
        output_scale=0.5, existing_dna=existing,
    )
    child.d_persona = torch.zeros_like(child.d_persona)
    write_cell(model, victim, child)
    model.cell_atp[victim] = 1.0
    model.cell_alive_ema[victim] = 1.0 / model.num_cells