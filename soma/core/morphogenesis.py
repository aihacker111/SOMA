"""Structural growth: mitosis (`K -> K+1`) and apoptosis/rebirth of daughter cells.

Cells are stored as slices of stacked tensors. `CellGenes` gathers every slice that belongs to one cell, so
birth, rebirth and tournament selection all read and write a cell through the same list of fields.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .graph import build_cortical_graph, make_orthogonal_dna
from .organism import SOMAOrganism

ParamRemap = List[Tuple[nn.Parameter, nn.Parameter]]

# Stacked over all cells / over daughters only (mother excluded)
GENOME_TENSORS = ("morphogen_dna", "epigenetic_genes", "alive_bias")
DAUGHTER_TENSORS = (
    "d_q_down", "d_q_up", "d_v_down", "d_v_up", "d_niche_w1", "d_niche_w3", "d_niche_w2", "d_persona",
)
_INPUT_SIDE = ("d_q_down", "d_v_down", "d_niche_w1", "d_niche_w3")


@dataclass
class CellGenes:
    morphogen_dna: torch.Tensor
    epigenetic_genes: torch.Tensor
    alive_bias: torch.Tensor
    d_q_down: torch.Tensor
    d_q_up: torch.Tensor
    d_v_down: torch.Tensor
    d_v_up: torch.Tensor
    d_niche_w1: torch.Tensor
    d_niche_w3: torch.Tensor
    d_niche_w2: torch.Tensor
    d_persona: torch.Tensor


def _slice_index(name: str, cell: int) -> int:
    return cell if name in GENOME_TENSORS else cell - 1


@torch.no_grad()
def read_cell(model: SOMAOrganism, cell: int) -> CellGenes:
    """Copy one daughter cell out of the organism."""
    return CellGenes(
        **{f.name: getattr(model, f.name)[_slice_index(f.name, cell)].detach().clone() for f in fields(CellGenes)}
    )


@torch.no_grad()
def write_cell(model: SOMAOrganism, cell: int, genes: CellGenes) -> None:
    for f in fields(CellGenes):
        getattr(model, f.name)[_slice_index(f.name, cell)] = getattr(genes, f.name)


def _noise(gen: torch.Generator, like: torch.Tensor, std: float) -> torch.Tensor:
    return torch.randn(like.shape, generator=gen).to(like) * std


@torch.no_grad()
def make_child(
    model: SOMAOrganism, parent: int, mutation_std: float, seed: int, output_scale: float = 1.0
) -> CellGenes:
    """Genes of a child of `parent`.

    A child of the mother starts with zero output projections, so it behaves exactly like her. A child of a
    daughter inherits her weights, mutated on the input side only. `mutation_std == 0` gives an exact clone.
    """
    gen = torch.Generator().manual_seed(seed)
    dna = model.morphogen_dna[parent].detach().clone()
    genes = model.epigenetic_genes[parent].detach().clone()
    bias = model.alive_bias[parent].detach().clone()

    if parent > 0:
        private = {name: getattr(model, name)[parent - 1].detach().clone() for name in DAUGHTER_TENSORS}
        if mutation_std > 0.0:
            dna = F.normalize(dna + _noise(gen, dna, 4.0 * mutation_std), dim=-1) * 0.5
            for name in _INPUT_SIDE:
                private[name] += _noise(gen, private[name], mutation_std)
        for name in ("d_q_up", "d_v_up", "d_niche_w2"):
            private[name] *= output_scale
    else:
        init_std = 0.04 / math.sqrt(model.d_model)
        private = {}
        for name in DAUGHTER_TENSORS:
            blank = getattr(model, name).new_zeros(getattr(model, name).shape[1:])
            private[name] = _noise(gen, blank, init_std) if name in _INPUT_SIDE else blank
        if mutation_std > 0.0:
            dna = F.normalize(_noise(gen, dna, 1.0), dim=-1) * 0.5
    if mutation_std > 0.0:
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
    """Grow one cell. Returns `(new_cell_id, [(old_param, new_param), ...])` for optimizer state transfer.

    Parent and child split the parent's vote (`bias - ln 2` each), which leaves every sibling's share unchanged.
    """
    k = model.num_cells
    if k >= model.cfg.max_cells:
        raise RuntimeError(f"The organism already has max_cells={model.cfg.max_cells} cells.")
    if not 0 <= parent < k:
        raise ValueError(f"parent={parent} but the organism has {k} cells.")

    child = make_child(model, parent, mutation_std, seed=1337 + (k + 1) * 97 if seed is None else seed)
    if parent == 0 and mutation_std > 0.0:
        child.morphogen_dna = make_orthogonal_dna(k + 1, model.cfg.morph_dim, seed=1337 + (k + 1) * 31)[k].to(
            child.morphogen_dna
        )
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
    """Replace a starved daughter with a mutated child of `donor`, at half the donor's output strength."""
    if not 1 <= victim < model.num_cells:
        raise ValueError(f"Only daughters 1..{model.num_cells - 1} can be reborn, got {victim}.")
    if donor == victim:
        donor = 0
    child = make_child(model, donor, mutation_std, seed=7919 + victim * 53 if seed is None else seed, output_scale=0.5)
    child.d_persona = torch.zeros_like(child.d_persona)
    write_cell(model, victim, child)
    model.cell_atp[victim] = 1.0
    model.cell_alive_ema[victim] = 1.0 / model.num_cells
