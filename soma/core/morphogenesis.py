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
DAUGHTER_TENSORS = ("cell_col_delta", "cell_persona")


@dataclass
class CellGenes:
    morphogen_dna: torch.Tensor
    epigenetic_genes: torch.Tensor
    alive_bias: torch.Tensor
    cell_col_delta: torch.Tensor
    cell_persona: torch.Tensor


def _slice_index(name: str, cell: int) -> int:
    return cell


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
    """Genes of a child of `parent` preserving exact newborn invariance via cloned column profile & persona."""
    gen = torch.Generator().manual_seed(seed)
    dna = model.morphogen_dna[parent].detach().clone()
    genes = model.epigenetic_genes[parent].detach().clone()
    bias = model.alive_bias[parent].detach().clone()
    col_delta = model.cell_col_delta[parent].detach().clone()
    persona = model.cell_persona[parent].detach().clone()

    if parent > 0:
        if mutation_std > 0.0:
            dna = F.normalize(dna + _noise(gen, dna, 4.0 * mutation_std), dim=-1) * 0.5
            col_delta = col_delta + _noise(gen, col_delta, mutation_std)
        col_delta = col_delta * output_scale
        persona = persona * output_scale
    else:
        # Budding from Mother: keep `col_delta` & `persona` identical to Mother (`0.0` at birth -> exact invariance!)
        # while giving the newborn an orthogonal `morphogen_dna` vector so tokens immediately route distinctly.
        if mutation_std > 0.0:
            dna = _orthogonal_candidate_dna(
                model.morphogen_dna if existing_dna is None else existing_dna, gen
            )
    if mutation_std > 0.0:
        if parent == 0:
            # Preserve exact newborn invariance on shared DAM temp & episodic genes (indices 3, 4);
            # mutate only column/diffusion genes (indices 0, 1, 2) at birth.
            delta = _noise(gen, genes, mutation_std)
            delta[3:] = 0.0
            genes = genes + delta
        else:
            genes = genes + _noise(gen, genes, mutation_std)
    return CellGenes(
        morphogen_dna=dna,
        epigenetic_genes=genes,
        alive_bias=bias,
        cell_col_delta=col_delta,
        cell_persona=persona,
    )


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
        if parent == 0 and mutation_std > 0.0:
            # Orthogonal niche budding from Mother: do NOT penalize C0's dialogue vote; start newborn gently.
            child.alive_bias = model.alive_bias.detach().mean() - 0.25
        else:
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
    child.cell_col_delta = torch.zeros_like(child.cell_col_delta)
    child.cell_persona = torch.zeros_like(child.cell_persona)
    write_cell(model, victim, child)
    model.cell_atp[victim] = 1.0
    model.cell_alive_ema[victim] = 1.0 / model.num_cells