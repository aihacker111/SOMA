"""SOMA v8 Structural Growth: GNG Error-Driven Mitosis (K -> K+1) and Age/ATP-Based Apoptosis/Rebirth.

Implements Fritzke (NIPS 1994) Growing Neural Gas node insertion + CHL topology rewiring on top of
Strict-Dormancy RIM specialist cells with exact zero-lobotomy newborn invariance:
  - Selects the overloaded parent `q = argmax gng_error` (or explicit `parent`).
  - Inserts child `r` at the GNG midpoint `0.5 * (k_q + k_f)` (with worst CHL neighbor `f`) or an orthogonal
    workspace routing key while cloning parent specialist weights `(cell_down, cell_up, cell_ws_proj)` and
    splitting `cell_bias[q] -= log(2)` so forward logits remain invariant at birth (`diff < 1e-5`).
  - Redistributes local GNG error `error[q] *= 0.5`, `error[r] = error[q]` and rewires edges `(q,r)` and `(r,f)`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .organism import SOMAOrganism
from .workspace import select_gng_parent_and_neighbor

ParamRemap = List[Tuple[nn.Parameter, nn.Parameter]]

GENOME_TENSORS = ("cell_key", "cell_bias", "epigenetic_genes")
DAUGHTER_TENSORS = ("cell_down", "cell_up", "cell_ws_proj")


@dataclass
class CellGenes:
    cell_key: torch.Tensor
    cell_bias: torch.Tensor
    epigenetic_genes: torch.Tensor
    cell_down: torch.Tensor
    cell_up: torch.Tensor
    cell_ws_proj: torch.Tensor


@torch.no_grad()
def read_cell(model: SOMAOrganism, cell: int) -> CellGenes:
    return CellGenes(**{f.name: getattr(model, f.name)[cell].detach().clone() for f in fields(CellGenes)})


@torch.no_grad()
def write_cell(model: SOMAOrganism, cell: int, genes: CellGenes) -> None:
    for f in fields(CellGenes):
        getattr(model, f.name)[cell] = getattr(genes, f.name)


def _noise(gen: torch.Generator, like: torch.Tensor, std: float) -> torch.Tensor:
    return torch.randn(like.shape, generator=gen).to(like) * std


def _orthogonal_candidate_key(existing: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Sample a unit-norm routing key orthogonal to every existing cell key."""
    dim = existing.shape[-1]
    vec = torch.randn(dim, generator=gen, dtype=torch.float32)
    if existing.numel() > 0 and existing.shape[0] < dim:
        basis, _ = torch.linalg.qr(existing.detach().float().cpu().T, mode="reduced")
        vec = vec - basis @ (basis.T @ vec)
    if vec.norm().item() < 1e-6:
        vec = torch.randn(dim, generator=gen, dtype=torch.float32)
    return F.normalize(vec, dim=-1).to(existing)


@torch.no_grad()
def make_child(
    model: SOMAOrganism,
    parent: int,
    mutation_std: float,
    seed: int,
    neighbor: Optional[int] = None,
    existing_keys: Optional[torch.Tensor] = None,
    zero_output: bool = False,
) -> CellGenes:
    """Construct newborn cell genes preserving exact zero-lobotomy invariance at birth.

    Specialist weights `(cell_down, cell_up, cell_ws_proj)` and `epigenetic_genes` are cloned identically from
    `parent` so `w_q' f_q + w_r' f_r == w_q f_q`, while `cell_key` receives a GNG midpoint or orthogonal direction
    so the daughter immediately begins claiming distinct workspace tokens on subsequent gradient/SGES updates.
    """
    gen = torch.Generator().manual_seed(seed)
    key = model.cell_key[parent].detach().clone()
    bias = model.cell_bias[parent].detach().clone()
    genes = model.epigenetic_genes[parent].detach().clone()
    down = model.cell_down[parent].detach().clone()
    up = torch.zeros_like(model.cell_up[parent]) if zero_output else model.cell_up[parent].detach().clone()
    ws_proj = torch.zeros_like(model.cell_ws_proj[parent]) if zero_output else model.cell_ws_proj[parent].detach().clone()

    if mutation_std > 0.0:
        if neighbor is not None and 0 <= neighbor < model.num_cells and neighbor != parent:
            # Fritzke (1994) GNG midpoint insertion between overloaded parent q and its worst CHL neighbor f
            mid = 0.5 * (model.cell_key[parent].detach().float() + model.cell_key[neighbor].detach().float())
            key = F.normalize(mid + _noise(gen, mid, mutation_std).float(), dim=-1).to(key)
        elif parent == 0 and model.num_cells == 1 and float(up.abs().max().item()) == 0.0:
            # First split from fresh K=1 stem embryo: orthogonal routing key while keeping cell_up=0 -> exact 0 jump!
            key = _orthogonal_candidate_key(model.cell_key if existing_keys is None else existing_keys, gen)
        else:
            key = F.normalize(key.float() + _noise(gen, key, 2.5 * mutation_std).float(), dim=-1).to(key)
        # Mild diversity on down-encoder only when cell_up is zero (keeps exact newborn invariance!)
        if float(up.abs().max().item()) == 0.0:
            down = down + _noise(gen, down, mutation_std)

    return CellGenes(
        cell_key=key,
        cell_bias=bias,
        epigenetic_genes=genes,
        cell_down=down,
        cell_up=up,
        cell_ws_proj=ws_proj,
    )


@torch.no_grad()
def bud_cell(
    model: SOMAOrganism,
    parent: Optional[int] = None,
    label: Optional[str] = None,
    mutation_std: float = 0.02,
    seed: Optional[int] = None,
) -> Tuple[int, ParamRemap]:
    """Perform GNG Error-Driven Mitosis (`K -> K + 1`). Returns `(new_cell_index, optimizer_param_remap)`."""
    k = model.num_cells
    if k >= model.cfg.max_cells:
        raise RuntimeError(f"The organism already has max_cells={model.cfg.max_cells} cells.")
    if parent is not None and not 0 <= parent < k:
        raise ValueError(f"parent={parent} but the organism has {k} cells.")

    q, f_nb = select_gng_parent_and_neighbor(model.gng_error, model.gng_edges, forced_parent=parent)
    child_seed = 1337 + (k + 1) * 97 if seed is None else seed
    child = make_child(model, q, mutation_std, seed=child_seed, neighbor=f_nb)

    # Split parent's log-odds by log(2) so exact clones satisfy w_q' + w_r' == w_q identically (0.0 jump!)
    model.cell_bias[q] -= math.log(2.0)
    child.cell_bias = model.cell_bias[q].detach().clone()

    remap: ParamRemap = []
    for f in fields(CellGenes):
        old = getattr(model, f.name)
        new = nn.Parameter(torch.cat([old.detach(), getattr(child, f.name).unsqueeze(0)], dim=0))
        setattr(model, f.name, new)
        remap.append((old, new))

    model.num_cells = k + 1
    model.cell_labels.append(label or f"rim_c{k}")
    device = model.cell_key.device

    # Grow GNG error counters & CHL topology graph (Fritzke Step 7)
    new_err = torch.zeros(k + 1, device=device, dtype=model.gng_error.dtype)
    new_err[:k] = model.gng_error
    new_err[q] *= 0.5
    new_err[k] = new_err[q]
    if f_nb is not None:
        new_err[f_nb] *= 0.5
    model.gng_error = new_err

    new_edges = torch.zeros((k + 1, k + 1), device=device, dtype=torch.bool)
    new_edges[:k, :k] = model.gng_edges
    new_ages = torch.zeros((k + 1, k + 1), device=device, dtype=model.gng_edge_age.dtype)
    new_ages[:k, :k] = model.gng_edge_age
    # Wire (q, r); if GNG neighbor f existed, replace (q, f) with (q, r) and (r, f)
    new_edges[q, k] = new_edges[k, q] = True
    new_ages[q, k] = new_ages[k, q] = 0
    if f_nb is not None:
        new_edges[q, f_nb] = new_edges[f_nb, q] = False
        new_ages[q, f_nb] = new_ages[f_nb, q] = 0
        new_edges[f_nb, k] = new_edges[k, f_nb] = True
        new_ages[f_nb, k] = new_ages[k, f_nb] = 0
    model.gng_edges = new_edges
    model.gng_edge_age = new_ages

    ema = model.cell_alive_ema.clone()
    ema[q] *= 0.5
    model.cell_alive_ema = torch.cat([ema, ema[q : q + 1]])
    model.cell_atp = torch.cat([model.cell_atp, model.cell_atp.new_ones(1)])
    return k, remap


@torch.no_grad()
def rebirth_cell(
    model: SOMAOrganism, victim: int, donor: int = 0, mutation_std: float = 0.04, seed: Optional[int] = None
) -> None:
    """Apoptosis + RSOM-style local rewiring rebirth of a starved or topologically isolated daughter cell."""
    if not 1 <= victim < model.num_cells:
        raise ValueError(f"Only daughters 1..{model.num_cells - 1} can be reborn, got {victim}.")
    if donor == victim:
        donor = 0
    existing = torch.cat([model.cell_key[:victim], model.cell_key[victim + 1 :]], dim=0)
    child = make_child(
        model, donor, mutation_std, seed=7919 + victim * 53 if seed is None else seed,
        existing_keys=existing, zero_output=True,
    )
    child.cell_key = _orthogonal_candidate_key(existing, torch.Generator().manual_seed(7919 + victim * 53 if seed is None else seed))
    child.cell_bias = model.cell_bias.detach().mean() - 0.15
    write_cell(model, victim, child)

    # Clear dead GNG edges on victim and connect cleanly to donor (RSOM local rewiring)
    model.gng_edges[victim, :] = False
    model.gng_edges[:, victim] = False
    model.gng_edge_age[victim, :] = 0
    model.gng_edge_age[:, victim] = 0
    model.gng_edges[donor, victim] = model.gng_edges[victim, donor] = True
    model.gng_error[victim] = 0.5 * model.gng_error[donor]
    model.cell_atp[victim] = 1.0
    model.cell_alive_ema[victim] = 1.0 / model.num_cells
