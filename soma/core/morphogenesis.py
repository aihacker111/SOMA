"""SOMA v8.2 PA2 Structural Growth: GNG Mitosis, Apoptosis/Rebirth & Horizontal Gene Transfer of Orbiting Plasmids.

Implements Fritzke (NIPS 1994) Growing Neural Gas node insertion + CHL topology rewiring on top of
Strict-Dormancy RIM specialist cells:
  - Selects the overloaded parent `q = argmax gng_error` (or explicit `parent`).
  - Inserts child `r` at the GNG midpoint `0.5 * (k_q + k_f)` (with worst CHL neighbor `f`) or an orthogonal
    workspace routing key while cloning parent specialist weights `(cell_down, cell_up, cell_ws_proj)`.
  - Splits `cell_bias[q] -= log(2)` only when `K + 1 <= rim_top_k` (dense active set); under sparse Top-k_A
    routing (`K + 1 > rim_top_k`), preserves parent bias and initializes child bias at the population mean so
    newborn specialists remain competitive for Top-k_A entry instead of starving at exact 0.0 weight.
  - Redistributes local GNG error `error[q] *= 0.5`, `error[r] = error[q]` and rewires edges `(q,r)` and `(r,f)`.

PA2 Orbiting Cortical Plasmids (`plasmids_per_cell = M > 0`):
  - Mitosis clones the parent's M plasmids into the child (keys, biases, rank-r LoRA `down/up`, ATP, usage).
    Plasmid routing inside a cell depends only on that cell's plasmid keys, so an exact clone
    (`mutation_std = 0`) keeps `sum_c alive_c * sum_p pi_cp * Delta_cp` bit-for-bit invariant.
  - Rebirth gives the reborn cell zero-output plasmids (`plasmid_up = 0`) seeded from the donor's plasmids.
  - `transfer_plasmid` implements Horizontal Gene Transfer: copies plasmid `(c_src, p_src)` with a light
    relative mutation into slot `(c_dst, p_dst)` and returns the overwritten genes for tournament rollback.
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
# Per-cell plasmid tensors, all indexed `[cell, plasmid, ...]`
PLASMID_TENSORS = ("plasmid_key", "plasmid_bias", "plasmid_down", "plasmid_up")
PLASMID_BUFFERS = ("plasmid_atp", "plasmid_usage_ema")


@dataclass
class CellGenes:
    cell_key: torch.Tensor
    cell_bias: torch.Tensor
    epigenetic_genes: torch.Tensor
    cell_down: torch.Tensor
    cell_up: torch.Tensor
    cell_ws_proj: torch.Tensor
    # Orbiting plasmids of this cell (`None` when `plasmids_per_cell == 0`)
    plasmid_key: Optional[torch.Tensor] = None       # (M, ws_dim)
    plasmid_bias: Optional[torch.Tensor] = None      # (M,)
    plasmid_down: Optional[torch.Tensor] = None      # (M, r_p, d)
    plasmid_up: Optional[torch.Tensor] = None        # (M, d, r_p)


@dataclass
class PlasmidGenes:
    """One orbiting plasmid `(cell, p)`: what Horizontal Gene Transfer moves and what a rollback restores."""

    key: torch.Tensor
    bias: torch.Tensor
    down: torch.Tensor
    up: torch.Tensor
    atp: torch.Tensor
    usage: torch.Tensor


def has_plasmids(model: SOMAOrganism) -> bool:
    return model.plasmids_per_cell > 0 and model.plasmid_down is not None


@torch.no_grad()
def read_cell(model: SOMAOrganism, cell: int) -> CellGenes:
    values = {}
    for f in fields(CellGenes):
        t = getattr(model, f.name, None)
        values[f.name] = None if t is None else t[cell].detach().clone()
    return CellGenes(**values)


@torch.no_grad()
def write_cell(model: SOMAOrganism, cell: int, genes: CellGenes) -> None:
    for f in fields(CellGenes):
        value = getattr(genes, f.name)
        target = getattr(model, f.name, None)
        if value is None or target is None:
            continue
        target[cell] = value


@torch.no_grad()
def read_plasmid(model: SOMAOrganism, cell: int, plasmid: int) -> PlasmidGenes:
    assert has_plasmids(model)
    return PlasmidGenes(
        key=model.plasmid_key[cell, plasmid].detach().clone(),
        bias=model.plasmid_bias[cell, plasmid].detach().clone(),
        down=model.plasmid_down[cell, plasmid].detach().clone(),
        up=model.plasmid_up[cell, plasmid].detach().clone(),
        atp=model.plasmid_atp[cell, plasmid].detach().clone(),
        usage=model.plasmid_usage_ema[cell, plasmid].detach().clone(),
    )


@torch.no_grad()
def write_plasmid(model: SOMAOrganism, cell: int, plasmid: int, genes: PlasmidGenes) -> None:
    assert has_plasmids(model)
    model.plasmid_key[cell, plasmid] = genes.key
    model.plasmid_bias[cell, plasmid] = genes.bias
    model.plasmid_down[cell, plasmid] = genes.down
    model.plasmid_up[cell, plasmid] = genes.up
    model.plasmid_atp[cell, plasmid] = genes.atp
    model.plasmid_usage_ema[cell, plasmid] = genes.usage


def _noise(gen: torch.Generator, like: torch.Tensor, std: float) -> torch.Tensor:
    return torch.randn(like.shape, generator=gen).to(like) * std


def _relative_mutation(gen: torch.Generator, value: torch.Tensor, std: float, floor: float = 0.0) -> torch.Tensor:
    """`x + std * rms(x) * eps`: scale-aware point mutation (an all-zero tensor stays zero unless `floor > 0`)."""
    rms = float(value.detach().float().pow(2).mean().sqrt().item())
    scale = max(rms, floor)
    if std <= 0.0 or scale <= 0.0:
        return value.clone()
    return value + _noise(gen, value, std * scale)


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
def _child_plasmids(
    model: SOMAOrganism,
    parent: int,
    mutation_std: float,
    gen: torch.Generator,
    zero_output: bool,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Clone the parent's orbiting plasmids into a newborn (or reborn) cell."""
    if not has_plasmids(model):
        return None, None, None, None
    p_key = model.plasmid_key[parent].detach().clone()
    p_bias = model.plasmid_bias[parent].detach().clone()
    p_down = model.plasmid_down[parent].detach().clone()
    p_up = torch.zeros_like(model.plasmid_up[parent]) if zero_output else model.plasmid_up[parent].detach().clone()
    if mutation_std > 0.0:
        # Orbit keys are routed through `unit_rms`, so a small absolute jitter is a small angular mutation
        p_key = p_key + _noise(gen, p_key, mutation_std)
        # Symmetry breaking only where a plasmid is still silent (`up == 0` keeps the newborn output exact)
        silent = p_up.flatten(1).abs().amax(dim=1) == 0.0
        if bool(silent.any()):
            p_down[silent] = p_down[silent] + _noise(gen, p_down[silent], mutation_std)
    return p_key, p_bias, p_down, p_up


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
    """Construct newborn cell genes (with cloned orbiting plasmids) preserving smooth transition at birth."""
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
        if float(up.abs().max().item()) == 0.0:
            down = down + _noise(gen, down, mutation_std)

    p_key, p_bias, p_down, p_up = _child_plasmids(model, parent, mutation_std, gen, zero_output)
    return CellGenes(
        cell_key=key,
        cell_bias=bias,
        epigenetic_genes=genes,
        cell_down=down,
        cell_up=up,
        cell_ws_proj=ws_proj,
        plasmid_key=p_key,
        plasmid_bias=p_bias,
        plasmid_down=p_down,
        plasmid_up=p_up,
    )


@torch.no_grad()
def bud_cell(
    model: SOMAOrganism,
    parent: Optional[int] = None,
    label: Optional[str] = None,
    mutation_std: float = 0.02,
    seed: Optional[int] = None,
) -> Tuple[int, ParamRemap]:
    """Perform GNG Error-Driven Mitosis (`K -> K + 1`). Returns `(new_cell_index, optimizer_param_remap)`.

    With orbiting plasmids, the child inherits the parent's M plasmids; the remap covers every grown tensor
    (`cell_*` and `plasmid_*`), so `rebuild_after_mitosis` keeps all existing moments and starts the newborn at zero.
    """
    k = model.num_cells
    if k >= model.cfg.max_cells:
        raise RuntimeError(f"The organism already has max_cells={model.cfg.max_cells} cells.")
    if parent is not None and not 0 <= parent < k:
        raise ValueError(f"parent={parent} but the organism has {k} cells.")

    q, f_nb = select_gng_parent_and_neighbor(model.gng_error, model.gng_edges, forced_parent=parent)
    child_seed = 1337 + (k + 1) * 97 if seed is None else seed
    child = make_child(model, q, mutation_std, seed=child_seed, neighbor=f_nb)

    if k + 1 <= model.cfg.rim_top_k:
        # Dense active regime: split parent log-odds by log(2) so exact clones satisfy w_q' + w_r' == w_q
        model.cell_bias[q] -= math.log(2.0)
        child.cell_bias = model.cell_bias[q].detach().clone()
    else:
        # Sparse Top-k_A regime: keep parent untouched and initialize child at population mean to prevent starvation
        child.cell_bias = model.cell_bias.detach().mean().clone()

    remap: ParamRemap = []
    for f in fields(CellGenes):
        value = getattr(child, f.name)
        old = getattr(model, f.name, None)
        if value is None or old is None:
            continue
        new = nn.Parameter(torch.cat([old.detach(), value.unsqueeze(0)], dim=0))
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

    if has_plasmids(model):
        # Child plasmids inherit the parent's reputation (same weights at birth) and half of its usage
        p_use = model.plasmid_usage_ema.clone()
        p_use[q] *= 0.5
        model.plasmid_usage_ema = torch.cat([p_use, p_use[q : q + 1]], dim=0)
        model.plasmid_atp = torch.cat([model.plasmid_atp, model.plasmid_atp[q : q + 1].clone()], dim=0)
    return k, remap


@torch.no_grad()
def rebirth_cell(
    model: SOMAOrganism, victim: int, donor: int = 0, mutation_std: float = 0.04, seed: Optional[int] = None
) -> None:
    """Apoptosis + RSOM-style local rewiring rebirth of a starved or topologically isolated daughter cell.

    The reborn cell's plasmids are seeded from the donor's plasmids with `plasmid_up = 0` (zero disruption).
    """
    if not 1 <= victim < model.num_cells:
        raise ValueError(f"Only daughters 1..{model.num_cells - 1} can be reborn, got {victim}.")
    if donor == victim:
        donor = 0
    existing = torch.cat([model.cell_key[:victim], model.cell_key[victim + 1 :]], dim=0)
    rseed = 7919 + victim * 53 if seed is None else seed
    child = make_child(
        model, donor, mutation_std, seed=rseed, existing_keys=existing, zero_output=True,
    )
    child.cell_key = _orthogonal_candidate_key(existing, torch.Generator().manual_seed(rseed))
    child.cell_bias = model.cell_bias.detach().mean() - 0.05
    if child.plasmid_bias is not None:
        child.plasmid_bias = torch.zeros_like(child.plasmid_bias)
    write_cell(model, victim, child)

    model.gng_edges[victim, :] = False
    model.gng_edges[:, victim] = False
    model.gng_edge_age[victim, :] = 0
    model.gng_edge_age[:, victim] = 0
    model.gng_edges[donor, victim] = model.gng_edges[victim, donor] = True
    model.gng_error[victim] = 0.5 * model.gng_error[donor]
    model.cell_atp[victim] = 1.0
    model.cell_alive_ema[victim] = 1.0 / model.num_cells
    if has_plasmids(model):
        model.plasmid_atp[victim] = 1.0
        model.plasmid_usage_ema[victim] = model.plasmid_usage_ema.mean()


@torch.no_grad()
def transfer_plasmid(
    model: SOMAOrganism,
    src_cell: int,
    src_plasmid: int,
    dst_cell: int,
    dst_plasmid: int,
    mutation_std: float = 0.02,
    seed: int = 0,
) -> PlasmidGenes:
    """Horizontal Gene Transfer: copy plasmid `(src_cell, src_plasmid)` into slot `(dst_cell, dst_plasmid)`.

    - Key, LoRA `down` and `up` are copied with a relative point mutation (`x + std * rms(x) * eps`).
    - The incoming plasmid's routing bias is set to the destination cell's mean plasmid bias, so it competes
      fairly with the resident plasmid instead of importing the donor cell's local offset.
    - ATP / usage are set to the population mean (a grace period: the newcomer is not re-selected as the
      weakest before it had time to adapt).
    Returns the overwritten genes so a tournament can roll the transfer back.
    """
    if not has_plasmids(model):
        raise RuntimeError("transfer_plasmid needs plasmids_per_cell > 0.")
    if src_cell == dst_cell:
        raise ValueError("Horizontal gene transfer needs two different cells.")
    m = model.plasmids_per_cell
    if not (0 <= src_plasmid < m and 0 <= dst_plasmid < m):
        raise ValueError(f"plasmid index out of range (M={m}).")

    backup = read_plasmid(model, dst_cell, dst_plasmid)
    gen = torch.Generator().manual_seed(int(seed))
    src = read_plasmid(model, src_cell, src_plasmid)
    d = model.d_model
    new_key = _relative_mutation(gen, src.key, mutation_std)
    new_down = _relative_mutation(gen, src.down, mutation_std, floor=1.0 / math.sqrt(d))
    new_up = _relative_mutation(gen, src.up, mutation_std)
    others = [p for p in range(m) if p != dst_plasmid]
    new_bias = (
        model.plasmid_bias[dst_cell, others].detach().mean()
        if others
        else model.plasmid_bias[dst_cell, dst_plasmid].detach().clone()
    )
    write_plasmid(
        model, dst_cell, dst_plasmid,
        PlasmidGenes(
            key=new_key,
            bias=new_bias.to(backup.bias),
            down=new_down,
            up=new_up,
            atp=model.plasmid_atp.detach().mean().to(backup.atp),
            usage=model.plasmid_usage_ema.detach().mean().to(backup.usage),
        ),
    )
    return backup
