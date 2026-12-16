"""Hybrid optimizer: Muon for hidden matrices, AdamW for prototype banks & vectors, surviving mitosis."""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn

from ..core.morphogenesis import DAUGHTER_TENSORS, GENOME_TENSORS, ParamRemap
from ..core.organism import SOMAOrganism

_FAMILIES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("shell", ("adapter.", "prelude.", "coda.")),
    ("memory", ("memory.",)),
    (
        "mother",
        (
            "core_layers.", "ctm.", "step_emb", "loop_norm.", "inject_norm.",
            "anchor_gate", "ep_loop_gate", "out_gate", "exit_head.",
        ),
    ),
)
# Prototype dictionaries (.xi, tok_emb) use AdamW so sparse row updates never smear across prototypes
_NEVER_MUON = ("tok_emb", "step_emb", "d_persona", *GENOME_TENSORS)
_NO_DECAY = (
    "init_slots", "step_emb", "d_persona", "q_conv", "k_conv", "nca_kernel",
    ".ffn.xi", ".xi_key", "d_niche_xi", "raw_beta", "raw_alpha", "raw_eta", "d_niche_beta",
    *GENOME_TENSORS,
)


def parameter_family(name: str) -> str:
    """`shell`, `memory`, `mother`, or `growth` for daughters, genome and the cortical engine."""
    return next((family for family, prefixes in _FAMILIES if name.startswith(prefixes)), "growth")


def _orthogonalize(g: torch.Tensor, steps: int) -> torch.Tensor:
    """Quintic Newton-Schulz iteration towards the nearest semi-orthogonal matrices. `g`: (N, rows, cols)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.to(torch.bfloat16) if g.is_cuda and torch.cuda.is_bf16_supported() else g.float()
    tall = x.shape[1] > x.shape[2]
    if tall:
        x = x.mT
    x = x / x.flatten(1).norm(dim=1).clamp_min(1e-7)[:, None, None]
    for _ in range(steps):
        gram = x @ x.mT
        x = a * x + (b * gram + c * (gram @ gram)) @ x
    return (x.mT if tall else x).to(g.dtype)


class HybridMuonAdamW(torch.optim.Optimizer):
    """Groups with `is_muon=True` use Nesterov Muon scaled to RMS 0.2; the others use AdamW."""

    def __init__(
        self,
        groups: List[Dict[str, Any]],
        lr: float,
        momentum: float = 0.95,
        ns_steps: int = 5,
        betas: Tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
    ) -> None:
        defaults = dict(
            lr=lr, is_muon=False, lr_scale=1.0, weight_decay=0.0, momentum=momentum, ns_steps=ns_steps,
            betas=betas, eps=eps,
        )
        super().__init__(groups, defaults)
        self.set_lr(lr)

    def set_lr(self, base_lr: float) -> None:
        for group in self.param_groups:
            group["lr"] = base_lr * group["lr_scale"]

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            params = [p for p in group["params"] if p.grad is not None]
            if params:
                (self._muon if group["is_muon"] else self._adamw)(group, params)
        return loss

    def _muon(self, group: Dict[str, Any], params: List[torch.Tensor]) -> None:
        by_shape: Dict[torch.Size, List[torch.Tensor]] = {}
        for p in params:
            by_shape.setdefault(p.shape, []).append(p)
        lr, mu = group["lr"], group["momentum"]
        for shape, ps in by_shape.items():
            for p in ps:
                self.state[p].setdefault("momentum", torch.zeros_like(p))
            buffers = [self.state[p]["momentum"] for p in ps]
            grads = [p.grad for p in ps]
            torch._foreach_mul_(buffers, mu)
            torch._foreach_add_(buffers, grads)
            updates = torch.stack(torch._foreach_add(grads, buffers, alpha=mu))
            directions = list(_orthogonalize(updates, group["ns_steps"]).unbind(0))
            torch._foreach_mul_(ps, 1.0 - lr * group["weight_decay"])
            torch._foreach_add_(ps, directions, alpha=-lr * 0.2 * math.sqrt(max(shape)))

    def _adamw(self, group: Dict[str, Any], params: List[torch.Tensor]) -> None:
        by_step: Dict[int, List[torch.Tensor]] = {}
        for p in params:
            state = self.state[p]
            if not state:
                state.update(step=0, exp_avg=torch.zeros_like(p), exp_avg_sq=torch.zeros_like(p))
            state["step"] += 1
            by_step.setdefault(state["step"], []).append(p)
        lr, (b1, b2) = group["lr"], group["betas"]
        for step, ps in by_step.items():
            grads = [p.grad for p in ps]
            m = [self.state[p]["exp_avg"] for p in ps]
            v = [self.state[p]["exp_avg_sq"] for p in ps]
            torch._foreach_lerp_(m, grads, 1.0 - b1)
            torch._foreach_mul_(v, b2)
            torch._foreach_addcmul_(v, grads, grads, value=1.0 - b2)
            denom = torch._foreach_sqrt(v)
            torch._foreach_div_(denom, math.sqrt(1.0 - b2**step))
            torch._foreach_add_(denom, group["eps"])
            torch._foreach_mul_(ps, 1.0 - lr * group["weight_decay"])
            torch._foreach_addcdiv_(ps, m, denom, value=-lr / (1.0 - b1**step))


def _build_groups(
    named_params: Iterable[Tuple[str, nn.Parameter]],
    weight_decay: float,
    muon_scale: float,
    family_scales: Optional[Dict[str, float]],
) -> List[Dict[str, Any]]:
    groups: Dict[Tuple[bool, float, float], List[nn.Parameter]] = {}
    for name, p in named_params:
        if not p.requires_grad:
            continue
        is_muon = p.ndim == 2 and min(p.shape) >= 16 and not any(n in name for n in _NEVER_MUON)
        no_decay = p.ndim < 2 or any(n in name for n in _NO_DECAY)
        if is_muon:
            decay = 0.0 if no_decay else weight_decay
        else:
            decay = 0.0 if no_decay else 0.5 * weight_decay
        scale = (family_scales or {}).get(parameter_family(name), 1.0) * (muon_scale if is_muon else 1.0)
        groups.setdefault((is_muon, scale, decay), []).append(p)
    return [
        {"params": params, "is_muon": is_muon, "lr_scale": scale, "weight_decay": decay}
        for (is_muon, scale, decay), params in groups.items()
    ]


def build_optimizer(
    model: nn.Module,
    lr: float,
    weight_decay: float = 0.04,
    muon_scale: float = 1.0,
    family_scales: Optional[Dict[str, float]] = None,
) -> HybridMuonAdamW:
    return HybridMuonAdamW(_build_groups(model.named_parameters(), weight_decay, muon_scale, family_scales), lr)


@torch.no_grad()
def rebuild_after_mitosis(
    optimizer: HybridMuonAdamW,
    model: nn.Module,
    remap: ParamRemap,
    lr: float,
    weight_decay: float,
    muon_scale: float = 1.0,
    family_scales: Optional[Dict[str, float]] = None,
) -> None:
    """Point the optimizer at the grown tensors. Existing cells keep their moments; the newborn starts at zero."""
    for old, new in remap:
        state = optimizer.state.pop(old, None)
        if not state:
            continue
        grown: Dict[str, Any] = {}
        for key, value in state.items():
            if isinstance(value, torch.Tensor) and value.shape == old.shape:
                fresh = torch.zeros_like(new)
                fresh[: old.shape[0]] = value
                value = fresh
            grown[key] = value
        optimizer.state[new] = grown
    optimizer.param_groups.clear()
    for group in _build_groups(model.named_parameters(), weight_decay, muon_scale, family_scales):
        optimizer.add_param_group(group)
    optimizer.set_lr(lr)


@torch.no_grad()
def forget_cell(optimizer: HybridMuonAdamW, model: SOMAOrganism, cell: int) -> None:
    """Clear the moments of a reborn daughter, so it does not inherit the momentum of the dead one."""
    for name in (*GENOME_TENSORS, *DAUGHTER_TENSORS):
        index = cell if name in GENOME_TENSORS else cell - 1
        for value in optimizer.state.get(getattr(model, name), {}).values():
            if isinstance(value, torch.Tensor):
                value[index] = 0.0