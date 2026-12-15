"""Hybrid Muon + Fused AdamW Optimizer for SOMA v4.5 with Exact DeepSeek Engram Rules (5x LR, wd=0.0)."""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn


@torch.no_grad()
def _newton_schulz_orthogonalize(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    assert g.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    work_dtype = torch.bfloat16 if (g.is_cuda and torch.cuda.is_bf16_supported()) else torch.float32
    x = g.to(work_dtype)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.t()
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        aa = x @ x.t()
        x = a * x + (b * aa + c * (aa @ aa)) @ x
    if transposed:
        x = x.t()
    return x.to(g.dtype)


@torch.no_grad()
def _newton_schulz_orthogonalize_batched(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    assert g.ndim == 3
    a, b, c = 3.4445, -4.7750, 2.0315
    work_dtype = torch.bfloat16 if (g.is_cuda and torch.cuda.is_bf16_supported()) else torch.float32
    x = g.to(work_dtype)
    transposed = x.shape[1] > x.shape[2]
    if transposed:
        x = x.transpose(1, 2).contiguous()
    x = x / x.flatten(1).norm(dim=1).clamp_min(1e-7).view(-1, 1, 1)
    for _ in range(steps):
        aa = torch.bmm(x, x.transpose(1, 2))
        x = a * x + torch.bmm(b * aa + c * torch.bmm(aa, aa), x)
    if transposed:
        x = x.transpose(1, 2)
    return x.to(g.dtype)


class HybridMuonAdamW(torch.optim.Optimizer):
    """Unified Batched-bmm Muon + Fused CUDA / Foreach AdamW with exact Engram zero-WD support."""

    def __init__(
        self,
        param_groups: List[Dict[str, object]],
        lr: float = 2.0e-3,
        muon_momentum: float = 0.95,
        muon_nesterov: bool = True,
        muon_ns_steps: int = 5,
        adam_betas: Tuple[float, float] = (0.9, 0.95),
        adam_eps: float = 1e-8,
        weight_decay: float = 0.04,
    ) -> None:
        defaults = dict(
            lr=lr,
            is_muon=False,
            muon_lr_mult=1.0,
            lr_scale=1.0,
            muon_momentum=muon_momentum,
            muon_nesterov=muon_nesterov,
            muon_ns_steps=muon_ns_steps,
            betas=adam_betas,
            eps=adam_eps,
            weight_decay=weight_decay,
        )
        super().__init__(param_groups, defaults)

    @staticmethod
    def _step_adamw_bucket(
        params: List[torch.Tensor],
        grads: List[torch.Tensor],
        exp_avgs: List[torch.Tensor],
        exp_avg_sqs: List[torch.Tensor],
        step_tensors: List[torch.Tensor],
        states: List[Dict[str, object]],
        lr: float,
        beta1: float,
        beta2: float,
        eps: float,
        wd: float,
    ) -> None:
        if not params:
            return
        dev = params[0].device
        if dev.type == "cuda" and hasattr(torch.optim, "_functional") and hasattr(torch.optim._functional, "adamw"):
            try:
                torch.optim._functional.adamw(
                    params,
                    grads,
                    exp_avgs,
                    exp_avg_sqs,
                    [],
                    step_tensors,
                    amsgrad=False,
                    beta1=beta1,
                    beta2=beta2,
                    lr=lr,
                    weight_decay=wd,
                    eps=eps,
                    maximize=False,
                    fused=True,
                )
                for st in states:
                    st["step"] = int(st["step"]) + 1  # type: ignore[arg-type]
                return
            except Exception:
                pass

        step_buckets: Dict[int, List[int]] = {}
        for idx, st in enumerate(states):
            nxt_t = int(st["step"]) + 1  # type: ignore[arg-type]
            st["step"] = nxt_t
            if "step_t" in st and isinstance(st["step_t"], torch.Tensor):
                st["step_t"].fill_(float(nxt_t))
            step_buckets.setdefault(nxt_t, []).append(idx)

        use_foreach = hasattr(torch, "_foreach_addcdiv_") and dev.type in {"cuda", "cpu"}
        for t_step, idxs in step_buckets.items():
            step_size = lr / (1.0 - beta1 ** t_step)
            inv_sqrt_bc2 = 1.0 / math.sqrt(1.0 - beta2 ** t_step)
            if use_foreach and len(idxs) >= 2:
                ps = [params[i] for i in idxs]
                gs = [grads[i] for i in idxs]
                ms = [exp_avgs[i] for i in idxs]
                vs = [exp_avg_sqs[i] for i in idxs]
                if wd > 0.0:
                    torch._foreach_mul_(ps, 1.0 - lr * wd)
                torch._foreach_lerp_(ms, gs, 1.0 - beta1)
                torch._foreach_mul_(vs, beta2)
                torch._foreach_addcmul_(vs, gs, gs, value=1.0 - beta2)
                denoms = torch._foreach_sqrt(vs)
                torch._foreach_mul_(denoms, inv_sqrt_bc2)
                torch._foreach_add_(denoms, eps)
                torch._foreach_addcdiv_(ps, ms, denoms, value=-step_size)
            else:
                for i in idxs:
                    p, g, m, v = params[i], grads[i], exp_avgs[i], exp_avg_sqs[i]
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    m.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                    p.addcdiv_(m, (v.sqrt() * inv_sqrt_bc2).add_(eps), value=-step_size)

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            if bool(group.get("is_muon", False)):
                mom = float(group["muon_momentum"])
                nesterov = bool(group["muon_nesterov"])
                ns_steps = int(group["muon_ns_steps"])
                shape_buckets: Dict[
                    Tuple[torch.device, torch.dtype, Tuple[int, int]],
                    List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
                ] = {}
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if g.ndim != 2 or min(g.shape) < 4:
                        buf = state.setdefault("buf", torch.zeros_like(p))
                        buf.mul_(mom).add_(g)
                        if wd > 0.0:
                            p.mul_(1.0 - lr * wd)
                        p.add_(buf, alpha=-lr)
                        continue
                    buf = state.setdefault("momentum_buffer", torch.zeros_like(p))
                    key = (p.device, p.dtype, (int(p.shape[0]), int(p.shape[1])))
                    shape_buckets.setdefault(key, []).append((p, g, buf))

                for (dev, _dt, (rows, cols)), items in shape_buckets.items():
                    step_scale = 0.2 * math.sqrt(max(float(rows), float(cols)))
                    if len(items) == 1:
                        p, g, buf = items[0]
                        buf.mul_(mom).add_(g)
                        upd = g.add(buf, alpha=mom) if nesterov else buf
                        orth = _newton_schulz_orthogonalize(upd, steps=ns_steps)
                        if wd > 0.0:
                            p.mul_(1.0 - lr * wd)
                        p.add_(orth, alpha=-lr * step_scale)
                    else:
                        ps = [it[0] for it in items]
                        gs = [it[1] for it in items]
                        bufs = [it[2] for it in items]
                        if hasattr(torch, "_foreach_mul_") and dev.type in {"cuda", "cpu"}:
                            torch._foreach_mul_(bufs, mom)
                            torch._foreach_add_(bufs, gs)
                            upds = torch._foreach_add(gs, bufs, alpha=mom) if nesterov else bufs
                        else:
                            for g_i, b_i in zip(gs, bufs):
                                b_i.mul_(mom).add_(g_i)
                            upds = [g_i.add(b_i, alpha=mom) for g_i, b_i in zip(gs, bufs)] if nesterov else bufs
                        orth_list = list(
                            _newton_schulz_orthogonalize_batched(torch.stack(upds, dim=0), steps=ns_steps).unbind(0)
                        )
                        if hasattr(torch, "_foreach_mul_") and dev.type in {"cuda", "cpu"}:
                            if wd > 0.0:
                                torch._foreach_mul_(ps, 1.0 - lr * wd)
                            torch._foreach_add_(ps, orth_list, alpha=-lr * step_scale)
                        else:
                            for p_i, o_i in zip(ps, orth_list):
                                if wd > 0.0:
                                    p_i.mul_(1.0 - lr * wd)
                                p_i.add_(o_i, alpha=-lr * step_scale)
            else:
                beta1, beta2 = group["betas"]
                eps = float(group["eps"])
                adam_buckets: Dict[
                    Tuple[torch.device, torch.dtype, bool],
                    Tuple[
                        List[torch.Tensor],
                        List[torch.Tensor],
                        List[torch.Tensor],
                        List[torch.Tensor],
                        List[torch.Tensor],
                        List[Dict[str, object]],
                    ],
                ] = {}
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    if p.device.type == "cuda" and "step_t" not in state:
                        state["step_t"] = torch.tensor(float(state["step"]), dtype=torch.float32, device=p.device)
                    step_t = state.get("step_t", torch.tensor(float(state["step"]), dtype=torch.float32))
                    apply_wd = wd > 0.0 and p.ndim >= 2
                    bucket = adam_buckets.setdefault(
                        (p.device, p.dtype, apply_wd), ([], [], [], [], [], [])
                    )
                    bucket[0].append(p)
                    bucket[1].append(p.grad)
                    bucket[2].append(state["exp_avg"])
                    bucket[3].append(state["exp_avg_sq"])
                    bucket[4].append(step_t)
                    bucket[5].append(state)

                for (_dev, _dt, apply_wd), (b_ps, b_gs, b_ms, b_vs, b_st_t, b_sts) in adam_buckets.items():
                    self._step_adamw_bucket(
                        b_ps,
                        b_gs,
                        b_ms,
                        b_vs,
                        b_st_t,
                        b_sts,
                        lr=lr,
                        beta1=beta1,
                        beta2=beta2,
                        eps=eps,
                        wd=(wd if apply_wd else 0.0),
                    )
        return loss


def _partition_muon_groups(
    named_params: Iterable[Tuple[str, nn.Parameter]],
    base_lr: float,
    muon_lr_mult: float,
    weight_decay: float,
    group_lr_scales: Optional[Dict[int, float]] = None,
    engram_table_lr_mult: float = 5.0,
) -> List[Dict[str, object]]:
    """Partition into Muon (2D hidden), AdamW (1D/emb/daughters), and DeepSeek Engram Tables (wd=0, 5x LR)."""
    buckets: Dict[Tuple[bool, float, float], List[nn.Parameter]] = {}
    exclude_muon = (
        "tok_emb",
        "emb_proj",
        "engram.tables",
        "engram.k_proj",
        "morphogen_dna",
        "epigenetic_genes",
        "d_persona",
        "alive_bias",
    )

    for name, p in named_params:
        if not p.requires_grad:
            continue
        if "engram.tables" in name:
            scale = group_lr_scales.get(id(p), engram_table_lr_mult) if group_lr_scales else engram_table_lr_mult
            buckets.setdefault((False, float(scale), 0.0), []).append(p)
            continue

        scale = group_lr_scales.get(id(p), 1.0) if group_lr_scales else 1.0
        use_muon = p.ndim == 2 and min(p.shape) >= 16 and not any(ex in name for ex in exclude_muon)
        eff_wd = weight_decay if use_muon else (weight_decay * 0.5)
        buckets.setdefault((use_muon, float(scale), float(eff_wd)), []).append(p)

    groups: List[Dict[str, object]] = []
    for (use_muon, scale, eff_wd), params in buckets.items():
        if not params:
            continue
        mult = muon_lr_mult if use_muon else 1.0
        groups.append(
            {
                "params": params,
                "is_muon": use_muon,
                "lr": base_lr * mult * scale,
                "lr_scale": scale,
                "muon_lr_mult": mult,
                "weight_decay": eff_wd,
            }
        )
    return groups


def build_hybrid_muon_optimizer(
    named_params: Iterable[Tuple[str, nn.Parameter]],
    base_lr: float = 2.0e-3,
    muon_lr_mult: float = 1.0,
    weight_decay: float = 0.04,
    group_lr_scales: Optional[Dict[int, float]] = None,
    engram_table_lr_mult: float = 5.0,
) -> HybridMuonAdamW:
    groups = _partition_muon_groups(
        named_params,
        base_lr=base_lr,
        muon_lr_mult=muon_lr_mult,
        weight_decay=weight_decay,
        group_lr_scales=group_lr_scales,
        engram_table_lr_mult=engram_table_lr_mult,
    )
    return HybridMuonAdamW(groups, lr=base_lr, weight_decay=weight_decay)


def sync_hybrid_muon_optimizer(
    optimizer: HybridMuonAdamW,
    named_params: Iterable[Tuple[str, nn.Parameter]],
    base_lr: float,
    muon_lr_mult: float = 1.0,
    weight_decay: float = 0.04,
    group_lr_scales: Optional[Dict[int, float]] = None,
    engram_table_lr_mult: float = 5.0,
    param_remap: Optional[Iterable[Tuple[nn.Parameter, nn.Parameter]]] = None,
) -> HybridMuonAdamW:
    """Zero-Amnesia Mitotic State Inheritance across expanded cortical & Engram Key tensors."""
    new_groups = _partition_muon_groups(
        named_params,
        base_lr=base_lr,
        muon_lr_mult=muon_lr_mult,
        weight_decay=weight_decay,
        group_lr_scales=group_lr_scales,
        engram_table_lr_mult=engram_table_lr_mult,
    )
    if param_remap:
        for old_p, new_p in param_remap:
            if old_p is new_p or old_p not in optimizer.state:
                continue
            old_st = optimizer.state[old_p]
            new_st: Dict[str, object] = {}
            for k_st, v_st in old_st.items():
                if (
                    isinstance(v_st, torch.Tensor)
                    and v_st.shape == old_p.shape
                    and new_p.ndim == old_p.ndim
                    and new_p.shape[1:] == old_p.shape[1:]
                ):
                    grown = torch.zeros(new_p.shape, device=v_st.device, dtype=v_st.dtype)
                    n_copy = min(old_p.shape[0], new_p.shape[0])
                    if n_copy > 0:
                        grown[:n_copy].copy_(v_st[:n_copy])
                    new_st[k_st] = grown
                elif isinstance(v_st, torch.Tensor):
                    new_st[k_st] = v_st.clone()
                else:
                    new_st[k_st] = v_st
            optimizer.state[new_p] = new_st

    live_ids = {id(p) for g in new_groups for p in g["params"]}  # type: ignore[union-attr]
    for p in [k for k in optimizer.state.keys() if id(k) not in live_ids]:
        del optimizer.state[p]
    optimizer.param_groups.clear()
    for g in new_groups:
        optimizer.add_param_group(g)
    return optimizer


@torch.no_grad()
def reset_cell_optimizer_state(optimizer: torch.optim.Optimizer, model: nn.Module, cell_idx: int) -> None:
    """Zero stale AdamW momentum strictly for a reborn daughter cell's slice after apoptosis."""
    if cell_idx <= 0:
        return
    d_slot = cell_idx - 1
    k_indexed = [getattr(model, a, None) for a in ("morphogen_dna", "alive_bias", "epigenetic_genes")]
    if getattr(model, "engram", None) is not None:
        k_indexed.append(model.engram.k_proj)  # type: ignore[union-attr]
    d_indexed = [
        getattr(model, a, None)
        for a in (
            "d_q_down",
            "d_q_up",
            "d_v_down",
            "d_v_up",
            "d_niche_w1",
            "d_niche_w3",
            "d_niche_w2",
            "d_persona",
        )
    ]

    targets = [(p, cell_idx) for p in k_indexed if p is not None] + [
        (p, d_slot) for p in d_indexed if p is not None
    ]
    for p, idx in targets:
        st = optimizer.state.get(p)
        if not st:
            continue
        for buf_name in ("exp_avg", "exp_avg_sq", "momentum_buffer", "buf"):
            t = st.get(buf_name)
            if isinstance(t, torch.Tensor) and t.ndim >= 1 and idx < t.shape[0]:
                t[idx].zero_()


def set_hybrid_muon_lr(optimizer: torch.optim.Optimizer, base_lr: float) -> None:
    for pg in optimizer.param_groups:
        pg["lr"] = base_lr * float(pg.get("muon_lr_mult", 1.0)) * float(pg.get("lr_scale", 1.0))