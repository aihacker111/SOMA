"""SOMA v8 Endogenous Modularity: Strict-Dormancy RIM, Shared Global Workspace (SW), and GNG Topology.

Optimized with zero-sync GNG scatter updates and cuBLAS `F.linear`/`matmul` workspace kernels for fast eager
and compiled execution with low activation VRAM.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .primitives import RMSNorm, unit_rms

_BLOCKED = -1e4


def make_orthogonal_keys(k: int, dim: int, seed: int = 1337) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(max(k, dim), dim, generator=gen))
    return F.normalize(q[:k], dim=-1)


class SharedGlobalWorkspace(nn.Module):
    """Bottleneck persistent Global Workspace (4..6 slots) + Strict-Dormancy RIM competition & broadcast."""

    def __init__(
        self,
        d_model: int = 512,
        ws_dim: int = 64,
        n_slots: int = 4,
        rim_top_k: int = 2,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.ws_dim = max(16, int(ws_dim))
        self.n_slots = max(2, int(n_slots))
        self.rim_top_k = max(1, int(rim_top_k))
        self.scale = 1.0 / math.sqrt(self.ws_dim)

        self.in_norm = RMSNorm(d_model)
        self.tok_to_ws = nn.Linear(d_model, self.ws_dim, bias=False)
        self.ws_to_tok = nn.Linear(self.ws_dim, d_model, bias=False)
        nn.init.normal_(self.tok_to_ws.weight, std=1.0 / math.sqrt(d_model))
        nn.init.zeros_(self.ws_to_tok.weight)

        self.init_slots = nn.Parameter(torch.randn(1, 1, self.n_slots, self.ws_dim) * 0.04)
        self.slot_norm = RMSNorm(self.ws_dim)

        self.w_q = nn.Linear(self.ws_dim, self.ws_dim, bias=False)
        self.w_k = nn.Linear(self.ws_dim, self.ws_dim, bias=False)
        self.w_v = nn.Linear(self.ws_dim, self.ws_dim, bias=False)
        self.input_gate = nn.Linear(2 * self.ws_dim, self.ws_dim)
        self.forget_gate = nn.Linear(2 * self.ws_dim, self.ws_dim)
        nn.init.zeros_(self.input_gate.weight)
        nn.init.constant_(self.input_gate.bias, -0.5)
        nn.init.zeros_(self.forget_gate.weight)
        nn.init.constant_(self.forget_gate.bias, 1.0)

        self.r_q = nn.Linear(self.ws_dim, self.ws_dim, bias=False)
        self.r_k = nn.Linear(self.ws_dim, self.ws_dim, bias=False)
        self.r_v = nn.Linear(self.ws_dim, self.ws_dim, bias=False)
        self.bcast_gate = nn.Parameter(torch.full((d_model,), 0.20))

        self.null_logit = nn.Parameter(torch.tensor(-1.5))
        self.raw_route_temp = nn.Parameter(torch.tensor(math.log(math.expm1(2.0))))

    def init_state(self, bsz: int, seq_len: int, dtype: torch.dtype) -> torch.Tensor:
        return self.init_slots.to(dtype).expand(bsz, seq_len, -1, -1)

    def route_cells(
        self,
        q_ws: torch.Tensor,
        cell_key: torch.Tensor,
        cell_bias: torch.Tensor,
        forced_cell: Optional[int] = None,
        live_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Strict-dormancy RIM Top-k_A competition with null-slot abstention."""
        bsz, seq_len, _ = q_ws.shape
        k_cells = cell_key.shape[0]
        dtype = q_ws.dtype

        if forced_cell is not None:
            weights = q_ws.new_zeros((bsz, k_cells, seq_len))
            weights[:, forced_cell, :] = 1.0
            null_w = q_ws.new_zeros((bsz, seq_len))
            raw_logits = q_ws.new_zeros((bsz, k_cells, seq_len), dtype=torch.float32)
            return weights, null_w, raw_logits

        q_u = unit_rms(q_ws.float())
        k_u = unit_rms(cell_key.float())
        temp = F.softplus(self.raw_route_temp.float()).clamp(min=0.5, max=12.0)
        logits = F.linear(q_u, k_u).transpose(1, 2) * (temp / float(self.ws_dim)) + cell_bias.float()[None, :, None]

        if live_mask is not None:
            logits = logits.masked_fill(~live_mask[None, :, None], _BLOCKED)

        k_active = min(k_cells, self.rim_top_k)
        if k_cells > k_active:
            _, topk_idx = torch.topk(logits, k=k_active, dim=1)
            active_mask = torch.zeros_like(logits, dtype=torch.bool).scatter_(1, topk_idx, True)
            if live_mask is not None:
                active_mask = active_mask & live_mask[None, :, None]
            masked_logits = logits.masked_fill(~active_mask, -1e9)
        else:
            active_mask = live_mask[None, :, None].expand_as(logits) if live_mask is not None else torch.ones_like(logits, dtype=torch.bool)
            masked_logits = logits.masked_fill(~active_mask, -1e9)

        null_col = self.null_logit.float().view(1, 1, 1).expand(bsz, 1, seq_len)
        all_probs = F.softmax(torch.cat([masked_logits, null_col], dim=1), dim=1)

        weights = all_probs[:, :k_cells, :] * active_mask.float()
        null_w = all_probs[:, k_cells, :]
        return weights.to(dtype), null_w.to(dtype), logits

    def step(
        self,
        h: torch.Tensor,
        ws_slots: torch.Tensor,
        cell_key: torch.Tensor,
        cell_bias: torch.Tensor,
        cell_down: torch.Tensor,
        cell_up: torch.Tensor,
        cell_ws_proj: torch.Tensor,
        ws_write_gain: torch.Tensor,
        forced_cell: Optional[int] = None,
        live_mask: Optional[torch.Tensor] = None,
        do_knockout: bool = False,
        knockout_prob: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fast cuBLAS RIM specialist + Global Workspace write/broadcast step."""
        bsz, seq_len, dim = h.shape
        k_cells = cell_key.shape[0]
        r = cell_down.shape[1]
        dtype = h.dtype

        hn = self.in_norm(h)
        q_ws = self.tok_to_ws(hn)

        if do_knockout and k_cells >= 3 and knockout_prob > 0.0 and forced_cell is None:
            hit = torch.rand(bsz, device=h.device) < knockout_prob
            victim = torch.randint(1, k_cells, (bsz,), device=h.device)
            ko_keep = ~(F.one_hot(victim, k_cells).bool() & hit[:, None])
        else:
            ko_keep = None

        alive, null_w, _ = self.route_cells(q_ws, cell_key, cell_bias, forced_cell=forced_cell, live_mask=live_mask)
        if ko_keep is not None:
            alive = alive * ko_keep[:, :, None].to(dtype)
            denom = (alive.sum(dim=1, keepdim=True) + null_w.unsqueeze(1)).clamp(min=1e-6)
            alive = alive / denom
            null_w = null_w / denom.squeeze(1)

        # Single dense GEMMs instead of 4D einsums (faster eager + zero 4D ws_prop_cells tensor!)
        u_bt = F.silu(F.linear(hn, cell_down.to(dtype).reshape(k_cells * r, dim))).view(bsz, seq_len, k_cells, r)
        wu_bt = (u_bt * alive.transpose(1, 2).unsqueeze(-1)).reshape(bsz, seq_len, k_cells * r)
        rim_delta = F.linear(wu_bt, cell_up.to(dtype).transpose(0, 1).reshape(dim, k_cells * r))
        ws_w = (cell_ws_proj.to(dtype) * ws_write_gain.to(dtype)[:, None, None]).transpose(0, 1).reshape(
            self.ws_dim, k_cells * r
        )
        ws_prop = F.linear(wu_bt, ws_w)

        sn = self.slot_norm(ws_slots)
        write_kv = torch.cat([sn, q_ws.unsqueeze(2), ws_prop.unsqueeze(2)], dim=2)
        wq = self.w_q(sn)
        wk = self.w_k(write_kv)
        wv = self.w_v(write_kv)
        w_scores = torch.matmul(wq, wk.transpose(-1, -2)).float() * self.scale
        w_attn = F.softmax(w_scores, dim=-1).to(dtype)
        cand = torch.matmul(w_attn, wv)

        gate_in = torch.cat([sn, cand], dim=-1)
        i_gate = torch.sigmoid(self.input_gate(gate_in).float()).to(dtype)
        f_gate = torch.sigmoid(self.forget_gate(gate_in).float()).to(dtype)
        prior = self.init_slots.to(dtype).expand(bsz, seq_len, -1, -1)
        next_ws = self.slot_norm(f_gate * ws_slots + (1.0 - f_gate) * prior + i_gate * cand)

        rq = self.r_q(q_ws)
        rk = self.r_k(next_ws)
        rv = self.r_v(next_ws)
        r_scores = torch.matmul(rq.unsqueeze(-2), rk.transpose(-1, -2)).squeeze(-2).float() * self.scale
        r_attn = F.softmax(r_scores, dim=-1).to(dtype)
        bcast = torch.matmul(r_attn.unsqueeze(-2), rv).squeeze(-2)

        h_out = h + rim_delta + torch.tanh(self.bcast_gate).to(dtype) * self.ws_to_tok(bcast)
        ws_activity = i_gate.detach().float().mean()
        return h_out, next_ws, alive, null_w, ws_activity


# ---------------------------------------------------------------------- GNG Topology (Fritzke, NIPS 1994)

@torch.no_grad()
def update_gng_topology(
    gng_error: torch.Tensor,
    gng_edges: torch.Tensor,
    gng_edge_age: torch.Tensor,
    alive_weights: torch.Tensor,
    per_token_loss: Optional[torch.Tensor] = None,
    tok_valid: Optional[torch.Tensor] = None,
    max_age: int = 50,
    error_decay: float = 0.985,
) -> None:
    """Zero-sync Fritzke (1994) Growing Neural Gas local error and Competitive Hebbian Learning (CHL) updates."""
    k_cells = gng_error.shape[0]
    w = alive_weights.detach().float()
    valid = (
        torch.ones((w.shape[0], w.shape[2]), device=w.device, dtype=torch.float32)
        if tok_valid is None
        else tok_valid.detach().float()
    )

    gng_error.mul_(error_decay)
    if per_token_loss is not None:
        loss_bt = per_token_loss.detach().float() * valid
        cell_mass = (w * valid.unsqueeze(1)).sum(dim=(0, 2))
        cell_err = (w * loss_bt.unsqueeze(1)).sum(dim=(0, 2)) / cell_mass.clamp(min=1.0)
        has_mass = cell_mass > 1e-3
        gng_error.add_(torch.where(has_mass, (1.0 - error_decay) * cell_err, torch.zeros_like(cell_err)).to(gng_error))

    if k_cells < 2:
        return

    dev = gng_edges.device
    w_btk = w.permute(0, 2, 1)
    top2 = torch.topk(w_btk, k=2, dim=-1)
    s1 = top2.indices[..., 0]
    s2 = top2.indices[..., 1]
    valid_b = valid > 0.5
    co_active = (top2.values[..., 1] > 1e-4) & valid_b

    won_counts = torch.zeros(k_cells, dtype=torch.int32, device=dev)
    won_counts.scatter_add_(0, s1.reshape(-1).to(dev), valid_b.to(torch.int32).reshape(-1).to(dev))
    won_any = won_counts > 0
    touch = (won_any[:, None] | won_any[None, :]) & gng_edges
    gng_edge_age.add_(touch.to(gng_edge_age.dtype))

    pair_idx = (s1 * k_cells + s2).reshape(-1).to(dev)
    pair_counts = torch.zeros(k_cells * k_cells, dtype=torch.int32, device=dev)
    pair_counts.scatter_add_(0, pair_idx, co_active.to(torch.int32).reshape(-1).to(dev))
    co_mat = pair_counts.view(k_cells, k_cells) > 0
    co_sym = co_mat | co_mat.t()
    gng_edges.logical_or_(co_sym)
    gng_edge_age.masked_fill_(co_sym, 0)

    eye = torch.eye(k_cells, dtype=torch.bool, device=dev)
    gng_edges.masked_fill_(eye, False)
    stale = gng_edge_age > int(max_age)
    gng_edges.masked_fill_(stale, False)
    gng_edge_age.masked_fill_(~gng_edges, 0)


@torch.no_grad()
def select_gng_parent_and_neighbor(
    gng_error: torch.Tensor, gng_edges: torch.Tensor, forced_parent: Optional[int] = None
) -> Tuple[int, Optional[int]]:
    """Select overloaded parent `q = argmax gng_error` and its worst CHL neighbor `f` (Fritzke Step 7)."""
    k_cells = gng_error.shape[0]
    if forced_parent is not None:
        q = int(forced_parent)
    elif float(gng_error.max().item()) > 1e-8:
        q = int(gng_error.argmax().item())
    else:
        q = 0
    if k_cells < 2:
        return q, None
    nbs = gng_edges[q].nonzero(as_tuple=False).flatten()
    if nbs.numel() == 0:
        return q, None
    f = int(nbs[gng_error[nbs].argmax()].item())
    return q, f