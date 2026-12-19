"""SOMA v8 Endogenous Modularity: Strict-Dormancy RIM, Shared Global Workspace (SW), and GNG Topology.

Replaces v7's pairwise O(K^2) CorticalEngine and hand-coded C0..C3 niche partitioning with three synergistic
mechanisms from cognitive/self-organizing literature:
  1. Strict-Dormancy RIM Competition (Goyal et al., 2020): Born cells compete via cosine keys against a
     learnable null-slot (abstention). Only the Top-k_A winning cells execute and receive gradients; all
     non-winning cells stay strictly dormant (exact 0.0 weight -> zero catastrophic interference).
  2. Tight Bandwidth-Limited Shared Global Workspace (Goyal et al., ICLR 2022; LoopViM, Dec 2026): Active RIM
     specialists compress proposals into a narrow 4..6-slot persistent blackboard (RMC input/forget gated)
     carried across recurrent loops, then broadcast globally back to the cortex in O(K * n_slots) time,
     strictly causal per token (100% <BOS>-isolated and O(1) KV-cache compatible).
  3. Growing Neural Gas Topology (Fritzke, NIPS 1994): Competitive Hebbian Learning (CHL) wires co-winning
     cells into an adaptive manifold graph with integer edge aging (`a_max`) and error-driven mitosis/apoptosis,
     implemented with zero GPU->CPU syncs.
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

        # Token <-> Workspace projections
        self.in_norm = RMSNorm(d_model)
        self.tok_to_ws = nn.Linear(d_model, self.ws_dim, bias=False)
        self.ws_to_tok = nn.Linear(self.ws_dim, d_model, bias=False)
        nn.init.normal_(self.tok_to_ws.weight, std=1.0 / math.sqrt(d_model))
        nn.init.zeros_(self.ws_to_tok.weight)  # smooth zero-start residual broadcast

        # Persistent bottleneck blackboard slots (1, 1, n_slots, ws_dim)
        self.init_slots = nn.Parameter(torch.randn(1, 1, self.n_slots, self.ws_dim) * 0.04)
        self.slot_norm = RMSNorm(self.ws_dim)

        # Competitive write into slots + RMC input/forget gates (Goyal et al., ICLR 2022)
        self.w_q = nn.Linear(self.ws_dim, self.ws_dim, bias=False)
        self.w_k = nn.Linear(self.ws_dim, self.ws_dim, bias=False)
        self.w_v = nn.Linear(self.ws_dim, self.ws_dim, bias=False)
        self.input_gate = nn.Linear(2 * self.ws_dim, self.ws_dim)
        self.forget_gate = nn.Linear(2 * self.ws_dim, self.ws_dim)
        nn.init.zeros_(self.input_gate.weight)
        nn.init.constant_(self.input_gate.bias, -0.5)
        nn.init.zeros_(self.forget_gate.weight)
        nn.init.constant_(self.forget_gate.bias, 1.0)

        # Global broadcast read from slots back to token stream
        self.r_q = nn.Linear(self.ws_dim, self.ws_dim, bias=False)
        self.r_k = nn.Linear(self.ws_dim, self.ws_dim, bias=False)
        self.r_v = nn.Linear(self.ws_dim, self.ws_dim, bias=False)
        self.bcast_gate = nn.Parameter(torch.full((d_model,), 0.20))

        # Learnable RIM null-slot (abstention) score & routing temperature
        self.null_logit = nn.Parameter(torch.tensor(-1.5))
        self.raw_route_temp = nn.Parameter(torch.tensor(math.log(math.expm1(2.0))))

    def init_state(self, bsz: int, seq_len: int, dtype: torch.dtype) -> torch.Tensor:
        """Return initial workspace blackboard `(B, T, n_slots, ws_dim)`."""
        return self.init_slots.to(dtype).expand(bsz, seq_len, -1, -1)

    def route_cells(
        self,
        q_ws: torch.Tensor,
        cell_key: torch.Tensor,
        cell_bias: torch.Tensor,
        forced_cell: Optional[int] = None,
        live_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Strict-dormancy RIM Top-k_A competition with null-slot abstention.

        Non-top-k_A cells receive EXACT 0.0 weight (strict dormancy: zero gradient interference).
        """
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
        logits = (torch.einsum("btd,kd->bkt", q_u, k_u) * (temp / float(self.ws_dim))) + cell_bias.float()[None, :, None]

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
        all_logits = torch.cat([masked_logits, null_col], dim=1)
        all_probs = F.softmax(all_logits, dim=1)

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
        """Run one strictly-causal RIM specialist + Global Workspace write/broadcast step."""
        bsz, seq_len, _ = h.shape
        k_cells = cell_key.shape[0]
        dtype = h.dtype

        hn = self.in_norm(h)
        q_ws = self.tok_to_ws(hn)

        eff_live = live_mask
        if do_knockout and k_cells >= 3 and knockout_prob > 0.0 and forced_cell is None:
            hit = torch.rand(bsz, device=h.device) < knockout_prob
            victim = torch.randint(1, k_cells, (bsz,), device=h.device)
            ko_keep = ~(F.one_hot(victim, k_cells).bool() & hit[:, None])
        else:
            ko_keep = None

        alive, null_w, _ = self.route_cells(q_ws, cell_key, cell_bias, forced_cell=forced_cell, live_mask=eff_live)
        if ko_keep is not None:
            alive = alive * ko_keep[:, :, None].to(dtype)
            denom = (alive.sum(dim=1, keepdim=True) + null_w.unsqueeze(1)).clamp(min=1e-6)
            alive = alive / denom
            null_w = null_w / denom.squeeze(1)

        u = F.silu(torch.einsum("btd,krd->bktr", hn, cell_down.to(dtype)))
        wu = alive.unsqueeze(-1) * u

        rim_delta = torch.einsum("bktr,kdr->btd", wu, cell_up.to(dtype))
        ws_prop_cells = torch.einsum("bktr,kwr->bktw", wu, cell_ws_proj.to(dtype))
        ws_prop = (ws_prop_cells * ws_write_gain.to(dtype)[None, :, None, None]).sum(dim=1)

        sn = self.slot_norm(ws_slots)
        write_kv = torch.cat([sn, q_ws.unsqueeze(2), ws_prop.unsqueeze(2)], dim=2)
        wq = self.w_q(sn)
        wk = self.w_k(write_kv)
        wv = self.w_v(write_kv)
        w_scores = torch.einsum("btsw,btmw->btsm", wq.float(), wk.float()) * self.scale
        w_attn = F.softmax(w_scores, dim=-1).to(dtype)
        cand = torch.einsum("btsm,btmw->btsw", w_attn, wv)

        gate_in = torch.cat([sn, cand], dim=-1)
        i_gate = torch.sigmoid(self.input_gate(gate_in).float()).to(dtype)
        f_gate = torch.sigmoid(self.forget_gate(gate_in).float()).to(dtype)
        prior = self.init_slots.to(dtype).expand(bsz, seq_len, -1, -1)
        next_ws = self.slot_norm(f_gate * ws_slots + (1.0 - f_gate) * prior + i_gate * cand)

        rq = self.r_q(q_ws)
        rk = self.r_k(next_ws)
        rv = self.r_v(next_ws)
        r_scores = torch.einsum("btw,btsw->bts", rq.float(), rk.float()) * self.scale
        r_attn = F.softmax(r_scores, dim=-1).to(dtype)
        bcast = torch.einsum("bts,btsw->btw", r_attn, rv)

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
    """Zero-sync Fritzke (1994) Growing Neural Gas local error and Competitive Hebbian Learning (CHL) updates.

    Uses fixed-size `scatter_add_` over `K` and `K*K` (<= 36 entries) with zero boolean masking and zero CUDA syncs.
    """
    k_cells = gng_error.shape[0]
    w = alive_weights.detach().float()  # (B, K, T)
    valid = (
        torch.ones((w.shape[0], w.shape[2]), device=w.device, dtype=torch.float32)
        if tok_valid is None
        else tok_valid.detach().float()
    )

    # 1. Local responsibility-weighted error accumulation (Fritzke Step 3 & Step 8)
    gng_error.mul_(error_decay)
    if per_token_loss is not None:
        loss_bt = per_token_loss.detach().float() * valid  # (B, T)
        cell_mass = (w * valid.unsqueeze(1)).sum(dim=(0, 2))
        cell_err = (w * loss_bt.unsqueeze(1)).sum(dim=(0, 2)) / cell_mass.clamp(min=1.0)
        has_mass = cell_mass > 1e-3
        gng_error.add_(torch.where(has_mass, (1.0 - error_decay) * cell_err, torch.zeros_like(cell_err)).to(gng_error))

    if k_cells < 2:
        return

    # 2. Vectorized zero-sync CHL on (s1, s2) winners + edge aging (Fritzke Steps 2, 5, 6)
    dev = gng_edges.device
    w_btk = w.permute(0, 2, 1)  # (B, T, K)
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

    # Zero self-loops and prune edges older than max_age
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