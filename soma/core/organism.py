"""SOMA v8.2 PA2 Organism: Self-Calibrated Stochastic Equilibrium Reasoner + Orbiting Cortical Plasmids (<= 5M).

Four non-overlapping biological/mathematical organs in one strictly causal single-stream pipeline:
  1. Sensory Reflex (Prelude):  Thalamus LanguageAdapter (+ learned per-token temp_head) + O(d) Conv-DeltaNet
                                + O(1) Engram Conditional Memory + Temporal Asymmetric Zero-Bleed Sparsemax DAM.
  2. Stochastic Cortex:         4-Layer Monarch H-LPT Shared-KV FoX + Kafraj 2026 Distributed Exponential DAM
                                + Orbiting Cortical Plasmids (Per-Layer LoRA micro-experts routed via RIM cells)
                                + Heteroscedastic Langevin pi(z|x) + DSM + Local EqProp + InfiLoop + FPRM.
  3. Conscious Workspace (RIM): Tight 4-slot persistent Shared Global Workspace + Strict-Dormancy Top-k_A RIM
                                specialists + Fritzke (1994) GNG mitosis, apoptosis & Horizontal Gene Transfer (HGT).
  4. Motor Coda & Metacog:      Untied MotorBlock + weight-tied LM head + Learned Metacognitive Controller
                                (`meta_head` for <THINK> & compute tier) + Internal Self-Verifier (`value_head`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .adapters import BaseModalityAdapter, LanguageAdapter
from .config import LoopTraceStep, SOMACache, SOMAConfig, SOMAOutput
from .cortex import (
    DistributedExponentialDAM,
    LayerCache,
    MotorBlock,
    ParallelSwiGLUDistDAM,
    SharedKV,
    UnifiedAssociativeLayer,
)
from .engram import EngramCache, EngramConditionalMemory
from .losses import (
    contraction_loss,
    dam_sparsity_loss,
    denoising_score_loss,
    differentiation_loss,
    exit_entropy_loss,
    metacog_calibration_loss,
    stochastic_kl_loss,
    token_cross_entropy,
    value_calibration_loss,
)
from .memory import (
    DeltaCache,
    EpisodicCache,
    EpisodicReadCache,
    MemoryResult,
    PlasticWorkingMemory,
    SOMAState,
)
from .primitives import RMSNorm, build_fox_block_mask, build_rope_cache, document_causal_mask, document_starts, unit_rms
from .workspace import SharedGlobalWorkspace, make_orthogonal_keys, update_gng_topology

NUM_GENES = 3
_SOFTPLUS_ONE = 0.5413


class Percept(NamedTuple):
    """Everything the recurrent cortex needs about the input stream."""

    stream: torch.Tensor
    memory: MemoryResult
    cos: torch.Tensor
    sin: torch.Tensor
    attn_mask: Optional[torch.Tensor]
    doc_starts: Optional[torch.Tensor]
    tok_valid: torch.Tensor
    ep_key_bank: Optional[torch.Tensor] = None
    ep_val_bank: Optional[torch.Tensor] = None
    ep_read_mask: Optional[torch.Tensor] = None
    ep_bank_pos: Optional[torch.Tensor] = None
    ep_tok_pos: Optional[torch.Tensor] = None
    ep_bank_valid: Optional[torch.Tensor] = None
    block_mask: Any = None
    engram_cache: Optional[EngramCache] = None
    engram_gate: Optional[torch.Tensor] = None
    ep_read_cache: Optional[EpisodicReadCache] = None


@dataclass
class _InfiLoopState:
    m: torch.Tensor
    n: torch.Tensor
    d: torch.Tensor

    def detach(self) -> "_InfiLoopState":
        return _InfiLoopState(self.m.detach(), self.n.detach(), self.d.detach())


class SOMAOrganism(nn.Module):
    """Unified SOMA v8.2 organism growing endogenously from K=1 embryo to K=max_cells RIM specialists + plasmids."""

    def __init__(self, cfg: Optional[SOMAConfig] = None, adapter: Optional[BaseModalityAdapter] = None) -> None:
        super().__init__()
        self.cfg = c = cfg or SOMAConfig()
        d = self.d_model = c.d_model
        self.head_dim = d // c.n_heads
        self.kv_dim = c.n_kv_heads * self.head_dim
        self.plasmids_per_cell = max(0, int(c.plasmids_per_cell))
        self.plasmid_rank = max(1, int(c.plasmid_rank))

        self.adapter = adapter or LanguageAdapter(
            c.vocab_size, d, thalamus_dim=c.thalamus_dim, use_temp_head=c.use_self_calibration
        )
        self.memory = PlasticWorkingMemory(
            d, c.mem_heads, c.mem_slots, c.mem_slot_dim, c.mem_chunk_size,
            c.use_fast_weights, c.use_slots, c.mem_min_halflife, c.mem_max_halflife,
            c.use_mem_conv, c.use_episodic, c.ep_chunk_size, c.ep_capacity,
            ep_mode=c.ep_mode, ep_temporal=c.ep_temporal, ep_heads=c.ep_heads,
            n_columns=c.n_columns, tract_rank=c.tract_rank, use_column_mix=c.use_column_mix,
        )
        self.engram: Optional[EngramConditionalMemory] = (
            EngramConditionalMemory(
                d, c.engram_table_size, c.engram_heads, c.engram_dim_per_head, c.engram_dropout
            )
            if c.use_engram
            else None
        )
        self.motor = MotorBlock(
            d, c.motor_mlp, n_columns=c.n_columns, tract_rank=c.tract_rank, use_column_mix=c.use_column_mix
        )

        mid = c.core_layers // 2

        def _layer_mixer(idx: int) -> str:
            if c.core_arch == "hybrid":
                return "fox" if idx == mid else "deltanet"
            if c.core_arch == "all_fox":
                return "fox"
            if c.core_arch == "all_selective":
                return "selective"
            if c.core_arch == "all_standard":
                return "standard"
            raise ValueError(f"Unknown core_arch={c.core_arch!r}")

        def _layer_ffn(idx: int) -> str:
            if c.ffn_type == "parallel_dist_dam":
                return "parallel_dist_dam" if idx == mid else "swiglu"
            if c.ffn_type == "dist_dam":
                return "dist_dam" if idx == mid else "swiglu"
            if c.ffn_type == "hybrid_dam":
                return "hybrid_dam" if idx == mid else "swiglu"
            return c.ffn_type

        self.core_layers = nn.ModuleList(
            UnifiedAssociativeLayer(
                d, c.n_heads, c.n_kv_heads, c.core_mlp,
                mixer_type=_layer_mixer(i),
                ffn_type=_layer_ffn(i),
                n_memories=c.core_memories,
                dam_mode=c.dam_mode,
                mem_heads=c.mem_heads,
                mem_chunk_size=c.mem_chunk_size,
                mem_min_halflife=c.mem_min_halflife,
                mem_max_halflife=c.mem_max_halflife,
                use_mem_conv=c.use_mem_conv,
                fox_min_halflife=c.fox_min_halflife,
                fox_max_halflife=c.fox_max_halflife,
                n_columns=c.n_columns,
                tract_rank=c.tract_rank,
                ffn_tract_rank=c.ffn_tract_rank,
                use_column_mix=c.use_column_mix,
                res_scale_init=c.fprm_res_scale,
            )
            for i in range(c.core_layers)
        )
        self._has_shared_dam = any(layer.is_dam for layer in self.core_layers)
        self._dam_layer_idx: Optional[int] = next((i for i, l in enumerate(self.core_layers) if l.is_dam), None)
        self.n_columns = max(1, c.n_columns)

        self.step_emb = (
            nn.Parameter(torch.randn(max(1, c.max_step_emb), d) * 0.01) if c.use_step_emb else None
        )
        self.loop_norm = RMSNorm(d)
        self.inject_norm = RMSNorm(d)
        self.anchor_gate = nn.Parameter(torch.full((d,), -0.8))
        self.ep_loop_gate = nn.Parameter(torch.full((d,), 0.15)) if c.use_episodic else None
        self.out_gate = nn.Parameter(torch.ones(d))
        self.plasmid_layer_gate: Optional[nn.Parameter] = (
            nn.Parameter(torch.full((c.core_layers,), 0.25)) if self.plasmids_per_cell > 0 else None
        )

        if c.use_stochastic_loops and c.langevin_rank > 0:
            self.sigma_down: Optional[nn.Linear] = nn.Linear(d, c.langevin_rank, bias=False)
            self.sigma_up: Optional[nn.Linear] = nn.Linear(c.langevin_rank, d, bias=True)
            nn.init.normal_(self.sigma_down.weight, std=1.0 / math.sqrt(d))
            nn.init.normal_(self.sigma_up.weight, std=0.05 / math.sqrt(c.langevin_rank))
            nn.init.constant_(self.sigma_up.bias, -1.1)
        else:
            self.sigma_down = None
            self.sigma_up = None

        if c.use_infiloop:
            self.infiloop_q: Optional[nn.Parameter] = nn.Parameter(torch.zeros(d))
            self.infiloop_raw_decay: Optional[nn.Parameter] = nn.Parameter(torch.tensor(0.0))
        else:
            self.infiloop_q = None
            self.infiloop_raw_decay = None

        if c.ouro_weight > 0.0:
            self.exit_head: Optional[nn.Linear] = nn.Linear(d, 1)
            nn.init.zeros_(self.exit_head.weight)
            nn.init.constant_(self.exit_head.bias, -2.0)
        else:
            self.exit_head = None

        # SOMA v8.2 Self-Calibration Heads (2,068 + 513 = 2,581 params; zero-init for smooth v8.1 -> v8.2 upgrade)
        if c.use_self_calibration:
            self.meta_head: Optional[nn.Linear] = nn.Linear(d + 4, 4)
            nn.init.zeros_(self.meta_head.weight)
            nn.init.zeros_(self.meta_head.bias)
            self.value_head: Optional[nn.Linear] = nn.Linear(d, 1)
            nn.init.zeros_(self.value_head.weight)
            nn.init.zeros_(self.value_head.bias)
            self.register_buffer("turn_ce_ema", torch.tensor(1.5, dtype=torch.float32))
        else:
            self.meta_head = None
            self.value_head = None
            self.register_buffer("turn_ce_ema", torch.tensor(1.5, dtype=torch.float32), persistent=False)

        self.workspace: Optional[SharedGlobalWorkspace] = (
            SharedGlobalWorkspace(d, ws_dim=c.ws_dim, n_slots=c.ws_slots, rim_top_k=c.rim_top_k)
            if c.use_workspace
            else None
        )
        self._rope_cache: Optional[Tuple[int, torch.device, torch.dtype, torch.Tensor, torch.Tensor]] = None
        self._deterministic_mode: bool = False

        self._init_population(max(1, min(c.init_cells, c.max_cells)))

        if c.param_cap > 0 and self.projected_capped_parameters_at(c.max_cells) > c.param_cap:
            raise ValueError(
                f"{self.projected_capped_parameters_at(c.max_cells):,} capped parameters at K={c.max_cells} exceed "
                f"param_cap={c.param_cap:,}. Check vocab_size ({c.vocab_size}), core_mlp ({c.core_mlp}), "
                f"engram_table_size ({c.engram_table_size}), or plasmids_per_cell ({c.plasmids_per_cell})."
            )

    def _init_population(self, k: int) -> None:
        c, d = self.cfg, self.d_model
        self.num_cells = k
        self.cell_labels = ["stem_embryo"] + [f"rim_c{i}" for i in range(1, k)]

        self.cell_key = nn.Parameter(make_orthogonal_keys(k, c.ws_dim))
        self.cell_bias = nn.Parameter(torch.zeros(k))
        self.epigenetic_genes = nn.Parameter(torch.zeros(k, NUM_GENES))
        self.cell_down = nn.Parameter(torch.randn(k, c.cell_rank, d) / math.sqrt(d))
        self.cell_up = nn.Parameter(torch.zeros(k, d, c.cell_rank))
        self.cell_ws_proj = nn.Parameter(torch.zeros(k, c.ws_dim, c.cell_rank))

        if self.plasmids_per_cell > 0:
            m, r_p = self.plasmids_per_cell, self.plasmid_rank
            p_keys = torch.stack([make_orthogonal_keys(m, c.ws_dim, seed=2027 + i * 37) for i in range(k)], dim=0)
            self.plasmid_key: Optional[nn.Parameter] = nn.Parameter(p_keys)
            self.plasmid_bias: Optional[nn.Parameter] = nn.Parameter(torch.zeros(k, m))
            self.plasmid_down: Optional[nn.Parameter] = nn.Parameter(torch.randn(k, m, r_p, d) / math.sqrt(d))
            self.plasmid_up: Optional[nn.Parameter] = nn.Parameter(torch.zeros(k, m, d, r_p))
            self.register_buffer("plasmid_atp", torch.ones((k, m), dtype=torch.float32))
            self.register_buffer("plasmid_usage_ema", torch.full((k, m), 1.0 / (k * m), dtype=torch.float32))
        else:
            self.plasmid_key = self.plasmid_bias = self.plasmid_down = self.plasmid_up = None
            self.register_buffer("plasmid_atp", torch.zeros((0, 0), dtype=torch.float32), persistent=False)
            self.register_buffer("plasmid_usage_ema", torch.zeros((0, 0), dtype=torch.float32), persistent=False)

        self.register_buffer("gng_error", torch.zeros(k, dtype=torch.float32))
        edges = torch.zeros((k, k), dtype=torch.bool)
        if k > 1:
            for i in range(k):
                edges[i, (i + 1) % k] = edges[(i + 1) % k, i] = True
        self.register_buffer("gng_edges", edges)
        self.register_buffer("gng_edge_age", torch.zeros((k, k), dtype=torch.int32))
        self.register_buffer("cell_alive_ema", torch.full((k,), 1.0 / k, dtype=torch.float32))
        self.register_buffer("cell_atp", torch.ones(k, dtype=torch.float32))

    @torch.no_grad()
    def observe_gng(
        self,
        alive_weights: Optional[torch.Tensor],
        per_token_ce: Optional[torch.Tensor],
        input_ids: torch.Tensor,
        pad_id: int = 0,
    ) -> None:
        if alive_weights is None:
            return
        tok_valid = (input_ids != pad_id).float()
        update_gng_topology(
            self.gng_error,
            self.gng_edges,
            self.gng_edge_age,
            alive_weights,
            per_token_loss=per_token_ce,
            tok_valid=tok_valid,
            max_age=self.cfg.gng_max_age,
        )

    @torch.no_grad()
    def update_alive_bias_balance(
        self,
        alive_weights: torch.Tensor,
        input_ids: torch.Tensor,
        pad_id: int = 0,
        step_size: float = 0.015,
        max_bias: float = 0.75,
    ) -> None:
        if self.num_cells < 2:
            return
        shares = self.alive_shares(alive_weights, input_ids, pad_id)
        self.cell_bias.add_(step_size * (1.0 / self.num_cells - shares).clamp(-0.25, 0.25))
        self.cell_bias.sub_(self.cell_bias.mean())
        self.cell_bias.clamp_(-max_bias, max_bias)

    @staticmethod
    def alive_shares(alive_weights: torch.Tensor, input_ids: torch.Tensor, pad_id: int = 0) -> torch.Tensor:
        valid = (input_ids != pad_id).float()
        w = alive_weights.float()
        denom = (w * valid.unsqueeze(1)).sum().clamp(min=1.0)
        return (w * valid.unsqueeze(1)).sum(dim=(0, 2)) / denom

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def engram_table_parameters(self) -> int:
        return 0 if self.engram is None else self.engram.table.weight.numel()

    def projected_parameters_at(self, target_cells: int) -> int:
        c, d = self.cfg, self.d_model
        per_cell = c.ws_dim + 1 + NUM_GENES + c.cell_rank * d + d * c.cell_rank + c.ws_dim * c.cell_rank
        if self.plasmids_per_cell > 0:
            per_cell += self.plasmids_per_cell * (c.ws_dim + 1 + 2 * self.plasmid_rank * d)
        return self.count_parameters() + max(0, target_cells - self.num_cells) * per_cell

    def projected_capped_parameters_at(self, target_cells: int) -> int:
        total = self.projected_parameters_at(target_cells)
        if not self.cfg.engram_counts_toward_cap:
            total -= self.engram_table_parameters()
        return total

    def parameter_breakdown(self) -> Dict[str, int]:
        parts = {
            "language_adapter": ("adapter.",),
            "engram_memory": ("engram.",),
            "sensory_memory": ("memory.",),
            "motor_readout": ("motor.",),
            "global_workspace": ("workspace.",),
            "self_calibration": ("meta_head.", "value_head."),
            "rim_cells": ("cell_key", "cell_bias", "epigenetic_genes", "cell_down", "cell_up", "cell_ws_proj", "plasmid_"),
        }
        counts = {
            name: sum(p.numel() for n, p in self.named_parameters() if n.startswith(prefixes))
            for name, prefixes in parts.items()
        }
        total = self.count_parameters()
        counts["recurrent_cortex"] = total - sum(counts.values())
        return {
            **counts,
            "orbiting_plasmids": sum(p.numel() for n, p in self.named_parameters() if n.startswith("plasmid_")),
            "num_cells": self.num_cells,
            "max_cells": self.cfg.max_cells,
            "total_params": total,
            "projected_max_cells_params": self.projected_parameters_at(self.cfg.max_cells),
            "projected_capped_params": self.projected_capped_parameters_at(self.cfg.max_cells),
        }

    def _route_plasmids(self, h_base_tok: torch.Tensor, alive: torch.Tensor) -> Optional[torch.Tensor]:
        """Hierarchical micro-routing: orbiting plasmids compete softly inside each active RIM cell `(B, K, M, T)`."""
        if self.plasmid_key is None or self.plasmid_bias is None or self.plasmids_per_cell <= 0:
            return None
        bsz, seq_len, _ = h_base_tok.shape
        k_cells, m_pl, ws_d = self.plasmid_key.shape
        q_ws = (
            self.workspace.tok_to_ws(self.workspace.in_norm(h_base_tok))
            if self.workspace is not None
            else h_base_tok[..., :ws_d]
        )
        q_u = unit_rms(q_ws.float())
        k_u = unit_rms(self.plasmid_key.float()).reshape(k_cells * m_pl, ws_d)
        logits = F.linear(q_u, k_u).view(bsz, seq_len, k_cells, m_pl)
        logits = logits * (2.0 / float(ws_d)) + self.plasmid_bias.float()[None, None, :, :]
        pi = F.softmax(logits, dim=-1)
        w = pi.permute(0, 2, 3, 1) * alive.float().unsqueeze(2)
        return w.to(h_base_tok.dtype)

    def _apply_plasmids(self, h: torch.Tensor, plasmid_w: torch.Tensor, layer_idx: int) -> torch.Tensor:
        """Inject active orbiting cortical plasmids directly into `core_layers[1..L-1]` via one fused GEMM."""
        assert self.plasmid_down is not None and self.plasmid_up is not None and self.plasmid_layer_gate is not None
        if layer_idx == 0 and len(self.core_layers) > 1:
            return h
        bsz, _, seq_len, dim = h.shape
        k_cells, m_pl, r_p, _ = self.plasmid_down.shape
        dtype = h.dtype
        h_in = self.loop_norm(h[:, 0])
        u = F.silu(F.linear(h_in, self.plasmid_down.to(dtype).reshape(k_cells * m_pl * r_p, dim)))
        u = u.view(bsz, seq_len, k_cells * m_pl, r_p)
        w_flat = plasmid_w.permute(0, 3, 1, 2).reshape(bsz, seq_len, k_cells * m_pl, 1).to(dtype)
        wu = (u * w_flat).reshape(bsz, seq_len, k_cells * m_pl * r_p)
        p_up = self.plasmid_up.to(dtype).permute(2, 0, 1, 3).reshape(dim, k_cells * m_pl * r_p)
        delta = F.linear(wu, p_up).unsqueeze(1)
        gate = torch.tanh(self.plasmid_layer_gate[layer_idx]).to(dtype)
        return h + gate * delta

    def _plasmid_diversity_loss(self) -> torch.Tensor:
        """Gentle intra-cell orbit-key repulsion so M plasmids around the SAME cell carve distinct micro-skills."""
        if self.plasmid_key is None or self.plasmids_per_cell < 2:
            return self.cell_key.new_zeros(())
        k_norm = F.normalize(self.plasmid_key.float(), dim=-1)
        cos = torch.matmul(k_norm, k_norm.transpose(-1, -2))
        off = ~torch.eye(self.plasmids_per_cell, dtype=torch.bool, device=cos.device)
        return F.relu(cos[:, off] - 0.35).pow(2).mean()

    def _infiloop_init(self, z0: torch.Tensor) -> Optional[_InfiLoopState]:
        if self.infiloop_q is None:
            return None
        s0 = (
            (unit_rms(z0.float()) * self.infiloop_q.float()).sum(dim=-1, keepdim=True)
            / math.sqrt(self.d_model)
        ).clamp(-20.0, 20.0)
        return _InfiLoopState(m=s0, n=z0.float(), d=torch.ones_like(s0))

    def _infiloop_update(
        self, state: _InfiLoopState, z_cand: torch.Tensor
    ) -> Tuple[torch.Tensor, _InfiLoopState, torch.Tensor]:
        assert self.infiloop_q is not None and self.infiloop_raw_decay is not None
        s_t = (
            (unit_rms(z_cand.float()) * self.infiloop_q.float()).sum(dim=-1, keepdim=True)
            / math.sqrt(self.d_model)
        ).clamp(-20.0, 20.0)
        lam = 0.5 * F.softplus(self.infiloop_raw_decay.float()).clamp(min=1e-4, max=10.0)
        m_prev = state.m - lam
        m_new = torch.maximum(m_prev, s_t)
        g_old = torch.exp(m_prev - m_new)
        g_new = torch.exp(s_t - m_new)
        n_new = g_old * state.n + g_new * z_cand.float()
        d_new = (g_old * state.d + g_new).clamp(min=1e-6)
        h_out = (n_new / d_new).to(z_cand.dtype)
        alpha_t = (g_new / d_new).detach().mean()
        return h_out, _InfiLoopState(m=m_new, n=n_new, d=d_new), alpha_t

    def _get_rope(
        self, seq_len: int, device: torch.device, dtype: torch.dtype, offset: int = 0
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        need = offset + seq_len
        cache = self._rope_cache
        if cache is None or cache[0] < need or cache[1] != device or cache[2] != dtype:
            size = max(need, self.cfg.max_seq_len)
            cos, sin = build_rope_cache(size, self.head_dim, device, dtype, base=self.cfg.rope_base)
            self._rope_cache = (size, device, dtype, cos, sin)
            return cos[:, :, offset:need], sin[:, :, offset:need]
        return cache[3][:, :, offset:need], cache[4][:, :, offset:need]

    def perceive(
        self,
        input_ids: torch.Tensor,
        mem_state: Optional[SOMAState] = None,
        use_doc_mask: bool = False,
        pad_id: int = 0,
        bos_id: int = 1,
        pos_offset: int = 0,
        delta_cache: Optional[DeltaCache] = None,
        ep_cache: Optional[EpisodicCache] = None,
        engram_cache: Optional[EngramCache] = None,
        use_cache: bool = False,
        left_pad_lens: Optional[torch.Tensor] = None,
    ) -> Percept:
        doc_starts = document_starts(input_ids, bos_id) if use_doc_mask else None
        tok_valid = (input_ids != pad_id).float()

        x = self.adapter.encode(input_ids)
        cos, sin = self._get_rope(x.shape[1], x.device, x.dtype, offset=pos_offset)
        memory = self.memory(x, mem_state, tok_valid, doc_starts, delta_cache, ep_cache, use_cache=use_cache)
        stream = memory.hidden

        next_engram_cache: Optional[EngramCache] = None
        engram_gate = tok_valid.new_zeros(())
        if self.engram is not None:
            stream, next_engram_cache, engram_gate = self.engram(
                stream, input_ids, tok_valid, doc_starts, cache=engram_cache, use_cache=use_cache
            )

        all_fox = all(getattr(layer, "_orig_mod", layer).mixer_type == "fox" for layer in self.core_layers)
        block_mask = None
        if (
            not use_cache
            and left_pad_lens is None
            and any(getattr(layer, "_orig_mod", layer).mixer_type == "fox" for layer in self.core_layers)
        ):
            block_mask = build_fox_block_mask(doc_starts, x.shape[1], x.device, x.dtype)
        attn_mask = None if (block_mask is not None and all_fox) else document_causal_mask(doc_starts)

        if left_pad_lens is not None and x.shape[1] > 1:
            seq_len = x.shape[1]
            pos = torch.arange(seq_len, device=x.device)
            causal = pos.unsqueeze(0) <= pos.unsqueeze(1)
            k_ok = pos.view(1, 1, seq_len) >= left_pad_lens.to(x.device).view(-1, 1, 1)
            diag = torch.eye(seq_len, device=x.device, dtype=torch.bool).unsqueeze(0)
            pad_causal = ((causal.unsqueeze(0) & k_ok) | diag).unsqueeze(1)
            attn_mask = pad_causal if attn_mask is None else (attn_mask & pad_causal)

        return Percept(
            stream, memory, cos, sin, attn_mask, doc_starts, tok_valid,
            memory.ep_key_bank, memory.ep_val_bank, memory.ep_read_mask,
            memory.ep_bank_pos, memory.ep_tok_pos, memory.ep_bank_valid,
            block_mask, next_engram_cache, engram_gate, memory.ep_read_cache,
        )

    def _langevin_sigma(self, z: torch.Tensor) -> Optional[torch.Tensor]:
        if self.sigma_down is None or self.sigma_up is None or not self.cfg.use_stochastic_loops:
            return None
        h = F.silu(self.sigma_down(z))
        raw = self.sigma_up(h)
        return (self.cfg.langevin_max_sigma * torch.sigmoid(raw.float())).to(z.dtype)

    def _dist_dam_module(self) -> Optional[DistributedExponentialDAM]:
        if self._dam_layer_idx is None:
            return None
        layer = getattr(self.core_layers[self._dam_layer_idx], "_orig_mod", self.core_layers[self._dam_layer_idx])
        if isinstance(layer.ffn, ParallelSwiGLUDistDAM):
            return layer.ffn.dam
        if isinstance(layer.ffn, DistributedExponentialDAM):
            return layer.ffn
        return None

    def commit_latent_memory(
        self,
        z_latent: torch.Tensor,
        prev_state: Optional[SOMAState] = None,
        tok_valid: Optional[torch.Tensor] = None,
        doc_starts: Optional[torch.Tensor] = None,
    ) -> SOMAState:
        base = prev_state or SOMAState()
        if self.memory.episodic is None:
            return base
        ep = self.memory.episodic
        ep_k, ep_v, ep_val, ep_pos, ep_step = ep.write_episodes(
            z_latent, base.ep_keys, base.ep_vals, base.ep_valid, base.ep_pos, base.ep_step, tok_valid, doc_starts
        )
        n_chunks = (z_latent.shape[1] + ep.chunk_size - 1) // ep.chunk_size
        prev_cnt = 0 if base.ep_keys is None else (base.ep_max_valid or ep.capacity)
        next_max = min(ep.capacity, prev_cnt + n_chunks)
        return SOMAState(base.fast_weights, base.slots, ep_k, ep_v, ep_val, ep_pos, ep_step, next_max)

    def encode_memory(
        self,
        input_ids: torch.Tensor,
        mem_state: Optional[SOMAState] = None,
        use_doc_mask: bool = False,
        pad_id: int = 0,
        bos_id: int = 1,
    ) -> SOMAState:
        if self.cfg.ep_write_source == "post_cortex" and self.memory.episodic is not None:
            enc_loops = self.cfg.ep_encode_loops if self.cfg.ep_encode_loops > 0 else self.cfg.default_loops
            out = self.forward(
                input_ids, loops=enc_loops, mem_state=mem_state, use_doc_mask=use_doc_mask,
                pad_id=pad_id, bos_id=bos_id, skip_decode=True, force_phantom_1step=self.training,
                update_mem_state=True,
            )
            return out.mem_state
        doc_starts = document_starts(input_ids, bos_id) if use_doc_mask else None
        tok_valid = (input_ids != pad_id).float()
        x = self.adapter.encode(input_ids)
        return self.memory(x, mem_state, tok_valid, doc_starts).state

    def _init_latent(
        self,
        x_in: torch.Tensor,
        init_streams: Optional[Union[torch.Tensor, Tuple[torch.Tensor, ...]]],
        noise_std: Union[float, torch.Tensor],
    ) -> torch.Tensor:
        base = self.loop_norm(x_in)
        if init_streams is None:
            z = base
            noise_mask: Union[float, torch.Tensor] = 1.0
        else:
            z_in = init_streams[0] if isinstance(init_streams, tuple) else init_streams
            z_t = z_in.to(base)
            if z_t.ndim == 4 and z_t.shape[1] > 1 and base.shape[1] == 1 and z_t.shape[0] == base.shape[0] and z_t.shape[2:] == base.shape[2:]:
                alive_m = (z_t.abs().sum(dim=-1, keepdim=True) > 1e-6).to(z_t.dtype)
                z = (z_t * alive_m).sum(dim=1, keepdim=True) / alive_m.sum(dim=1, keepdim=True).clamp(min=1.0)
            elif z_t.shape == base.shape:
                z = z_t
            else:
                raise ValueError(f"init_streams shape {tuple(z_t.shape)} does not match {tuple(base.shape)}.")
            noise_mask = (z.abs().sum(dim=-1, keepdim=True) > 1e-6).to(z.dtype)

        if isinstance(noise_std, torch.Tensor):
            z = self.loop_norm(z + torch.randn_like(z) * noise_std.to(z).view(-1, 1, 1, 1) * noise_mask) * noise_mask
        elif noise_std > 0.0:
            z = self.loop_norm(z + torch.randn_like(z) * noise_std * noise_mask) * noise_mask
        return z

    def _route_epigenetic_gains(
        self, alive: torch.Tensor, gains: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.num_cells == 1:
            return gains[0, 0].view(1, 1, 1, 1), gains[0, 1].view(1, 1, 1, 1)
        w = alive.float()
        w_sum = w.sum(dim=1, keepdim=True)
        w_norm = torch.where(w_sum > 1e-5, w / w_sum.clamp(min=1e-5), torch.full_like(w, 1.0 / self.num_cells))
        g_f = gains.float()
        t_scale = torch.einsum("bkt,k->bt", w_norm, g_f[:, 0])[:, None, :, None].to(alive.dtype)
        e_gain = torch.einsum("bkt,k->bt", w_norm, g_f[:, 1])[:, None, :, None].to(alive.dtype)
        return t_scale, e_gain

    def forward(
        self,
        input_ids: torch.Tensor,
        target_ids: Optional[torch.Tensor] = None,
        loops: Optional[int] = None,
        mem_state: Optional[SOMAState] = None,
        forced_cell: Optional[int] = None,
        init_streams: Optional[Union[torch.Tensor, Tuple[torch.Tensor, ...]]] = None,
        init_noise_std: Optional[Union[float, torch.Tensor]] = None,
        enable_knockout: Optional[bool] = None,
        ablate_cells: Sequence[int] = (),
        ablate_at_step: Optional[int] = None,
        use_doc_mask: bool = False,
        record_trace: bool = False,
        return_streams: bool = False,
        cache: Optional[SOMACache] = None,
        use_cache: bool = False,
        max_cache_len: Optional[int] = None,
        pad_id: int = 0,
        bos_id: int = 1,
        asst_id: int = 6,
        end_id: int = 7,
        think_id: int = 8,
        eos_id: int = 2,
        fpf_free_loops: int = 0,
        fpf_noise_std: float = 0.0,
        langevin_temp: Optional[Union[float, torch.Tensor]] = None,
        skip_decode: bool = False,
        return_latent: bool = False,
        force_phantom_1step: bool = False,
        run_dsm: bool = True,
        run_eqprop: bool = True,
        update_mem_state: Optional[bool] = None,
        left_pad_lens: Optional[torch.Tensor] = None,
    ) -> SOMAOutput:
        c = self.cfg
        k_cells = self.num_cells
        total_loops = max(1, int(loops or (cache.total_loops if cache is not None else c.default_loops)))
        training = self.training
        caching = use_cache or (cache is not None)
        if caching and training:
            raise ValueError("Incremental caching (`cache` / `use_cache`) is supported in eval mode only.")
        if forced_cell is not None and not 0 <= forced_cell < k_cells:
            raise ValueError(f"forced_cell={forced_cell} but the organism has {k_cells} cells.")

        pos_offset = 0 if cache is None else cache.seq_pos
        percept = self.perceive(
            input_ids, mem_state, use_doc_mask, pad_id, bos_id, pos_offset=pos_offset,
            delta_cache=None if cache is None else cache.sensory_delta,
            ep_cache=None if cache is None else cache.sensory_ep,
            engram_cache=None if cache is None else cache.engram,
            use_cache=caching,
            left_pad_lens=left_pad_lens,
        )
        stream, tok_valid = percept.stream, percept.tok_valid
        dtype = stream.dtype
        bsz, seq_len, _ = stream.shape

        x_stem = stream.unsqueeze(1)
        anc_gain = torch.sigmoid(self.anchor_gate).to(dtype)
        anchors_stem = anc_gain * self.inject_norm(x_stem)
        gains = F.softplus(self.epigenetic_genes + _SOFTPLUS_ONE).to(dtype)
        step_cap = 0 if self.step_emb is None else max(0, min(self.step_emb.shape[0], c.max_train_loops) - 1)

        if init_noise_std is None:
            init_noise_std = c.eq_noise_std if training else 0.0
        z = self._init_latent(x_stem, init_streams, init_noise_std)
        ws_slots = self.workspace.init_state(bsz, seq_len, dtype) if self.workspace is not None else None
        infi_state = self._infiloop_init(z[:, 0])

        live_after_lesion: Optional[torch.Tensor] = None
        if ablate_cells:
            live_after_lesion = torch.ones(k_cells, dtype=torch.bool, device=stream.device)
            live_after_lesion[list(ablate_cells)] = False
        lesion_step = (total_loops // 2 - 1 if k_cells > 1 else 0) if ablate_at_step is None else ablate_at_step

        can_share_kv = c.use_shared_kv and all(
            getattr(layer, "_orig_mod", layer).mixer_type in ("fox", "standard", "deltanet")
            for layer in self.core_layers
        )
        has_plasmids = self.plasmids_per_cell > 0 and self.plasmid_down is not None

        def cortical_step(
            z_in: torch.Tensor,
            ws_in: Optional[torch.Tensor],
            step_cue: Optional[torch.Tensor],
            live: Optional[torch.Tensor],
            do_ko: bool,
            prev_layer_caches: Optional[List[Optional[LayerCache]]],
            donor_kvs: Optional[List[Optional[SharedKV]]],
            want_kv: bool,
            allow_flex: bool = True,
        ) -> Tuple[
            torch.Tensor,
            Optional[torch.Tensor],
            torch.Tensor,
            torch.Tensor,
            Optional[torch.Tensor],
            Optional[torch.Tensor],
            Optional[List[Optional[LayerCache]]],
            Optional[List[Optional[SharedKV]]],
        ]:
            h_base = self.loop_norm(z_in + anchors_stem if step_cue is None else z_in + anchors_stem + step_cue)

            if self.workspace is not None and ws_in is not None:
                h_ws, next_ws, alive_s, null_s, _ = self.workspace.step(
                    h_base[:, 0], ws_in,
                    self.cell_key, self.cell_bias, self.cell_down, self.cell_up, self.cell_ws_proj,
                    gains[:, 2], forced_cell=forced_cell, live_mask=live,
                    do_knockout=do_ko, knockout_prob=c.knockout_prob,
                )
                h = h_ws.unsqueeze(1)
            else:
                h = h_base
                next_ws = ws_in
                alive_s = h_base.new_ones((bsz, k_cells, seq_len)) / float(k_cells)
                null_s = h_base.new_zeros((bsz, seq_len))

            plasmid_w = self._route_plasmids(h_base[:, 0], alive_s) if has_plasmids else None
            t_scale, e_gain = self._route_epigenetic_gains(alive_s, gains)
            next_caches: Optional[List[Optional[LayerCache]]] = [] if (caching and donor_kvs is None) else None
            out_kvs: Optional[List[Optional[SharedKV]]] = [] if want_kv else None
            firing_sum: Optional[torch.Tensor] = None
            firing_cnt = 0

            b_mask = percept.block_mask if allow_flex else None
            a_mask = (
                percept.attn_mask
                if (b_mask is not None or percept.attn_mask is not None or percept.doc_starts is None)
                else document_causal_mask(percept.doc_starts)
            )

            for idx, layer in enumerate(self.core_layers):
                l_cache = None if prev_layer_caches is None else prev_layer_caches[idx]
                l_donor = None if donor_kvs is None else donor_kvs[idx]
                h, _, l_firing, next_l_cache, l_kv = layer(
                    h, percept.cos, percept.sin, a_mask, percept.doc_starts, tok_valid,
                    return_energy=False,
                    temp_scale=t_scale if layer.is_dam else None,
                    layer_cache=l_cache, use_cache=(caching and l_donor is None), max_cache_len=max_cache_len,
                    block_mask=b_mask, donor_kv=l_donor, return_kv=want_kv,
                )
                if plasmid_w is not None:
                    h = self._apply_plasmids(h, plasmid_w, idx)
                if next_caches is not None:
                    next_caches.append(next_l_cache)
                if out_kvs is not None:
                    out_kvs.append(l_kv)
                if l_firing is not None:
                    firing_sum = l_firing if firing_sum is None else (firing_sum + l_firing)
                    firing_cnt += 1

            if self.memory.episodic is not None and self.ep_loop_gate is not None and percept.ep_key_bank is not None:
                ep_delta, _ = self.memory.episodic.read_lsr2(
                    h, percept.ep_key_bank, percept.ep_val_bank, percept.ep_read_mask,
                    ep_gain=e_gain, bank_pos=percept.ep_bank_pos, tok_pos=percept.ep_tok_pos,
                    bank_valid=percept.ep_bank_valid, precomputed=percept.ep_read_cache,
                )
                h = h + torch.tanh(self.ep_loop_gate).to(dtype) * ep_delta

            z_cand = self.loop_norm(h)
            mean_firing = None if firing_sum is None else (firing_sum / float(firing_cnt))
            return z_cand, next_ws, alive_s, null_s, plasmid_w, mean_firing, next_caches, out_kvs

        if training and fpf_free_loops > 0 and not caching:
            with torch.no_grad():
                fpf_kvs: Optional[List[Optional[SharedKV]]] = None
                for f_step in range(int(fpf_free_loops)):
                    if fpf_noise_std > 0.0:
                        z = self.loop_norm(z + torch.randn_like(z) * float(fpf_noise_std))
                    step_cue_f = None if self.step_emb is None else self.step_emb[min(f_step, step_cap)].to(dtype)
                    z_cand_f, ws_slots, _, _, _, _, _, out_kvs_f = cortical_step(
                        z, ws_slots, step_cue_f, None, False, None,
                        fpf_kvs if (can_share_kv and f_step > 0) else None,
                        want_kv=(can_share_kv and f_step == 0),
                    )
                    if can_share_kv and f_step == 0:
                        fpf_kvs = out_kvs_f
                    if infi_state is not None:
                        h_next_f, infi_state, _ = self._infiloop_update(infi_state, z_cand_f[:, 0])
                        z = h_next_f.unsqueeze(1)
                    else:
                        z = z_cand_f
                z = z.detach()
                if ws_slots is not None:
                    ws_slots = ws_slots.detach()
                if infi_state is not None:
                    infi_state = infi_state.detach()

        is_compiled = any(hasattr(layer, "_orig_mod") for layer in self.core_layers)
        use_1step = (c.eq_bptt_mode == "phantom_1step" or force_phantom_1step) and training and torch.is_grad_enabled()
        eff_bptt = 1 if use_1step else c.bptt_loops
        truncate = training and torch.is_grad_enabled() and 0 < eff_bptt < total_loops
        grad_start = total_loops - eff_bptt if truncate else 0

        if self._deterministic_mode:
            eff_l_temp: Union[float, torch.Tensor] = 0.0
        elif langevin_temp is not None:
            eff_l_temp = langevin_temp
        elif training and c.use_stochastic_loops and not skip_decode:
            eff_l_temp = 1.0
        elif (not training) and c.use_stochastic_loops and c.langevin_eval_temp > 0.0 and not skip_decode:
            eff_l_temp = float(c.langevin_eval_temp)
        else:
            eff_l_temp = 0.0
        apply_langevin = (
            self.sigma_down is not None
            and c.use_stochastic_loops
            and (isinstance(eff_l_temp, torch.Tensor) or float(eff_l_temp) > 0.0)
        )

        if stream.is_cuda:
            needs_ckpt = (bsz * seq_len * max(1, total_loops - grad_start)) >= 36864
        else:
            needs_ckpt = stream.shape[1] >= 512
        use_ckpt = (not caching) and torch.is_grad_enabled() and c.grad_checkpoint and needs_ckpt
        ckpt_start = (grad_start + 1) if (can_share_kv and truncate) else (1 if can_share_kv else grad_start)

        knockout = (training if enable_knockout is None else enable_knockout) and (
            k_cells >= 3 and c.knockout_prob > 0.0 and total_loops >= 2
        )
        knockout_step = max(0, total_loops - 2)
        mid_step = grad_start + max(0, (total_loops - grad_start) // 2 - 1)
        fire_p = c.async_fire_prob if training else 1.0
        tol = 0.0 if (training or caching) else 0.5 * c.early_exit_tol
        ent_tol = 0.0 if (training or caching) else c.entropy_exit_tol
        min_ent_step = max(0, c.min_train_loops - 1)
        log_vocab = math.log(max(2, c.vocab_size))

        use_ouro = self.exit_head is not None and c.ouro_weight > 0.0 and total_loops > 1
        use_deep_sup = training and target_ids is not None and c.deep_sup_weight > 0.0 and total_loops > 1 and not use_ouro
        need_mid = (not training and target_ids is not None and total_loops > 1) or c.eq_loss_weight > 0.0 or use_deep_sup
        read_every_loop = use_ouro

        survival = torch.ones_like(tok_valid)
        exp_depth = torch.zeros_like(tok_valid)
        active_tokens = torch.ones(tok_valid.shape, dtype=torch.bool, device=stream.device)
        token_depth = torch.zeros_like(tok_valid)
        atp_accum = stream.new_zeros((bsz,), dtype=torch.float32)
        valid_bool = tok_valid > 0.5
        n_tok = tok_valid.sum(dim=-1).clamp(min=1.0)

        exit_probs: List[torch.Tensor] = []
        readouts: List[torch.Tensor] = []
        raw_trace: List[Tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        next_loop_caches: List[List[Optional[LayerCache]]] = []
        shared_kvs: Optional[List[Optional[SharedKV]]] = None
        mid_residual: Optional[torch.Tensor] = None
        mid_readout: Optional[torch.Tensor] = None
        cached_logits: Optional[torch.Tensor] = None
        alive = stream.new_ones((bsz, k_cells, seq_len)) / float(k_cells)
        null_w = stream.new_zeros((bsz, seq_len))
        last_plasmid_w: Optional[torch.Tensor] = None
        dam_firing_list: List[torch.Tensor] = []
        stoch_kl_list: List[torch.Tensor] = []
        last_sigma: Optional[torch.Tensor] = None
        sigma_diag = tok_valid.new_zeros(())

        def _ckpt_shared_step(
            z_arg: torch.Tensor,
            ws_arg: torch.Tensor,
            step_cue_arg: Optional[torch.Tensor],
            live_arg: Optional[torch.Tensor],
            ko_arg: bool,
            *flat_kv: Optional[torch.Tensor],
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            rebuilt_kvs: Optional[List[Optional[SharedKV]]] = None
            if flat_kv:
                rebuilt_kvs = []
                for li in range(len(self.core_layers)):
                    k_t, v_t, g_t = flat_kv[3 * li], flat_kv[3 * li + 1], flat_kv[3 * li + 2]
                    rebuilt_kvs.append(None if k_t is None else (k_t, v_t, g_t))
            flex_ok = is_compiled
            if torch.is_autocast_enabled(z_arg.device.type) and not (is_compiled and z_arg.is_cuda):
                with torch.amp.autocast(
                    device_type=z_arg.device.type, dtype=torch.get_autocast_dtype(z_arg.device.type), cache_enabled=False
                ):
                    zc, nws, al, nl, pw, mf, _, _ = cortical_step(
                        z_arg, ws_arg if self.workspace is not None else None,
                        step_cue_arg, live_arg, ko_arg, None, rebuilt_kvs, False, allow_flex=flex_ok,
                    )
            else:
                zc, nws, al, nl, pw, mf, _, _ = cortical_step(
                    z_arg, ws_arg if self.workspace is not None else None,
                    step_cue_arg, live_arg, ko_arg, None, rebuilt_kvs, False, allow_flex=flex_ok,
                )
            ws_ret = z_arg.new_zeros((1,)) if nws is None else nws
            pw_ret = z_arg.new_zeros((1,)) if pw is None else pw
            mf_ret = z_arg.new_zeros(()) if mf is None else mf
            return zc, ws_ret, al, nl, pw_ret, mf_ret

        for step in range(total_loops):
            if step == grad_start and truncate:
                z = z.detach()
                if ws_slots is not None:
                    ws_slots = ws_slots.detach()
                if infi_state is not None:
                    infi_state = infi_state.detach()

            live = live_after_lesion if (k_cells > 1 and step >= lesion_step) else None
            do_ko = knockout and k_cells > 1 and step == knockout_step
            last = step == total_loops - 1
            step_cue = None if self.step_emb is None else self.step_emb[min(step, step_cap)].to(dtype)

            if cache is not None:
                prev_lc = cache.loop_caches[0] if (can_share_kv and step == 0) else (
                    None if can_share_kv else cache.loop_caches[step]
                )
            else:
                prev_lc = None

            want_kv = can_share_kv and (step == 0 or (truncate and step == grad_start))
            use_donor = can_share_kv and (not want_kv) and (shared_kvs is not None)

            z_step_in = z
            if training and c.eq_noise_std > 0.0 and step > 0:
                z_step_in = self.loop_norm(z + torch.randn_like(z) * float(c.eq_noise_std))

            with torch.set_grad_enabled(torch.is_grad_enabled() and step >= grad_start):
                if use_ckpt and step >= max(grad_start, ckpt_start) and not last:
                    flat_kv_args: List[Optional[torch.Tensor]] = []
                    if use_donor and shared_kvs is not None:
                        for kv_item in shared_kvs:
                            if kv_item is None:
                                flat_kv_args.extend([None, None, None])
                            else:
                                flat_kv_args.extend([kv_item[0], kv_item[1], kv_item[2]])
                    ws_in_t = z_step_in.new_zeros((1,)) if ws_slots is None else ws_slots
                    z_cand, ws_ret, alive_s, null_s, pw_ret, mf_ret = checkpoint(
                        _ckpt_shared_step, z_step_in, ws_in_t, step_cue, live, do_ko, *flat_kv_args,
                        use_reentrant=False,
                    )
                    next_ws = ws_ret if self.workspace is not None else None
                    plasmid_w = pw_ret if has_plasmids else None
                    mean_firing = mf_ret if self._has_shared_dam else None
                    step_caches = None
                    out_kvs = None
                else:
                    z_cand, next_ws, alive_s, null_s, plasmid_w, mean_firing, step_caches, out_kvs = cortical_step(
                        z_step_in, ws_slots, step_cue, live, do_ko, prev_lc,
                        shared_kvs if use_donor else None, want_kv=want_kv,
                    )

                if want_kv and out_kvs is not None:
                    shared_kvs = out_kvs
                if caching and step_caches is not None:
                    next_loop_caches.append(step_caches)
                if mean_firing is not None:
                    dam_firing_list.append(mean_firing)
                alive = alive_s
                null_w = null_s
                last_plasmid_w = plasmid_w
                ws_slots = next_ws

                sigma_t = self._langevin_sigma(z_cand)
                if sigma_t is not None:
                    sigma_diag = (sigma_t.detach().float().mean(dim=-1)[:, 0] * tok_valid).sum() / tok_valid.sum().clamp(min=1.0)
                    if step >= grad_start and not caching:
                        if c.use_self_calibration:
                            last_sigma = sigma_t
                        else:
                            stoch_kl_list.append(stochastic_kl_loss(sigma_t, c.langevin_max_sigma, tok_valid))
                    if apply_langevin:
                        l_scale = (
                            eff_l_temp.to(z_cand).view(-1, 1, 1, 1)
                            if isinstance(eff_l_temp, torch.Tensor)
                            else float(eff_l_temp)
                        )
                        z_cand = self.loop_norm(z_cand + (l_scale * sigma_t) * torch.randn_like(z_cand))

                if infi_state is not None:
                    h_next, infi_state, alpha_t = self._infiloop_update(infi_state, z_cand[:, 0])
                    z_new = h_next.unsqueeze(1)
                else:
                    z_new = z_cand
                    alpha_t = z_cand.new_tensor(1.0)

                residual = (z_new - z).float().pow(2).mean(dim=-1).add(1e-8).sqrt()
                atp_accum = atp_accum + (residual.detach().mean(dim=1) * tok_valid).sum(dim=-1) / n_tok

                if tol > 0.0 and step >= 2:
                    move = (residual >= tol).unsqueeze(-1)
                elif ent_tol > 0.0 and step > min_ent_step:
                    move = active_tokens[:, None, :, None]
                elif fire_p < 1.0 and not last:
                    move = torch.rand(residual.shape, device=residual.device).unsqueeze(-1) < fire_p
                else:
                    move = None
                z = z_new if move is None else torch.where(move, z_new, z)

            ent_converged = False
            if ent_tol > 0.0:
                token_depth = token_depth + active_tokens.float()
                if step >= min_ent_step and not last:
                    step_logits = self._decode(z[:, 0], percept)
                    log_p = F.log_softmax(step_logits.float(), dim=-1)
                    norm_ent = -(log_p.exp() * log_p).sum(dim=-1) / log_vocab
                    tau = norm_ent + c.halt_residual_beta * residual[:, 0]
                    active_tokens = active_tokens & (tau >= ent_tol)
                    ent_converged = not bool((active_tokens & valid_bool).any())
                    if ent_converged:
                        cached_logits = step_logits

            converged = ent_converged or (tol > 0.0 and step >= 2 and bool((residual < tol).all()))
            last = last or converged

            if step >= grad_start and (last or read_every_loop or (need_mid and step == mid_step)):
                y_out = z[:, 0]
                if use_ouro:
                    exit_p = torch.sigmoid(self.exit_head(y_out).float()).squeeze(-1).clamp(1e-4, 1.0 - 1e-4)
                    p = survival if last else survival * exit_p
                    survival = survival * (1.0 - exit_p)
                    exp_depth = exp_depth + p * float(step + 1)
                    exit_probs.append(p)
                if last or read_every_loop:
                    readouts.append(y_out)
                if need_mid and step == mid_step and not last:
                    mid_residual, mid_readout = residual, y_out
            if record_trace:
                mean_exit = (
                    exit_p.detach().mean()
                    if (use_ouro and step >= grad_start)
                    else residual.new_tensor(1.0 if last else 0.0)
                )
                raw_trace.append((step + 1, residual.detach().mean(), mean_exit, alpha_t))
            if last:
                break

        z_final = readouts[-1]
        logits = (
            z_final.new_empty((bsz, 0, 0))
            if skip_decode
            else (cached_logits if cached_logits is not None else self._decode(z_final, percept))
        )
        fp_per_sample = (residual.detach()[:, 0] * tok_valid).sum(dim=-1) / n_tok

        # SOMA v8.2 Self-Calibration Heads (detached z_final -> zero interference with core LM representations!)
        meta_logits: Optional[torch.Tensor] = None
        value_pred: Optional[torch.Tensor] = None
        h_norm_det: Optional[torch.Tensor] = None
        if not skip_decode and (
            self.meta_head is not None
            or self.value_head is not None
            or (c.use_self_calibration and last_sigma is not None)
        ):
            with torch.no_grad():
                lp_d = F.log_softmax(logits.detach().float(), dim=-1)
                p_d = lp_d.exp()
                ent_d = -(p_d * lp_d).sum(dim=-1, keepdim=True)
                h_norm_det = (ent_d.squeeze(-1) / log_vocab).clamp(0.0, 1.0)
                if self.meta_head is not None:
                    ve_d = (p_d * (-lp_d - ent_d).pow(2)).sum(dim=-1)
                    p_th_d = p_d[..., think_id] if think_id < logits.shape[-1] else torch.zeros_like(h_norm_det)
                    fp_d = residual.detach()[:, 0].float()
                    meta_feat = torch.cat(
                        [
                            z_final.detach().float(),
                            fp_d.unsqueeze(-1),
                            h_norm_det.unsqueeze(-1),
                            (ve_d / 4.0).clamp(0.0, 2.0).unsqueeze(-1),
                            p_th_d.unsqueeze(-1),
                        ],
                        dim=-1,
                    )
            if self.meta_head is not None:
                meta_logits = self.meta_head(meta_feat.to(self.meta_head.weight.dtype))
            if self.value_head is not None:
                value_pred = self.value_head(z_final.detach().to(self.value_head.weight.dtype)).squeeze(-1)

        need_mem_write = (caching or skip_decode or (not training)) if update_mem_state is None else bool(update_mem_state)
        next_post_ep: Optional[EpisodicCache] = None
        if need_mem_write and c.ep_write_source == "post_cortex" and self.memory.episodic is not None:
            ep = self.memory.episodic
            init_ep_k = None if mem_state is None else mem_state.ep_keys
            init_ep_v = None if mem_state is None else mem_state.ep_vals
            init_ep_val = None if mem_state is None else mem_state.ep_valid
            init_ep_pos = None if mem_state is None else mem_state.ep_pos
            init_ep_step = None if mem_state is None else mem_state.ep_step
            if caching:
                next_post_ep = ep.write_episodes_cached(
                    z_final,
                    cache=None if cache is None else cache.post_ep,
                    init_keys=init_ep_k, init_vals=init_ep_v, init_valid=init_ep_val,
                    init_pos=init_ep_pos, init_step=init_ep_step, tok_valid=tok_valid,
                )
                out_mem_state = SOMAState(
                    percept.memory.state.fast_weights, percept.memory.state.slots,
                    next_post_ep.ep_keys, next_post_ep.ep_vals, next_post_ep.ep_valid,
                    next_post_ep.ep_pos, next_post_ep.ep_step, None,
                )
            else:
                ep_k, ep_v, ep_val, ep_pos, ep_step = ep.write_episodes(
                    z_final, init_ep_k, init_ep_v, init_ep_val, init_ep_pos, init_ep_step,
                    tok_valid=tok_valid, doc_starts=percept.doc_starts,
                )
                n_chunks = (z_final.shape[1] + ep.chunk_size - 1) // ep.chunk_size
                prev_cnt = 0 if (mem_state is None or mem_state.ep_keys is None) else (
                    mem_state.ep_max_valid or ep.capacity
                )
                next_max = min(ep.capacity, prev_cnt + n_chunks)
                out_mem_state = SOMAState(
                    percept.memory.state.fast_weights, percept.memory.state.slots,
                    ep_k, ep_v, ep_val, ep_pos, ep_step, next_max,
                )
        else:
            out_mem_state = percept.memory.state

        if caching or skip_decode:
            zero_t = tok_valid.new_zeros(())
            diff_loss, mutual_info = zero_t, zero_t
            p_div_loss = zero_t
        else:
            diff_loss, mutual_info = differentiation_loss(alive, self.cell_key, tok_valid)
            p_div_loss = self._plasmid_diversity_loss() if (has_plasmids and c.plasmid_div_weight > 0.0) else tok_valid.new_zeros(())

        dam_sp = (
            dam_sparsity_loss(torch.stack(dam_firing_list).mean(), c.dam_target_sparsity)
            if (dam_firing_list and c.dam_sparsity_weight > 0.0 and not skip_decode)
            else tok_valid.new_zeros(())
        )
        if c.use_self_calibration and last_sigma is not None and c.stochastic_kl_weight > 0.0 and not skip_decode and not caching:
            stoch_kl = stochastic_kl_loss(last_sigma, c.langevin_max_sigma, tok_valid, target_entropy=h_norm_det)
        elif stoch_kl_list and c.stochastic_kl_weight > 0.0 and not skip_decode:
            stoch_kl = torch.stack(stoch_kl_list).mean()
        else:
            stoch_kl = tok_valid.new_zeros(())

        if (
            run_dsm and training and torch.is_grad_enabled() and not caching and not skip_decode
            and not self._deterministic_mode and c.dsm_weight > 0.0 and c.dsm_noise_std > 0.0
        ):
            z_clean = z.detach()
            z_noisy = self.loop_norm(z_clean + torch.randn_like(z_clean) * float(c.dsm_noise_std))
            ws_det = None if ws_slots is None else ws_slots.detach()
            det_kvs: Optional[List[Optional[SharedKV]]] = None
            if can_share_kv and shared_kvs is not None:
                det_kvs = [
                    None if kv is None else (kv[0].detach(), kv[1].detach(), None if kv[2] is None else kv[2].detach())
                    for kv in shared_kvs
                ]
            if use_ckpt:
                flat_det: List[Optional[torch.Tensor]] = []
                if det_kvs is not None:
                    for kv_item in det_kvs:
                        flat_det.extend([None, None, None] if kv_item is None else [kv_item[0], kv_item[1], kv_item[2]])
                ws_in_d = z_noisy.new_zeros((1,)) if ws_det is None else ws_det
                z_denoise, _, _, _, _, _ = checkpoint(
                    _ckpt_shared_step, z_noisy, ws_in_d, None, None, False, *flat_det,
                    use_reentrant=False,
                )
            else:
                z_denoise, _, _, _, _, _, _, _ = cortical_step(
                    z_noisy, ws_det, None, None, False, None, det_kvs, want_kv=False,
                )
            dsm_l = denoising_score_loss(z_denoise, z_clean, tok_valid)
        else:
            dsm_l = tok_valid.new_zeros(())

        eqprop_l = tok_valid.new_zeros(())
        if (
            run_eqprop and training and torch.is_grad_enabled() and not caching and not skip_decode
            and not self._deterministic_mode and target_ids is not None and c.eqprop_weight > 0.0
        ):
            dam_mod = self._dist_dam_module()
            if dam_mod is not None:
                targets_ep = target_ids.masked_fill(target_ids == pad_id, -100)
                y_probe = z_final.detach().requires_grad_(True)
                s_det = percept.stream.detach()
                g_det = self.out_gate.detach().to(y_probe.dtype)
                probe_logits = self.adapter.decode(self.motor(s_det + g_det * (y_probe - s_det)))
                probe_ce = token_cross_entropy(probe_logits, targets_ep).sum()
                (grad_hint,) = torch.autograd.grad(probe_ce, y_probe, create_graph=False, retain_graph=False)
                t_scale_eq, _ = self._route_epigenetic_gains(alive.detach(), gains.detach())
                eqprop_l = dam_mod.symmetric_eqprop_loss(
                    z_final.unsqueeze(1), grad_hint.unsqueeze(1),
                    tok_valid=tok_valid, beta=c.eqprop_beta, n_steps=c.eqprop_steps, temp_scale=t_scale_eq,
                )

        if use_ouro:
            eff_loops_t = (exp_depth.detach() * tok_valid).sum() / tok_valid.sum().clamp(min=1.0)
            exit_ent = exit_entropy_loss(exit_probs, tok_valid)
        elif ent_tol > 0.0:
            eff_loops_t = (token_depth.detach() * tok_valid).sum() / tok_valid.sum().clamp(min=1.0)
            exit_ent = tok_valid.new_zeros(())
        else:
            eff_loops_t = tok_valid.new_tensor(float(step + 1))
            exit_ent = tok_valid.new_zeros(())

        eq_loss = (
            contraction_loss(
                residual, mid_residual if (mid_residual is not None and mid_residual.shape == residual.shape) else None,
                tok_valid,
            )
            if c.eq_loss_weight > 0.0
            else tok_valid.new_zeros(())
        )

        next_cache = (
            SOMACache(
                seq_pos=pos_offset + input_ids.shape[1],
                total_loops=total_loops,
                sensory_delta=percept.memory.delta_cache,
                sensory_ep=percept.memory.ep_cache,
                engram=percept.engram_cache,
                loop_caches=next_loop_caches,
                post_ep=next_post_ep,
            )
            if caching
            else None
        )

        out = SOMAOutput(
            logits=logits,
            mem_state=out_mem_state,
            eq_loss=eq_loss,
            diff_loss=diff_loss,
            plasmid_div_loss=p_div_loss,
            dam_sparsity_loss=dam_sp,
            dsm_loss=dsm_l,
            eqprop_loss=eqprop_l,
            stochastic_kl_loss=stoch_kl,
            meta_loss=tok_valid.new_zeros(()),
            value_loss=tok_valid.new_zeros(()),
            exit_ent_loss=exit_ent,
            fp_residual_per_sample=fp_per_sample,
            atp_cost_per_sample=atp_accum / float(step + 1),
            alive_weights=alive.detach(),
            plasmid_weights=None if last_plasmid_w is None else last_plasmid_w.detach(),
            null_weight=null_w.detach(),
            meta_logits=meta_logits,
            value_pred=value_pred,
            streams_out=z.detach() if return_streams else None,
            latent_out=z_final.detach() if return_latent else None,
            cache=next_cache,
            _metric_tensors=(
                fp_per_sample.mean(),
                eff_loops_t,
                mutual_info,
                percept.memory.surprise_lr,
                percept.memory.slot_write,
                percept.engram_gate if percept.engram_gate is not None else tok_valid.new_zeros(()),
                sigma_diag,
            ),
        )
        if target_ids is not None and not skip_decode:
            self._attach_lm_losses(
                out, target_ids, percept, exit_probs, readouts, mid_readout, use_ckpt, use_ouro, use_deep_sup, pad_id
            )
            if training and torch.is_grad_enabled() and out.per_token_ce is not None:
                if meta_logits is not None and c.meta_loss_weight > 0.0:
                    out.meta_loss = metacog_calibration_loss(
                        meta_logits, input_ids, target_ids, out.per_token_ce, self.turn_ce_ema,
                        asst_id=asst_id, think_id=think_id, end_id=end_id, eos_id=eos_id, pad_id=pad_id,
                    )
                if value_pred is not None and c.value_loss_weight > 0.0:
                    out.value_loss = value_calibration_loss(value_pred, target_ids, out.per_token_ce, pad_id=pad_id)

        if raw_trace:
            values = torch.stack([torch.stack([r, e, a]) for _, r, e, a in raw_trace]).tolist()
            out.loop_trace = [
                LoopTraceStep(idx, round(r, 4), round(e, 3), round(a, 3))
                for (idx, _, _, _), (r, e, a) in zip(raw_trace, values)
            ]
        return out

    def _decode(self, y_out: torch.Tensor, percept: Percept) -> torch.Tensor:
        gate = self.out_gate.to(y_out.dtype)
        h = percept.stream + gate * (y_out - percept.stream)
        return self.adapter.decode(self.motor(h))

    def _attach_lm_losses(
        self,
        out: SOMAOutput,
        target_ids: torch.Tensor,
        percept: Percept,
        exit_probs: List[torch.Tensor],
        readouts: List[torch.Tensor],
        mid_readout: Optional[torch.Tensor],
        use_ckpt: bool,
        use_ouro: bool,
        use_deep_sup: bool,
        pad_id: int,
    ) -> None:
        targets = target_ids.masked_fill(target_ids == pad_id, -100)
        n_targets = (targets != -100).sum().clamp(min=1)

        def depth_loss(y_out: torch.Tensor) -> torch.Tensor:
            if use_ckpt and torch.is_autocast_enabled(y_out.device.type):
                with torch.amp.autocast(
                    device_type=y_out.device.type, dtype=torch.get_autocast_dtype(y_out.device.type), cache_enabled=False
                ):
                    return token_cross_entropy(self._decode(y_out, percept), targets)
            return token_cross_entropy(self._decode(y_out, percept), targets)

        ce_final = token_cross_entropy(out.logits, targets)
        out.per_token_ce = ce_final.detach()
        out.final_lm_loss = out.lm_loss = ce_final.sum() / n_targets

        if use_ouro and len(readouts) > 1:
            expected = exit_probs[-1] * ce_final
            for p, y_out in zip(exit_probs[:-1], readouts[:-1]):
                ce = checkpoint(depth_loss, y_out, use_reentrant=False) if use_ckpt else depth_loss(y_out)
                expected = expected + p * ce
            w = self.cfg.ouro_weight
            out.lm_loss = (1.0 - w) * out.final_lm_loss + w * expected.sum() / n_targets
        elif use_deep_sup and mid_readout is not None:
            ce_mid = checkpoint(depth_loss, mid_readout, use_reentrant=False) if use_ckpt else depth_loss(mid_readout)
            dw = min(0.5, max(0.0, float(self.cfg.deep_sup_weight)))
            out.lm_loss = (1.0 - dw) * out.final_lm_loss + dw * (ce_mid.sum() / n_targets)

        if not self.training and mid_readout is not None:
            out.mid_lm_loss = depth_loss(mid_readout).sum() / n_targets