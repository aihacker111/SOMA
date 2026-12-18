"""SOMA v7 organism: Epigenetic Column Self-Partitioning Multi-Tier Associative Cortex + Alife (<= 5M params).

Three associative tiers unified in one single-stream recurrent organism:
  1. Tier-1 O(d) Linear Working Memory:  Sensory Conv-DeltaNet (O(T) training, O(1) decode).
  2. Tier-2 O(e^d) Non-Parametric Memory: 4-Layer Forgetting Attention (FoX, FlexAttention Triton fused) +
                                          Key-Value Epanechnikov LSR2 Episodic Bank (256+ slots outside cap).
  3. Tier-3 Self-Partitioning Cortex:    8 Cortical Columns (4 Shared Trunk + 4 Epigenetically Differentiated
                                          Specialist Columns across FoX, Monarch SwiGLU & 8-Col MH-GDAM),
                                          running at exact 1x single-stream compute for all K=1..4 cells.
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
from .cortex import LayerCache, MotorBlock, UnifiedAssociativeLayer
from .graph import CorticalEngine, build_cortical_graph, make_orthogonal_dna
from .losses import (
    column_partition_loss,
    contraction_loss,
    differentiation_loss,
    exit_entropy_loss,
    morphogen_niche_loss,
    token_cross_entropy,
)
from .memory import DeltaCache, EpisodicCache, MemoryResult, PlasticWorkingMemory, SOMAState
from .primitives import RMSNorm, build_fox_block_mask, build_rope_cache, document_causal_mask, document_starts

# Epigenetic genes per cell: [attn_col_gain, ffn_col_gain, diff_gain, dam_temp_shift, ep_gain]
NUM_GENES = 5
_SOFTPLUS_ONE = 0.5413  # softplus(0.5413) == 1.0, so a zero gene means "unit gain"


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
    block_mask: Any = None


@dataclass
class CellStreams:
    z: torch.Tensor

    def detach(self) -> "CellStreams":
        return CellStreams(self.z.detach())


class SOMAOrganism(nn.Module):
    """One embryonic stem cell that differentiates into `max_cells` specialist cells sharing the Associative Cortex."""

    def __init__(self, cfg: Optional[SOMAConfig] = None, adapter: Optional[BaseModalityAdapter] = None) -> None:
        super().__init__()
        self.cfg = c = cfg or SOMAConfig()
        d = self.d_model = c.d_model
        self.head_dim = d // c.n_heads
        self.kv_dim = c.n_kv_heads * self.head_dim

        self.adapter = adapter or LanguageAdapter(c.vocab_size, d, thalamus_dim=c.thalamus_dim)
        self.memory = PlasticWorkingMemory(
            d, c.mem_heads, c.mem_slots, c.mem_slot_dim, c.mem_chunk_size,
            c.use_fast_weights, c.use_slots, c.mem_min_halflife, c.mem_max_halflife,
            c.use_mem_conv, c.use_episodic, c.ep_chunk_size, c.ep_capacity,
            n_columns=c.n_columns, tract_rank=c.tract_rank, use_column_mix=c.use_column_mix,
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
            if c.ffn_type == "parallel_mh":
                return "parallel_mh" if idx == mid else "swiglu"
            if c.ffn_type == "sandwich_mh":
                return "mh_gdam" if idx == mid else "swiglu"
            if c.ffn_type == "sandwich":
                return "hetero_dam" if idx == mid else "swiglu"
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
            )
            for i in range(c.core_layers)
        )
        self._attn_layer_indices: List[int] = [i for i, layer in enumerate(self.core_layers) if layer.is_attention]
        self._has_shared_dam = any(layer.is_dam for layer in self.core_layers)
        self._dam_layer_idx: int = next(
            (i for i, layer in enumerate(self.core_layers) if layer.is_dam), len(self.core_layers) - 1
        )
        self.n_columns = max(1, c.n_columns)

        self.step_emb = (
            nn.Parameter(torch.randn(max(1, c.max_step_emb), d) * 0.01) if c.use_step_emb else None
        )
        self.loop_norm = RMSNorm(d)
        self.inject_norm = RMSNorm(d)
        self.anchor_gate = nn.Parameter(torch.full((d,), -0.8))
        self.ep_loop_gate = nn.Parameter(torch.full((d,), 0.15)) if c.use_episodic else None
        self.out_gate = nn.Parameter(torch.ones(d))

        if c.ouro_weight > 0.0:
            self.exit_head: Optional[nn.Linear] = nn.Linear(d, 1)
            nn.init.zeros_(self.exit_head.weight)
            nn.init.constant_(self.exit_head.bias, -2.0)
        else:
            self.exit_head = None

        self.engine = CorticalEngine(d, c.morph_dim, use_energy_vote=self._has_shared_dam)
        self._rope_cache: Optional[Tuple[int, torch.device, torch.dtype, torch.Tensor, torch.Tensor]] = None

        self._init_population(max(1, min(c.init_cells, c.max_cells)))

        if c.param_cap > 0 and self.projected_parameters_at(c.max_cells) > c.param_cap:
            raise ValueError(
                f"{self.projected_parameters_at(c.max_cells):,} parameters at K={c.max_cells} exceed "
                f"param_cap={c.param_cap:,}. Check vocab_size ({c.vocab_size}) and core_memories ({c.core_memories})."
            )

    # ------------------------------------------------------------------ population

    def _init_population(self, k: int) -> None:
        c, d = self.cfg, self.d_model
        self.num_cells = k
        self.cell_labels = ["stem_mother"] + [f"cortex_c{i}" for i in range(1, k)]

        self.morphogen_dna = nn.Parameter(make_orthogonal_dna(k, c.morph_dim))
        self.alive_bias = nn.Parameter(torch.zeros(k))
        self.epigenetic_genes = nn.Parameter(torch.zeros(k, NUM_GENES))
        # SOMA v7: Epigenetic column self-partitioning profiles `(K, L, G)` + cell personas `(K, D)`.
        # Starting at 0.0 uses 100% of all G columns at K=1 and guarantees exact newborn invariance on mitosis.
        self.cell_col_delta = nn.Parameter(torch.zeros(k, len(self.core_layers), self.n_columns))
        self.cell_persona = nn.Parameter(torch.zeros(k, d))

        neighbor_idx, neighbor_mask = build_cortical_graph(k, c.max_degree)
        self.register_buffer("neighbor_idx", neighbor_idx)
        self.register_buffer("neighbor_mask", neighbor_mask)
        self.register_buffer("cell_alive_ema", torch.full((k,), 1.0 / k))
        self.register_buffer("cell_atp", torch.ones(k))

    def _epigenetic_step(
        self,
        h_base: torch.Tensor,
        gains: torch.Tensor,
        prev_cell_energy: Optional[torch.Tensor],
        forced_cell: Optional[int],
        live: Optional[torch.Tensor],
        differentiated: bool,
        do_knockout: bool = False,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        torch.Tensor,
        torch.Tensor,
    ]:
        """Single-stream epigenetic routing + per-layer column gates (shared by `forward()` and CUDA Graph decode)."""
        bsz, _, seq_len, _ = h_base.shape
        dtype = h_base.dtype
        k_cells = self.num_cells

        if not differentiated:
            t_scale = gains[0, 3].view(1, 1, 1, 1)
            e_gain = gains[0, 4].view(1, 1, 1, 1)
            alive = h_base.new_ones((bsz, 1, seq_len))
            return h_base, alive, None, None, None, None, t_scale, e_gain

        if k_cells == 1:
            h = h_base + self.cell_persona[0].to(dtype)
            alive = h_base.new_ones((bsz, 1, seq_len))
            col_prof0 = torch.tanh(self.cell_col_delta[0].float())  # (L, G)
            attn_gates = (1.0 + 0.65 * gains[0, 0].float() * col_prof0).clamp(0.35, 1.80).to(dtype)[None, :, None, :]
            ffn_gates = (1.0 + 0.65 * gains[0, 1].float() * col_prof0).clamp(0.35, 1.80).to(dtype)[None, :, None, :]
            t_scale = gains[0, 3].view(1, 1, 1, 1)
            e_gain = gains[0, 4].view(1, 1, 1, 1)
            return h, alive, None, None, attn_gates, ffn_gates, t_scale, e_gain

        # Multi-cell differentiated phase: O(B*K*T*64) synaptic diffusion + consensus on lightweight cell views,
        # collapsing cleanly onto ONE modulated `(B, 1, T, D)` cortical stream (1x Attention/SwiGLU/DAM compute!).
        z_cells = h_base + self.cell_persona.to(dtype)[None, :, None, :]
        if do_knockout:
            hit = torch.rand(bsz, device=z_cells.device) < self.cfg.knockout_prob
            victim = torch.randint(1, k_cells, (bsz,), device=z_cells.device)
            keep = ~(F.one_hot(victim, k_cells).bool() & hit[:, None])
            z_cells = z_cells * keep[:, :, None, None].to(dtype)
        if live is not None:
            z_cells = z_cells * live[None, :, None, None].to(dtype)

        diff_gain = gains[None, :, 2, None, None]
        z_cells, affinity = self.engine.diffuse(
            z_cells, self.morphogen_dna, diff_gain, self.neighbor_idx, self.neighbor_mask, live
        )
        y_cue, alive = self.engine.consensus(
            z_cells, self.morphogen_dna, self.alive_bias, forced_cell, live, prev_cell_energy
        )
        h = y_cue.unsqueeze(1)  # (B, 1, T, D)

        w_f = alive.float()                                                     # (B, K, T)
        g_f = gains.float()                                                     # (K, 5)
        attn_col_gain = torch.einsum("bkt,k->bt", w_f, g_f[:, 0])               # (B, T)
        ffn_col_gain = torch.einsum("bkt,k->bt", w_f, g_f[:, 1])                # (B, T)
        t_scale = torch.einsum("bkt,k->bt", w_f, g_f[:, 3])[:, None, :, None]   # (B, 1, T, 1)
        e_gain = torch.einsum("bkt,k->bt", w_f, g_f[:, 4])[:, None, :, None]    # (B, 1, T, 1)

        col_prof = torch.tanh(self.cell_col_delta.float())                      # (K, L, G)
        delta_g = torch.einsum("bkt,klg->bltg", w_f, col_prof)                  # (B, L, T, G)
        attn_gates = (1.0 + 0.65 * attn_col_gain[:, None, :, None] * delta_g).clamp(0.35, 1.80).to(dtype)
        ffn_gates = (1.0 + 0.65 * ffn_col_gain[:, None, :, None] * delta_g).clamp(0.35, 1.80).to(dtype)

        # Causal lesion: physically silence ablated cells' dedicated specialist columns (`n_shared + c`)
        if live is not None and self.n_columns > 1:
            n_shared = max(0, self.n_columns - self.cfg.max_cells)
            col_live = torch.ones(self.n_columns, device=h.device, dtype=dtype)
            for c_idx in range(k_cells):
                if not bool(live[c_idx]) and (n_shared + c_idx) < self.n_columns:
                    col_live[n_shared + c_idx] = 0.0
            attn_gates = attn_gates * col_live
            ffn_gates = ffn_gates * col_live

        return h, alive, z_cells, affinity, attn_gates, ffn_gates, t_scale, e_gain

    def _project_cell_energy(self, layer_energy: Optional[torch.Tensor], bsz: int, seq_len: int) -> Optional[torch.Tensor]:
        """Map per-column MH-GDAM energy `(B, 1, T, G)` onto per-cell attractor energy `(B, K, T)`."""
        if layer_energy is None or self.num_cells < 2:
            return None
        if layer_energy.ndim == 4:
            he = layer_energy[:, 0].float()  # (B, T, Hm)
            if he.shape[-1] == self.n_columns:
                col_w = F.softmax(self.cell_col_delta[:, self._dam_layer_idx, :].float(), dim=-1)  # (K, G)
                return torch.einsum("kg,btg->bkt", col_w, he)
            return he.sum(dim=-1).unsqueeze(1).expand(bsz, self.num_cells, seq_len)
        return layer_energy.float().expand(bsz, self.num_cells, seq_len)

    def column_partition_loss(self) -> torch.Tensor:
        """Soft epigenetic column ownership loss over the organism's `cell_col_delta`."""
        return column_partition_loss(self.cell_col_delta, self.cfg.max_cells)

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
        self.alive_bias.add_(step_size * (1.0 / self.num_cells - shares).clamp(-0.25, 0.25))
        self.alive_bias.sub_(self.alive_bias.mean())
        self.alive_bias.clamp_(-max_bias, max_bias)

    @torch.no_grad()
    def balance_alive_bias_ema(self, step_size: float = 0.015, max_bias: float = 0.75) -> None:
        """Globally balance `alive_bias` from cross-domain `cell_alive_ema` without fighting single-domain niches."""
        if self.num_cells < 2:
            return
        shares = self.cell_alive_ema.to(self.alive_bias)
        self.alive_bias.add_(step_size * (1.0 / self.num_cells - shares).clamp(-0.25, 0.25))
        self.alive_bias.sub_(self.alive_bias.mean())
        self.alive_bias.clamp_(-max_bias, max_bias)

    @staticmethod
    def alive_shares(alive_weights: torch.Tensor, input_ids: torch.Tensor, pad_id: int = 0) -> torch.Tensor:
        valid = (input_ids != pad_id).float()
        return (alive_weights.float() * valid.unsqueeze(1)).sum(dim=(0, 2)) / valid.sum().clamp(min=1.0)

    # ------------------------------------------------------------------ parameter accounting

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def projected_parameters_at(self, target_cells: int) -> int:
        c, d = self.cfg, self.d_model
        per_cell = c.morph_dim + 1 + NUM_GENES + len(self.core_layers) * self.n_columns + d
        return self.count_parameters() + max(0, target_cells - self.num_cells) * per_cell

    def parameter_breakdown(self) -> Dict[str, int]:
        parts = {
            "language_adapter": ("adapter.",),
            "motor_readout": ("motor.",),
            "sensory_memory": ("memory.",),
            "cortical_engine": ("engine.",),
            "differentiated_cells": ("morphogen_dna", "alive_bias", "epigenetic_genes", "cell_col_delta", "cell_persona"),
        }
        counts = {
            name: sum(p.numel() for n, p in self.named_parameters() if n.startswith(prefixes))
            for name, prefixes in parts.items()
        }
        total = self.count_parameters()
        counts["associative_cortex"] = total - sum(counts.values())
        return {
            **counts,
            "num_cells": self.num_cells,
            "max_cells": self.cfg.max_cells,
            "total_params": total,
            "projected_max_cells_params": self.projected_parameters_at(self.cfg.max_cells),
        }

    # ------------------------------------------------------------------ perception and memory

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
        use_cache: bool = False,
    ) -> Percept:
        doc_starts = document_starts(input_ids, bos_id) if use_doc_mask else None
        tok_valid = (input_ids != pad_id).float()

        x = self.adapter.encode(input_ids)
        cos, sin = self._get_rope(x.shape[1], x.device, x.dtype, offset=pos_offset)
        memory = self.memory(x, mem_state, tok_valid, doc_starts, delta_cache, ep_cache, use_cache=use_cache)

        all_fox = all(getattr(layer, "_orig_mod", layer).mixer_type == "fox" for layer in self.core_layers)
        block_mask = None
        if not use_cache and any(getattr(layer, "_orig_mod", layer).mixer_type == "fox" for layer in self.core_layers):
            block_mask = build_fox_block_mask(doc_starts, x.shape[1], x.device, x.dtype)
        # Skip O(T^2) bool doc-mask allocation when FlexAttention handles every layer (single-stream for all K!)
        attn_mask = None if (block_mask is not None and all_fox) else document_causal_mask(doc_starts)
        return Percept(
            memory.hidden, memory, cos, sin, attn_mask, doc_starts, tok_valid,
            memory.ep_key_bank, memory.ep_val_bank, memory.ep_read_mask, block_mask,
        )

    def encode_memory(
        self,
        input_ids: torch.Tensor,
        mem_state: Optional[SOMAState] = None,
        use_doc_mask: bool = False,
        pad_id: int = 0,
        bos_id: int = 1,
    ) -> SOMAState:
        """Absorb tokens into O(d) DeltaNet + O(e^d) KV Episodic LSR2 memory in O(T) without running loops."""
        return self.perceive(input_ids, mem_state, use_doc_mask, pad_id, bos_id).memory.state

    # ------------------------------------------------------------------ recurrent cortex

    def _init_streams(
        self,
        x_in: torch.Tensor,
        init_streams: Optional[Union[torch.Tensor, Tuple[torch.Tensor, ...]]],
        noise_std: Union[float, torch.Tensor],
    ) -> CellStreams:
        base = self.loop_norm(x_in)
        if init_streams is None:
            z = base
            noise_mask: Union[float, torch.Tensor] = 1.0
        else:
            z_in = init_streams[0] if isinstance(init_streams, tuple) else init_streams
            z_t = z_in.to(base)
            if z_t.ndim == 4 and z_t.shape[1] == self.num_cells and base.shape[1] == 1 and z_t.shape[0] == base.shape[0] and z_t.shape[2:] == base.shape[2:]:
                # Replay pool stores `(B, K, T, D)` cell states (possibly with a damaged cell); average surviving cells
                cell_alive = (z_t.abs().sum(dim=-1, keepdim=True) > 1e-6).to(z_t.dtype)
                z = (z_t * cell_alive).sum(dim=1, keepdim=True) / cell_alive.sum(dim=1, keepdim=True).clamp(min=1.0)
            elif z_t.shape == base.shape:
                z = z_t
            else:
                raise ValueError(f"init_streams shape {tuple(z_t.shape)} does not match {tuple(base.shape)}.")
            noise_mask = (z.abs().sum(dim=-1, keepdim=True) > 1e-6).to(z.dtype)

        if isinstance(noise_std, torch.Tensor):
            z = self.loop_norm(z + torch.randn_like(z) * noise_std.to(z).view(-1, 1, 1, 1) * noise_mask) * noise_mask
        elif noise_std > 0.0:
            z = self.loop_norm(z + torch.randn_like(z) * noise_std * noise_mask) * noise_mask
        return CellStreams(z)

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
        target_niche: Optional[torch.Tensor] = None,
        niche_token_mask: Optional[torch.Tensor] = None,
        niche_strength: float = 0.65,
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
            use_cache=caching,
        )
        stream, tok_valid = percept.stream, percept.tok_valid
        dtype = stream.dtype

        # Late-loop epigenetic differentiation: early loops run shared trunk (1x), late loops activate column gating (1x!)
        branch_start = max(0, total_loops - c.branch_loops) if c.branch_loops > 0 else 0

        bsz, seq_len, _ = stream.shape
        x_stem = stream.unsqueeze(1)  # (B, 1, T, D)
        anc_gain = torch.sigmoid(self.anchor_gate).to(dtype)
        anchors_stem = anc_gain * self.inject_norm(x_stem)

        gains = F.softplus(self.epigenetic_genes + _SOFTPLUS_ONE).to(dtype)  # (K, 5)
        step_cap = 0 if self.step_emb is None else max(0, min(self.step_emb.shape[0], c.max_train_loops) - 1)
        need_cell_energy = k_cells > 1 and self._has_shared_dam

        if init_noise_std is None:
            init_noise_std = c.eq_noise_std if training else 0.0
        s = self._init_streams(x_stem, init_streams, init_noise_std)

        live_after_lesion: Optional[torch.Tensor] = None
        if ablate_cells:
            live_after_lesion = torch.ones(k_cells, dtype=torch.bool, device=stream.device)
            live_after_lesion[list(ablate_cells)] = False
        default_lesion = max(branch_start, total_loops // 2 - 1) if k_cells > 1 else 0
        lesion_step = default_lesion if ablate_at_step is None else ablate_at_step

        def cortical_step(
            z: torch.Tensor,
            step_cue: Optional[torch.Tensor],
            live: Optional[torch.Tensor],
            prev_ce: Optional[torch.Tensor],
            differentiated: bool,
            do_knockout: bool,
            prev_layer_caches: Optional[List[Optional[LayerCache]]] = None,
            allow_flex: bool = True,
        ) -> Tuple[
            torch.Tensor,
            torch.Tensor,
            Optional[torch.Tensor],
            Optional[torch.Tensor],
            Optional[torch.Tensor],
            Optional[List[Optional[LayerCache]]],
        ]:
            h_base = self.loop_norm(z + anchors_stem if step_cue is None else z + anchors_stem + step_cue)
            h, alive_s, z_cells_s, aff_s, attn_gates, ffn_gates, t_scale, e_gain = self._epigenetic_step(
                h_base, gains, prev_ce, forced_cell, live, differentiated, do_knockout=do_knockout,
            )

            next_ce: Optional[torch.Tensor] = None
            next_caches: Optional[List[Optional[LayerCache]]] = [] if caching else None
            b_mask = percept.block_mask if allow_flex else None
            a_mask = (
                percept.attn_mask
                if (b_mask is not None or percept.attn_mask is not None or percept.doc_starts is None)
                else document_causal_mask(percept.doc_starts)
            )

            for idx, layer in enumerate(self.core_layers):
                want_e = need_cell_energy and layer.is_dam
                l_cache = None if prev_layer_caches is None else prev_layer_caches[idx]
                ag_l = None if attn_gates is None else attn_gates[:, idx : idx + 1]
                fg_l = None if ffn_gates is None else ffn_gates[:, idx : idx + 1]
                h, e_layer, next_l_cache = layer(
                    h, percept.cos, percept.sin, ag_l, fg_l, a_mask, percept.doc_starts, tok_valid,
                    return_energy=want_e, return_head_energy=want_e,
                    temp_scale=t_scale if layer.is_dam else None,
                    layer_cache=l_cache, use_cache=caching, max_cache_len=max_cache_len,
                    block_mask=b_mask,
                )
                if next_caches is not None:
                    next_caches.append(next_l_cache)
                if e_layer is not None:
                    ce_part = self._project_cell_energy(e_layer, bsz, seq_len)
                    if ce_part is not None:
                        next_ce = ce_part if next_ce is None else (next_ce + ce_part)

            # Iterative Key-Value Episodic Epanechnikov LSR2 readout inside every loop (1x single stream!)
            if self.memory.episodic is not None and self.ep_loop_gate is not None and percept.ep_key_bank is not None:
                ep_delta, _ = self.memory.episodic.read_lsr2(
                    h, percept.ep_key_bank, percept.ep_val_bank, percept.ep_read_mask, ep_gain=e_gain
                )
                h = h + torch.tanh(self.ep_loop_gate).to(dtype) * ep_delta

            z_next = self.loop_norm(h)
            return z_next, alive_s, z_cells_s, aff_s, next_ce, next_caches

        is_compiled = any(hasattr(layer, "_orig_mod") for layer in self.core_layers)

        def ckpt_step(
            z: torch.Tensor,
            step_cue: Optional[torch.Tensor],
            live: Optional[torch.Tensor],
            prev_ce: Optional[torch.Tensor],
            diff_flag: bool,
            ko_flag: bool,
        ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
            # Standalone torch.compile'd flex_attention cannot be called inside FX-traced checkpoint recompute when
            # core_layers are eager (`not is_compiled`); compiled core_layers trace `_flex_fox_eager` natively.
            flex_ok = is_compiled
            if torch.is_autocast_enabled(z.device.type) and not (is_compiled and z.is_cuda):
                with torch.amp.autocast(
                    device_type=z.device.type, dtype=torch.get_autocast_dtype(z.device.type), cache_enabled=False
                ):
                    zn, al, zc, aff, nce, _ = cortical_step(
                        z, step_cue, live, prev_ce, diff_flag, ko_flag, None, allow_flex=flex_ok
                    )
                    return zn, al, zc, aff, nce
            zn, al, zc, aff, nce, _ = cortical_step(
                z, step_cue, live, prev_ce, diff_flag, ko_flag, None, allow_flex=flex_ok
            )
            return zn, al, zc, aff, nce

        truncate = training and torch.is_grad_enabled() and 0 < c.bptt_loops < total_loops
        grad_start = total_loops - c.bptt_loops if truncate else 0
        # Single-stream SOMA v7 runs exact 1x activations for all K=1..4: on CUDA, only checkpoint genuinely large
        # batches (Stage 1A 32x1024); Stage 1B (<=12x1024) and Stage 2 (mb<=4) stay <=~10 GB without checkpointing.
        if stream.is_cuda:
            needs_ckpt = (bsz * seq_len > 16384) if (percept.block_mask is not None) else (bsz * seq_len > 4096)
        else:
            needs_ckpt = k_cells > 1 or stream.shape[1] >= 512
        use_ckpt = (not caching) and torch.is_grad_enabled() and c.grad_checkpoint and needs_ckpt
        # Single-stream v7 + FlexAttention eliminates O(T^2) bias & 4x cell blowup: skip checkpointing on last 2 loops
        ckpt_until = (
            max(0, total_loops - 2)
            if (use_ckpt and percept.block_mask is not None and bsz * seq_len <= 32768)
            else total_loops
        )
        knockout = (training if enable_knockout is None else enable_knockout) and (
            k_cells >= 3 and c.knockout_prob > 0.0 and (total_loops - branch_start) >= 2
        )
        knockout_step = max(branch_start, total_loops - 2)
        mid_step = grad_start + max(0, (total_loops - grad_start) // 2 - 1)
        fire_p = c.async_fire_prob if training else 1.0
        tol = 0.0 if (training or caching) else 0.5 * c.early_exit_tol
        ent_tol = 0.0 if (training or caching) else c.entropy_exit_tol
        min_ent_step = max(branch_start, c.min_train_loops - 1)

        use_ouro = self.exit_head is not None and c.ouro_weight > 0.0 and total_loops > 1
        need_mid = (not training and target_ids is not None and total_loops > 1) or c.eq_loss_weight > 0.0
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
        raw_trace: List[Tuple[int, torch.Tensor, torch.Tensor]] = []
        next_loop_caches: List[List[Optional[LayerCache]]] = []
        affinity: Optional[torch.Tensor] = None
        cell_energy: Optional[torch.Tensor] = None
        mid_residual: Optional[torch.Tensor] = None
        mid_readout: Optional[torch.Tensor] = None
        cached_logits: Optional[torch.Tensor] = None
        alive: torch.Tensor = stream.new_ones((bsz, 1, seq_len))
        last_z_cells: Optional[torch.Tensor] = None

        for step in range(total_loops):
            if step == grad_start and truncate:
                s = s.detach()
                if cell_energy is not None:
                    cell_energy = cell_energy.detach()

            differentiated = step >= branch_start
            live = live_after_lesion if (differentiated and k_cells > 1 and step >= lesion_step) else None
            do_ko = knockout and differentiated and k_cells > 1 and step == knockout_step
            last = step == total_loops - 1
            step_cue = None if self.step_emb is None else self.step_emb[min(step, step_cap)].to(dtype)
            prev_lc = None if cache is None else cache.loop_caches[step]

            with torch.set_grad_enabled(torch.is_grad_enabled() and step >= grad_start):
                if use_ckpt and step >= grad_start and step < ckpt_until:
                    z_new, alive_s, z_cells_s, aff_s, cell_energy = checkpoint(
                        ckpt_step, s.z, step_cue, live, cell_energy, differentiated, do_ko, use_reentrant=False
                    )
                    step_caches = None
                else:
                    z_new, alive_s, z_cells_s, aff_s, cell_energy, step_caches = cortical_step(
                        s.z, step_cue, live, cell_energy, differentiated, do_ko, prev_lc
                    )
                if caching and step_caches is not None:
                    next_loop_caches.append(step_caches)
                if aff_s is not None:
                    affinity = aff_s
                if differentiated:
                    alive = alive_s
                    if z_cells_s is not None:
                        last_z_cells = z_cells_s

                residual = (z_new - s.z).float().pow(2).mean(dim=-1).add(1e-8).sqrt()
                atp_accum = atp_accum + (residual.detach().mean(dim=1) * tok_valid).sum(dim=-1) / n_tok

                if tol > 0.0 and step >= max(3, branch_start):
                    move = (residual >= tol).unsqueeze(-1)
                elif ent_tol > 0.0 and step > min_ent_step:
                    move = active_tokens[:, None, :, None]
                elif fire_p < 1.0 and not last:
                    move = torch.rand(residual.shape, device=residual.device).unsqueeze(-1) < fire_p
                else:
                    move = None
                z = z_new if move is None else torch.where(move, z_new, s.z)
                s = CellStreams(z)

            ent_converged = False
            if ent_tol > 0.0:
                token_depth = token_depth + active_tokens.float()
                if step >= min_ent_step and not last:
                    step_logits = self._decode(s.z[:, 0], percept)
                    log_p = F.log_softmax(step_logits.float(), dim=-1)
                    ent = -(log_p.exp() * log_p).sum(dim=-1)
                    active_tokens = active_tokens & (ent >= ent_tol)
                    ent_converged = not bool((active_tokens & valid_bool).any())
                    if ent_converged:
                        cached_logits = step_logits

            converged = ent_converged or (
                tol > 0.0 and step >= max(3, branch_start) and bool((residual < tol).all())
            )
            last = last or converged

            if step >= grad_start and (last or read_every_loop or (need_mid and step == mid_step)):
                y_out = s.z[:, 0]
                if use_ouro:
                    exit_p = torch.sigmoid(self.exit_head(y_out).float()).squeeze(-1).clamp(1e-4, 1.0 - 1e-4)
                    p = survival if last else survival * exit_p
                    survival = survival * (1.0 - exit_p)
                    exp_depth = exp_depth + p * float(step + 1)
                    exit_probs.append(p)
                if last or use_ouro:
                    readouts.append(y_out)
                if need_mid and step == mid_step and not last:
                    mid_residual, mid_readout = residual, y_out
            if record_trace:
                mean_exit = (
                    exit_p.detach().mean()
                    if (use_ouro and step >= grad_start)
                    else residual.new_tensor(1.0 if last else 0.0)
                )
                raw_trace.append((step + 1, residual.detach().mean(), mean_exit))
            if last:
                break

        logits = cached_logits if cached_logits is not None else self._decode(readouts[-1], percept)
        fp_per_sample = (residual.detach()[:, 0] * tok_valid).sum(dim=-1) / n_tok
        cells_for_diff = last_z_cells if (last_z_cells is not None and last_z_cells.shape[1] == alive.shape[1]) else s.z
        if caching:
            zero_t = tok_valid.new_zeros(())
            diff_loss, mutual_info, niche_loss = zero_t, zero_t, zero_t
        else:
            diff_loss, mutual_info = differentiation_loss(alive, cells_for_diff, tok_valid)
            niche_loss = (
                morphogen_niche_loss(alive, target_niche, tok_valid, niche_strength, niche_token_mask)
                if target_niche is not None
                else tok_valid.new_zeros(())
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
            contraction_loss(residual, mid_residual if (mid_residual is not None and mid_residual.shape == residual.shape) else None, tok_valid)
            if c.eq_loss_weight > 0.0
            else tok_valid.new_zeros(())
        )

        next_cache = (
            SOMACache(
                seq_pos=pos_offset + input_ids.shape[1],
                total_loops=total_loops,
                sensory_delta=percept.memory.delta_cache,
                sensory_ep=percept.memory.ep_cache,
                loop_caches=next_loop_caches,
            )
            if caching
            else None
        )

        streams_snap = None
        if return_streams:
            streams_snap = (
                last_z_cells.detach()
                if (last_z_cells is not None and last_z_cells.shape[1] == k_cells)
                else s.z.detach().expand(-1, k_cells, -1, -1).contiguous()
            )

        out = SOMAOutput(
            logits=logits,
            mem_state=percept.memory.state,
            eq_loss=eq_loss,
            diff_loss=diff_loss,
            niche_loss=niche_loss,
            exit_ent_loss=exit_ent,
            fp_residual_per_sample=fp_per_sample,
            atp_cost_per_sample=atp_accum / float(step + 1),
            alive_weights=alive.detach(),
            synaptic_affinity=affinity,
            streams_out=streams_snap,
            cache=next_cache,
            _metric_tensors=(
                fp_per_sample.mean(),
                eff_loops_t,
                mutual_info,
                percept.memory.surprise_lr,
                percept.memory.slot_write,
            ),
        )
        if target_ids is not None:
            self._attach_lm_losses(
                out, target_ids, percept, exit_probs, readouts, mid_readout, use_ckpt, use_ouro, pad_id
            )

        if raw_trace:
            values = torch.stack([torch.stack([r, e]) for _, r, e in raw_trace]).tolist()
            out.loop_trace = [
                LoopTraceStep(idx, round(r, 4), round(e, 3)) for (idx, _, _), (r, e) in zip(raw_trace, values)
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
        out.final_lm_loss = out.lm_loss = ce_final.sum() / n_targets
        if use_ouro and len(readouts) > 1:
            expected = exit_probs[-1] * ce_final
            for p, y_out in zip(exit_probs[:-1], readouts[:-1]):
                ce = checkpoint(depth_loss, y_out, use_reentrant=False) if use_ckpt else depth_loss(y_out)
                expected = expected + p * ce
            w = self.cfg.ouro_weight
            out.lm_loss = (1.0 - w) * out.final_lm_loss + w * expected.sum() / n_targets
        if not self.training and mid_readout is not None:
            out.mid_lm_loss = depth_loss(mid_readout).sum() / n_targets
