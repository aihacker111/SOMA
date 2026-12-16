"""SOMA v5.2 organism: Hybrid Loop-DAM (Selective GQA + LSE/LSR2 DAM-FFN + Episodic LSR2 Memory)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .adapters import BaseModalityAdapter, LanguageAdapter
from .config import LoopTraceStep, SOMAConfig, SOMAOutput
from .cortex import CTMSynchronization, DaughterWeights, RelationalCorticalLayer, ShellBlock
from .graph import CorticalEngine, build_cortical_graph, make_orthogonal_dna
from .losses import contraction_loss, differentiation_loss, exit_entropy_loss, token_cross_entropy
from .memory import MemoryResult, PlasticWorkingMemory, SOMAState
from .primitives import RMSNorm, build_rope_cache, document_causal_mask, document_starts

NUM_GENES = 4  # epigenetic genes per cell: [lens, niche, diffusion, synchronization]
_SOFTPLUS_ONE = 0.5413  # softplus(0.5413) == 1, so a zero gene means "gain 1"


class Percept(NamedTuple):
    """Everything the recurrent cortex needs to know about the input."""

    stream: torch.Tensor
    memory: MemoryResult
    cos: torch.Tensor
    sin: torch.Tensor
    attn_mask: Optional[torch.Tensor]
    doc_starts: Optional[torch.Tensor]
    tok_valid: torch.Tensor
    ep_bank: Optional[torch.Tensor] = None       # (B, Cap + N_c, D)
    ep_read_mask: Optional[torch.Tensor] = None  # (B, T, Cap + N_c) bool


@dataclass
class CellStreams:
    z: torch.Tensor
    y: torch.Tensor
    history: Tuple[torch.Tensor, ...] = ()
    sync_num: Optional[torch.Tensor] = None
    sync_den: Optional[torch.Tensor] = None

    def detach(self) -> "CellStreams":
        def cut(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
            return None if t is None else t.detach()

        return CellStreams(
            cut(self.z), cut(self.y), tuple(h.detach() for h in self.history), cut(self.sync_num), cut(self.sync_den)
        )


class SOMAOrganism(nn.Module):
    """One stem cell that grows into `max_cells` specialist cells sharing the Hybrid Loop-DAM core."""

    def __init__(self, cfg: Optional[SOMAConfig] = None, adapter: Optional[BaseModalityAdapter] = None) -> None:
        super().__init__()
        self.cfg = c = cfg or SOMAConfig()
        d = self.d_model = c.d_model
        self.head_dim = d // c.n_heads
        self.kv_dim = c.n_kv_heads * self.head_dim

        self.adapter = adapter or LanguageAdapter(c.vocab_size, d)
        self.prelude = ShellBlock(d, c.n_heads, c.n_kv_heads, c.prelude_mlp)
        self.memory = PlasticWorkingMemory(
            d, c.mem_heads, c.mem_slots, c.mem_slot_dim, c.mem_chunk_size,
            c.use_fast_weights, c.use_slots, c.mem_min_halflife, c.mem_max_halflife,
            c.use_mem_conv, c.use_episodic, c.ep_capacity,
        )
        self.coda = ShellBlock(d, c.n_heads, c.n_kv_heads, c.coda_mlp)

        # Mother DNA: looped Selective-GQA + DenseAM / Sandwich layers
        def _layer_ffn(idx: int) -> str:
            if c.ffn_type == "sandwich":
                return "hetero_dam" if idx == c.core_layers // 2 else "swiglu"
            return c.ffn_type

        self.core_layers = nn.ModuleList(
            RelationalCorticalLayer(
                d, c.n_heads, c.n_kv_heads, c.core_mlp, c.rel_heads,
                use_relational=c.use_relational,
                use_selective_attn=c.use_selective_attn,
                ffn_type=_layer_ffn(i),
                n_memories=c.core_memories,
                dam_mode=c.dam_mode,
            )
            for i in range(c.core_layers)
        )
        self.ctm = CTMSynchronization(d, c.ctm_history, c.ctm_sync_pairs) if c.use_ctm else None
        self.step_emb = (
            nn.Parameter(torch.randn(max(1, c.max_step_emb), d) * 0.01) if c.use_step_emb else None
        )
        self.loop_norm = RMSNorm(d)
        self.inject_norm = RMSNorm(d)
        self.anchor_gate = nn.Parameter(torch.full((d,), -0.8))
        self.ep_loop_gate = nn.Parameter(torch.full((d,), 0.15)) if c.use_episodic else None
        self.out_gate = nn.Parameter(torch.ones(d))
        self.exit_head = nn.Linear(d, 1)
        nn.init.zeros_(self.exit_head.weight)
        nn.init.constant_(self.exit_head.bias, -2.0)

        self.engine = CorticalEngine(d, c.morph_dim)
        self.mother_persona = nn.Parameter(torch.zeros(d))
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

        # Private daughter weights: low-rank attention lenses + specialized DenseAM prototype bank (384 slots)
        n, layers, r, m_niche = k - 1, c.core_layers, c.lens_rank, c.niche_memories
        std = 0.04 / math.sqrt(d)
        self.d_q_down = nn.Parameter(torch.randn(n, layers, d, r) * std)
        self.d_q_up = nn.Parameter(torch.zeros(n, layers, r, d))
        self.d_v_down = nn.Parameter(torch.randn(n, layers, d, r) * std)
        self.d_v_up = nn.Parameter(torch.zeros(n, layers, r, self.kv_dim))

        # Unit-RMS daughter prototypes with zero-initialized gate -> exact newborn invariance!
        xi = F.normalize(torch.randn(n, m_niche, d), dim=-1) * math.sqrt(d) if n > 0 else torch.empty(0, m_niche, d)
        self.d_niche_xi = nn.Parameter(xi)
        self.d_niche_gate = nn.Parameter(torch.zeros(n, d))
        inv_sp = lambda v: math.log(math.expm1(max(v, 1e-4)))
        beta_init = torch.tensor([inv_sp(4.0), inv_sp(1.15)]).expand(n, 2).clone()
        self.d_niche_beta = nn.Parameter(beta_init)
        self.d_persona = nn.Parameter(torch.zeros(n, d))

        neighbor_idx, neighbor_mask = build_cortical_graph(k, c.max_degree)
        self.register_buffer("neighbor_idx", neighbor_idx)
        self.register_buffer("neighbor_mask", neighbor_mask)
        self.register_buffer("cell_alive_ema", torch.full((k,), 1.0 / k))
        self.register_buffer("cell_atp", torch.ones(k))

    def _daughter_weights(self, gains: torch.Tensor) -> List[Optional[DaughterWeights]]:
        n_layers = len(self.core_layers)
        if self.num_cells == 1:
            return [None] * n_layers
        lens_gain, niche_gain = gains[1:, 0, None, None], gains[1:, 1, None, None]
        niche_dam = (self.d_niche_xi, self.d_niche_gate, self.d_niche_beta)
        return [
            DaughterWeights(
                q_lens=(self.d_q_down[:, i], self.d_q_up[:, i]),
                v_lens=(self.d_v_down[:, i], self.d_v_up[:, i]),
                lens_gain=lens_gain,
                niche_dam=niche_dam if i == n_layers - 1 else None,
                niche_gain=niche_gain,
            )
            for i in range(n_layers)
        ]

    @torch.no_grad()
    def update_alive_bias_balance(
        self, alive_weights: torch.Tensor, input_ids: torch.Tensor, pad_id: int = 0, step_size: float = 0.015
    ) -> None:
        if self.num_cells < 2:
            return
        shares = self.alive_shares(alive_weights, input_ids, pad_id)
        self.alive_bias.add_(step_size * (1.0 / self.num_cells - shares).clamp(-0.25, 0.25))
        self.alive_bias.sub_(self.alive_bias.mean())

    @staticmethod
    def alive_shares(alive_weights: torch.Tensor, input_ids: torch.Tensor, pad_id: int = 0) -> torch.Tensor:
        valid = (input_ids != pad_id).float()
        return (alive_weights.float() * valid.unsqueeze(1)).sum(dim=(0, 2)) / valid.sum().clamp(min=1.0)

    # ------------------------------------------------------------------ parameter accounting

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def projected_parameters_at(self, target_cells: int) -> int:
        c, d = self.cfg, self.d_model
        per_daughter = (
            c.morph_dim + 1 + NUM_GENES + d
            + c.core_layers * c.lens_rank * (3 * d + self.kv_dim)
            + c.niche_memories * d + d + 2
        )
        return self.count_parameters() + max(0, target_cells - self.num_cells) * per_daughter

    def parameter_breakdown(self) -> Dict[str, int]:
        parts = {
            "language_adapter": ("adapter.",),
            "prelude_coda_shell": ("prelude.", "coda."),
            "plastic_memory": ("memory.",),
            "cortical_engine": ("engine.", "mother_persona"),
            "differentiated_cells": ("morphogen_dna", "alive_bias", "epigenetic_genes", "d_"),
        }
        counts = {
            name: sum(p.numel() for n, p in self.named_parameters() if n.startswith(prefixes))
            for name, prefixes in parts.items()
        }
        total = self.count_parameters()
        counts["mother_dna_and_ctm"] = total - sum(counts.values())
        return {
            **counts,
            "num_cells": self.num_cells,
            "max_cells": self.cfg.max_cells,
            "total_params": total,
            "projected_max_cells_params": self.projected_parameters_at(self.cfg.max_cells),
        }

    # ------------------------------------------------------------------ perception and memory

    def _get_rope(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        cache = self._rope_cache
        if cache is None or cache[0] < seq_len or cache[1] != device or cache[2] != dtype:
            size = max(seq_len, self.cfg.max_seq_len)
            cos, sin = build_rope_cache(size, self.head_dim, device, dtype, base=self.cfg.rope_base)
            self._rope_cache = (size, device, dtype, cos, sin)
            return cos[:, :, :seq_len], sin[:, :, :seq_len]
        return cache[3][:, :, :seq_len], cache[4][:, :, :seq_len]

    def perceive(
        self,
        input_ids: torch.Tensor,
        mem_state: Optional[SOMAState] = None,
        use_doc_mask: bool = False,
        pad_id: int = 0,
        bos_id: int = 1,
    ) -> Percept:
        doc_starts = document_starts(input_ids, bos_id) if use_doc_mask else None
        attn_mask = document_causal_mask(doc_starts)
        tok_valid = (input_ids != pad_id).float()

        x = self.adapter.encode(input_ids)
        cos, sin = self._get_rope(x.shape[1], x.device, x.dtype)
        x = self.prelude(x, cos, sin, attn_mask=attn_mask)
        memory = self.memory(x, mem_state, tok_valid, doc_starts)
        return Percept(
            memory.hidden, memory, cos, sin, attn_mask, doc_starts, tok_valid, memory.ep_bank, memory.ep_read_mask
        )

    def encode_memory(
        self,
        input_ids: torch.Tensor,
        mem_state: Optional[SOMAState] = None,
        use_doc_mask: bool = False,
        pad_id: int = 0,
        bos_id: int = 1,
    ) -> SOMAState:
        """Absorb tokens into both DeltaNet working scratchpad and Episodic LSR2 bank without running loops."""
        return self.perceive(input_ids, mem_state, use_doc_mask, pad_id, bos_id).memory.state

    # ------------------------------------------------------------------ recurrent cortex

    def _cell_inputs(self, stream: torch.Tensor) -> torch.Tensor:
        mother = stream + self.mother_persona.to(stream.dtype)
        if self.num_cells == 1:
            return mother.unsqueeze(1)
        daughters = mother.unsqueeze(1) + self.d_persona.to(stream.dtype)[None, :, None, :]
        return torch.cat([mother.unsqueeze(1), daughters], dim=1)

    def _init_streams(
        self,
        x_cells: torch.Tensor,
        init_streams: Optional[Tuple[torch.Tensor, torch.Tensor]],
        noise_std: Union[float, torch.Tensor],
    ) -> CellStreams:
        base = self.loop_norm(x_cells)
        if init_streams is None:
            z = base
            noise_mask: Union[float, torch.Tensor] = 1.0
        else:
            z = init_streams[0].to(base)
            if z.shape != base.shape:
                raise ValueError(f"init_streams shape {tuple(z.shape)} does not match {tuple(base.shape)}.")
            noise_mask = (z.abs().sum(dim=-1, keepdim=True) > 1e-6).to(z.dtype)

        if isinstance(noise_std, torch.Tensor):
            z = self.loop_norm(z + torch.randn_like(z) * noise_std.to(z).view(-1, 1, 1, 1) * noise_mask) * noise_mask
        elif noise_std > 0.0:
            z = self.loop_norm(z + torch.randn_like(z) * noise_std * noise_mask) * noise_mask

        if self.ctm is None:
            return CellStreams(z, z)
        num, den = self.ctm.init_sync(z)
        return CellStreams(z, z, (z,) * self.ctm.history_len, num, den)

    def _knock_out_daughters(self, s: CellStreams) -> CellStreams:
        bsz, k_cells = s.z.shape[:2]
        hit = torch.rand(bsz, device=s.z.device) < self.cfg.knockout_prob
        victim = torch.randint(1, k_cells, (bsz,), device=s.z.device)
        keep = ~(F.one_hot(victim, k_cells).bool() & hit[:, None])
        keep_f = keep[:, :, None, None].to(s.z.dtype)
        z = s.z * keep_f
        return CellStreams(z, z, s.history, s.sync_num, s.sync_den)

    def forward(
        self,
        input_ids: torch.Tensor,
        target_ids: Optional[torch.Tensor] = None,
        loops: Optional[int] = None,
        mem_state: Optional[SOMAState] = None,
        forced_cell: Optional[int] = None,
        init_streams: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        init_noise_std: Optional[Union[float, torch.Tensor]] = None,
        enable_knockout: Optional[bool] = None,
        ablate_cells: Sequence[int] = (),
        ablate_at_step: Optional[int] = None,
        use_doc_mask: bool = False,
        record_trace: bool = False,
        return_streams: bool = False,
        pad_id: int = 0,
        bos_id: int = 1,
    ) -> SOMAOutput:
        c = self.cfg
        k_cells = self.num_cells
        total_loops = max(1, int(loops or c.default_loops))
        training = self.training
        if forced_cell is not None and not 0 <= forced_cell < k_cells:
            raise ValueError(f"forced_cell={forced_cell} but the organism has {k_cells} cells.")

        percept = self.perceive(input_ids, mem_state, use_doc_mask, pad_id, bos_id)
        stream, tok_valid = percept.stream, percept.tok_valid
        dtype = stream.dtype

        x_cells = self._cell_inputs(stream)
        anchors = torch.sigmoid(self.anchor_gate).to(dtype) * self.inject_norm(x_cells)
        gains = F.softplus(self.epigenetic_genes + _SOFTPLUS_ONE).to(dtype)
        diff_gain, sync_gain = gains[None, :, 2, None, None], gains[None, :, 3, None, None]
        daughters = self._daughter_weights(gains)
        attn_mask_k = (
            percept.attn_mask.repeat_interleave(k_cells, dim=0)
            if percept.attn_mask is not None and k_cells > 1
            else percept.attn_mask
        )
        step_cap = 0 if self.step_emb is None else max(0, min(self.step_emb.shape[0], c.max_train_loops) - 1)
        need_cell_energy = k_cells > 1

        if init_noise_std is None:
            init_noise_std = c.eq_noise_std if training else 0.0
        s = self._init_streams(x_cells, init_streams, init_noise_std)

        live_after_lesion: Optional[torch.Tensor] = None
        if ablate_cells:
            live_after_lesion = torch.ones(k_cells, dtype=torch.bool, device=stream.device)
            live_after_lesion[list(ablate_cells)] = False
        lesion_step = max(0, total_loops // 2 - 1) if ablate_at_step is None else ablate_at_step
        n_core = len(self.core_layers)

        def cortical_step(
            z: torch.Tensor, step_cue: Optional[torch.Tensor], live: Optional[torch.Tensor], *history: torch.Tensor
        ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
            h = self.loop_norm(z + anchors if step_cue is None else z + anchors + step_cue)
            affinity = None
            if k_cells > 1:
                h, affinity = self.engine.diffuse(
                    h, self.morphogen_dna, diff_gain, self.neighbor_idx, self.neighbor_mask, live
                )
            cell_energy: Optional[torch.Tensor] = None
            for idx, (layer, private) in enumerate(zip(self.core_layers, daughters)):
                want_e = need_cell_energy and (
                    layer.ffn_type in ("hybrid_dam", "hetero_dam", "mh_gdam") or idx == n_core - 1
                )
                h, e_layer = layer(
                    h, percept.cos, percept.sin, private, attn_mask_k, percept.doc_starts, tok_valid,
                    return_energy=want_e,
                )
                if e_layer is not None:
                    cell_energy = e_layer if cell_energy is None else (cell_energy + e_layer)
            # Iterative Episodic Epanechnikov LSR2 readout inside every loop (0.0 outside ball!)
            if self.memory.episodic is not None and self.ep_loop_gate is not None and percept.ep_bank is not None:
                ep_delta, _ = self.memory.episodic.read_lsr2(h, percept.ep_bank, percept.ep_read_mask)
                h = h + torch.tanh(self.ep_loop_gate).to(dtype) * ep_delta
            if self.ctm is not None:
                h = h + self.ctm.temporal_filter(history)
            z_next = self.loop_norm(h)
            if live is not None:
                z_next = z_next * live[None, :, None, None].to(dtype)
            return z_next, affinity, cell_energy

        def read_out(
            s: CellStreams, live: Optional[torch.Tensor], cell_energy: Optional[torch.Tensor]
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            y = s.y
            if self.ctm is not None:
                y = self.ctm.readout(y, s.sync_num, s.sync_den, sync_gain)
            return self.engine.consensus(y, self.morphogen_dna, self.alive_bias, forced_cell, live, cell_energy)

        truncate = training and torch.is_grad_enabled() and 0 < c.bptt_loops < total_loops
        grad_start = total_loops - c.bptt_loops if truncate else 0
        use_ckpt = training and torch.is_grad_enabled() and c.grad_checkpoint and k_cells > 1
        knockout = (training if enable_knockout is None else enable_knockout) and (
            k_cells >= 3 and c.knockout_prob > 0.0 and total_loops >= 4
        )
        knockout_step = max(1, total_loops // 2 - 1)
        mid_step = grad_start + max(0, (total_loops - grad_start) // 2 - 1)
        fire_p = c.async_fire_prob if training else 1.0
        tol = 0.0 if training else 0.5 * c.early_exit_tol
        ent_tol = 0.0 if training else c.entropy_exit_tol
        min_ent_step = max(0, c.min_train_loops - 1)

        use_ouro = c.ouro_weight > 0.0 and total_loops > 1
        need_mid = (not training and target_ids is not None and total_loops > 1) or c.eq_loss_weight > 0.0
        read_every_loop = use_ouro or record_trace

        survival = torch.ones_like(tok_valid)
        exp_depth = torch.zeros_like(tok_valid)
        active_tokens = torch.ones(tok_valid.shape, dtype=torch.bool, device=stream.device)
        token_depth = torch.zeros_like(tok_valid)
        valid_bool = tok_valid > 0.5

        exit_probs: List[torch.Tensor] = []
        readouts: List[torch.Tensor] = []
        raw_trace: List[Tuple[int, torch.Tensor, torch.Tensor]] = []
        affinity: Optional[torch.Tensor] = None
        cell_energy: Optional[torch.Tensor] = None
        mid_residual: Optional[torch.Tensor] = None
        mid_readout: Optional[torch.Tensor] = None
        cached_logits: Optional[torch.Tensor] = None
        alive: Optional[torch.Tensor] = None

        for step in range(total_loops):
            if step == grad_start and truncate:
                s = s.detach()
            live = live_after_lesion if step >= lesion_step else None
            last = step == total_loops - 1
            step_cue = None if self.step_emb is None else self.step_emb[min(step, step_cap)].to(dtype)

            with torch.set_grad_enabled(torch.is_grad_enabled() and step >= grad_start):
                if use_ckpt and step >= grad_start:
                    z_new, affinity, cell_energy = checkpoint(
                        cortical_step, s.z, step_cue, live, *s.history, use_reentrant=False
                    )
                else:
                    z_new, affinity, cell_energy = cortical_step(s.z, step_cue, live, *s.history)
                residual = (z_new - s.z).float().pow(2).mean(dim=-1).add(1e-8).sqrt()

                if tol > 0.0 and step >= 3:
                    move = (residual >= tol).unsqueeze(-1)
                elif ent_tol > 0.0 and step > min_ent_step:
                    move = active_tokens[:, None, :, None]
                elif fire_p < 1.0 and not last:
                    move = torch.rand(residual.shape, device=residual.device).unsqueeze(-1) < fire_p
                else:
                    move = None
                z = z_new if move is None else torch.where(move, z_new, s.z)
                s = CellStreams(z, z, s.history, s.sync_num, s.sync_den)
                if knockout and step == knockout_step:
                    s = self._knock_out_daughters(s)
                if self.ctm is not None:
                    s.history = (*s.history[1:], s.z)
                    s.sync_num, s.sync_den = self.ctm.update(s.z, s.sync_num, s.sync_den)

            ent_converged = False
            if ent_tol > 0.0:
                token_depth = token_depth + active_tokens.float()
                if step >= min_ent_step and not last:
                    y_step, alive_step = read_out(s, live, cell_energy)
                    step_logits = self._decode(y_step, percept)
                    log_p = F.log_softmax(step_logits.float(), dim=-1)
                    ent = -(log_p.exp() * log_p).sum(dim=-1)
                    active_tokens = active_tokens & (ent >= ent_tol)
                    ent_converged = not bool((active_tokens & valid_bool).any())
                    if ent_converged:
                        cached_logits = step_logits
                        alive = alive_step

            converged = ent_converged or (tol > 0.0 and step >= 3 and bool((residual < tol).all()))
            last = last or converged

            if step >= grad_start and (last or read_every_loop or (need_mid and step == mid_step)):
                y_out, alive = read_out(s, live, cell_energy)
                if use_ouro or record_trace:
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
                mean_exit = exit_p.detach().mean() if step >= grad_start else residual.new_zeros(())
                raw_trace.append((step + 1, residual.detach().mean(), mean_exit))
            if last:
                break

        logits = cached_logits if cached_logits is not None else self._decode(readouts[-1], percept)
        n_tok = tok_valid.sum(dim=-1).clamp(min=1.0)
        fp_per_sample = (((alive.detach().float() * residual.detach()).sum(dim=1)) * tok_valid).sum(dim=-1) / n_tok
        diff_loss, mutual_info = differentiation_loss(alive, s.y, tok_valid)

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
            contraction_loss(residual, mid_residual, tok_valid)
            if c.eq_loss_weight > 0.0
            else tok_valid.new_zeros(())
        )

        out = SOMAOutput(
            logits=logits,
            mem_state=percept.memory.state,
            eq_loss=eq_loss,
            diff_loss=diff_loss,
            exit_ent_loss=exit_ent,
            fp_residual_per_sample=fp_per_sample,
            alive_weights=alive.detach(),
            synaptic_affinity=affinity,
            streams_out=(s.z.detach(), s.y.detach()) if return_streams else None,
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
        return self.adapter.decode(self.coda(h, percept.cos, percept.sin, attn_mask=percept.attn_mask))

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