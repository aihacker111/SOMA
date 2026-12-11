"""EvoOrganism v0.3: Multicellular VLM (500K->5M) with:
  - RoPE + QK-Norm Self-Attention + Gated FSQ Cross-Attention + Loop Stabilization
  - Deep Supervision logits (mid-loop + final-loop)
  - Switch-MoE Auxiliary Load-Balancing Loss (prevents router collapse)
  - Cached Visual Token Inference (2-3x faster generation on CPU)
  - 2-Pass Self-Reflection & Shared Hippocampus <MEM> injection
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cell import LoopedCell, LoopedTransformerBlock, LoopStepTrace, RMSNorm, _build_rope_cache
from .emergent_bus import EmergentLanguageBus
from .engram import EngramConditionalMemory
from .fsq_bus import FSQCommunicationBus
from .surgeon import MetaSurgeonPolicy
from .tokenizer import SymbolTokenizer
from soma.modalities.vision import TinyVisionEncoder
from soma.modalities.vocal_tract import DifferentiableVocalTract, text_to_target_controls


@dataclass
class OrganismForwardOutput:
    logits: torch.Tensor
    mid_logits: torch.Tensor                  # Mid-loop logits for Deep Supervision
    jepa_pred: torch.Tensor
    jepa_target: Optional[torch.Tensor]
    jepa_current: torch.Tensor                # Current visual latent (for Hippocampus lookup)
    router_weights: torch.Tensor
    load_balance_loss: torch.Tensor           # Switch-MoE auxiliary load-balancing loss
    active_cell_indices: List[int]
    emergent_symbols: Optional[torch.Tensor]
    bus_tokens: Optional[torch.Tensor]
    halt_kl_loss: torch.Tensor
    effective_loops: float
    bus_commit_loss: Optional[torch.Tensor] = None
    cell_traces: Dict[int, List[LoopStepTrace]] = field(default_factory=dict)


class EvoOrganism(nn.Module):
    """Self-evolving multicellular VLM (1 cell ~492K -> 10 cells ~4.32M <= 5M hard cap)."""

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        mlp_hidden: int = 192,
        n_blocks_per_cell: int = 2,
        jepa_hidden: int = 160,
        vocab_size: int = 128,
        max_seq_len: int = 128,
        image_size: int = 32,
        image_channels: int = 3,
        default_loops: int = 6,
        max_loops: int = 64,
        max_cells: int = 10,
        top_k_cells: int = 2,
        fsq_levels: Sequence[int] = (4, 4, 4),
        msg_len: int = 4,
        n_kv_heads: Optional[int] = None,
        prelude_layers: int = 0,
        coda_layers: int = 0,
        engram_buckets: int = 2048,
        engram_dim: int = 32,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_heads if n_kv_heads is None else int(n_kv_heads)
        self.mlp_hidden = mlp_hidden
        self.n_blocks_per_cell = n_blocks_per_cell
        self.prelude_layers = max(0, int(prelude_layers))
        self.coda_layers = max(0, int(coda_layers))
        self.engram_buckets = int(engram_buckets)
        self.engram_dim = int(engram_dim)
        self.jepa_hidden = jepa_hidden
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.image_size = image_size
        self.image_channels = image_channels
        self.default_loops = default_loops
        self.max_loops = max_loops
        self.bptt_loops = 0
        self.max_cells = max_cells
        self.top_k_cells = top_k_cells
        self.head_dim = d_model // n_heads

        self.vision_encoder = TinyVisionEncoder(image_channels, d_model, image_size)
        self.target_vision_encoder = copy.deepcopy(self.vision_encoder)
        for p in self.target_vision_encoder.parameters():
            p.requires_grad = False

        self.token_emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.token_emb.weight, mean=0.0, std=0.02)

        # Engram Conditional Memory (RAM Tier: O(1) hashed 2-gram + 3-gram context-gated lookup)
        self.engram_ram = EngramConditionalMemory(d_model=d_model, num_buckets=self.engram_buckets, engram_dim=self.engram_dim)

        # Thin Sensory Prelude & Motor Coda (Ouro/Huginn 2025): frees LoopedCells for 100% pure iterative reasoning!
        self.prelude = nn.ModuleList(
            [
                LoopedTransformerBlock(d_model=d_model, n_heads=n_heads, mlp_hidden=mlp_hidden, n_kv_heads=self.n_kv_heads)
                for _ in range(self.prelude_layers)
            ]
        )
        self.coda = nn.ModuleList(
            [
                LoopedTransformerBlock(d_model=d_model, n_heads=n_heads, mlp_hidden=mlp_hidden, n_kv_heads=self.n_kv_heads)
                for _ in range(self.coda_layers)
            ]
        )

        self.router = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Linear(64, max_cells),
        )

        # Open-Ended Emergent Cellular Language Bus (starts at 4 primordial symbols -> self-invents up to 256+)
        self.fsq_bus = EmergentLanguageBus(d_model=d_model, code_dim=24, init_vocab=4, max_vocab=256, max_msg_len=10)
        self.vocal_tract = DifferentiableVocalTract(d_model=d_model)
        self.meta_surgeon = MetaSurgeonPolicy(hidden_dim=48)
        self.final_norm = RMSNorm(d_model)

        root_cell = self._make_cell(specialty="broca_language", generation=0, zero_init_gate=False)
        self.cells = nn.ModuleList([root_cell])

    def _make_cell(
        self,
        specialty: str,
        generation: int,
        zero_init_gate: bool = False,
        default_loops: Optional[int] = None,
    ) -> LoopedCell:
        return LoopedCell(
            d_model=self.d_model,
            n_heads=self.n_heads,
            n_kv_heads=self.n_kv_heads,
            mlp_hidden=self.mlp_hidden,
            n_blocks=self.n_blocks_per_cell,
            jepa_hidden=self.jepa_hidden,
            max_loops=self.max_loops,
            default_loops=default_loops if default_loops is not None else self.default_loops,
            bptt_loops=self.bptt_loops,
            specialty=specialty,
            generation=generation,
            zero_init_gate=zero_init_gate,
        )

    def _run_shell_blocks(self, blocks: nn.ModuleList, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        if len(blocks) == 0:
            return x
        cos, sin = _build_rope_cache(x.shape[1], self.head_dim, x.device, x.dtype)
        for blk in blocks:
            x = blk(x, cos=cos, sin=sin, attn_mask=attn_mask, residual_scale=1.0)
        return x

    def set_bptt_loops(self, bptt_loops: int) -> None:
        """Enable/disable Huginn-style Truncated Loop BPTT across all current & future cells."""
        self.bptt_loops = max(0, int(bptt_loops))
        for cell in self.cells:
            cell.bptt_loops = self.bptt_loops

    def set_early_exit(self, tol: float) -> None:
        """Enable dynamic inference early-exit (stops looping once state_delta dH < tol, e.g. 2.0)."""
        val = max(0.0, float(tol))
        for cell in self.cells:
            cell.early_exit_tol = val

    @property
    def num_cells(self) -> int:
        return len(self.cells)

    def parameter_breakdown(self) -> Dict[str, int]:
        vision_p = sum(p.numel() for p in self.vision_encoder.parameters())
        token_p = self.token_emb.weight.numel()
        engram_p = sum(p.numel() for p in self.engram_ram.parameters())
        shell_p = sum(p.numel() for p in self.prelude.parameters()) + sum(p.numel() for p in self.coda.parameters())
        router_p = sum(p.numel() for p in self.router.parameters())
        fsq_p = sum(p.numel() for p in self.fsq_bus.parameters())
        vocal_p = sum(p.numel() for p in self.vocal_tract.parameters())
        surgeon_p = sum(p.numel() for p in self.meta_surgeon.parameters())
        norm_p = sum(p.numel() for p in self.final_norm.parameters())
        cells_p = sum(c.count_parameters() for c in self.cells)
        shared_p = vision_p + token_p + engram_p + shell_p + router_p + fsq_p + vocal_p + surgeon_p + norm_p
        return {
            "vision_encoder": vision_p,
            "symbol_embeddings": token_p,
            "engram_ram": engram_p,
            "prelude_coda": shell_p,
            "sparse_router": router_p,
            "fsq_language_bus": fsq_p,
            "neural_vocal_tract": vocal_p,
            "meta_surgeon": surgeon_p,
            "shared_total": shared_p,
            "per_cell": self.cells[0].count_parameters(),
            "cells_total": cells_p,
            "organism_total": shared_p + cells_p,
            "num_cells": self.num_cells,
            "max_cells_projected_total": shared_p + self.max_cells * self.cells[0].count_parameters(),
        }

    @torch.no_grad()
    def update_jepa_target(self, momentum: float = 0.98) -> None:
        for p_online, p_target in zip(self.vision_encoder.parameters(), self.target_vision_encoder.parameters()):
            p_target.data.mul_(momentum).add_(p_online.data, alpha=1.0 - momentum)

    @torch.no_grad()
    def encode_visual_latent(self, image: torch.Tensor) -> torch.Tensor:
        """Compute pooled visual latent vector (d_model,) for Hippocampus similarity lookup."""
        device = next(self.parameters()).device
        img = image.unsqueeze(0).to(device) if image.dim() == 3 else image.to(device)
        return self.vision_encoder(img).mean(dim=1).squeeze(0)

    def _build_multimodal_mask(self, n_vis: int, n_txt: int, device: torch.device) -> torch.Tensor:
        total = n_vis + n_txt
        mask = torch.zeros((total, total), dtype=torch.bool, device=device)
        mask[:n_vis, :n_vis] = True
        mask[n_vis:, :n_vis] = True
        mask[n_vis:, n_vis:] = torch.tril(torch.ones((n_txt, n_txt), dtype=torch.bool, device=device))
        return mask

    @staticmethod
    def _compute_load_balance_loss(route_weights: torch.Tensor) -> torch.Tensor:
        """Switch-MoE auxiliary load-balancing loss preventing router collapse onto 1 cell."""
        n_cells = route_weights.shape[-1]
        if n_cells <= 1:
            return torch.zeros((), device=route_weights.device, dtype=route_weights.dtype)
        mean_prob = route_weights.mean(dim=0)  # (n_cells,)
        top1_idx = route_weights.argmax(dim=-1)
        frac = F.one_hot(top1_idx, num_classes=n_cells).float().mean(dim=0)
        return n_cells * (mean_prob * frac).sum()

    def forward(
        self,
        images: Optional[torch.Tensor],
        input_ids: torch.Tensor,
        next_images: Optional[torch.Tensor] = None,
        loops: Optional[int] = None,
        forced_cell_idx: Optional[int] = None,
        record_trace: bool = False,
        cached_vis_tokens: Optional[torch.Tensor] = None,
        prompt_lens: Optional[torch.Tensor] = None,
    ) -> OrganismForwardOutput:
        bsz, seq_len = input_ids.shape
        device = input_ids.device

        if cached_vis_tokens is not None:
            vis_tokens = cached_vis_tokens
        else:
            assert images is not None, "Either images or cached_vis_tokens must be provided."
            vis_tokens = self.vision_encoder(images)

        jepa_current = vis_tokens.mean(dim=1)
        n_vis = vis_tokens.shape[1]
        base_txt = self.token_emb(input_ids)
        # Inject O(1) Engram RAM conditional memory residual into text tokens before Looped CPU reasoning
        txt_tokens = base_txt + self.engram_ram(input_ids, base_txt)
        x = torch.cat([vis_tokens, txt_tokens], dim=1)
        attn_mask = self._build_multimodal_mask(n_vis, seq_len, device)
        # Sensory Prelude encodes syntax & cross-modal context once before LoopedCells reason!
        x = self._run_shell_blocks(self.prelude, x, attn_mask)

        # Strictly causal prompt-content summary (averages actual prompt tokens `[n_vis .. summary_idx-1]`
        # instead of the shared `|` delimiter!) so the Sparse Router truly reads domain tags & topic words!
        if prompt_lens is not None:
            p_end_txt = (prompt_lens.to(device).long() - 1).clamp(min=0, max=seq_len - 1)
        else:
            p_end_txt = torch.full((bsz,), seq_len - 1, dtype=torch.long, device=device)
        summary_idx = n_vis + p_end_txt

        total_len = n_vis + seq_len
        pos_grid = torch.arange(total_len, device=device).unsqueeze(0)  # (1, total_len)
        eff_end = torch.where(summary_idx > n_vis, summary_idx - 1, summary_idx).unsqueeze(1)
        p_mask = ((pos_grid >= n_vis) & (pos_grid <= eff_end)).to(x.dtype).unsqueeze(-1)
        prompt_ctx_mean = (x * p_mask).sum(dim=1) / p_mask.sum(dim=1).clamp(min=1.0)

        route_feat = 0.25 * jepa_current + 0.75 * prompt_ctx_mean
        route_logits = self.router(route_feat)[:, : self.num_cells]
        route_weights = F.softmax(route_logits, dim=-1)
        lb_loss = self._compute_load_balance_loss(route_weights)

        emergent_symbols: Optional[torch.Tensor] = None
        bus_tokens: Optional[torch.Tensor] = None
        bus_commit_loss: torch.Tensor = torch.zeros((), device=device, dtype=x.dtype)
        active_indices: List[int] = []
        cell_traces: Dict[int, List[LoopStepTrace]] = {}

        if forced_cell_idx is not None:
            out = self.cells[forced_cell_idx](
                x, num_visual_tokens=n_vis, loops=loops, attn_mask=attn_mask, record_trace=record_trace, summary_token_idx=summary_idx
            )
            bus_tokens, emergent_symbols, bus_commit_loss, _ = self.fsq_bus(out.cell_summary, vision_encoder=self.vision_encoder)
            final_hidden, mid_hidden = out.hidden, out.mid_hidden
            jepa_pred = out.jepa_pred
            halt_kl = out.halt_kl_loss
            eff_loops_val = out.effective_loops
            active_indices = [forced_cell_idx]
            eff_loops = float(eff_loops_val.item()) if isinstance(eff_loops_val, torch.Tensor) else float(eff_loops_val)
            if record_trace:
                cell_traces[forced_cell_idx] = out.loop_trace
        elif self.num_cells == 1:
            out = self.cells[0](
                x, num_visual_tokens=n_vis, loops=loops, attn_mask=attn_mask, record_trace=record_trace, summary_token_idx=summary_idx
            )
            bus_tokens, emergent_symbols, bus_commit_loss, _ = self.fsq_bus(out.cell_summary, vision_encoder=self.vision_encoder)
            final_hidden, mid_hidden = out.hidden, out.mid_hidden
            jepa_pred = out.jepa_pred
            halt_kl = out.halt_kl_loss
            eff_loops_val = out.effective_loops
            active_indices = [0]
            eff_loops = float(eff_loops_val.item()) if isinstance(eff_loops_val, torch.Tensor) else float(eff_loops_val)
            if record_trace:
                cell_traces[0] = out.loop_trace
            with torch.no_grad():
                self.cells[0].usage_ema.mul_(0.95).add_(0.05)
        else:
            # True Per-Sample Group-Dispatched Top-K Routing:
            # Each sample routes to its OWN specialist cells (never collapsing mixed batches onto 1 global pair!).
            k = min(self.top_k_cells, self.num_cells)
            per_sample_top = torch.topk(route_weights, k=k, dim=-1).indices  # (B, k)
            top_lists = per_sample_top.detach().cpu().tolist()
            groups: Dict[Tuple[int, ...], List[int]] = {}
            for b_i, pair in enumerate(top_lists):
                key = tuple(int(c) for c in pair)
                groups.setdefault(key, []).append(b_i)

            # Most frequent pair reported in active_indices for clean telemetry
            dominant_pair = max(groups.keys(), key=lambda g: len(groups[g]))
            active_indices = list(dominant_pair)

            if len(groups) == 1:
                # Fast path: single group -> zero scatter overhead
                primary_idx = dominant_pair[0]
                out_a = self.cells[primary_idx](
                    x, num_visual_tokens=n_vis, loops=loops, attn_mask=attn_mask, record_trace=record_trace, summary_token_idx=summary_idx
                )
                if record_trace:
                    cell_traces[primary_idx] = out_a.loop_trace
                bus_tokens, emergent_symbols, bus_commit_loss, _ = self.fsq_bus(out_a.cell_summary, vision_encoder=self.vision_encoder)

                if k >= 2:
                    secondary_idx = dominant_pair[1]
                    out_b = self.cells[secondary_idx](
                        out_a.hidden,
                        num_visual_tokens=n_vis,
                        loops=loops,
                        attn_mask=attn_mask,
                        bus_tokens=bus_tokens,
                        record_trace=record_trace,
                    )
                    if record_trace:
                        cell_traces[secondary_idx] = out_b.loop_trace
                    w_a = route_weights[:, primary_idx : primary_idx + 1]
                    w_b = route_weights[:, secondary_idx : secondary_idx + 1]
                    w_sum = torch.clamp(w_a + w_b, min=1e-6)
                    w_a_n = (w_a / w_sum).unsqueeze(-1)
                    w_b_n = (w_b / w_sum).unsqueeze(-1)
                    final_hidden = w_a_n * out_a.hidden + w_b_n * out_b.hidden
                    mid_hidden = w_a_n * out_a.mid_hidden + w_b_n * out_b.mid_hidden
                    jepa_pred = (w_a / w_sum) * out_a.jepa_pred + (w_b / w_sum) * out_b.jepa_pred
                    halt_kl = 0.5 * (out_a.halt_kl_loss + out_b.halt_kl_loss)
                    eff_loops = 0.5 * (float(out_a.effective_loops.item()) + float(out_b.effective_loops.item()))
                else:
                    final_hidden, mid_hidden = out_a.hidden, out_a.mid_hidden
                    jepa_pred = out_a.jepa_pred
                    halt_kl = out_a.halt_kl_loss
                    eff_loops = float(out_a.effective_loops.item())
            else:
                # Per-sample multi-group dispatch: genuinely isolates specialists within mixed batches!
                final_parts: List[torch.Tensor] = [torch.empty(0, device=device)] * bsz
                mid_parts: List[torch.Tensor] = [torch.empty(0, device=device)] * bsz
                jepa_parts: List[torch.Tensor] = [torch.empty(0, device=device)] * bsz
                bus_tok_parts: List[torch.Tensor] = [torch.empty(0, device=device)] * bsz
                sym_parts: List[torch.Tensor] = [torch.empty(0, device=device, dtype=torch.long)] * bsz
                halt_acc = torch.zeros((), device=device, dtype=x.dtype)
                commit_acc = torch.zeros((), device=device, dtype=x.dtype)
                eff_acc = 0.0

                for pair, idxs in groups.items():
                    idx_t = torch.tensor(idxs, dtype=torch.long, device=device)
                    frac = len(idxs) / float(bsz)
                    x_g = x.index_select(0, idx_t)
                    sum_g = summary_idx.index_select(0, idx_t)
                    rec_g = record_trace and (0 in idxs)
                    primary_idx = pair[0]
                    out_a = self.cells[primary_idx](
                        x_g, num_visual_tokens=n_vis, loops=loops, attn_mask=attn_mask, record_trace=rec_g, summary_token_idx=sum_g
                    )
                    if rec_g:
                        cell_traces[primary_idx] = out_a.loop_trace
                    bt_g, sym_g, bc_g, _ = self.fsq_bus(out_a.cell_summary, vision_encoder=self.vision_encoder)
                    commit_acc = commit_acc + frac * bc_g

                    if k >= 2:
                        secondary_idx = pair[1]
                        out_b = self.cells[secondary_idx](
                            out_a.hidden,
                            num_visual_tokens=n_vis,
                            loops=loops,
                            attn_mask=attn_mask,
                            bus_tokens=bt_g,
                            record_trace=rec_g,
                        )
                        if rec_g:
                            cell_traces[secondary_idx] = out_b.loop_trace
                        rw_g = route_weights.index_select(0, idx_t)
                        w_a = rw_g[:, primary_idx : primary_idx + 1]
                        w_b = rw_g[:, secondary_idx : secondary_idx + 1]
                        w_sum = torch.clamp(w_a + w_b, min=1e-6)
                        w_a_n = (w_a / w_sum).unsqueeze(-1)
                        w_b_n = (w_b / w_sum).unsqueeze(-1)
                        fh_g = w_a_n * out_a.hidden + w_b_n * out_b.hidden
                        mh_g = w_a_n * out_a.mid_hidden + w_b_n * out_b.mid_hidden
                        jp_g = (w_a / w_sum) * out_a.jepa_pred + (w_b / w_sum) * out_b.jepa_pred
                        halt_acc = halt_acc + frac * 0.5 * (out_a.halt_kl_loss + out_b.halt_kl_loss)
                        eff_acc += frac * 0.5 * (float(out_a.effective_loops.item()) + float(out_b.effective_loops.item()))
                    else:
                        fh_g, mh_g, jp_g = out_a.hidden, out_a.mid_hidden, out_a.jepa_pred
                        halt_acc = halt_acc + frac * out_a.halt_kl_loss
                        eff_acc += frac * float(out_a.effective_loops.item())

                    for local_i, orig_i in enumerate(idxs):
                        final_parts[orig_i] = fh_g[local_i]
                        mid_parts[orig_i] = mh_g[local_i]
                        jepa_parts[orig_i] = jp_g[local_i]
                        bus_tok_parts[orig_i] = bt_g[local_i]
                        sym_parts[orig_i] = sym_g[local_i]

                final_hidden = torch.stack(final_parts, dim=0)
                mid_hidden = torch.stack(mid_parts, dim=0)
                jepa_pred = torch.stack(jepa_parts, dim=0)
                bus_tokens = torch.stack(bus_tok_parts, dim=0)
                emergent_symbols = torch.stack(sym_parts, dim=0)
                bus_commit_loss = commit_acc
                halt_kl = halt_acc
                eff_loops = eff_acc

            mean_probs = route_weights.mean(dim=0)
            with torch.no_grad():
                for idx, c in enumerate(self.cells):
                    c.usage_ema.mul_(0.95).add_(0.05 * float(mean_probs[idx].item()))

        jepa_target: Optional[torch.Tensor] = None
        if next_images is not None:
            with torch.no_grad():
                jepa_target = self.target_vision_encoder(next_images).mean(dim=1)

        # Motor Coda translates converged cellular thought into fluent language logits!
        final_hidden = self._run_shell_blocks(self.coda, final_hidden, attn_mask)
        logits = F.linear(self.final_norm(final_hidden[:, n_vis:, :]), self.token_emb.weight)
        mid_logits = F.linear(self.final_norm(mid_hidden[:, n_vis:, :]), self.token_emb.weight)

        return OrganismForwardOutput(
            logits=logits,
            mid_logits=mid_logits,
            jepa_pred=jepa_pred,
            jepa_target=jepa_target,
            jepa_current=jepa_current,
            router_weights=route_weights,
            load_balance_loss=lb_loss,
            active_cell_indices=active_indices,
            emergent_symbols=emergent_symbols,
            bus_tokens=bus_tokens,
            halt_kl_loss=halt_kl,
            effective_loops=eff_loops,
            bus_commit_loss=bus_commit_loss,
            cell_traces=cell_traces,
        )

    def forward_text_only(
        self,
        input_ids: torch.Tensor,
        loops: Optional[int] = None,
        use_eager_cell: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Ultra-fast pure-text pretraining forward pass (skips Vision & Voice during Stage 1 Language Pretraining).
        Trains the exact same `token_emb`, `engram_ram`, `prelude`, `cells[0]`, `coda`, and `final_norm`!
        """
        _, seq_len = input_ids.shape
        device = input_ids.device
        base_txt = self.token_emb(input_ids)
        x = base_txt + self.engram_ram(input_ids, base_txt)
        causal_mask = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device))

        x = self._run_shell_blocks(self.prelude, x, causal_mask)
        cell0 = getattr(self.cells[0], "_orig_mod", self.cells[0]) if use_eager_cell else self.cells[0]
        out = cell0(x, num_visual_tokens=1, loops=loops, attn_mask=causal_mask, record_trace=False)
        final_h = self._run_shell_blocks(self.coda, out.hidden, causal_mask)
        logits = F.linear(self.final_norm(final_h), self.token_emb.weight)
        mid_logits = F.linear(self.final_norm(out.mid_hidden), self.token_emb.weight)
        return logits, mid_logits, out.halt_kl_loss, out.effective_loops

    def compute_response_log_probs(
        self,
        images: torch.Tensor,
        full_ids: torch.Tensor,
        prompt_lens: torch.Tensor,
        pad_id: int,
        loops: Optional[int] = None,
        return_tokens: bool = False,
    ):
        """Compute mean per-token log-probability and entropy over generated response tokens (for Darwinian GRPO)."""
        inp = full_ids[:, :-1]
        tgt = full_ids[:, 1:]
        out = self.forward(images=images, input_ids=inp, loops=loops, prompt_lens=prompt_lens)
        log_p = F.log_softmax(out.logits.float(), dim=-1)
        tok_lp = log_p.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)  # (B, L-1)

        bsz, seq_m1 = tgt.shape
        pos = torch.arange(seq_m1, device=tgt.device).unsqueeze(0)
        start = (prompt_lens.to(tgt.device).long() - 1).clamp(min=0).unsqueeze(1)
        resp_mask = ((pos >= start) & (tgt != pad_id)).float()  # (B, L-1)

        seq_lp = (tok_lp * resp_mask).sum(dim=1) / resp_mask.sum(dim=1).clamp(min=1.0)
        probs = log_p.exp()
        tok_ent = -(probs * log_p).sum(dim=-1)
        mean_ent = (tok_ent * resp_mask).sum() / resp_mask.sum().clamp(min=1.0)
        if return_tokens:
            return seq_lp, mean_ent, tok_lp, resp_mask
        return seq_lp, mean_ent

    @torch.no_grad()
    def generate_text_continuation(
        self,
        prompt: str,
        tokenizer,
        max_new_tokens: int = 48,
        loops: Optional[int] = None,
        temperature: float = 0.75,
        repetition_penalty: float = 1.2,
    ) -> str:
        """Sample fluent text continuation during Stage 1 Language Pretraining to inspect language quality live."""
        self.eval()
        device = next(self.parameters()).device
        raw_ids = (
            tokenizer.encode_raw(prompt)
            if hasattr(tokenizer, "encode_raw")
            else [t for t in tokenizer.encode(prompt, max_len=self.max_seq_len, add_bos=False, add_eos=False) if t != tokenizer.PAD_ID]
        )
        seq = [tokenizer.BOS_ID] + list(raw_ids)
        prompt_len = len(seq)

        for _ in range(max_new_tokens):
            ctx = seq[-self.max_seq_len :]
            inp = torch.tensor([ctx], dtype=torch.long, device=device)
            # Use eager `_orig_mod` for 28-token eval previews so torch.compile NEVER recompiles 28 times!
            logits, _, _, _ = self.forward_text_only(inp, loops=loops, use_eager_cell=True)
            step_logits = self._apply_repetition_penalty(
                logits[0, -1],
                seq[prompt_len:],
                penalty=repetition_penalty,
                block_tokens={tokenizer.PAD_ID, tokenizer.BOS_ID},
            )
            if temperature > 0.05:
                probs = F.softmax(step_logits / temperature, dim=-1)
                top_probs, top_idx = torch.topk(probs, k=min(24, probs.shape[-1]))
                top_probs = top_probs / top_probs.sum()
                pick = int(top_idx[torch.multinomial(top_probs, 1).item()].item())
            else:
                pick = int(step_logits.argmax(dim=-1).item())
            if pick == tokenizer.EOS_ID:
                break
            seq.append(pick)
        return tokenizer.decode(seq[prompt_len:], skip_special=True)

    def compute_vocal_evolution_loss(
        self,
        texts: List[str],
        tokenizer: SymbolTokenizer,
        real_target_waves: Optional[List[Optional[torch.Tensor]]] = None,
        loops: Optional[int] = None,
        max_vocal_frames: int = 16,
    ) -> torch.Tensor:
        """
        End-to-end differentiable vocal evolution:
          1. Cell 0 (Broca) encodes text sequence -> predicts 8 physical vocal-tract controls.
          2. DifferentiableVocalTract renders real 16kHz audio waveform.
          3. Organism's Ear computes Multi-Resolution STFT loss against target waveform
             (real human WAV if provided, else canonical articulatory acoustic target) + articulatory guidance.
        """
        device = next(self.parameters()).device
        ids_list = [tokenizer.encode(t[:max_vocal_frames], max_len=max_vocal_frames, add_bos=False, add_eos=False) for t in texts]
        inp = torch.tensor(ids_list, dtype=torch.long, device=device)
        seq_len = inp.shape[1]
        txt_emb = self.token_emb(inp)
        causal_mask = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device))

        out = self.cells[0](
            txt_emb,
            num_visual_tokens=1,
            loops=min(3, loops if loops is not None else self.default_loops),
            attn_mask=causal_mask,
        )
        pred_ctrl = self.vocal_tract.predict_controls(self.final_norm(out.hidden))  # (B, T, 8)
        pred_wave = self.vocal_tract.synthesize_waveform(pred_ctrl)  # (B, S)

        tgt_ctrls = torch.stack(
            [text_to_target_controls(t[:max_vocal_frames], seq_len=seq_len, device=device) for t in texts],
            dim=0,
        )
        ctrl_loss = F.smooth_l1_loss(pred_ctrl, tgt_ctrls)

        # Build target acoustic waveforms (prefer real human WAV recordings when available!)
        synth_tgt_wave = self.vocal_tract.synthesize_waveform(tgt_ctrls).detach()
        if real_target_waves is not None:
            s_len = pred_wave.shape[1]
            tgt_waves_list = []
            for i, rw in enumerate(real_target_waves):
                if rw is not None and rw.numel() >= 512:
                    w = rw.to(device)
                    if w.numel() < s_len:
                        w = F.pad(w, (0, s_len - w.numel()))
                    else:
                        w = w[:s_len]
                    tgt_waves_list.append(w)
                else:
                    tgt_waves_list.append(synth_tgt_wave[i])
            target_wave = torch.stack(tgt_waves_list, dim=0)
        else:
            target_wave = synth_tgt_wave

        stft_loss = self.vocal_tract.acoustic_stft_loss(pred_wave, target_wave)
        return ctrl_loss + 0.35 * stft_loss

    @torch.no_grad()
    def synthesize_own_voice(
        self,
        text: str,
        tokenizer: SymbolTokenizer,
        emotion_pitch_shift: float = 0.0,
        emotion_energy_scale: float = 1.0,
        max_frames: int = 28,
        loops: Optional[int] = None,
    ) -> torch.Tensor:
        """Synthesize a 16kHz audio waveform purely from the organism's own neural vocal tract (0 external TTS)."""
        self.eval()
        device = next(self.parameters()).device
        clean = text.strip()[:max_frames] or "a"
        ids = tokenizer.encode(clean, max_len=max(4, len(clean)), add_bos=False, add_eos=False)
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        seq_len = inp.shape[1]
        causal_mask = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device))

        out = self.cells[0](
            self.token_emb(inp),
            num_visual_tokens=1,
            loops=min(3, loops if loops is not None else self.default_loops),
            attn_mask=causal_mask,
        )
        ctrl = self.vocal_tract.predict_controls(
            self.final_norm(out.hidden),
            emotion_pitch_shift=emotion_pitch_shift,
            emotion_energy_scale=emotion_energy_scale,
        )
        return self.vocal_tract.synthesize_waveform(ctrl).squeeze(0)

    def forward_broca_translate(
        self,
        bus_tokens: torch.Tensor,
        trans_input_ids: torch.Tensor,
        loops: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Neural Broca Translator (0 extra parameters!):
        Cell 0 (Broca Language Cell) attends via its Gated Cross-Attention directly onto
        the 4 discrete FSQ bus_tokens emitted by any specialist cell, translating them into English.
        """
        _, seq_len = trans_input_ids.shape
        device = trans_input_ids.device
        txt_tokens = self.token_emb(trans_input_ids)
        causal_mask = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device))

        # Cell 0 cross-attends directly to the incoming FSQ discrete tokens
        out = self.cells[0](
            txt_tokens,
            num_visual_tokens=1,
            loops=loops if loops is not None else min(4, self.default_loops),
            attn_mask=causal_mask,
            bus_tokens=bus_tokens,
            record_trace=False,
            use_step_res_scale=True,
        )
        return F.linear(self.final_norm(out.hidden), self.token_emb.weight)

    @staticmethod
    def _apply_repetition_penalty(
        logits_1d: torch.Tensor,
        recent_tokens: List[int],
        penalty: float = 1.12,
        block_tokens: Optional[set[int]] = None,
    ) -> torch.Tensor:
        """Apply frequency + repetition penalty and ban >2 consecutive identical tokens."""
        adjusted = logits_1d.clone()
        if block_tokens:
            for bt in block_tokens:
                if 0 <= bt < adjusted.shape[0]:
                    adjusted[bt] = float("-inf")
        if not recent_tokens:
            return adjusted

        window = recent_tokens[-16:]
        counts: Dict[int, int] = {}
        for tok in window:
            counts[tok] = counts.get(tok, 0) + 1
        for tok, cnt in counts.items():
            if 0 <= tok < adjusted.shape[0]:
                if adjusted[tok] > 0:
                    adjusted[tok] = adjusted[tok] / (penalty ** min(cnt, 4))
                else:
                    adjusted[tok] = adjusted[tok] * (penalty ** min(cnt, 4))
                adjusted[tok] = adjusted[tok] - 0.15 * cnt

        # Hard ban emitting the same token 3+ times in a row (kills '|||||' and '<THINK><THINK>' loops)
        if len(recent_tokens) >= 2 and recent_tokens[-1] == recent_tokens[-2]:
            tok = recent_tokens[-1]
            if 0 <= tok < adjusted.shape[0]:
                adjusted[tok] = float("-inf")
        return adjusted

    @torch.no_grad()
    def translate_fsq_with_broca(
        self,
        bus_tokens: Optional[torch.Tensor],
        tokenizer: SymbolTokenizer,
        max_new_tokens: int = 44,
        loops: Optional[int] = None,
        repetition_penalty: float = 1.25,
    ) -> str:
        """Generate a free-form English explanation directly from discrete FSQ bus_tokens using Cell 0."""
        if bus_tokens is None:
            return "(no FSQ bus tokens)"
        self.eval()
        device = next(self.parameters()).device
        bt = bus_tokens[:1].to(device)

        prompt_ids = tokenizer.encode("<TRANS>", max_len=self.max_seq_len, add_bos=True, add_eos=False)
        seq = [tok for tok in prompt_ids if tok != tokenizer.PAD_ID]
        prompt_len = len(seq)

        # Broca is trained at <= 3 loops; running it at 50 loops wastes 16x compute and degrades gloss quality!
        broca_loops = min(3, loops if loops is not None else self.default_loops)
        for step_i in range(max_new_tokens):
            if len(seq) >= self.max_seq_len:
                break
            inp = torch.tensor([seq], dtype=torch.long, device=device)
            logits = self.forward_broca_translate(bt, inp, loops=broca_loops)
            block = {tokenizer.PAD_ID, tokenizer.BOS_ID}
            if step_i < 4:
                block.add(tokenizer.EOS_ID)
            step_logits = self._apply_repetition_penalty(
                logits[0, -1], seq[prompt_len:], penalty=repetition_penalty, block_tokens=block
            )
            next_tok = int(step_logits.argmax(dim=-1).item())
            if next_tok == tokenizer.EOS_ID:
                break
            seq.append(next_tok)

        return tokenizer.decode(seq[prompt_len:], skip_special=True)

    @staticmethod
    def _sample_adaptive_token(logits_1d: torch.Tensor, phase: str = "ans") -> Tuple[int, float]:
        """
        Self-Regulated Adaptive Decoding (Confidence x Entropy Temperature + Min-P, 0 hardcoded temp!):
          - Computes model's own certainty `p_max` and Shannon entropy `H` at each token.
          - Effective temperature: T_eff = clamp(p_max * sqrt(H), 0.05, 0.80)
              * Young/unsure model (low p_max, flat tail) -> T_eff automatically drops low (no gibberish drift!)
              * Exact math/code/fact (p_max -> 1, low H) -> Min-P keeps only the exact winner (deterministic!)
              * Mature model with 2-4 natural human phrasings -> T_eff breathes smoothly among valid choices only!
        """
        raw_probs = F.softmax(logits_1d, dim=-1)
        p_max = float(raw_probs.max().item())
        safe_log = torch.where(raw_probs > 1e-9, raw_probs.clamp_min(1e-9).log(), torch.zeros_like(raw_probs))
        entropy = float(-(raw_probs * safe_log).sum().item())

        t_eff = max(0.05, min(0.80, p_max * math.sqrt(max(entropy, 0.0))))
        if phase == "think":
            t_eff = max(0.05, t_eff * 0.50)

        scaled_probs = F.softmax(logits_1d / t_eff, dim=-1)
        # Adaptive Min-P: tighter noise cutoff when uncertain, relaxed slightly when confident
        min_p_ratio = 0.12 + 0.18 * (1.0 - p_max)
        threshold = min_p_ratio * scaled_probs.max()
        filtered = scaled_probs.masked_fill(scaled_probs < threshold, 0.0)
        denom = filtered.sum()
        if float(denom.item()) <= 1e-8:
            return int(logits_1d.argmax(dim=-1).item()), t_eff
        choice = int(torch.multinomial(filtered / denom, num_samples=1).item())
        return choice, t_eff

    @staticmethod
    def _sample_next_token(logits_1d: torch.Tensor, temperature: Optional[float] = 0.0, top_p: float = 0.90) -> int:
        """Greedy argmax when temperature == 0, Adaptive Entropy+Min-P when None/<0, or Top-p when > 0."""
        if temperature is None or temperature < 0.0:
            tok, _ = EvoOrganism._sample_adaptive_token(logits_1d)
            return tok
        if temperature <= 1e-4:
            return int(logits_1d.argmax(dim=-1).item())
        scaled = logits_1d / temperature
        probs = F.softmax(scaled, dim=-1)
        if 0.0 < top_p < 1.0:
            sorted_probs, sorted_idx = torch.sort(probs, descending=True)
            cum_probs = torch.cumsum(sorted_probs, dim=-1)
            remove_mask = cum_probs > top_p
            remove_mask[..., 1:] = remove_mask[..., :-1].clone()
            remove_mask[..., 0] = False
            sorted_probs = sorted_probs.masked_fill(remove_mask, 0.0)
            denom = sorted_probs.sum().clamp(min=1e-8)
            choice = int(torch.multinomial(sorted_probs / denom, num_samples=1).item())
            return int(sorted_idx[choice].item())
        return int(torch.multinomial(probs, num_samples=1).item())

    @torch.no_grad()
    def generate_with_reasoning(
        self,
        image: torch.Tensor,
        prompt: str,
        tokenizer: SymbolTokenizer,
        max_new_tokens: int = 96,
        loops: Optional[int] = None,
        forced_cell_idx: Optional[int] = None,
        repetition_penalty: float = 1.12,
        temperature: Optional[float] = 0.0,
        top_p: float = 0.90,
        stream_callback: Optional[Callable[[str, object], None]] = None,
        include_broca: bool = True,
    ) -> Dict[str, object]:
        """Fast autoregressive generation with cached visual tokens, Top-p sampling & live streaming callbacks."""
        self.eval()
        device = next(self.parameters()).device
        img = image.unsqueeze(0).to(device) if image.dim() == 3 else image.to(device)

        cached_vis = self.vision_encoder(img)
        jepa_vec = cached_vis.mean(dim=1).squeeze(0).detach().cpu()

        prompt_ids = tokenizer.encode(prompt, max_len=self.max_seq_len, add_bos=True, add_eos=False)
        seq = [tok for tok in prompt_ids if tok != tokenizer.PAD_ID]
        prompt_len = len(seq)
        if not seq:
            seq = [tokenizer.BOS_ID]
            prompt_len = 1

        last_symbols: Optional[List[int]] = None
        last_bus_tokens: Optional[torch.Tensor] = None
        first_jepa_pred: Optional[torch.Tensor] = None
        active_cells: List[int] = [0]
        first_step_traces: Dict[int, List[LoopStepTrace]] = {}

        think_id = tokenizer.special_tags["<THINK>"]
        end_think_id = tokenizer.special_tags["</THINK>"]
        ans_id = tokenizer.special_tags["<ANS>"]
        end_ans_id = tokenizer.end_ans_id

        # Prompt-only structural tags must NEVER be emitted inside generated <THINK> or <ANS>
        base_block = {tokenizer.PAD_ID, tokenizer.BOS_ID, tokenizer.SEP_ID}
        for tag_name in (
            "<MEM>", "</MEM>", "<ERR>", "</ERR>", "<LANG>", "<MATH>", "<PHYS>",
            "<BIO>", "<CS>", "<PROOF>", "<EQ>", "<CODE>", "<LEAN>", "<TRANS>",
        ):
            tid = tokenizer.special_tags.get(tag_name)
            if tid is not None:
                base_block.add(tid)

        phase = "pre"  # pre -> think -> between -> ans
        think_tokens = 0
        ans_tokens = 0
        adaptive_temps: List[float] = []
        # Reserve enough sequence room so <THINK> can never eat the whole context and leave <ANS> empty!
        avail_budget = max(8, min(max_new_tokens, self.max_seq_len - prompt_len))
        max_think_tokens = min(36, max(12, avail_budget // 2 - 4))
        prev_think_str = ""
        prev_ans_str = ""

        def _flush_stream() -> None:
            nonlocal prev_think_str, prev_ans_str
            if stream_callback is None:
                return
            cur_raw = tokenizer.decode(seq[prompt_len:], skip_special=False)
            cur_t, cur_a = tokenizer.split_reasoning_and_answer(cur_raw)
            if phase == "think" and len(cur_t) > len(prev_think_str):
                stream_callback("think", cur_t[len(prev_think_str) :])
                prev_think_str = cur_t
            elif phase == "ans" and len(cur_a) > len(prev_ans_str):
                stream_callback("answer", cur_a[len(prev_ans_str) :])
                prev_ans_str = cur_a

        for step_i in range(max_new_tokens):
            if len(seq) >= self.max_seq_len:
                break

            # If <THINK> hits its budget without closing, cleanly transition </THINK><ANS>
            if phase == "think" and think_tokens >= max_think_tokens and len(seq) + 2 < self.max_seq_len:
                _flush_stream()
                seq.append(end_think_id)
                if stream_callback is not None:
                    stream_callback("phase", "end_think")
                seq.append(ans_id)
                phase = "ans"
                if stream_callback is not None:
                    stream_callback("phase", "answer")
                continue

            # If we just closed </THINK>, immediately open <ANS> (deterministic structural transition)
            if phase == "between":
                seq.append(ans_id)
                phase = "ans"
                if stream_callback is not None:
                    stream_callback("phase", "answer")
                continue

            inp = torch.tensor([seq], dtype=torch.long, device=device)
            out = self.forward(
                images=None,
                input_ids=inp,
                next_images=None,
                loops=loops,
                forced_cell_idx=forced_cell_idx,
                record_trace=(step_i == 0),
                cached_vis_tokens=cached_vis,
                prompt_lens=torch.tensor([prompt_len], dtype=torch.long, device=device),
            )
            active_cells = out.active_cell_indices
            if out.emergent_symbols is not None:
                raw_syms = out.emergent_symbols[0].detach().cpu().tolist()
                last_symbols = [int(s) for s in raw_syms if int(s) >= 0]
                last_bus_tokens = out.bus_tokens
            if step_i == 0:
                first_step_traces = out.cell_traces
                first_jepa_pred = out.jepa_pred[0].detach().cpu()
                if stream_callback is not None:
                    ut = self.fsq_bus.render_utterance(last_symbols or []) if hasattr(self.fsq_bus, "render_utterance") else {}
                    stream_callback(
                        "meta",
                        {
                            "loop_traces": first_step_traces,
                            "active_cells": active_cells,
                            "fsq_symbols": last_symbols or [],
                            "emergent": ut,
                        },
                    )

            # Strict Tag State Machine: prevents malformed `</THINK><ANS>` leaks inside answers!
            block = set(base_block)
            if phase == "pre":
                block.update({end_think_id, end_ans_id})
                if step_i == 0:
                    block.add(tokenizer.EOS_ID)
            elif phase == "think":
                block.update({think_id, ans_id, end_ans_id, tokenizer.EOS_ID})
                if think_tokens < 2:
                    block.add(end_think_id)
            elif phase == "ans":
                block.update({think_id, end_think_id, ans_id})
                if ans_tokens < 2:
                    block.update({end_ans_id, tokenizer.EOS_ID})

            step_logits = self._apply_repetition_penalty(
                out.logits[0, -1], seq[prompt_len:], penalty=repetition_penalty, block_tokens=block
            )
            if temperature is None or temperature < 0.0:
                next_tok, eff_t = self._sample_adaptive_token(step_logits, phase=phase)
                adaptive_temps.append(eff_t)
            else:
                # Keep <THINK> crisp (low temp) and let <ANS> breathe slightly warmer when fixed sampling is set
                step_temp = (temperature * 0.40) if (phase == "think" and temperature > 0.0) else temperature
                next_tok = self._sample_next_token(step_logits, temperature=step_temp, top_p=top_p)
            if next_tok == tokenizer.EOS_ID:
                break
            seq.append(next_tok)

            # Always update phase state machine (even when stream_callback is None!)
            if next_tok == think_id:
                phase = "think"
                if stream_callback is not None:
                    stream_callback("phase", "think")
            elif next_tok == end_think_id:
                _flush_stream()
                phase = "between"
                if stream_callback is not None:
                    stream_callback("phase", "end_think")
            elif next_tok == ans_id:
                phase = "ans"
                if stream_callback is not None:
                    stream_callback("phase", "answer")
            elif next_tok == end_ans_id:
                _flush_stream()
                if stream_callback is not None:
                    stream_callback("phase", "end_answer")
                break
            else:
                if phase == "think":
                    think_tokens += 1
                elif phase == "ans":
                    ans_tokens += 1
                _flush_stream()

        _flush_stream()

        gen_ids = seq[prompt_len:]
        raw_tagged = tokenizer.decode(gen_ids, skip_special=False)
        thinking, answer = tokenizer.split_reasoning_and_answer(raw_tagged)
        broca_en = (
            self.translate_fsq_with_broca(last_bus_tokens, tokenizer, max_new_tokens=36, loops=loops, repetition_penalty=repetition_penalty)
            if include_broca
            else ""
        )
        emergent_info = (
            self.fsq_bus.render_utterance(last_symbols or [])
            if hasattr(self.fsq_bus, "render_utterance")
            else {"ids": last_symbols or [], "script": str(last_symbols), "phonetic": "", "active_vocab": 64}
        )

        return {
            "raw": raw_tagged,
            "gen_ids": gen_ids,
            "thinking": thinking,
            "answer": answer,
            "fsq_symbols": last_symbols or [],
            "emergent_script": emergent_info.get("script", ""),
            "emergent_phonetic": emergent_info.get("phonetic", ""),
            "emergent_vocab": emergent_info.get("active_vocab", 4),
            "broca_translation": broca_en,
            "active_cells": active_cells,
            "loop_traces": first_step_traces,
            "jepa_vec": jepa_vec,
            "jepa_pred": first_jepa_pred,
            "avg_adaptive_temp": (sum(adaptive_temps) / len(adaptive_temps)) if adaptive_temps else None,
        }

    @torch.no_grad()
    def generate_batch_rollouts(
        self,
        image: torch.Tensor,
        prompt: str,
        tokenizer: SymbolTokenizer,
        num_rollouts: int = 4,
        max_new_tokens: int = 80,
        loops: Optional[int] = None,
        repetition_penalty: float = 1.10,
        temps: Optional[Sequence[float]] = None,
    ) -> List[Dict[str, object]]:
        """
        VRAM-Safe Batched Parallel Rollouts (4-16x faster on GPU, < 4 GB VRAM on H200!):
          - Generates `num_rollouts` competing thought+answer candidates in ONE parallel tensor batch `(G, L)`.
          - Powers BOTH Darwinian Batched GRPO and Best-of-N Test-Time Compute with 0 extra parameters!
        """
        self.eval()
        g = max(1, min(int(num_rollouts), 16))  # Hard micro-batch cap <= 16 keeps VRAM well under 4 GB!
        device = next(self.parameters()).device
        img = image.unsqueeze(0).to(device) if image.dim() == 3 else image.to(device)

        cached_vis_1 = self.vision_encoder(img)  # (1, n_vis, d)
        jepa_vec = cached_vis_1.mean(dim=1).squeeze(0).detach().cpu()
        cached_vis = cached_vis_1.expand(g, -1, -1).contiguous()

        prompt_ids = tokenizer.encode(prompt, max_len=max(16, self.max_seq_len - 16), add_bos=True, add_eos=False)
        base_prompt = [tok for tok in prompt_ids if tok != tokenizer.PAD_ID] or [tokenizer.BOS_ID]
        prompt_len = len(base_prompt)

        think_id = tokenizer.special_tags["<THINK>"]
        end_think_id = tokenizer.special_tags["</THINK>"]
        ans_id = tokenizer.special_tags["<ANS>"]
        end_ans_id = tokenizer.end_ans_id

        base_block = {tokenizer.PAD_ID, tokenizer.BOS_ID, tokenizer.SEP_ID}
        for tag_name in (
            "<MEM>", "</MEM>", "<ERR>", "</ERR>", "<LANG>", "<MATH>", "<PHYS>",
            "<BIO>", "<CS>", "<PROOF>", "<EQ>", "<CODE>", "<LEAN>", "<TRANS>",
        ):
            tid = tokenizer.special_tags.get(tag_name)
            if tid is not None:
                base_block.add(tid)

        # Diverse temperatures across parallel group: rollout 0 crisp, siblings explore smoothly
        if temps is not None and len(temps) >= g:
            roll_temps = [float(temps[i]) for i in range(g)]
        else:
            roll_temps = [0.0 if i == 0 else min(0.85, 0.35 + 0.12 * i) for i in range(g)]

        seqs: List[List[int]] = [list(base_prompt) for _ in range(g)]
        finished = [False] * g
        phases = ["pre"] * g
        think_cnt = [0] * g
        ans_cnt = [0] * g
        avail_budget = max(8, min(max_new_tokens, self.max_seq_len - prompt_len))
        max_think_tokens = min(40, max(12, avail_budget // 2 - 4))
        plens_t = torch.full((g,), prompt_len, dtype=torch.long, device=device)

        last_symbols: List[List[int]] = [[] for _ in range(g)]
        active_cells: List[int] = [0]

        for step_i in range(max_new_tokens):
            if all(finished) or (prompt_len + step_i) >= self.max_seq_len:
                break
            inp = torch.tensor(seqs, dtype=torch.long, device=device)
            out = self.forward(
                images=None,
                input_ids=inp,
                next_images=None,
                loops=loops,
                record_trace=False,
                cached_vis_tokens=cached_vis,
                prompt_lens=plens_t,
            )
            active_cells = out.active_cell_indices
            if step_i == 0 and out.emergent_symbols is not None:
                sym_mat = out.emergent_symbols.detach().cpu().tolist()
                last_symbols = [[int(s) for s in row if int(s) >= 0] for row in sym_mat]

            step_logits_b = out.logits[:, -1, :]  # (G, V)
            for b_i in range(g):
                if finished[b_i]:
                    seqs[b_i].append(tokenizer.PAD_ID)
                    continue
                if phases[b_i] == "between":
                    seqs[b_i].append(ans_id)
                    phases[b_i] = "ans"
                    continue
                if phases[b_i] == "think" and think_cnt[b_i] >= max_think_tokens:
                    seqs[b_i].append(end_think_id)
                    phases[b_i] = "between"
                    continue

                blk = set(base_block)
                if phases[b_i] == "pre":
                    blk.update({end_think_id, end_ans_id})
                    if step_i == 0:
                        blk.add(tokenizer.EOS_ID)
                elif phases[b_i] == "think":
                    blk.update({think_id, ans_id, end_ans_id, tokenizer.EOS_ID})
                    if think_cnt[b_i] < 2:
                        blk.add(end_think_id)
                elif phases[b_i] == "ans":
                    blk.update({think_id, end_think_id, ans_id})
                    if ans_cnt[b_i] < 1:
                        blk.update({end_ans_id, tokenizer.EOS_ID})

                adj = self._apply_repetition_penalty(
                    step_logits_b[b_i], seqs[b_i][prompt_len:], penalty=repetition_penalty, block_tokens=blk
                )
                t_val = roll_temps[b_i]
                if t_val <= 1e-4:
                    nt = int(adj.argmax(dim=-1).item())
                else:
                    eff_t = t_val * 0.55 if phases[b_i] == "think" else t_val
                    nt = self._sample_next_token(adj, temperature=eff_t, top_p=0.90)

                if nt == tokenizer.EOS_ID:
                    finished[b_i] = True
                    seqs[b_i].append(tokenizer.EOS_ID)
                    continue

                seqs[b_i].append(nt)
                if nt == think_id:
                    phases[b_i] = "think"
                elif nt == end_think_id:
                    phases[b_i] = "between"
                elif nt == ans_id:
                    phases[b_i] = "ans"
                elif nt == end_ans_id:
                    finished[b_i] = True
                else:
                    if phases[b_i] == "think":
                        think_cnt[b_i] += 1
                    elif phases[b_i] == "ans":
                        ans_cnt[b_i] += 1

        results: List[Dict[str, object]] = []
        for b_i in range(g):
            raw_gen: List[int] = []
            for tok in seqs[b_i][prompt_len:]:
                if tok in (tokenizer.PAD_ID, tokenizer.EOS_ID):
                    break
                raw_gen.append(tok)
                if tok == end_ans_id:
                    break
            raw_tagged = tokenizer.decode(raw_gen, skip_special=False)
            thinking, answer = tokenizer.split_reasoning_and_answer(raw_tagged)
            results.append(
                {
                    "raw": raw_tagged,
                    "gen_ids": raw_gen,
                    "thinking": thinking,
                    "answer": answer,
                    "fsq_symbols": last_symbols[b_i],
                    "active_cells": active_cells,
                    "jepa_vec": jepa_vec,
                }
            )
        return results

    @torch.no_grad()
    def generate_with_reflection(
        self,
        image: torch.Tensor,
        base_prompt: str,
        tokenizer: SymbolTokenizer,
        verify_fn: Callable[[str], Tuple[bool, str]],
        memory_hint: str = "",
        max_new_tokens: int = 64,
        loops: Optional[int] = None,
        include_broca: bool = True,
    ) -> Dict[str, object]:
        """
        2-Pass Self-Reflection:
          Pass 1: Solve (optionally enriched with <MEM> from neighboring cells in Hippocampus).
          If Pass 1 fails sandbox verification:
          Pass 2: Inject <ERR>prev_ans|sandbox_feedback</ERR> and route to a neighbor cell (or deeper loop)
                  to self-correct!
        """
        pass1_prompt = f"<MEM>{memory_hint}</MEM>{base_prompt}" if memory_hint else base_prompt
        gen1 = self.generate_with_reasoning(
            image, pass1_prompt, tokenizer, max_new_tokens=max_new_tokens, loops=loops, include_broca=include_broca
        )
        ok1, note1 = verify_fn(str(gen1["answer"]))
        if ok1:
            return {
                "final": gen1,
                "pass1": gen1,
                "reflected": False,
                "passed": True,
                "note": note1,
                "memory_hint": memory_hint,
            }

        # Pass 2: Feed Pass 1's attempt + sandbox error back into a neighbor cell (or +2 deeper loops)
        prev_ans = str(gen1["answer"])[:18]
        short_err = note1[:24]
        reflect_prompt = f"<ERR>{prev_ans}|{short_err}</ERR>{base_prompt}"
        deeper_loops = min(self.max_loops, (loops if loops is not None else self.default_loops) + 2)

        # Invite a neighboring cell if multicellular, else self-reflect with deeper loops
        neighbor_idx: Optional[int] = None
        if self.num_cells >= 2:
            used = set(gen1["active_cells"])  # type: ignore[arg-type]
            others = [i for i in range(self.num_cells) if i not in used]
            neighbor_idx = others[0] if others else (gen1["active_cells"][-1])  # type: ignore[index]

        gen2 = self.generate_with_reasoning(
            image,
            reflect_prompt,
            tokenizer,
            max_new_tokens=max_new_tokens,
            loops=deeper_loops,
            forced_cell_idx=neighbor_idx,
            include_broca=include_broca,
        )
        ok2, note2 = verify_fn(str(gen2["answer"]))
        return {
            "final": gen2 if ok2 else gen1,
            "pass1": gen1,
            "pass2": gen2,
            "reflected": True,
            "passed": ok2,
            "note": note2 if ok2 else f"pass1:{note1} | pass2:{note2}",
            "memory_hint": memory_hint,
        }
