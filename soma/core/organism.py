"""EvoOrganism v2.0 — True Living Multicellular Organism (<= 5,000,000 hard cap, ZERO BPE!):

Unified Artificial-Life Architecture:
  1. Tokenizer-Free Raw UTF-8 Byte Sensory Cortex + H-Net Dynamic Byte-Chunking (~4x dynamic compression, 0 <UNK>!)
  2. 3-Tier Infinite-Context Memory:
       - Tier 1: Local Chunk FlashAttention (exact syntax, arithmetic & code precision)
       - Tier 2: Exact Chunkwise Gated DeltaNet O(1) RAM (multi-timescale mutated `decay_gene` per cell!)
       - Tier 3: Unbounded Episodic Spore Bank (0 trainable params, Top-K recall across infinite lifetime!)
  3. Colony Global Workspace (Multicellular Parallel Debate):
       - Round 1 (0..L/2): Parallel independent thought (`x + cell_persona`) + Niche Diversity Loss
       - Mid-Point: Bidirectional Compositional PQ Visual Self-Reading Bus (32^4 = 1,048,576+ glyphs!)
       - Round 2 (L/2..L): Cross-attended debate + Per-Token Confidence Quorum Fusion
  4. Unified Intrinsic Motivation Trinity:
       - Gaussian Surprisal + EMA k-step Learning Progress (arXiv:1703.01732, 0 extra trainable params!)
       - Variational Empowerment (Social, Memory, Evolutionary & Tool causal control!)
  5. Higher-Order Cognition:
       - mHC 2-stream residual inside every LoopedCell + MTP 2-step lookahead
       - COCONUT Silent Continuous Latent Thought steps (`0` extra params!)
       - Self-Verifier Head (`P(correct)` intuition for Test-Time Compute voting!)
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .byte_codec import BYTE_VOCAB_SIZE
from .cell import LoopedCell, LoopedTransformerBlock, LoopStepTrace, RMSNorm, _build_rope_cache
from .emergent_bus import EmergentLanguageBus
from .empowerment import VariationalEmpowermentOrgan
from .engram import EngramConditionalMemory
from .genome import EpigeneticPlasmidBank
from .hnet_sensory import HNetByteRouter
from .nca_tissue import NCALanguageTissue
from .surgeon import MetaSurgeonPolicy
from .tokenizer import SymbolTokenizer
from soma.memory.spores import EpisodicSporeBank
from soma.modalities.vision import TinyVisionEncoder
from soma.modalities.vocal_tract import DifferentiableVocalTract, text_to_target_controls


@dataclass
class TextPretrainOutput:
    logits: torch.Tensor
    mid_logits: torch.Tensor
    mtp_logits: torch.Tensor                  # 2-step Multi-Token Prediction lookahead (x_{t+2})
    halt_kl_loss: torch.Tensor
    effective_loops: torch.Tensor
    hnet_ratio_loss: torch.Tensor
    compression_ratio: torch.Tensor
    mem_emp_loss: torch.Tensor
    mem_emp_mi: torch.Tensor
    overflow_pct: Optional[torch.Tensor] = None
    mem_states: Optional[Dict[str, Any]] = None
    eq_residual_loss: Optional[torch.Tensor] = None
    fixed_point_residual: float = 0.0
    tissue_div_loss: Optional[torch.Tensor] = None


@dataclass
class OrganismForwardOutput:
    logits: torch.Tensor
    mid_logits: torch.Tensor
    jepa_pred: torch.Tensor
    jepa_target: Optional[torch.Tensor]
    jepa_current: torch.Tensor
    router_weights: torch.Tensor
    load_balance_loss: torch.Tensor
    active_cell_indices: List[int]
    emergent_symbols: Optional[torch.Tensor]
    bus_tokens: Optional[torch.Tensor]
    halt_kl_loss: torch.Tensor
    effective_loops: float
    bus_commit_loss: Optional[torch.Tensor] = None
    bus_tokens_b: Optional[torch.Tensor] = None
    cell_traces: Dict[int, List[LoopStepTrace]] = field(default_factory=dict)
    # SOMA v2.0 telemetry & auxiliary losses
    mtp_logits: Optional[torch.Tensor] = None
    hnet_ratio_loss: Optional[torch.Tensor] = None
    compression_ratio: float = 1.0
    overflow_pct: float = 0.0
    niche_div_loss: Optional[torch.Tensor] = None
    social_emp_loss: Optional[torch.Tensor] = None
    social_emp_mi: float = 0.0
    mem_emp_loss: Optional[torch.Tensor] = None
    mem_emp_mi: float = 0.0
    gaussian_surprisal: Optional[torch.Tensor] = None     # (B,) exact arXiv:1703.01732 NLL
    learning_progress: Optional[torch.Tensor] = None      # (B,) exact arXiv:1703.01732 k-step LP
    verifier_logit: Optional[torch.Tensor] = None         # (B,) Self-Verifier intuition logit
    colony_primary_share: float = 1.0                     # Token-level quorum share of primary cell
    spore_candidate: Optional[Tuple[torch.Tensor, torch.Tensor]] = None  # (key [B,D], summary_toks [B,2,D])
    mem_states: Optional[Dict[str, Any]] = None
    # SOMA v3.3 Equilibrium Reasoner (2605.21488) + NCA Neural Tissue (2609.36126)
    eq_residual_loss: Optional[torch.Tensor] = None
    fixed_point_residual: float = 0.0
    tissue_div_loss: Optional[torch.Tensor] = None
    tissue_streams_out: Optional[torch.Tensor] = None
    tissue_alive_weights: Optional[torch.Tensor] = None
    has_vision_mask: Optional[torch.Tensor] = None        # (B,) bool Thalamic sensory-gating mask (True = eyes open)
    # SOMA v3.3.3 Bio-Linguistic Emergent Communication telemetry
    ref_loss: Optional[torch.Tensor] = None               # Lewis Referential Signaling Game InfoNCE loss
    ref_acc: float = 0.0                                  # Lewis Referential Communication Accuracy [0..1]
    concept_target: Optional[torch.Tensor] = None         # (B, D) Prompt concept target for TopSim
    speaker_cell_idx: int = 0
    responder_cell_idx: int = 0


class EvoOrganism(nn.Module):
    """SOMA v2.0 Self-Organizing Multicellular Living Organism (1 cell ~1.72M -> 5 cells ~4.70M <= 5M hard cap!)."""

    def __init__(
        self,
        d_model: int = 192,
        n_heads: int = 6,
        mlp_hidden: int = 256,
        n_blocks_per_cell: int = 2,
        jepa_hidden: int = 144,
        vocab_size: int = BYTE_VOCAB_SIZE,
        max_seq_len: int = 512,
        image_size: int = 32,
        image_channels: int = 3,
        default_loops: int = 16,
        max_loops: int = 64,
        max_cells: int = 5,
        top_k_cells: int = 2,
        fsq_levels: Sequence[int] = (4, 4, 4),
        msg_len: int = 8,
        n_kv_heads: Optional[int] = 2,
        prelude_layers: int = 1,
        coda_layers: int = 1,
        engram_buckets: int = 3584,
        engram_dim: int = 32,
        use_hnet: Optional[bool] = None,
        use_deltanet: bool = True,
        hnet_target_ratio: float = 4.0,
        bus_max_radicals: int = 8,
        deltanet_loop_mode: str = "ends",
        train_latent_steps: int = 0,
        equilibrium_mode: bool = False,
        step_emb_scale: Optional[float] = None,
        use_nca_tissue: bool = False,
        nca_tissue_cells: int = 1,
        max_tissue_cells: int = 8,
        nca_niche_mlp: Optional[int] = None,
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
        self.use_deltanet = bool(use_deltanet)
        self.use_hnet = (vocab_size == BYTE_VOCAB_SIZE) if use_hnet is None else bool(use_hnet)
        self.hnet_target_ratio = float(hnet_target_ratio)
        self.bus_max_radicals = int(bus_max_radicals)
        self.deltanet_loop_mode = str(deltanet_loop_mode)
        self.train_latent_steps = max(0, min(int(train_latent_steps), 4))
        self.equilibrium_mode = bool(equilibrium_mode)
        self.step_emb_scale = (
            float(step_emb_scale)
            if step_emb_scale is not None
            else (0.0 if self.equilibrium_mode else 1.0)
        )
        self.eq_breadth: int = 1
        self.use_nca_tissue = bool(use_nca_tissue)
        self.max_tissue_cells = max(1, int(max_tissue_cells))
        self.nca_niche_mlp = int(nca_niche_mlp) if nca_niche_mlp is not None else int(mlp_hidden)

        # Vision Eye + EMA Target Eye (JEPA)
        self.vision_encoder = TinyVisionEncoder(image_channels, d_model, image_size)
        self.target_vision_encoder = copy.deepcopy(self.vision_encoder)
        for p in self.target_vision_encoder.parameters():
            p.requires_grad = False

        # Raw Sensory Embeddings (280 raw UTF-8 bytes + bio tags = only 53,760 params, tied with LM head!)
        self.token_emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.token_emb.weight, mean=0.0, std=0.02)

        # Engram Conditional Memory (O(1) hashed 2-byte + 3-byte local RAM)
        self.engram_ram = EngramConditionalMemory(d_model=d_model, num_buckets=self.engram_buckets, engram_dim=self.engram_dim)

        # Sensory Prelude & Motor Coda (with Exact Chunk-64 Gated DeltaNet: 2x fewer sequential loops on 512B!)
        self.prelude = nn.ModuleList(
            [
                LoopedTransformerBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    mlp_hidden=mlp_hidden,
                    n_kv_heads=self.n_kv_heads,
                    use_deltanet=self.use_deltanet,
                    delta_chunk_size=64,
                )
                for _ in range(self.prelude_layers)
            ]
        )
        self.coda = nn.ModuleList(
            [
                LoopedTransformerBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    mlp_hidden=mlp_hidden,
                    n_kv_heads=self.n_kv_heads,
                    use_deltanet=self.use_deltanet,
                    delta_chunk_size=64,
                )
                for _ in range(self.coda_layers)
            ]
        )

        # H-Net Dynamic Byte-Chunking Router (~24.9K params): replaces frozen BPE!
        self.hnet_router = HNetByteRouter(d_model=d_model, router_dim=64, target_ratio=self.hnet_target_ratio)

        # MTP 2-Step Lookahead Head (~24.7K params): forces planning x_{t+2} on tiny models!
        self.mtp_norm = RMSNorm(d_model)
        self.mtp_down = nn.Linear(d_model, 64, bias=False)
        self.mtp_up = nn.Linear(64, d_model, bias=False)
        nn.init.normal_(self.mtp_down.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.mtp_up.weight)

        self.router = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Linear(64, max_cells),
        )

        # Sweet-Spot Compositional Visual Self-Reading Emergent Language Bus (default 8^4 = 4,096 core glyphs x unbounded length!)
        self.fsq_bus = EmergentLanguageBus(
            d_model=d_model,
            code_dim=24,
            init_vocab=2,
            max_vocab=self.bus_max_radicals,
            max_msg_len=max(6, int(msg_len)),
            num_factors=4,
        )
        # Variational Empowerment Organ (~12.4K params)
        self.empowerment = VariationalEmpowermentOrgan(d_model=d_model, proj_dim=32)

        self.vocal_tract = DifferentiableVocalTract(d_model=d_model)
        self.meta_surgeon = MetaSurgeonPolicy(hidden_dim=48)
        self.final_norm = RMSNorm(d_model)

        # Tier-3 Unbounded Episodic Spore Bank (0 trainable params!) & Epigenetic Mitochondrial Plasmids (0 params until Endosymbiosis!)
        self.spore_bank = EpisodicSporeBank(d_model=d_model, tokens_per_spore=2)
        self.plasmids = EpigeneticPlasmidBank(d_model=d_model)

        root_cell = self._make_cell(specialty="broca_language", generation=0, zero_init_gate=False)
        self.cells = nn.ModuleList([root_cell])
        self.nca_tissue: Optional[NCALanguageTissue] = (
            NCALanguageTissue(
                d_model=d_model,
                niche_mlp=self.nca_niche_mlp,
                num_cells=max(1, min(int(nca_tissue_cells), self.max_tissue_cells)),
                max_tissue_cells=self.max_tissue_cells,
            )
            if self.use_nca_tissue
            else None
        )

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
            use_deltanet=self.use_deltanet,
            deltanet_loop_mode=self.deltanet_loop_mode,
            equilibrium_mode=self.equilibrium_mode,
            step_emb_scale=self.step_emb_scale,
            eq_noise_std=0.12 if self.equilibrium_mode else 0.0,
            async_fire_prob=0.82 if self.equilibrium_mode else 1.0,
        )

    def set_equilibrium_mode(
        self,
        enabled: bool = True,
        step_emb_scale: Optional[float] = None,
        eq_noise_std: float = 0.12,
        async_fire_prob: float = 0.80,
        uniform_loop_core: bool = False,
    ) -> None:
        """Enable/configure autonomous Equilibrium Reasoner dynamics (arXiv:2605.21488) with +0 extra params."""
        self.equilibrium_mode = bool(enabled)
        eff_scale = (
            max(0.0, min(1.0, float(step_emb_scale)))
            if step_emb_scale is not None
            else (0.0 if self.equilibrium_mode else 1.0)
        )
        self.step_emb_scale = eff_scale
        if uniform_loop_core and self.equilibrium_mode:
            self.deltanet_loop_mode = "none"
        for cell in self.cells:
            raw_c = getattr(cell, "_orig_mod", cell)
            raw_c.equilibrium_mode = self.equilibrium_mode
            raw_c.step_emb_scale = eff_scale
            raw_c.eq_noise_std = float(eq_noise_std) if self.equilibrium_mode else 0.0
            raw_c.async_fire_prob = float(async_fire_prob) if self.equilibrium_mode else 1.0
            if uniform_loop_core and self.equilibrium_mode:
                raw_c.deltanet_loop_mode = "none"
        if self.nca_tissue is not None:
            self.nca_tissue.eq_noise_std = float(eq_noise_std) if self.equilibrium_mode else 0.0
            self.nca_tissue.async_fire_prob = float(async_fire_prob) if self.equilibrium_mode else 1.0

    def set_eq_breadth(self, breadth: int) -> None:
        self.eq_breadth = max(1, min(int(breadth), 8))

    def enable_nca_tissue(
        self,
        num_cells: int = 1,
        max_tissue_cells: int = 8,
        niche_mlp: Optional[int] = None,
        specialties: Optional[Sequence[str]] = None,
    ) -> NCALanguageTissue:
        """
        Attach Two-Scale Equilibrium NCA Neural Tissue directly onto pretrained Mother Cell 0
        with EXACT Zero-Disruption Budding (`max|logits_tissue - logits_cell0| == 0.0` at birth!).
        """
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        self.use_nca_tissue = True
        self.max_tissue_cells = max(1, int(max_tissue_cells))
        if niche_mlp is not None:
            self.nca_niche_mlp = int(niche_mlp)
        if self.nca_tissue is None:
            self.nca_tissue = NCALanguageTissue(
                d_model=self.d_model,
                niche_mlp=self.nca_niche_mlp,
                num_cells=max(1, min(int(num_cells), self.max_tissue_cells)),
                max_tissue_cells=self.max_tissue_cells,
            ).to(device=device, dtype=dtype)
        else:
            self.nca_tissue.max_tissue_cells = max(self.nca_tissue.max_tissue_cells, self.max_tissue_cells)
            while self.nca_tissue.num_tissue_cells < min(int(num_cells), self.nca_tissue.max_tissue_cells):
                self.nca_tissue.bud_cell()
        if specialties:
            for idx_s, sp_name in enumerate(specialties[: self.nca_tissue.num_tissue_cells]):
                self.nca_tissue.cell_specialties[idx_s] = str(sp_name)
        return self.nca_tissue

    def bud_nca_cell(self, specialty: Optional[str] = None) -> int:
        if self.nca_tissue is None:
            self.enable_nca_tissue(num_cells=1, max_tissue_cells=self.max_tissue_cells)
        assert self.nca_tissue is not None
        return self.nca_tissue.bud_cell(specialty=specialty)

    def _run_shell_blocks(
        self,
        blocks: nn.ModuleList,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
        delta_states: Optional[List[Optional[torch.Tensor]]] = None,
        return_states: bool = False,
    ):
        if len(blocks) == 0:
            return (x, []) if return_states else x
        cos, sin = _build_rope_cache(x.shape[1], self.head_dim, x.device, x.dtype)
        next_states: List[Optional[torch.Tensor]] = []
        for idx, blk in enumerate(blocks):
            st_in = delta_states[idx] if (delta_states is not None and idx < len(delta_states)) else None
            if return_states:
                x, st_out = blk(x, cos=cos, sin=sin, attn_mask=attn_mask, residual_scale=1.0, delta_state=st_in, return_state=True)
                next_states.append(st_out)
            else:
                x = blk(x, cos=cos, sin=sin, attn_mask=attn_mask, residual_scale=1.0, delta_state=st_in, return_state=False)
        return (x, next_states) if return_states else x

    def run_arcuate_coda(self, seq_x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Biological Arcuate Fasciculus Motor Speech Bridge (+0 trainable params!):
        Routes `[arcuate_bus_tokens ; byte_embeddings]` through SOMA's OWN pretrained Motor Language Cortex
        (`coda` + `final_norm`) with READ-ONLY detached weights (`torch.func.functional_call`) so gradients flow
        cleanly into `bus_tokens` & `fsq_bus` while guaranteeing EXACT 0.0 gradient corruption on `coda`/`final_norm`!
        """
        x = seq_x
        if len(self.coda) > 0:
            cos, sin = _build_rope_cache(x.shape[1], self.head_dim, x.device, x.dtype)
            for blk in self.coda:
                raw_blk = getattr(blk, "_orig_mod", blk)
                if torch.is_grad_enabled():
                    det_state = {k: v.detach() for k, v in raw_blk.named_parameters()}
                    det_state.update({k: v.detach() for k, v in raw_blk.named_buffers()})
                    x = torch.func.functional_call(
                        raw_blk,
                        det_state,
                        (x,),
                        {"cos": cos, "sin": sin, "attn_mask": attn_mask, "residual_scale": 1.0, "delta_state": None, "return_state": False},
                    )
                else:
                    x = raw_blk(x, cos=cos, sin=sin, attn_mask=attn_mask, residual_scale=1.0, delta_state=None, return_state=False)
        if torch.is_grad_enabled():
            fn_state = {k: v.detach() for k, v in self.final_norm.named_parameters()}
            fn_state.update({k: v.detach() for k, v in self.final_norm.named_buffers()})
            return torch.func.functional_call(self.final_norm, fn_state, (x,))
        return self.final_norm(x)

    def _compute_mtp_logits(self, h_coda: torch.Tensor) -> torch.Tensor:
        """Multi-Token Prediction 2-step lookahead head (`x_{t+2}`): forces structural planning!"""
        delta = self.mtp_up(F.gelu(self.mtp_down(self.mtp_norm(h_coda))))
        return F.linear(self.final_norm(h_coda + delta), self.token_emb.weight)

    def set_bptt_loops(self, bptt_loops: int) -> None:
        self.bptt_loops = max(0, int(bptt_loops))
        for cell in self.cells:
            cell.bptt_loops = self.bptt_loops

    def set_early_exit(self, tol: float) -> None:
        val = max(0.0, float(tol))
        for cell in self.cells:
            cell.early_exit_tol = val

    @torch.no_grad()
    def update_jepa_target(self, momentum: float = 0.98) -> None:
        for p_online, p_target in zip(self.vision_encoder.parameters(), self.target_vision_encoder.parameters()):
            p_target.data.mul_(momentum).add_(p_online.data, alpha=1.0 - momentum)
        for cell in self.cells:
            if hasattr(cell, "update_jepa_shadow"):
                cell.update_jepa_shadow(tau=0.99)

    @property
    def num_cells(self) -> int:
        return len(self.cells)

    def parameter_breakdown(self) -> Dict[str, int]:
        vision_p = sum(p.numel() for p in self.vision_encoder.parameters())
        token_p = self.token_emb.weight.numel()
        engram_p = sum(p.numel() for p in self.engram_ram.parameters())
        shell_p = sum(p.numel() for p in self.prelude.parameters()) + sum(p.numel() for p in self.coda.parameters())
        hnet_p = sum(p.numel() for p in self.hnet_router.parameters())
        mtp_p = (
            sum(p.numel() for p in self.mtp_norm.parameters())
            + sum(p.numel() for p in self.mtp_down.parameters())
            + sum(p.numel() for p in self.mtp_up.parameters())
        )
        router_p = sum(p.numel() for p in self.router.parameters())
        fsq_p = sum(p.numel() for p in self.fsq_bus.parameters())
        emp_p = sum(p.numel() for p in self.empowerment.parameters())
        vocal_p = sum(p.numel() for p in self.vocal_tract.parameters())
        surgeon_p = sum(p.numel() for p in self.meta_surgeon.parameters())
        plasmid_p = sum(p.numel() for p in self.plasmids.parameters())
        tissue_p = self.nca_tissue.count_parameters() if self.nca_tissue is not None else 0
        norm_p = sum(p.numel() for p in self.final_norm.parameters())
        cells_p = sum(c.count_parameters() for c in self.cells)
        shared_p = (
            vision_p + token_p + engram_p + shell_p + hnet_p + mtp_p
            + router_p + fsq_p + emp_p + vocal_p + surgeon_p + plasmid_p + norm_p
        )
        if self.nca_tissue is not None:
            max_proj = shared_p + cells_p + self.nca_tissue.projected_parameters_at(self.nca_tissue.max_tissue_cells)
        else:
            max_proj = shared_p + self.max_cells * self.cells[0].count_parameters()
        return {
            "vision_encoder": vision_p,
            "symbol_embeddings": token_p,
            "engram_ram": engram_p,
            "prelude_coda": shell_p,
            "hnet_byte_router": hnet_p,
            "mtp_lookahead": mtp_p,
            "sparse_router": router_p,
            "fsq_language_bus": fsq_p,
            "empowerment_organ": emp_p,
            "neural_vocal_tract": vocal_p,
            "meta_surgeon": surgeon_p,
            "epigenetic_plasmids": plasmid_p,
            "nca_tissue": tissue_p,
            "num_tissue_cells": self.nca_tissue.num_tissue_cells if self.nca_tissue is not None else 0,
            "shared_total": shared_p,
            "per_cell": self.cells[0].count_parameters(),
            "cells_total": cells_p,
            "organism_total": shared_p + cells_p + tissue_p,
            "num_cells": self.num_cells,
            "max_cells_projected_total": max_proj,
        }

    def _encode_retinal_tokens(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Biological Thalamic Reticular Nucleus (TRN) Visual Gate (+0 trainable params):
          - Eyes open (non-zero retinal stimulus, e.g. ARC/Physics/DNA/`/see`/`/cam`): encode via `vision_encoder`.
          - Eyes closed (dark retina `||I||_inf <= 1e-4`, pure language): silence visual tokens to exact 0.0
            so inactive retinal slots NEVER inject noise or steal attention from short text prompts!
        """
        has_vis = images.detach().abs().amax(dim=(1, 2, 3)) > 1e-4  # (B,) bool
        if not bool(has_vis.any().item()):
            bsz = images.shape[0]
            n_tok = int(getattr(self.vision_encoder, "num_tokens", max(1, (self.image_size // 8) ** 2)))
            dtype = self.token_emb.weight.dtype
            return torch.zeros((bsz, n_tok, self.d_model), device=images.device, dtype=dtype), has_vis
        vis = self.vision_encoder(images)
        if not bool(has_vis.all().item()):
            vis = vis * has_vis.to(vis.dtype).view(-1, 1, 1)
        return vis, has_vis

    @torch.no_grad()
    def encode_visual_latent(self, image: torch.Tensor) -> torch.Tensor:
        device = next(self.parameters()).device
        img = image.unsqueeze(0).to(device) if image.dim() == 3 else image.to(device)
        vis, _ = self._encode_retinal_tokens(img)
        return vis.mean(dim=1).squeeze(0)

    @staticmethod
    def _build_structural_boundary_mask(input_ids: torch.Tensor, vocab_size: int = BYTE_VOCAB_SIZE) -> torch.Tensor:
        """Strictly-causal structural sensory boundaries at biological control tags (< 24),
        the opening byte immediately after a control tag, and the turn delimiter `|` (id 148).
        Zero hardcoded words; guarantees short prompts like `<LANG>hi|` enter every recurrent loop!"""
        is_ctrl = (input_ids > 0) & (input_ids < 24)
        is_sep = (input_ids == 148) if int(vocab_size) == BYTE_VOCAB_SIZE else torch.zeros_like(is_ctrl)
        after_ctrl = torch.zeros_like(is_ctrl)
        if input_ids.shape[1] > 1:
            after_ctrl[:, 1:] = is_ctrl[:, :-1]
        return is_ctrl | is_sep | after_ctrl

    def _build_multimodal_mask(
        self,
        n_vis: int,
        n_txt: int,
        device: torch.device,
        has_vision: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Thalamic-Gated Multimodal Causal Attention Mask:
          - Eyes open (`has_vision=True`): text chunks attend to visual tokens + causal past text (full VLM).
          - Eyes closed (`has_vision=False`): text-to-visual columns are strictly masked (`False`) so softmax
            gives EXACT 0.0 attention weight to dark retinal slots (bit-identical to pure-text pretraining!).
        """
        total = n_vis + n_txt
        tril_txt = torch.tril(torch.ones((n_txt, n_txt), dtype=torch.bool, device=device))
        if has_vision is None or bool(has_vision.all().item()):
            mask = torch.zeros((total, total), dtype=torch.bool, device=device)
            mask[:n_vis, :n_vis] = True
            mask[n_vis:, :n_vis] = True
            mask[n_vis:, n_vis:] = tril_txt
            return mask
        if not bool(has_vision.any().item()):
            mask = torch.zeros((total, total), dtype=torch.bool, device=device)
            mask[:n_vis, :n_vis] = True
            mask[n_vis:, :n_vis] = False
            mask[n_vis:, n_vis:] = tril_txt
            return mask
        bsz = int(has_vision.shape[0])
        mask4 = torch.zeros((bsz, 1, total, total), dtype=torch.bool, device=device)
        mask4[:, :, :n_vis, :n_vis] = True
        mask4[:, :, n_vis:, :n_vis] = has_vision.to(device=device, dtype=torch.bool).view(bsz, 1, 1, 1)
        mask4[:, :, n_vis:, n_vis:] = tril_txt.view(1, 1, n_txt, n_txt)
        return mask4

    @staticmethod
    def _compute_load_balance_loss(route_weights: torch.Tensor) -> torch.Tensor:
        n_cells = route_weights.shape[-1]
        if n_cells <= 1:
            return torch.zeros((), device=route_weights.device, dtype=route_weights.dtype)
        mean_prob = route_weights.mean(dim=0)
        top1_idx = route_weights.argmax(dim=-1)
        frac = F.one_hot(top1_idx, num_classes=n_cells).float().mean(dim=0)
        return n_cells * (mean_prob * frac).sum()

    def _run_colony_pair(
        self,
        primary_idx: int,
        secondary_idx: int,
        x_g: torch.Tensor,
        n_vis: int,
        loops: Optional[int],
        attn_mask: torch.Tensor,
        summary_idx: torch.Tensor,
        w_a: torch.Tensor,
        w_b: torch.Tensor,
        spore_tokens: Optional[torch.Tensor],
        record_trace: bool,
        cell_traces: Dict[int, List[LoopStepTrace]],
        jepa_target_g: Optional[torch.Tensor],
        delta_states_pair: Optional[Dict[int, List[Optional[torch.Tensor]]]] = None,
        return_states: bool = False,
        last_valid_idx: Optional[torch.Tensor] = None,
        cached_workspace: Optional[Dict[str, Any]] = None,
        asymmetric_colony: bool = False,
        bus_eye: Optional[nn.Module] = None,
    ) -> Dict[str, Any]:
        """
        Colony Global Workspace (Multicellular Parallel Debate + Bidirectional Visual Bus + Per-Token Quorum):
          - Round 1 (loops 0..L//2): Both cells independently analyze `x_g + cell_persona` in parallel!
            When `asymmetric_colony=True`, Cell B receives a strictly-causal partially-masked prompt view
            (`n_vis+1 .. summary_idx`) so Cell B MUST decode Cell A's emergent bus message `bt_a` in Round 2!
          - Mid-point: Both emit compositional self-drawn visual glyphs -> shared Workspace W = [M_A; M_B; Spores]!
          - Round 2 (loops L//2..L): Both refine via Cross-Attention onto W + Social Empowerment I(M; Delta h)!
          - Per-Token Confidence Quorum: alpha_i(t) = softmax(log w_i + c_i(t)) dynamically hands the pen per token!
        """
        cell_a = self.cells[primary_idx]
        cell_b = self.cells[secondary_idx]
        total_l = loops if loops is not None else max(cell_a.default_loops, cell_b.default_loops)
        mid_l = max(1, total_l // 2)

        st_a_in = delta_states_pair.get(primary_idx) if delta_states_pair else None
        st_b_in = delta_states_pair.get(secondary_idx) if delta_states_pair else None

        # Strictly-causal Information Asymmetry: mask ~45% of Cell B's prompt chunks (NEVER touches future tokens!)
        x_b = x_g
        if asymmetric_colony and x_g.shape[1] > n_vis + 2:
            seq_tot = x_g.shape[1]
            pos = torch.arange(seq_tot, device=x_g.device).unsqueeze(0)  # (1, L)
            in_prompt = (pos > n_vis) & (pos <= summary_idx.unsqueeze(1))
            hide_odd = ((pos - n_vis) % 2) == 1
            keep_b = (~(in_prompt & hide_odd)).to(x_g.dtype).unsqueeze(-1)
            x_b = x_g * keep_b

        # Round 1: Parallel Independent Reasoning (zero sequential overwrite!)
        out_a1 = cell_a(
            x_g, num_visual_tokens=n_vis, loops=total_l, attn_mask=attn_mask,
            bus_tokens=spore_tokens, record_trace=record_trace, summary_token_idx=summary_idx,
            start_loop=0, end_loop=mid_l, add_persona=True, delta_states=st_a_in, return_delta_states=False,
            last_valid_idx=last_valid_idx,
        )
        out_b1 = cell_b(
            x_b, num_visual_tokens=n_vis, loops=total_l, attn_mask=attn_mask,
            bus_tokens=spore_tokens, record_trace=record_trace, summary_token_idx=summary_idx,
            start_loop=0, end_loop=mid_l, add_persona=True, delta_states=st_b_in, return_delta_states=False,
            last_valid_idx=last_valid_idx,
        )

        # Bidirectional Compositional Visual Global Workspace
        # Strictly causal prompt-only summaries allow exact reuse during autoregressive decoding!
        if cached_workspace is not None:
            workspace = cached_workspace["workspace"]
            bt_a = cached_workspace["bt_a"]
            sym_a = cached_workspace["sym_a"]
            bt_b = cached_workspace["bt_b"]
            bc_a = torch.zeros((), device=x_g.device, dtype=x_g.dtype)
            bc_b = bc_a
            niche_div = bc_a
            ref_loss = bc_a
            ref_acc = 0.0
            concept_tgt = out_a1.cell_summary.detach()
        else:
            cos_ab = F.cosine_similarity(out_a1.cell_summary.float(), out_b1.cell_summary.float(), dim=-1)
            niche_div = F.relu(cos_ab - 0.88).pow(2).mean().to(x_g.dtype)
            pos_c = torch.arange(x_g.shape[1], device=x_g.device).unsqueeze(0)
            p_c_mask = (pos_c >= n_vis) & (pos_c <= summary_idx.long().clamp(min=n_vis, max=x_g.shape[1] - 1).unsqueeze(1))
            bt_a, sym_a, bc_a, _ = self.fsq_bus(
                out_a1.cell_summary, vision_encoder=bus_eye, context_seq=out_a1.hidden, context_mask=p_c_mask
            )
            bt_b, sym_b, bc_b, _ = self.fsq_bus(
                out_b1.cell_summary, vision_encoder=bus_eye, context_seq=out_b1.hidden, context_mask=p_c_mask
            )
            concept_tgt = out_a1.cell_summary.detach()
            if hasattr(self.fsq_bus, "compute_referential_loss") and x_g.shape[0] >= 2:
                rl_a, acc_a = self.fsq_bus.compute_referential_loss(bt_a, concept_tgt)
                rl_b, acc_b = self.fsq_bus.compute_referential_loss(bt_b, concept_tgt)
                ref_loss = 0.5 * (rl_a + rl_b)
                ref_acc = 0.5 * (acc_a + acc_b)
            else:
                ref_loss = torch.zeros((), device=x_g.device, dtype=x_g.dtype)
                ref_acc = 0.0
            ws_parts = [bt_a, bt_b]
            if spore_tokens is not None:
                ws_parts.append(spore_tokens)
            workspace = torch.cat(ws_parts, dim=1)

        # Round 2: Cross-Attended Mutual Debate (loops mid_l..total_l)
        if total_l > mid_l:
            out_a2 = cell_a(
                x_g, num_visual_tokens=n_vis, loops=total_l, attn_mask=attn_mask,
                bus_tokens=workspace, record_trace=record_trace, summary_token_idx=summary_idx,
                start_loop=mid_l, end_loop=total_l, init_streams=out_a1.streams_out,
                add_persona=True, delta_states=st_a_in, return_delta_states=return_states,
                last_valid_idx=last_valid_idx,
            )
            out_b2 = cell_b(
                x_b, num_visual_tokens=n_vis, loops=total_l, attn_mask=attn_mask,
                bus_tokens=workspace, record_trace=record_trace, summary_token_idx=summary_idx,
                start_loop=mid_l, end_loop=total_l, init_streams=out_b1.streams_out,
                add_persona=True, delta_states=st_b_in, return_delta_states=return_states,
                last_valid_idx=last_valid_idx,
            )
            if record_trace:
                cell_traces[primary_idx] = out_a1.loop_trace + out_a2.loop_trace
                cell_traces[secondary_idx] = out_b1.loop_trace + out_b2.loop_trace
        else:
            out_a2, out_b2 = out_a1, out_b1
            if record_trace:
                cell_traces[primary_idx] = out_a1.loop_trace
                cell_traces[secondary_idx] = out_b1.loop_trace

        # Bidirectional Social Empowerment: I(M_A; Delta h_B) + I(M_B; Delta h_A) (skipped during cached eval decode)
        if cached_workspace is not None:
            social_emp_loss = torch.zeros((), device=x_g.device, dtype=x_g.dtype)
            social_emp_mi = 0.0
        else:
            se_ab, mi_ab = self.empowerment.social_empowerment(bt_a, out_b1.hidden, out_b2.hidden)
            se_ba, mi_ba = self.empowerment.social_empowerment(bt_b, out_a1.hidden, out_a2.hidden)
            social_emp_loss = 0.5 * (se_ab + se_ba)
            social_emp_mi = float(0.5 * (mi_ab.item() + mi_ba.item()))

        # Per-Token Confidence Quorum Fusion: alpha_i(t) = softmax(log w_i + c_i(t))
        w_sum = torch.clamp(w_a + w_b, min=1e-6)
        wa_norm = (w_a / w_sum).clamp(min=1e-5)  # (B, 1)
        wb_norm = (w_b / w_sum).clamp(min=1e-5)  # (B, 1)
        ca = out_a2.confidence_logits if out_a2.confidence_logits is not None else torch.zeros_like(out_a2.hidden[..., :1])
        cb = out_b2.confidence_logits if out_b2.confidence_logits is not None else torch.zeros_like(out_b2.hidden[..., :1])
        q_logits = torch.cat([torch.log(wa_norm).unsqueeze(-1) + ca, torch.log(wb_norm).unsqueeze(-1) + cb], dim=-1)
        q_w = F.softmax(q_logits, dim=-1)
        alpha_a = q_w[..., 0:1]
        alpha_b = q_w[..., 1:2]

        final_h = alpha_a * out_a2.hidden + alpha_b * out_b2.hidden
        mid_h = alpha_a * out_a1.hidden + alpha_b * out_b1.hidden
        jepa_pred = wa_norm * out_a2.jepa_pred + wb_norm * out_b2.jepa_pred
        ver_a = out_a2.verifier_logit if out_a2.verifier_logit is not None else torch.zeros(x_g.shape[0], device=x_g.device)
        ver_b = out_b2.verifier_logit if out_b2.verifier_logit is not None else torch.zeros(x_g.shape[0], device=x_g.device)
        verifier_logit = wa_norm.squeeze(-1) * ver_a + wb_norm.squeeze(-1) * ver_b

        # Exact arXiv:1703.01732 Gaussian Surprisal & k-step Learning Progress
        surp_g: Optional[torch.Tensor] = None
        lp_g: Optional[torch.Tensor] = None
        if jepa_target_g is not None and out_a2.jepa_logvar is not None and out_a2.vis_summary is not None:
            s_a, lp_a = cell_a.compute_surprisal_and_lp(out_a2.vis_summary, out_a2.jepa_pred, out_a2.jepa_logvar, jepa_target_g)
            s_b, lp_b = cell_b.compute_surprisal_and_lp(out_b2.vis_summary, out_b2.jepa_pred, out_b2.jepa_logvar, jepa_target_g)
            surp_g = wa_norm.squeeze(-1) * s_a + wb_norm.squeeze(-1) * s_b
            lp_g = wa_norm.squeeze(-1) * lp_a + wb_norm.squeeze(-1) * lp_b

        primary_share = float(alpha_a[:, n_vis:, 0].mean().item()) if alpha_a.shape[1] > n_vis else 0.5
        halt_kl = 0.25 * (out_a1.halt_kl_loss + out_b1.halt_kl_loss + out_a2.halt_kl_loss + out_b2.halt_kl_loss)
        eff_l = 0.5 * (
            float(out_a1.effective_loops.item()) + float(out_a2.effective_loops.item())
            + float(out_b1.effective_loops.item()) + float(out_b2.effective_loops.item())
        )
        next_cell_states = (
            {primary_idx: out_a2.delta_states, secondary_idx: out_b2.delta_states}
            if return_states
            else None
        )
        return {
            "final_h": final_h,
            "mid_h": mid_h,
            "jepa_pred": jepa_pred,
            "bus_tokens": bt_a,
            "bus_tokens_b": bt_b,
            "workspace": workspace,
            "emergent_symbols": sym_a,
            "bus_commit": 0.5 * (bc_a + bc_b),
            "halt_kl": halt_kl,
            "eff_loops": eff_l,
            "niche_div": niche_div,
            "social_emp_loss": social_emp_loss,
            "social_emp_mi": social_emp_mi,
            "surprisal": surp_g,
            "lp": lp_g,
            "verifier_logit": verifier_logit,
            "primary_share": primary_share,
            "cell_states": next_cell_states,
            "ref_loss": ref_loss,
            "ref_acc": ref_acc,
            "concept_target": concept_tgt,
        }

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
        use_spores: bool = True,
        latent_steps: int = 0,
        mem_states: Optional[Dict[str, Any]] = None,
        return_states: bool = False,
        asymmetric_colony: bool = False,
        init_tissue_streams: Optional[torch.Tensor] = None,
        eq_breadth: Optional[int] = None,
    ) -> OrganismForwardOutput:
        bsz, seq_len = input_ids.shape
        device = input_ids.device

        if cached_vis_tokens is not None:
            vis_tokens = cached_vis_tokens
            has_vision = vis_tokens.detach().abs().amax(dim=(1, 2)) > 1e-4
        else:
            assert images is not None, "Either images or cached_vis_tokens must be provided."
            vis_tokens, has_vision = self._encode_retinal_tokens(images)

        jepa_current = vis_tokens.mean(dim=1)
        n_vis = vis_tokens.shape[1]

        jepa_target: Optional[torch.Tensor] = None
        if next_images is not None and bool(has_vision.any().item()):
            with torch.no_grad():
                nxt_has = next_images.detach().abs().amax(dim=(1, 2, 3)) > 1e-4
                if bool(nxt_has.any().item()):
                    jt_raw = self.target_vision_encoder(next_images).mean(dim=1)
                    jepa_target = jt_raw * (has_vision & nxt_has).to(jt_raw.dtype).unsqueeze(-1)

        # Sensory Cortex: Raw UTF-8 Bytes + Engram O(1) RAM + Causal Prelude (with Gated DeltaNet!)
        base_txt = self.token_emb(input_ids)
        txt_in = base_txt + self.engram_ram(input_ids, base_txt)
        pre_in = mem_states.get("prelude") if mem_states else None
        if return_states:
            h_byte, pre_out = self._run_shell_blocks(self.prelude, txt_in, attn_mask=None, delta_states=pre_in, return_states=True)
        else:
            h_byte = self._run_shell_blocks(self.prelude, txt_in, attn_mask=None, delta_states=pre_in, return_states=False)
            pre_out = None

        # Pad-aware valid byte mask (PAD_ID == 0 across RawByteCodec, SymbolTokenizer, and EvoBPETokenizer)
        valid_byte_mask = (input_ids != 0)
        valid_byte_mask[:, 0] = True
        last_real_byte = (valid_byte_mask.long().sum(dim=1) - 1).clamp(min=0, max=seq_len - 1)

        # H-Net Dynamic Byte-Chunking (~4x semantic patch compression, strictly causal, PAD-masked!)
        pack = None
        hnet_ratio_loss = torch.zeros((), device=device, dtype=h_byte.dtype)
        comp_ratio = 1.0
        overflow_pct = 0.0
        if self.use_hnet:
            replay_chunks: Optional[int] = None
            if init_tissue_streams is not None and init_tissue_streams.ndim == 5:
                replay_chunks = max(1, int(init_tissue_streams.shape[3]) - n_vis)
            fb_mask = self._build_structural_boundary_mask(input_ids, self.vocab_size)
            pack = self.hnet_router.chunk(
                h_byte, fixed_chunks=replay_chunks, valid_mask=valid_byte_mask, force_boundary_mask=fb_mask
            )
            core_txt = pack.chunks
            hnet_ratio_loss = pack.ratio_loss
            comp_ratio = float(pack.compression_ratio.item())
            overflow_pct = float(pack.overflow_pct.item())
        else:
            core_txt = h_byte

        # Strictly-causal sequence core (COCONUT <LATENT> slots are now placed causally right after prompt in input_ids!)
        core_txt_run = core_txt
        m_len = core_txt_run.shape[1]
        x = torch.cat([vis_tokens, core_txt_run], dim=1)
        attn_mask = self._build_multimodal_mask(n_vis, m_len, device, has_vision=has_vision)

        # Exact index of last real (non-PAD) chunk/token for verifier_head (never reads trailing <PAD>!)
        if pack is not None:
            last_real_chunk = pack.chunk_idx.gather(1, last_real_byte.unsqueeze(1)).squeeze(1).clamp(min=0, max=m_len - 1)
        else:
            last_real_chunk = last_real_byte.clamp(min=0, max=m_len - 1)
        last_valid_idx = n_vis + last_real_chunk

        # Map byte-level prompt boundary cleanly onto chunk index (strictly causal!)
        if prompt_lens is not None:
            p_end_byte = (prompt_lens.to(device).long() - 1).clamp(min=0, max=seq_len - 1)
        else:
            p_end_byte = torch.full((bsz,), seq_len - 1, dtype=torch.long, device=device)

        if pack is not None:
            p_end_chunk = pack.chunk_idx.gather(1, p_end_byte.unsqueeze(1)).squeeze(1).clamp(min=0, max=m_len - 1)
        else:
            p_end_chunk = p_end_byte.clamp(min=0, max=m_len - 1)
        summary_idx = n_vis + p_end_chunk

        # Strictly-causal byte-level prompt pooling: preserves ALL prompt tokens (including short `<LANG>hi|` & `<MATH><EQ>`!)
        # without ever losing bytes between H-Net chunk boundaries or leaking answer bytes (> p_end_byte).
        byte_pos = torch.arange(seq_len, device=device).unsqueeze(0)
        p_mask = ((byte_pos <= p_end_byte.unsqueeze(1)) & valid_byte_mask).to(h_byte.dtype).unsqueeze(-1)
        prompt_ctx_mean = (h_byte * p_mask).sum(dim=1) / p_mask.sum(dim=1).clamp(min=1.0)

        vis_route_w = 0.25 * has_vision.to(h_byte.dtype).unsqueeze(-1)
        route_feat = vis_route_w * jepa_current + (1.0 - vis_route_w) * prompt_ctx_mean
        route_logits = self.router(route_feat)[:, : self.num_cells]
        route_weights = F.softmax(route_logits, dim=-1)
        lb_loss = self._compute_load_balance_loss(route_weights)

        # Tier-3 Unbounded Episodic Spore Retrieval (0 trainable params!)
        spore_tokens = (
            self.spore_bank.retrieve_spores(route_feat, top_k=2, min_sim=0.30)
            if (use_spores and len(self.spore_bank) > 0)
            else None
        )

        emergent_symbols: Optional[torch.Tensor] = None
        bus_tokens: Optional[torch.Tensor] = None
        bus_tokens_b: Optional[torch.Tensor] = None
        bus_commit_loss = torch.zeros((), device=device, dtype=x.dtype)
        niche_div_loss = torch.zeros((), device=device, dtype=x.dtype)
        social_emp_loss = torch.zeros((), device=device, dtype=x.dtype)
        social_emp_mi = 0.0
        gaussian_surprisal: Optional[torch.Tensor] = None
        learning_progress: Optional[torch.Tensor] = None
        verifier_logit: Optional[torch.Tensor] = None
        colony_primary_share = 1.0
        active_indices: List[int] = []
        cell_traces: Dict[int, List[LoopStepTrace]] = {}
        next_cell_states: Optional[Dict[int, List[Optional[torch.Tensor]]]] = {} if return_states else None
        in_cell_states = mem_states.get("cells") if mem_states else None
        eq_residual_loss = torch.zeros((), device=device, dtype=x.dtype)
        fixed_point_residual = 0.0
        tissue_div_loss = torch.zeros((), device=device, dtype=x.dtype)
        tissue_streams_out: Optional[torch.Tensor] = None
        tissue_alive_weights: Optional[torch.Tensor] = None
        ref_loss = torch.zeros((), device=device, dtype=x.dtype)
        ref_acc: float = 0.0
        concept_target: Optional[torch.Tensor] = None
        speaker_cell_idx: int = 0
        responder_cell_idx: int = 0
        # Thalamic Visual Gating for Emergent Bus: keep visual tablet Eye OFF when retinas are dark!
        eff_bus_eye = self.vision_encoder if bool(has_vision.any().item()) else None
        pos_c_all = torch.arange(x.shape[1], device=device).unsqueeze(0)
        p_chunk_mask = (pos_c_all >= n_vis) & (pos_c_all <= summary_idx.long().clamp(min=n_vis, max=x.shape[1] - 1).unsqueeze(1))

        if self.nca_tissue is not None:
            raw_m0 = getattr(self.cells[0], "_orig_mod", self.cells[0])
            eff_b = int(eq_breadth) if eq_breadth is not None else int(getattr(self, "eq_breadth", 1))
            ftc = (
                int(forced_cell_idx)
                if (forced_cell_idx is not None and 0 <= int(forced_cell_idx) < self.nca_tissue.num_tissue_cells)
                else None
            )
            if (not self.training) and eff_b > 1 and bsz == 1 and init_tissue_streams is None:
                out = self.nca_tissue.forward_with_breadth(
                    mother_cell=raw_m0,
                    x_in=x,
                    num_visual_tokens=n_vis,
                    loops=loops,
                    attn_mask=attn_mask,
                    bus_tokens=spore_tokens,
                    summary_token_idx=summary_idx,
                    add_persona=True,
                    last_valid_idx=last_valid_idx,
                    eq_breadth=eff_b,
                    forced_tissue_cell=ftc,
                    fsq_bus=self.fsq_bus,
                    vision_encoder=eff_bus_eye,
                )
            else:
                out = self.nca_tissue(
                    mother_cell=raw_m0,
                    x_in=x,
                    num_visual_tokens=n_vis,
                    loops=loops,
                    attn_mask=attn_mask,
                    bus_tokens=spore_tokens,
                    record_trace=record_trace,
                    summary_token_idx=summary_idx,
                    add_persona=True,
                    last_valid_idx=last_valid_idx,
                    init_streams=init_tissue_streams,
                    forced_tissue_cell=ftc,
                    fsq_bus=self.fsq_bus,
                    vision_encoder=eff_bus_eye,
                    asymmetric_tissue=asymmetric_colony,
                )
            if out.mid_bus_tokens is not None:
                bus_tokens = out.mid_bus_tokens
                bus_tokens_b = out.mid_bus_tokens_b
                emergent_symbols = out.mid_emergent_symbols
                if out.mid_bus_commit_loss is not None:
                    bus_commit_loss = out.mid_bus_commit_loss
                if out.mid_ref_loss is not None:
                    ref_loss = out.mid_ref_loss
                    ref_acc = float(out.mid_ref_acc)
                concept_target = out.mid_concept_target
                speaker_cell_idx = int(out.speaker_cell_idx)
                responder_cell_idx = int(out.responder_cell_idx)
            else:
                bus_tokens, emergent_symbols, bus_commit_loss, _ = self.fsq_bus(
                    out.cell_summary, vision_encoder=eff_bus_eye, context_seq=out.hidden, context_mask=p_chunk_mask
                )
                concept_target = out.cell_summary.detach()
                if hasattr(self.fsq_bus, "compute_referential_loss") and bsz >= 2:
                    ref_loss, ref_acc = self.fsq_bus.compute_referential_loss(bus_tokens, concept_target)
                speaker_cell_idx = ftc if ftc is not None else 0
                responder_cell_idx = speaker_cell_idx
            final_hidden, mid_hidden = out.hidden, out.mid_hidden
            jepa_pred = out.jepa_pred
            halt_kl = out.halt_kl_loss
            verifier_logit = out.verifier_logit
            eff_loops = float(out.effective_loops.item()) if isinstance(out.effective_loops, torch.Tensor) else float(out.effective_loops)
            active_indices = [ftc] if ftc is not None else list(range(self.nca_tissue.num_tissue_cells))
            if out.eq_residual_loss is not None:
                eq_residual_loss = out.eq_residual_loss
            if out.fixed_point_residual is not None:
                fixed_point_residual = float(out.fixed_point_residual.mean().item())
            if out.tissue_div_loss is not None:
                tissue_div_loss = out.tissue_div_loss
            tissue_streams_out = out.streams_out
            tissue_alive_weights = out.tissue_alive_weights
            if record_trace:
                cell_traces[0] = out.loop_trace
            if jepa_target is not None and out.jepa_logvar is not None and out.vis_summary is not None:
                gaussian_surprisal, learning_progress = raw_m0.compute_surprisal_and_lp(
                    out.vis_summary, out.jepa_pred, out.jepa_logvar, jepa_target
                )
            with torch.no_grad():
                self.cells[0].usage_ema.mul_(0.95).add_(0.05)
        elif forced_cell_idx is not None or self.num_cells == 1:
            c_idx = forced_cell_idx if forced_cell_idx is not None else 0
            st_in = in_cell_states.get(c_idx) if in_cell_states else None
            out = self.cells[c_idx](
                x, num_visual_tokens=n_vis, loops=loops, attn_mask=attn_mask,
                bus_tokens=spore_tokens, record_trace=record_trace, summary_token_idx=summary_idx,
                add_persona=True, delta_states=st_in, return_delta_states=return_states,
                last_valid_idx=last_valid_idx,
            )
            bus_tokens, emergent_symbols, bus_commit_loss, _ = self.fsq_bus(
                out.cell_summary, vision_encoder=eff_bus_eye, context_seq=out.hidden, context_mask=p_chunk_mask
            )
            concept_target = out.cell_summary.detach()
            if hasattr(self.fsq_bus, "compute_referential_loss") and bsz >= 2:
                ref_loss, ref_acc = self.fsq_bus.compute_referential_loss(bus_tokens, concept_target)
            speaker_cell_idx = c_idx
            responder_cell_idx = c_idx
            final_hidden, mid_hidden = out.hidden, out.mid_hidden
            jepa_pred = out.jepa_pred
            halt_kl = out.halt_kl_loss
            verifier_logit = out.verifier_logit
            if out.eq_residual_loss is not None:
                eq_residual_loss = out.eq_residual_loss
            if out.fixed_point_residual is not None:
                fixed_point_residual = float(out.fixed_point_residual.mean().item())
            eff_loops = float(out.effective_loops.item()) if isinstance(out.effective_loops, torch.Tensor) else float(out.effective_loops)
            active_indices = [c_idx]
            if record_trace:
                cell_traces[c_idx] = out.loop_trace
            if jepa_target is not None and out.jepa_logvar is not None and out.vis_summary is not None:
                gaussian_surprisal, learning_progress = self.cells[c_idx].compute_surprisal_and_lp(
                    out.vis_summary, out.jepa_pred, out.jepa_logvar, jepa_target
                )
            if return_states and next_cell_states is not None:
                next_cell_states[c_idx] = out.delta_states
            if forced_cell_idx is None:
                with torch.no_grad():
                    self.cells[0].usage_ema.mul_(0.95).add_(0.05)
        else:
            k = min(self.top_k_cells, self.num_cells)
            per_sample_top = torch.topk(route_weights, k=k, dim=-1).indices
            top_lists = per_sample_top.detach().cpu().tolist()
            groups: Dict[Tuple[int, ...], List[int]] = {}
            for b_i, pair in enumerate(top_lists):
                groups.setdefault(tuple(int(c) for c in pair), []).append(b_i)

            dominant_pair = max(groups.keys(), key=lambda g: len(groups[g]))
            active_indices = list(dominant_pair)

            if len(groups) == 1:
                primary_idx = dominant_pair[0]
                if k >= 2:
                    secondary_idx = dominant_pair[1]
                    res = self._run_colony_pair(
                        primary_idx, secondary_idx, x, n_vis, loops, attn_mask, summary_idx,
                        route_weights[:, primary_idx : primary_idx + 1],
                        route_weights[:, secondary_idx : secondary_idx + 1],
                        spore_tokens, record_trace, cell_traces, jepa_target,
                        delta_states_pair=in_cell_states, return_states=return_states,
                        last_valid_idx=last_valid_idx,
                        asymmetric_colony=asymmetric_colony,
                        bus_eye=eff_bus_eye,
                    )
                    final_hidden, mid_hidden = res["final_h"], res["mid_h"]
                    jepa_pred = res["jepa_pred"]
                    bus_tokens, emergent_symbols = res["bus_tokens"], res["emergent_symbols"]
                    bus_tokens_b = res.get("bus_tokens_b")
                    bus_commit_loss = res["bus_commit"]
                    ref_loss = res.get("ref_loss", ref_loss)
                    ref_acc = float(res.get("ref_acc", 0.0))
                    concept_target = res.get("concept_target")
                    speaker_cell_idx = int(primary_idx)
                    responder_cell_idx = int(secondary_idx)
                    halt_kl, eff_loops = res["halt_kl"], res["eff_loops"]
                    niche_div_loss = res["niche_div"]
                    social_emp_loss, social_emp_mi = res["social_emp_loss"], res["social_emp_mi"]
                    gaussian_surprisal, learning_progress = res["surprisal"], res["lp"]
                    verifier_logit = res["verifier_logit"]
                    colony_primary_share = res["primary_share"]
                    if return_states and res["cell_states"] is not None:
                        next_cell_states = res["cell_states"]
                else:
                    st_in = in_cell_states.get(primary_idx) if in_cell_states else None
                    out_a = self.cells[primary_idx](
                        x, num_visual_tokens=n_vis, loops=loops, attn_mask=attn_mask,
                        bus_tokens=spore_tokens, record_trace=record_trace, summary_token_idx=summary_idx,
                        add_persona=True, delta_states=st_in, return_delta_states=return_states,
                        last_valid_idx=last_valid_idx,
                    )
                    bus_tokens, emergent_symbols, bus_commit_loss, _ = self.fsq_bus(
                        out_a.cell_summary, vision_encoder=eff_bus_eye, context_seq=out_a.hidden, context_mask=p_chunk_mask
                    )
                    concept_target = out_a.cell_summary.detach()
                    if hasattr(self.fsq_bus, "compute_referential_loss") and bsz >= 2:
                        ref_loss, ref_acc = self.fsq_bus.compute_referential_loss(bus_tokens, concept_target)
                    speaker_cell_idx = int(primary_idx)
                    responder_cell_idx = int(primary_idx)
                    final_hidden, mid_hidden, jepa_pred = out_a.hidden, out_a.mid_hidden, out_a.jepa_pred
                    halt_kl, eff_loops, verifier_logit = out_a.halt_kl_loss, float(out_a.effective_loops.item()), out_a.verifier_logit
                    if jepa_target is not None and out_a.jepa_logvar is not None and out_a.vis_summary is not None:
                        gaussian_surprisal, learning_progress = self.cells[primary_idx].compute_surprisal_and_lp(
                            out_a.vis_summary, out_a.jepa_pred, out_a.jepa_logvar, jepa_target
                        )
                    if record_trace:
                        cell_traces[primary_idx] = out_a.loop_trace
                    if return_states and next_cell_states is not None:
                        next_cell_states[primary_idx] = out_a.delta_states
            else:
                final_parts: List[torch.Tensor] = [torch.empty(0, device=device)] * bsz
                mid_parts: List[torch.Tensor] = [torch.empty(0, device=device)] * bsz
                jepa_parts: List[torch.Tensor] = [torch.empty(0, device=device)] * bsz
                bus_tok_parts: List[torch.Tensor] = [torch.empty(0, device=device)] * bsz
                sym_parts: List[torch.Tensor] = [torch.empty(0, device=device, dtype=torch.long)] * bsz
                ver_parts: List[torch.Tensor] = [torch.empty(0, device=device)] * bsz
                surp_parts: List[Optional[torch.Tensor]] = [None] * bsz
                lp_parts: List[Optional[torch.Tensor]] = [None] * bsz
                halt_acc = torch.zeros((), device=device, dtype=x.dtype)
                commit_acc = torch.zeros((), device=device, dtype=x.dtype)
                niche_acc = torch.zeros((), device=device, dtype=x.dtype)
                semp_acc = torch.zeros((), device=device, dtype=x.dtype)
                eff_acc, mi_acc, share_acc = 0.0, 0.0, 0.0

                for pair, idxs in groups.items():
                    idx_t = torch.tensor(idxs, dtype=torch.long, device=device)
                    frac = len(idxs) / float(bsz)
                    x_g = x.index_select(0, idx_t)
                    sum_g = summary_idx.index_select(0, idx_t)
                    lvi_g = last_valid_idx.index_select(0, idx_t)
                    sp_g = spore_tokens.index_select(0, idx_t) if spore_tokens is not None else None
                    jt_g = jepa_target.index_select(0, idx_t) if jepa_target is not None else None
                    rec_g = record_trace and (0 in idxs)
                    rw_g = route_weights.index_select(0, idx_t)
                    am_g = attn_mask.index_select(0, idx_t) if (attn_mask is not None and attn_mask.ndim == 4) else attn_mask

                    if len(pair) >= 2:
                        res = self._run_colony_pair(
                            pair[0], pair[1], x_g, n_vis, loops, am_g, sum_g,
                            rw_g[:, pair[0] : pair[0] + 1], rw_g[:, pair[1] : pair[1] + 1],
                            sp_g, rec_g, cell_traces, jt_g, last_valid_idx=lvi_g,
                            asymmetric_colony=asymmetric_colony,
                            bus_eye=eff_bus_eye,
                        )
                    else:
                        # Clean single-cell dispatch when top_k_cells == 1 (never indexes pair[1]!)
                        c0 = pair[0]
                        out_g = self.cells[c0](
                            x_g, num_visual_tokens=n_vis, loops=loops, attn_mask=am_g,
                            bus_tokens=sp_g, record_trace=rec_g, summary_token_idx=sum_g,
                            add_persona=True, last_valid_idx=lvi_g,
                        )
                        bt_g, sym_g, bc_g, _ = self.fsq_bus(
                            out_g.cell_summary, vision_encoder=eff_bus_eye, context_seq=out_g.hidden,
                            context_mask=p_chunk_mask.index_select(0, idx_t),
                        )
                        if rec_g:
                            cell_traces[c0] = out_g.loop_trace
                        surp_g, lp_g = None, None
                        if jt_g is not None and out_g.jepa_logvar is not None and out_g.vis_summary is not None:
                            surp_g, lp_g = self.cells[c0].compute_surprisal_and_lp(
                                out_g.vis_summary, out_g.jepa_pred, out_g.jepa_logvar, jt_g
                            )
                        ver_g = (
                            out_g.verifier_logit
                            if out_g.verifier_logit is not None
                            else torch.zeros(x_g.shape[0], device=device, dtype=x.dtype)
                        )
                        res = {
                            "final_h": out_g.hidden,
                            "mid_h": out_g.mid_hidden,
                            "jepa_pred": out_g.jepa_pred,
                            "bus_tokens": bt_g,
                            "emergent_symbols": sym_g,
                            "bus_commit": bc_g,
                            "halt_kl": out_g.halt_kl_loss,
                            "eff_loops": float(out_g.effective_loops.item()),
                            "niche_div": torch.zeros((), device=device, dtype=x.dtype),
                            "social_emp_loss": torch.zeros((), device=device, dtype=x.dtype),
                            "social_emp_mi": 0.0,
                            "surprisal": surp_g,
                            "lp": lp_g,
                            "verifier_logit": ver_g,
                            "primary_share": 1.0,
                        }
                    commit_acc = commit_acc + frac * res["bus_commit"]
                    halt_acc = halt_acc + frac * res["halt_kl"]
                    niche_acc = niche_acc + frac * res["niche_div"]
                    semp_acc = semp_acc + frac * res["social_emp_loss"]
                    eff_acc += frac * res["eff_loops"]
                    mi_acc += frac * res["social_emp_mi"]
                    share_acc += frac * res["primary_share"]

                    for local_i, orig_i in enumerate(idxs):
                        final_parts[orig_i] = res["final_h"][local_i]
                        mid_parts[orig_i] = res["mid_h"][local_i]
                        jepa_parts[orig_i] = res["jepa_pred"][local_i]
                        bus_tok_parts[orig_i] = res["bus_tokens"][local_i]
                        sym_parts[orig_i] = res["emergent_symbols"][local_i]
                        ver_parts[orig_i] = res["verifier_logit"][local_i]
                        if res["surprisal"] is not None:
                            surp_parts[orig_i] = res["surprisal"][local_i]
                            lp_parts[orig_i] = res["lp"][local_i]

                final_hidden = torch.stack(final_parts, dim=0)
                mid_hidden = torch.stack(mid_parts, dim=0)
                jepa_pred = torch.stack(jepa_parts, dim=0)
                bus_tokens = torch.stack(bus_tok_parts, dim=0)
                emergent_symbols = torch.stack(sym_parts, dim=0)
                verifier_logit = torch.stack(ver_parts, dim=0)
                if all(p is not None for p in surp_parts):
                    gaussian_surprisal = torch.stack([p for p in surp_parts if p is not None], dim=0)
                    learning_progress = torch.stack([p for p in lp_parts if p is not None], dim=0)
                bus_commit_loss = commit_acc
                halt_kl = halt_acc
                niche_div_loss = niche_acc
                social_emp_loss = semp_acc
                social_emp_mi = mi_acc
                colony_primary_share = share_acc
                eff_loops = eff_acc

            mean_probs = route_weights.mean(dim=0)
            with torch.no_grad():
                for idx, c in enumerate(self.cells):
                    c.usage_ema.mul_(0.95).add_(0.05 * float(mean_probs[idx].item()))

        # Map chunk thoughts back to byte resolution + apply Epigenetic Mitochondrial Plasmids (active after Endosymbiosis!)
        txt_chunks_final = final_hidden[:, n_vis : n_vis + core_txt.shape[1], :]
        txt_chunks_mid = mid_hidden[:, n_vis : n_vis + core_txt.shape[1], :]
        if len(self.plasmids) > 0:
            txt_chunks_final, _ = self.plasmids.apply_epigenetic_modulation(txt_chunks_final, route_feat)
            txt_chunks_mid, _ = self.plasmids.apply_epigenetic_modulation(txt_chunks_mid, route_feat)

        # H-Net Dechunking back to full byte resolution (100% strictly causal!)
        if pack is not None:
            dec_in = self.hnet_router.dechunk(h_byte, txt_chunks_final, pack)
            mid_byte = self.hnet_router.dechunk(h_byte, txt_chunks_mid, pack)
        else:
            dec_in = txt_chunks_final
            mid_byte = txt_chunks_mid

        # Motor Coda (Causal FlashAttention + Gated DeltaNet!)
        coda_in = mem_states.get("coda") if mem_states else None
        if return_states:
            coda_out, coda_out_states = self._run_shell_blocks(self.coda, dec_in, attn_mask=None, delta_states=coda_in, return_states=True)
        else:
            coda_out = self._run_shell_blocks(self.coda, dec_in, attn_mask=None, delta_states=coda_in, return_states=False)
            coda_out_states = None

        logits = F.linear(self.final_norm(coda_out), self.token_emb.weight)
        mid_logits = F.linear(self.final_norm(mid_byte), self.token_emb.weight)
        mtp_logits = self._compute_mtp_logits(coda_out)

        # Exact Prompt-Response Variational Mutual Information I(Prompt; Response) (+0 extra params!):
        # Aligns the InfoNCE split boundary to `prompt_lens` (when response tokens exist) so every cell in the
        # tissue is mathematically forced to make response representations maximally informative about its SPECIFIC prompt
        # (prevents degenerate prompt-blind prior `P(Y|X) ~= P(Y)`!). Falls back to midpoint on prompt-only sequences.
        pos_b = torch.arange(seq_len, device=device).unsqueeze(0)  # (1, T)
        valid_lens_b = valid_byte_mask.long().sum(dim=1).clamp(min=1)  # (B,)
        mid_split = (valid_lens_b // 2).clamp(min=1)  # (B,)
        if prompt_lens is not None:
            p_l = prompt_lens.to(device).long().clamp(min=1)
            use_prompt_split = (p_l < valid_lens_b)
            eff_split = torch.where(use_prompt_split, p_l, mid_split).unsqueeze(1)
        else:
            eff_split = mid_split.unsqueeze(1)
        first_m = (valid_byte_mask & (pos_b < eff_split)).to(dec_in.dtype).unsqueeze(-1)
        second_m = (valid_byte_mask & (pos_b >= eff_split)).to(coda_out.dtype).unsqueeze(-1)
        mem_sum = (dec_in * first_m).sum(dim=1) / first_m.sum(dim=1).clamp(min=1.0)
        fut_sum = torch.where(
            second_m.sum(dim=1) > 0.5,
            (coda_out * second_m).sum(dim=1) / second_m.sum(dim=1).clamp(min=1.0),
            mem_sum,
        )
        mem_emp_loss, mem_mi_t, _ = self.empowerment.memory_empowerment(mem_sum, fut_sum)
        spore_cand = (
            route_feat.detach(),
            torch.stack([mem_sum.detach(), fut_sum.detach()], dim=1),  # (B, 2, D)
        )

        out_states = (
            {"prelude": pre_out, "cells": next_cell_states, "coda": coda_out_states}
            if return_states
            else None
        )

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
            bus_tokens_b=bus_tokens_b,
            halt_kl_loss=halt_kl,
            effective_loops=eff_loops,
            bus_commit_loss=bus_commit_loss,
            cell_traces=cell_traces,
            mtp_logits=mtp_logits,
            hnet_ratio_loss=hnet_ratio_loss,
            compression_ratio=comp_ratio,
            overflow_pct=overflow_pct,
            niche_div_loss=niche_div_loss,
            social_emp_loss=social_emp_loss,
            social_emp_mi=social_emp_mi,
            mem_emp_loss=mem_emp_loss,
            mem_emp_mi=float(mem_mi_t.item()),
            gaussian_surprisal=gaussian_surprisal,
            learning_progress=learning_progress,
            verifier_logit=verifier_logit,
            colony_primary_share=colony_primary_share,
            spore_candidate=spore_cand,
            mem_states=out_states,
            eq_residual_loss=eq_residual_loss,
            fixed_point_residual=fixed_point_residual,
            tissue_div_loss=tissue_div_loss,
            tissue_streams_out=tissue_streams_out,
            tissue_alive_weights=tissue_alive_weights,
            has_vision_mask=has_vision,
            ref_loss=ref_loss,
            ref_acc=ref_acc,
            concept_target=concept_target,
            speaker_cell_idx=speaker_cell_idx,
            responder_cell_idx=responder_cell_idx,
        )

    def forward_text_only(
        self,
        input_ids: torch.Tensor,
        loops: Optional[int] = None,
        use_eager_cell: bool = False,
        fixed_chunks: Optional[int] = None,
        mem_states: Optional[Dict[str, Any]] = None,
        return_states: bool = False,
    ) -> TextPretrainOutput:
        """
        Blazing-Fast Tokenizer-Free Stage 1 Pretraining Forward Pass:
          - Raw UTF-8 Bytes -> Engram O(1) RAM -> Causal Prelude (FlashAttn + Gated DeltaNet)
          - H-Net Dynamic Byte-Chunking (~4x compression with optional `fixed_chunks` for ZERO torch.compile recompiles!)
          - Deep LoopedCell (mHC 2-stream + Gated DeltaNet + Truncated Loop BPTT)
          - Strictly-Causal H-Net Dechunking -> Motor Coda -> Next-Byte Logits + MTP 2-Step Lookahead!
        """
        bsz, seq_len = input_ids.shape
        device = input_ids.device

        base_txt = self.token_emb(input_ids)
        x_in = base_txt + self.engram_ram(input_ids, base_txt)

        pre_in = mem_states.get("prelude") if mem_states else None
        if return_states:
            h_byte, pre_out = self._run_shell_blocks(self.prelude, x_in, attn_mask=None, delta_states=pre_in, return_states=True)
        else:
            h_byte = self._run_shell_blocks(self.prelude, x_in, attn_mask=None, delta_states=pre_in, return_states=False)
            pre_out = None

        cell0 = getattr(self.cells[0], "_orig_mod", self.cells[0]) if use_eager_cell else self.cells[0]
        cell_in = mem_states.get("cell0") if mem_states else None
        valid_byte_mask = (input_ids != 0)
        valid_byte_mask[:, 0] = True
        last_real_byte = (valid_byte_mask.long().sum(dim=1) - 1).clamp(min=0, max=seq_len - 1)

        if self.use_hnet:
            fb_mask = self._build_structural_boundary_mask(input_ids, self.vocab_size)
            pack = self.hnet_router.chunk(
                h_byte, fixed_chunks=fixed_chunks, valid_mask=valid_byte_mask, force_boundary_mask=fb_mask
            )
            last_real_chunk = pack.chunk_idx.gather(1, last_real_byte.unsqueeze(1)).squeeze(1).clamp(min=0, max=pack.chunks.shape[1] - 1)
            if self.nca_tissue is not None and self.nca_tissue.num_tissue_cells > 1 and not return_states:
                raw_m0 = getattr(self.cells[0], "_orig_mod", self.cells[0])
                out = self.nca_tissue(
                    mother_cell=raw_m0,
                    x_in=pack.chunks,
                    num_visual_tokens=1,
                    loops=loops,
                    attn_mask=None,
                    record_trace=False,
                    last_valid_idx=last_real_chunk,
                )
            else:
                out = cell0(
                    pack.chunks,
                    num_visual_tokens=1,
                    loops=loops,
                    attn_mask=None,
                    record_trace=False,
                    delta_states=cell_in,
                    return_delta_states=return_states,
                    last_valid_idx=last_real_chunk,
                    fast_pretrain=(not return_states),
                )
            dec_in = self.hnet_router.dechunk(h_byte, out.hidden, pack)
            mid_byte = self.hnet_router.dechunk(h_byte, out.mid_hidden, pack)
            hnet_ratio_loss = pack.ratio_loss
            comp_ratio = pack.compression_ratio
            overflow_pct = pack.overflow_pct
        else:
            if self.nca_tissue is not None and self.nca_tissue.num_tissue_cells > 1 and not return_states:
                raw_m0 = getattr(self.cells[0], "_orig_mod", self.cells[0])
                out = self.nca_tissue(
                    mother_cell=raw_m0,
                    x_in=h_byte,
                    num_visual_tokens=1,
                    loops=loops,
                    attn_mask=None,
                    record_trace=False,
                    last_valid_idx=last_real_byte,
                )
            else:
                out = cell0(
                    h_byte,
                    num_visual_tokens=1,
                    loops=loops,
                    attn_mask=None,
                    record_trace=False,
                    delta_states=cell_in,
                    return_delta_states=return_states,
                    last_valid_idx=last_real_byte,
                    fast_pretrain=(not return_states),
                )
            dec_in = out.hidden
            mid_byte = out.mid_hidden
            hnet_ratio_loss = torch.zeros((), device=device, dtype=h_byte.dtype)
            comp_ratio = torch.ones((), device=device, dtype=torch.float32)
            overflow_pct = torch.zeros((), device=device, dtype=torch.float32)

        coda_in = mem_states.get("coda") if mem_states else None
        if return_states:
            coda_out, coda_out_states = self._run_shell_blocks(self.coda, dec_in, attn_mask=None, delta_states=coda_in, return_states=True)
        else:
            coda_out = self._run_shell_blocks(self.coda, dec_in, attn_mask=None, delta_states=coda_in, return_states=False)
            coda_out_states = None

        logits = F.linear(self.final_norm(coda_out), self.token_emb.weight)
        mid_logits = F.linear(self.final_norm(mid_byte), self.token_emb.weight)
        mtp_logits = self._compute_mtp_logits(coda_out)

        half_t = max(1, seq_len // 2)
        mem_sum = dec_in[:, :half_t, :].mean(dim=1)
        fut_sum = coda_out[:, half_t:, :].mean(dim=1) if seq_len > 1 else coda_out[:, 0, :]
        mem_emp_loss, mem_mi_t, _ = self.empowerment.memory_empowerment(mem_sum, fut_sum)

        out_states = (
            {"prelude": pre_out, "cell0": out.delta_states, "coda": coda_out_states}
            if return_states
            else None
        )
        return TextPretrainOutput(
            logits=logits,
            mid_logits=mid_logits,
            mtp_logits=mtp_logits,
            halt_kl_loss=out.halt_kl_loss,
            effective_loops=out.effective_loops,
            hnet_ratio_loss=hnet_ratio_loss,
            compression_ratio=comp_ratio,
            mem_emp_loss=mem_emp_loss,
            mem_emp_mi=mem_mi_t,
            overflow_pct=overflow_pct,
            mem_states=out_states,
            eq_residual_loss=out.eq_residual_loss,
            fixed_point_residual=float(out.fixed_point_residual.mean().item()) if out.fixed_point_residual is not None else 0.0,
            tissue_div_loss=out.tissue_div_loss,
        )

    @torch.no_grad()
    def stream_infinite_text(
        self,
        token_ids: Optional[torch.Tensor] = None,
        segment_len: int = 512,
        loops: Optional[int] = None,
        bud_spores: bool = True,
        *,
        text: Optional[str] = None,
        tokenizer: Any = None,
        window_bytes: Optional[int] = None,
        record_spores: Optional[bool] = None,
    ):
        """
        Process an ARBITRARILY LONG raw UTF-8 sequence (T = 10,000 .. 1,000,000+ bytes!) with CONSTANT O(1) VRAM:
          - Carries exact Gated DeltaNet FP32 memory states across segments.
          - Buds high-Empowerment Episodic Spores into `self.spore_bank` (0 trainable params!).
        Supports two call modes:
          1. Tensor API: `stream_infinite_text(token_ids, segment_len=512, loops=..., bud_spores=True)` -> `(last_logits, states)`
          2. Text API  : `stream_infinite_text(text=..., tokenizer=..., window_bytes=512, loops=..., record_spores=True)` -> `stats dict`
        """
        self.eval()
        device = next(self.parameters()).device
        eff_seg = int(window_bytes if window_bytes is not None else segment_len)
        eff_bud = bool(bud_spores if record_spores is None else record_spores)
        text_mode = token_ids is None

        if text_mode:
            if text is None or tokenizer is None:
                raise ValueError("Provide either `token_ids` tensor or both `text` and `tokenizer`.")
            raw_ids = (
                tokenizer.encode_raw(text)
                if hasattr(tokenizer, "encode_raw")
                else [t for t in tokenizer.encode(text, max_len=max(len(text) + 4, 64), add_bos=False, add_eos=False) if t != tokenizer.PAD_ID]
            )
            if not raw_ids:
                return {"total_bytes": 0, "windows": 0, "spores_budded": 0, "total_spores": len(self.spore_bank)}
            token_ids = torch.tensor([raw_ids], dtype=torch.long, device=device)
        else:
            token_ids = token_ids.to(device)

        total_len = token_ids.shape[1]
        states: Optional[Dict[str, Any]] = None
        last_logits = None
        spores_before = len(self.spore_bank)
        n_windows = 0
        for seg_idx, start in enumerate(range(0, total_len, eff_seg)):
            seg = token_ids[:, start : start + eff_seg]
            out = self.forward_text_only(seg, loops=loops, use_eager_cell=True, mem_states=states, return_states=True)
            states = out.mem_states
            last_logits = out.logits
            n_windows += 1
            if eff_bud and seg.shape[1] >= 16:
                emb = self.token_emb(seg)
                k_vec = emb.mean(dim=1)[0]
                t_toks = torch.stack([emb[:, : seg.shape[1] // 2].mean(dim=1)[0], emb[:, seg.shape[1] // 2 :].mean(dim=1)[0]], dim=0)
                self.spore_bank.maybe_bud_spore(
                    key_vec=k_vec,
                    summary_tokens=t_toks,
                    lp_score=0.5,
                    emp_score=float(out.mem_emp_mi.item()),
                    step=seg_idx,
                    epoch="stream",
                    snippet=f"stream_seg_{seg_idx}",
                )
        if text_mode:
            return {
                "total_bytes": int(total_len),
                "windows": n_windows,
                "spores_budded": len(self.spore_bank) - spores_before,
                "total_spores": len(self.spore_bank),
                "mem_states": states,
            }
        assert last_logits is not None and states is not None
        return last_logits, states

    def compute_response_log_probs(
        self,
        images: torch.Tensor,
        full_ids: torch.Tensor,
        prompt_lens: torch.Tensor,
        pad_id: int,
        loops: Optional[int] = None,
        return_tokens: bool = False,
        return_verifier: bool = False,
    ):
        inp = full_ids[:, :-1]
        tgt = full_ids[:, 1:]
        out = self.forward(images=images, input_ids=inp, loops=loops, prompt_lens=prompt_lens)
        log_p = F.log_softmax(out.logits.float(), dim=-1)
        tok_lp = log_p.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)

        bsz, seq_m1 = tgt.shape
        pos = torch.arange(seq_m1, device=tgt.device).unsqueeze(0)
        start = (prompt_lens.to(tgt.device).long() - 1).clamp(min=0).unsqueeze(1)
        resp_mask = ((pos >= start) & (tgt != pad_id)).float()

        seq_lp = (tok_lp * resp_mask).sum(dim=1) / resp_mask.sum(dim=1).clamp(min=1.0)
        probs = log_p.exp()
        tok_ent = -(probs * log_p).sum(dim=-1)
        mean_ent = (tok_ent * resp_mask).sum() / resp_mask.sum().clamp(min=1.0)
        if return_verifier and return_tokens:
            return seq_lp, mean_ent, tok_lp, resp_mask, out.verifier_logit
        if return_tokens:
            return seq_lp, mean_ent, tok_lp, resp_mask
        return seq_lp, mean_ent

    @torch.no_grad()
    def _forward_decode_step_cached(
        self,
        input_ids: torch.Tensor,
        cached_vis: torch.Tensor,
        prompt_lens: torch.Tensor,
        loops: Optional[int],
        forced_cell_idx: Optional[int],
        record_trace: bool,
        latent_steps: int,
        cache: Dict[str, Any],
        eq_breadth: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        Exact Prompt + Chunk-Level Core Cache for Autoregressive Decoding (ZERO approximation!):
          - `prelude` and `hnet_router.chunk` are strictly causal, so when a newly generated byte
            does NOT open a new H-Net boundary (`b_bound[:, -1] == 0`), `pack.chunks` is bit-for-bit
            identical to the previous step -> reuses cached `z_chunks` directly through `dechunk + coda`,
            skipping Router, Spores, EmergentBus, Eye, and ALL 24-48 recurrent Colony loops (~3-5x faster!).
          - Even on chunk-boundary misses, prompt-invariant `route_weights` and `spore_tokens` are reused
            from step 0 (exact because `prompt_lens` prefix never changes before sliding-window wrap!).
        Returns `(logits_last_step [B, V], meta_dict)`.
        """
        bsz, seq_len = input_ids.shape
        device = input_ids.device

        base_txt = self.token_emb(input_ids)
        txt_in = base_txt + self.engram_ram(input_ids, base_txt)
        h_byte = self._run_shell_blocks(self.prelude, txt_in, attn_mask=None, return_states=False)

        valid_byte_mask = (input_ids != 0)
        valid_byte_mask[:, 0] = True
        fb_mask = self._build_structural_boundary_mask(input_ids, self.vocab_size)
        pack = (
            self.hnet_router.chunk(h_byte, valid_mask=valid_byte_mask, force_boundary_mask=fb_mask)
            if self.use_hnet
            else None
        )

        # Exact Chunk-Cache Hit: appended 1 byte with NO new chunk boundary anywhere in batch!
        can_reuse_core = (
            pack is not None
            and "z_chunks" in cache
            and latent_steps == 0
            and not record_trace
            and cache.get("seq_len", -1) + 1 == seq_len
            and cache.get("m_chunks", -1) == pack.chunks.shape[1]
            and bool((pack.b_bound[:, -1] < 0.5).all().item())
        )
        if can_reuse_core and pack is not None:
            dec_in = self.hnet_router.dechunk(h_byte, cache["z_chunks"], pack)
            coda_out = self._run_shell_blocks(self.coda, dec_in, attn_mask=None, return_states=False)
            logits_last = F.linear(self.final_norm(coda_out[:, -1:, :]), self.token_emb.weight).squeeze(1)
            cache["seq_len"] = seq_len
            cache["hits"] = int(cache.get("hits", 0)) + 1
            return logits_last, cache["meta"]

        # Chunk-Cache Miss (step 0, new H-Net chunk opened, or H-Net off): run Colony on chunks
        core_txt = pack.chunks if pack is not None else h_byte
        n_vis = cached_vis.shape[1]
        has_vis_dec = cached_vis.detach().abs().amax(dim=(1, 2)) > 1e-4
        jepa_current = cache.get("jepa_current")
        if jepa_current is None:
            jepa_current = cached_vis.mean(dim=1)
            cache["jepa_current"] = jepa_current

        core_txt_run = core_txt
        m_len = core_txt_run.shape[1]
        x = torch.cat([cached_vis, core_txt_run], dim=1)
        attn_mask = self._build_multimodal_mask(n_vis, m_len, device, has_vision=has_vis_dec)

        p_end_byte = (prompt_lens.to(device).long() - 1).clamp(min=0, max=seq_len - 1)
        last_real_byte = (valid_byte_mask.long().sum(dim=1) - 1).clamp(min=0, max=seq_len - 1)
        if pack is not None:
            p_end_chunk = pack.chunk_idx.gather(1, p_end_byte.unsqueeze(1)).squeeze(1).clamp(min=0, max=m_len - 1)
            last_real_chunk = pack.chunk_idx.gather(1, last_real_byte.unsqueeze(1)).squeeze(1).clamp(min=0, max=m_len - 1)
        else:
            p_end_chunk = p_end_byte.clamp(min=0, max=m_len - 1)
            last_real_chunk = last_real_byte.clamp(min=0, max=m_len - 1)
        summary_idx = n_vis + p_end_chunk
        last_valid_idx = n_vis + last_real_chunk

        # Prompt-invariant Router & Spore retrieval (exact reuse when prompt prefix hasn't wrapped!)
        wrapped = cache.get("seq_len", 0) >= seq_len and "route_weights" in cache
        if "route_weights" not in cache or wrapped:
            byte_pos = torch.arange(seq_len, device=device).unsqueeze(0)
            p_mask = ((byte_pos <= p_end_byte.unsqueeze(1)) & valid_byte_mask).to(h_byte.dtype).unsqueeze(-1)
            prompt_ctx_mean = (h_byte * p_mask).sum(dim=1) / p_mask.sum(dim=1).clamp(min=1.0)
            vis_rw = 0.25 * has_vis_dec.to(h_byte.dtype).unsqueeze(-1)
            route_feat = vis_rw * jepa_current + (1.0 - vis_rw) * prompt_ctx_mean
            route_weights = F.softmax(self.router(route_feat)[:, : self.num_cells], dim=-1)
            spore_tokens = (
                self.spore_bank.retrieve_spores(route_feat, top_k=2, min_sim=0.30)
                if len(self.spore_bank) > 0
                else None
            )
            cache["route_feat"] = route_feat
            cache["route_weights"] = route_weights
            cache["spore_tokens"] = spore_tokens
        else:
            route_feat = cache["route_feat"]
            route_weights = cache["route_weights"]
            spore_tokens = cache["spore_tokens"]

        cell_traces: Dict[int, List[LoopStepTrace]] = {}
        emergent_symbols: Optional[torch.Tensor] = None
        bus_tokens: Optional[torch.Tensor] = None
        bus_tokens_b: Optional[torch.Tensor] = None
        colony_primary_share = 1.0
        active_indices: List[int] = [0]
        fp_residual_val = 0.0
        fp_residual_per_sample: Optional[List[float]] = None
        tissue_alive_shares: Optional[List[float]] = None
        speaker_cell_idx: int = 0
        responder_cell_idx: int = 0
        eff_bus_eye_dec = self.vision_encoder if bool(has_vis_dec.any().item()) else None
        pos_dec_all = torch.arange(x.shape[1], device=device).unsqueeze(0)
        p_dec_mask = (pos_dec_all >= n_vis) & (pos_dec_all <= summary_idx.long().clamp(min=n_vis, max=x.shape[1] - 1).unsqueeze(1))

        if self.nca_tissue is not None:
            raw_m0 = getattr(self.cells[0], "_orig_mod", self.cells[0])
            eff_b = int(eq_breadth) if eq_breadth is not None else int(getattr(self, "eq_breadth", 1))
            ftc = (
                int(forced_cell_idx)
                if (forced_cell_idx is not None and 0 <= int(forced_cell_idx) < self.nca_tissue.num_tissue_cells)
                else None
            )
            cached_mid_ws = None if (wrapped or record_trace) else cache.get("tissue_mid_ws")
            if eff_b > 1 and bsz == 1:
                out_c = self.nca_tissue.forward_with_breadth(
                    mother_cell=raw_m0,
                    x_in=x,
                    num_visual_tokens=n_vis,
                    loops=loops,
                    attn_mask=attn_mask,
                    bus_tokens=spore_tokens,
                    summary_token_idx=summary_idx,
                    add_persona=True,
                    last_valid_idx=last_valid_idx,
                    eq_breadth=eff_b,
                    forced_tissue_cell=ftc,
                    fsq_bus=self.fsq_bus,
                    vision_encoder=eff_bus_eye_dec,
                    record_trace=record_trace,
                )
            else:
                out_c = self.nca_tissue(
                    mother_cell=raw_m0,
                    x_in=x,
                    num_visual_tokens=n_vis,
                    loops=loops,
                    attn_mask=attn_mask,
                    bus_tokens=spore_tokens,
                    record_trace=record_trace,
                    summary_token_idx=summary_idx,
                    add_persona=True,
                    last_valid_idx=last_valid_idx,
                    forced_tissue_cell=ftc,
                    fsq_bus=self.fsq_bus if cached_mid_ws is None else None,
                    vision_encoder=eff_bus_eye_dec,
                    override_mid_bus=cached_mid_ws,
                )
            if out_c.mid_bus_tokens is not None:
                bus_tokens = out_c.mid_bus_tokens
                bus_tokens_b = out_c.mid_bus_tokens_b
                emergent_symbols = out_c.mid_emergent_symbols
                speaker_cell_idx = int(out_c.speaker_cell_idx)
                responder_cell_idx = int(out_c.responder_cell_idx)
                cache["bus_tokens"] = bus_tokens
                cache["bus_tokens_b"] = bus_tokens_b
                cache["emergent_symbols"] = emergent_symbols
                cache["speaker_cell_idx"] = speaker_cell_idx
                cache["responder_cell_idx"] = responder_cell_idx
                cache["tissue_mid_ws"] = (
                    torch.cat([bus_tokens, bus_tokens_b], dim=1) if bus_tokens_b is not None else bus_tokens
                )
            elif "bus_tokens" not in cache or record_trace:
                bus_tokens, emergent_symbols, _, _ = self.fsq_bus(
                    out_c.cell_summary, vision_encoder=eff_bus_eye_dec, context_seq=out_c.hidden, context_mask=p_dec_mask
                )
                cache["bus_tokens"] = bus_tokens
                cache["emergent_symbols"] = emergent_symbols
            else:
                bus_tokens = cache["bus_tokens"]
                bus_tokens_b = cache.get("bus_tokens_b")
                emergent_symbols = cache["emergent_symbols"]
                speaker_cell_idx = int(cache.get("speaker_cell_idx", 0))
                responder_cell_idx = int(cache.get("responder_cell_idx", 0))
            final_hidden = out_c.hidden
            jepa_pred = out_c.jepa_pred
            verifier_logit = out_c.verifier_logit
            active_indices = [ftc] if ftc is not None else list(range(self.nca_tissue.num_tissue_cells))
            if out_c.fixed_point_residual is not None:
                fp_residual_val = float(out_c.fixed_point_residual.mean().item())
                fp_residual_per_sample = [round(float(v), 4) for v in out_c.fixed_point_residual.mean(dim=-1).cpu().tolist()]
            if out_c.tissue_alive_weights is not None:
                tissue_alive_shares = [
                    round(float(v), 3)
                    for v in out_c.tissue_alive_weights[0, :, n_vis:].float().mean(dim=-1).cpu().tolist()
                ]
            if record_trace:
                cell_traces[0] = out_c.loop_trace
        elif forced_cell_idx is not None or self.num_cells == 1:
            c_idx = forced_cell_idx if forced_cell_idx is not None else 0
            out_c = self.cells[c_idx](
                x, num_visual_tokens=n_vis, loops=loops, attn_mask=attn_mask,
                bus_tokens=spore_tokens, record_trace=record_trace, summary_token_idx=summary_idx,
                add_persona=True, last_valid_idx=last_valid_idx,
            )
            if "bus_tokens" not in cache or record_trace:
                bus_tokens, emergent_symbols, _, _ = self.fsq_bus(
                    out_c.cell_summary, vision_encoder=eff_bus_eye_dec, context_seq=out_c.hidden, context_mask=p_dec_mask
                )
                cache["bus_tokens"] = bus_tokens
                cache["emergent_symbols"] = emergent_symbols
            else:
                bus_tokens = cache["bus_tokens"]
                emergent_symbols = cache["emergent_symbols"]
            speaker_cell_idx = c_idx
            responder_cell_idx = c_idx
            final_hidden = out_c.hidden
            jepa_pred = out_c.jepa_pred
            verifier_logit = out_c.verifier_logit
            if out_c.fixed_point_residual is not None:
                fp_residual_val = float(out_c.fixed_point_residual.mean().item())
                fp_residual_per_sample = [round(float(v), 4) for v in out_c.fixed_point_residual.mean(dim=-1).cpu().tolist()]
            active_indices = [c_idx]
            if record_trace:
                cell_traces[c_idx] = out_c.loop_trace
        else:
            k = min(self.top_k_cells, self.num_cells)
            top_cells = torch.topk(route_weights[:1], k=k, dim=-1).indices[0].detach().cpu().tolist()
            active_indices = [int(c) for c in top_cells]
            if k >= 2:
                p_idx, s_idx = active_indices[0], active_indices[1]
                ws_cache = None if (wrapped or record_trace) else cache.get("colony_workspace")
                res = self._run_colony_pair(
                    p_idx, s_idx, x, n_vis, loops, attn_mask, summary_idx,
                    route_weights[:, p_idx : p_idx + 1], route_weights[:, s_idx : s_idx + 1],
                    spore_tokens, record_trace, cell_traces, None, last_valid_idx=last_valid_idx,
                    cached_workspace=ws_cache,
                    bus_eye=eff_bus_eye_dec,
                )
                speaker_cell_idx = int(p_idx)
                responder_cell_idx = int(s_idx)
                if ws_cache is None:
                    cache["colony_workspace"] = {
                        "workspace": res["workspace"],
                        "bt_a": res["bus_tokens"],
                        "bt_b": res["bus_tokens_b"],
                        "sym_a": res["emergent_symbols"],
                    }
                final_hidden = res["final_h"]
                jepa_pred = res["jepa_pred"]
                bus_tokens = res["bus_tokens"]
                bus_tokens_b = res.get("bus_tokens_b")
                emergent_symbols = res["emergent_symbols"]
                verifier_logit = res["verifier_logit"]
                colony_primary_share = res["primary_share"]
            else:
                p_idx = active_indices[0]
                out_c = self.cells[p_idx](
                    x, num_visual_tokens=n_vis, loops=loops, attn_mask=attn_mask,
                    bus_tokens=spore_tokens, record_trace=record_trace, summary_token_idx=summary_idx,
                    add_persona=True, last_valid_idx=last_valid_idx,
                )
                if "bus_tokens" not in cache or record_trace or wrapped:
                    bus_tokens, emergent_symbols, _, _ = self.fsq_bus(out_c.cell_summary, vision_encoder=self.vision_encoder)
                    cache["bus_tokens"] = bus_tokens
                    cache["emergent_symbols"] = emergent_symbols
                else:
                    bus_tokens = cache["bus_tokens"]
                    emergent_symbols = cache["emergent_symbols"]
                final_hidden = out_c.hidden
                jepa_pred = out_c.jepa_pred
                verifier_logit = out_c.verifier_logit
                if record_trace:
                    cell_traces[p_idx] = out_c.loop_trace

        txt_chunks_final = final_hidden[:, n_vis : n_vis + core_txt.shape[1], :]
        if len(self.plasmids) > 0:
            txt_chunks_final, _ = self.plasmids.apply_epigenetic_modulation(txt_chunks_final, route_feat)

        dec_in = self.hnet_router.dechunk(h_byte, txt_chunks_final, pack) if pack is not None else txt_chunks_final
        coda_out = self._run_shell_blocks(self.coda, dec_in, attn_mask=None, return_states=False)
        logits_last = F.linear(self.final_norm(coda_out[:, -1:, :]), self.token_emb.weight).squeeze(1)

        meta = {
            "active_cells": active_indices,
            "colony_primary_share": colony_primary_share,
            "verifier_logit": verifier_logit,
            "emergent_symbols": emergent_symbols,
            "bus_tokens": bus_tokens,
            "bus_tokens_b": bus_tokens_b,
            "cell_traces": cell_traces,
            "jepa_pred": jepa_pred,
            "fixed_point_residual": fp_residual_val,
            "fixed_point_residual_per_sample": fp_residual_per_sample,
            "tissue_alive_shares": tissue_alive_shares,
            "speaker_cell_idx": speaker_cell_idx,
            "responder_cell_idx": responder_cell_idx,
        }
        if pack is not None:
            cache["z_chunks"] = txt_chunks_final
            cache["m_chunks"] = pack.chunks.shape[1]
        else:
            cache.pop("z_chunks", None)
        cache["seq_len"] = seq_len
        cache["meta"] = meta
        cache["misses"] = int(cache.get("misses", 0)) + 1
        return logits_last, meta

    @torch.no_grad()
    def measure_causal_bus_kl(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        prompt_lens: Optional[torch.Tensor] = None,
        loops: Optional[int] = None,
        asymmetric_colony: bool = True,
    ) -> float:
        """
        Confound-free Counterfactual Causal Bus KL Diagnostic (nats):
        Measures how much Listener cells' Round-2 output distribution actually changes when Speaker's emergent bus
        message is replaced by a rolled/zeroed counterfactual message! Works on BOTH 8-cell NCA Tissue & Colony!
        (0.0 = listeners ignore the bus; > 0.02 = genuine causal inter-cellular listening!)
        """
        has_nca_multi = (self.nca_tissue is not None) and (self.nca_tissue.num_tissue_cells >= 2)
        if (not has_nca_multi) and (self.num_cells < 2):
            return 0.0
        was_training = self.training
        self.eval()
        try:
            device = input_ids.device
            bsz, seq_len = input_ids.shape
            vis_tokens, has_vis = self._encode_retinal_tokens(images)
            n_vis = vis_tokens.shape[1]
            eff_eye = self.vision_encoder if bool(has_vis.any().item()) else None
            base_txt = self.token_emb(input_ids)
            h_byte = self._run_shell_blocks(self.prelude, base_txt + self.engram_ram(input_ids, base_txt), attn_mask=None)
            vm = (input_ids != 0)
            vm[:, 0] = True
            fbm_kl = self._build_structural_boundary_mask(input_ids, self.vocab_size)
            pack = self.hnet_router.chunk(h_byte, valid_mask=vm, force_boundary_mask=fbm_kl) if self.use_hnet else None
            core_txt = pack.chunks if pack is not None else h_byte
            m_len = core_txt.shape[1]
            x = torch.cat([vis_tokens, core_txt], dim=1)
            attn_mask = self._build_multimodal_mask(n_vis, m_len, device, has_vision=has_vis)

            p_end_byte = (prompt_lens.to(device).long() - 1).clamp(min=0, max=seq_len - 1) if prompt_lens is not None else torch.full((bsz,), seq_len - 1, dtype=torch.long, device=device)
            p_end_chunk = pack.chunk_idx.gather(1, p_end_byte.unsqueeze(1)).squeeze(1).clamp(min=0, max=m_len - 1) if pack is not None else p_end_byte.clamp(min=0, max=m_len - 1)
            summary_idx = n_vis + p_end_chunk
            total_l = loops if loops is not None else self.default_loops

            if has_nca_multi and self.nca_tissue is not None:
                raw_m0 = getattr(self.cells[0], "_orig_mod", self.cells[0])
                out_real = self.nca_tissue(
                    mother_cell=raw_m0, x_in=x, num_visual_tokens=n_vis, loops=total_l, attn_mask=attn_mask,
                    summary_token_idx=summary_idx, add_persona=True, fsq_bus=self.fsq_bus, vision_encoder=eff_eye,
                )
                if out_real.mid_bus_tokens is None:
                    return 0.0
                ws_real = (
                    torch.cat([out_real.mid_bus_tokens, out_real.mid_bus_tokens_b], dim=1)
                    if out_real.mid_bus_tokens_b is not None
                    else out_real.mid_bus_tokens
                )
                ws_cf = ws_real.roll(shifts=1, dims=0) if bsz >= 2 else torch.zeros_like(ws_real)
                out_cf = self.nca_tissue(
                    mother_cell=raw_m0, x_in=x, num_visual_tokens=n_vis, loops=total_l, attn_mask=attn_mask,
                    summary_token_idx=summary_idx, add_persona=True, fsq_bus=self.fsq_bus, vision_encoder=eff_eye,
                    override_mid_bus=ws_cf,
                )
                l_real = F.linear(self.final_norm(out_real.hidden[:, n_vis:, :]), self.token_emb.weight).float()
                l_cf = F.linear(self.final_norm(out_cf.hidden[:, n_vis:, :]), self.token_emb.weight).float()
                p_real = F.softmax(l_real, dim=-1)
                kl = (p_real * (F.log_softmax(l_real, dim=-1) - F.log_softmax(l_cf, dim=-1))).sum(dim=-1).mean()
                return round(float(kl.clamp(min=0.0).item()), 6)

            x_b = x
            if asymmetric_colony and x.shape[1] > n_vis + 2:
                pos = torch.arange(x.shape[1], device=device).unsqueeze(0)
                in_prompt = (pos > n_vis) & (pos <= summary_idx.unsqueeze(1))
                hide_odd = ((pos - n_vis) % 2) == 1
                x_b = x * (~(in_prompt & hide_odd)).to(x.dtype).unsqueeze(-1)

            mid_l = max(1, total_l // 2)
            out_a1 = self.cells[0](x, num_visual_tokens=n_vis, loops=total_l, attn_mask=attn_mask, summary_token_idx=summary_idx, start_loop=0, end_loop=mid_l, add_persona=True)
            out_b1 = self.cells[1](x_b, num_visual_tokens=n_vis, loops=total_l, attn_mask=attn_mask, summary_token_idx=summary_idx, start_loop=0, end_loop=mid_l, add_persona=True)
            bt_a, _, _, _ = self.fsq_bus(out_a1.cell_summary, vision_encoder=eff_eye)
            bt_b, _, _, _ = self.fsq_bus(out_b1.cell_summary, vision_encoder=eff_eye)

            ws_real = torch.cat([bt_a, bt_b], dim=1)
            bt_a_cf = bt_a.roll(shifts=1, dims=0) if bsz >= 2 else torch.zeros_like(bt_a)
            ws_cf = torch.cat([bt_a_cf, bt_b], dim=1)

            out_b2_real = self.cells[1](x_b, num_visual_tokens=n_vis, loops=total_l, attn_mask=attn_mask, bus_tokens=ws_real, summary_token_idx=summary_idx, start_loop=mid_l, end_loop=total_l, init_streams=out_b1.streams_out, add_persona=True)
            out_b2_cf = self.cells[1](x_b, num_visual_tokens=n_vis, loops=total_l, attn_mask=attn_mask, bus_tokens=ws_cf, summary_token_idx=summary_idx, start_loop=mid_l, end_loop=total_l, init_streams=out_b1.streams_out, add_persona=True)

            l_real = F.linear(self.final_norm(out_b2_real.hidden[:, n_vis:, :]), self.token_emb.weight).float()
            l_cf = F.linear(self.final_norm(out_b2_cf.hidden[:, n_vis:, :]), self.token_emb.weight).float()
            p_real = F.softmax(l_real, dim=-1)
            log_p_real = F.log_softmax(l_real, dim=-1)
            log_p_cf = F.log_softmax(l_cf, dim=-1)
            kl = (p_real * (log_p_real - log_p_cf)).sum(dim=-1).mean()
            return round(float(kl.clamp(min=0.0).item()), 6)
        finally:
            if was_training:
                self.train()

    @torch.no_grad()
    def generate_text_continuation(
        self,
        prompt: str,
        tokenizer,
        max_new_tokens: int = 96,
        loops: Optional[int] = None,
        temperature: float = 0.75,
        repetition_penalty: float = 1.15,
    ) -> str:
        """Sample fluent UTF-8 continuation during Stage 1 Pretraining with exact H-Net chunk-core caching."""
        self.eval()
        device = next(self.parameters()).device
        raw_ids = (
            tokenizer.encode_raw(prompt)
            if hasattr(tokenizer, "encode_raw")
            else [t for t in tokenizer.encode(prompt, max_len=self.max_seq_len, add_bos=False, add_eos=False) if t != tokenizer.PAD_ID]
        )
        seq = [tokenizer.BOS_ID] + list(raw_ids)
        prompt_len = len(seq)
        cell0 = getattr(self.cells[0], "_orig_mod", self.cells[0])

        cached_z_chunks: Optional[torch.Tensor] = None
        cached_m: int = -1
        cached_len: int = -1

        for _ in range(max_new_tokens):
            ctx = seq[-self.max_seq_len :]
            inp = torch.tensor([ctx], dtype=torch.long, device=device)
            if self.use_hnet:
                base_txt = self.token_emb(inp)
                h_byte = self._run_shell_blocks(self.prelude, base_txt + self.engram_ram(inp, base_txt), attn_mask=None)
                vm = (inp != 0)
                vm[:, 0] = True
                fbm_gen = self._build_structural_boundary_mask(inp, self.vocab_size)
                pack = self.hnet_router.chunk(h_byte, valid_mask=vm, force_boundary_mask=fbm_gen)
                if (
                    cached_z_chunks is not None
                    and cached_len + 1 == len(ctx)
                    and pack.chunks.shape[1] == cached_m
                    and float(pack.b_bound[0, -1].item()) < 0.5
                ):
                    z_chunks = cached_z_chunks
                else:
                    if self.nca_tissue is not None and self.nca_tissue.num_tissue_cells > 1:
                        out_c = self.nca_tissue(
                            mother_cell=cell0,
                            x_in=pack.chunks,
                            num_visual_tokens=1,
                            loops=loops,
                            attn_mask=None,
                            record_trace=False,
                        )
                    else:
                        out_c = cell0(pack.chunks, num_visual_tokens=1, loops=loops, attn_mask=None, record_trace=False)
                    z_chunks = out_c.hidden
                    cached_z_chunks = z_chunks
                    cached_m = pack.chunks.shape[1]
                cached_len = len(ctx)
                dec_in = self.hnet_router.dechunk(h_byte, z_chunks, pack)
                coda_out = self._run_shell_blocks(self.coda, dec_in, attn_mask=None)
                last_logits = F.linear(self.final_norm(coda_out[:, -1:, :]), self.token_emb.weight)[0, 0]
            else:
                out = self.forward_text_only(inp, loops=loops, use_eager_cell=True)
                last_logits = out.logits[0, -1]

            step_logits = self._apply_repetition_penalty(
                last_logits,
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
        pred_ctrl = self.vocal_tract.predict_controls(self.final_norm(out.hidden))
        pred_wave = self.vocal_tract.synthesize_waveform(pred_ctrl)

        tgt_ctrls = torch.stack(
            [text_to_target_controls(t[:max_vocal_frames], seq_len=seq_len, device=device) for t in texts],
            dim=0,
        )
        ctrl_loss = F.smooth_l1_loss(pred_ctrl, tgt_ctrls)

        synth_tgt_wave = self.vocal_tract.synthesize_waveform(tgt_ctrls).detach()
        if real_target_waves is not None:
            s_len = pred_wave.shape[1]
            tgt_waves_list = []
            for i, rw in enumerate(real_target_waves):
                if rw is not None and rw.numel() >= 512:
                    w = rw.to(device)
                    w = F.pad(w, (0, s_len - w.numel())) if w.numel() < s_len else w[:s_len]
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
        _, seq_len = trans_input_ids.shape
        device = trans_input_ids.device
        txt_tokens = self.token_emb(trans_input_ids)
        causal_mask = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device))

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
        adjusted = logits_1d.clone()
        if block_tokens:
            for bt in block_tokens:
                if 0 <= bt < adjusted.shape[0]:
                    adjusted[bt] = float("-inf")
        if not recent_tokens:
            return adjusted

        # Ban 4+ identical consecutive bytes/tokens (allows valid 'll', 'oo', '1000' while killing 'vvvvvv'!)
        if len(recent_tokens) >= 3 and recent_tokens[-1] == recent_tokens[-2] == recent_tokens[-3]:
            tok = recent_tokens[-1]
            if 0 <= tok < adjusted.shape[0]:
                adjusted[tok] = float("-inf")

        if adjusted.shape[0] <= 512:
            # EXACT Byte-Level Multi-Character N-Gram Loop Penalty (ZERO single-byte penalty!):
            # Normal English repeats ' ', 'e', 't', 'a', 'o', 'i', 'n' 3-6x in 20 bytes; penalizing single-byte
            # frequency destroys grammar and forces rare consonant word-salad. Instead, detect EXACT repeated
            # multi-byte suffixes (n = 5, 8, 12, 16) and penalize ONLY the exact continuation byte that loops!
            window = recent_tokens[-96:]
            w_len = len(window)
            if w_len >= 6 and penalty > 1.0:
                pen_scale = max(0.5, min(2.0, (penalty - 1.0) / 0.12))
                for n, base_pen in ((16, 6.0), (12, 3.8), (8, 2.2), (5, 1.2)):
                    if w_len <= n:
                        continue
                    suf = window[-n:]
                    match_counts: Dict[int, int] = {}
                    for i in range(0, w_len - n):
                        if window[i : i + n] == suf:
                            nxt = window[i + n]
                            match_counts[nxt] = match_counts.get(nxt, 0) + 1
                    for nxt, m_cnt in match_counts.items():
                        if 0 <= nxt < adjusted.shape[0]:
                            if n >= 8 and m_cnt >= 2:
                                adjusted[nxt] = float("-inf")
                            else:
                                adjusted[nxt] = adjusted[nxt] - (base_pen * pen_scale * min(m_cnt, 3))
            return adjusted

        # Legacy BPE token-level repetition penalty (vocab > 512 where tokens are whole words/subwords)
        window = recent_tokens[-24:]
        counts: Dict[int, int] = {}
        for tok in window:
            counts[tok] = counts.get(tok, 0) + 1
        for tok, cnt in counts.items():
            if 0 <= tok < adjusted.shape[0] and cnt >= 2:
                eff_cnt = min(cnt - 1, 4)
                if adjusted[tok] > 0:
                    adjusted[tok] = adjusted[tok] / (penalty ** eff_cnt)
                else:
                    adjusted[tok] = adjusted[tok] * (penalty ** eff_cnt)
                adjusted[tok] = adjusted[tok] - 0.08 * eff_cnt
        return adjusted

    @torch.no_grad()
    def translate_fsq_with_broca(
        self,
        bus_tokens: Optional[torch.Tensor],
        tokenizer: SymbolTokenizer,
        max_new_tokens: int = 80,
        loops: Optional[int] = None,
        repetition_penalty: float = 1.15,
    ) -> str:
        if bus_tokens is None:
            return "(no emergent bus tokens)"
        self.eval()
        device = next(self.parameters()).device
        bt = bus_tokens[:1].to(device)

        prompt_ids = tokenizer.encode("<TRANS>", max_len=self.max_seq_len, add_bos=True, add_eos=False)
        seq = [tok for tok in prompt_ids if tok != tokenizer.PAD_ID]
        prompt_len = len(seq)

        broca_loops = min(3, loops if loops is not None else self.default_loops)
        for step_i in range(max_new_tokens):
            if len(seq) >= self.max_seq_len:
                break
            inp = torch.tensor([seq], dtype=torch.long, device=device)
            logits = self.forward_broca_translate(bt, inp, loops=broca_loops)
            block = {tokenizer.PAD_ID, tokenizer.BOS_ID}
            if step_i < 6:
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
    def _sample_adaptive_token(logits_1d: torch.Tensor, phase: str = "ans", temp_mult: float = 1.0) -> Tuple[int, float]:
        raw_probs = F.softmax(logits_1d, dim=-1)
        p_max = float(raw_probs.max().item())
        safe_log = torch.where(raw_probs > 1e-9, raw_probs.clamp_min(1e-9).log(), torch.zeros_like(raw_probs))
        entropy = float(-(raw_probs * safe_log).sum().item())
        h_sqrt = math.sqrt(max(entropy, 0.0))

        t_eff = max(0.05, min(0.85, p_max * h_sqrt * (0.45 if phase == "think" else 0.90) * float(temp_mult)))
        if t_eff <= 0.10 or p_max >= 0.92:
            return int(logits_1d.argmax(dim=-1).item()), t_eff

        probs = F.softmax(logits_1d / t_eff, dim=-1)
        min_p = 0.12 if phase == "think" else 0.08
        keep = probs >= (probs.max() * min_p)
        if int(keep.sum().item()) <= 1:
            return int(logits_1d.argmax(dim=-1).item()), t_eff
        filtered = torch.where(keep, probs, torch.zeros_like(probs))
        filtered = filtered / filtered.sum().clamp_min(1e-9)
        return int(torch.multinomial(filtered, 1).item()), t_eff

    @staticmethod
    def _sample_next_token(logits_1d: torch.Tensor, temperature: float = 0.55, top_p: float = 0.90) -> int:
        if temperature <= 1e-4:
            return int(logits_1d.argmax(dim=-1).item())
        probs = F.softmax(logits_1d / temperature, dim=-1)
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        cutoff = cum_probs > top_p
        cutoff[0] = False
        sorted_probs[cutoff] = 0.0
        sorted_probs = sorted_probs / sorted_probs.sum().clamp_min(1e-9)
        choice = int(torch.multinomial(sorted_probs, 1).item())
        return int(sorted_idx[choice].item())

    @torch.no_grad()
    def generate_with_reasoning(
        self,
        image: torch.Tensor,
        prompt: str,
        tokenizer: SymbolTokenizer,
        max_new_tokens: int = 180,
        loops: Optional[int] = None,
        forced_cell_idx: Optional[int] = None,
        include_broca: bool = True,
        repetition_penalty: float = 1.12,
        temperature: Optional[float] = None,
        top_p: float = 0.90,
        stream_callback: Optional[Callable[[str, object], None]] = None,
        latent_steps: Optional[int] = None,
        inhibited_token_ids: Optional[set[int]] = None,
        eq_breadth: Optional[int] = None,
        temp_mult: float = 1.0,
    ) -> Dict[str, object]:
        """Generate structured `<THINK>...</THINK><ANS>...</ANS>` with exact Prompt+Chunk Cache & causal COCONUT."""
        self.eval()
        device = next(self.parameters()).device
        img = image.unsqueeze(0).to(device) if image.dim() == 3 else image.to(device)

        cached_vis, _ = self._encode_retinal_tokens(img)
        jepa_vec = cached_vis.mean(dim=1).squeeze(0).detach().cpu()

        # Byte sequences are ~3.5-4x longer than BPE; scale max_new_tokens gracefully for byte codec
        eff_max_new = max_new_tokens if self.vocab_size == BYTE_VOCAB_SIZE else min(max_new_tokens, 96)
        prompt_ids = tokenizer.encode(prompt, max_len=max(32, self.max_seq_len - 32), add_bos=True, add_eos=False)
        seq = [tok for tok in prompt_ids if tok != tokenizer.PAD_ID] or [tokenizer.BOS_ID]
        # Strictly-causal train-aligned COCONUT <LATENT> slots right after prompt (+0 extra params!)
        eff_lat = self.train_latent_steps if latent_steps is None else max(0, min(int(latent_steps), 4))
        lat_tid = getattr(tokenizer, "latent_id", tokenizer.special_tags.get("<LATENT>"))
        if eff_lat > 0 and lat_tid is not None and len(seq) + eff_lat < self.max_seq_len - 16:
            seq.extend([int(lat_tid)] * eff_lat)
        prompt_len = len(seq)

        think_id = tokenizer.special_tags["<THINK>"]
        end_think_id = tokenizer.special_tags["</THINK>"]
        ans_id = tokenizer.special_tags["<ANS>"]
        end_ans_id = tokenizer.end_ans_id

        base_block = {tokenizer.PAD_ID, tokenizer.BOS_ID, tokenizer.SEP_ID}
        for tag_name in (
            "<MEM>", "</MEM>", "<ERR>", "</ERR>", "<LANG>", "<MATH>", "<PHYS>",
            "<BIO>", "<CS>", "<PROOF>", "<EQ>", "<CODE>", "<LEAN>", "<TRANS>", "<LATENT>",
        ):
            tid = tokenizer.special_tags.get(tag_name)
            if tid is not None:
                base_block.add(tid)

        first_step_traces: Dict[int, List[LoopStepTrace]] = {}
        last_symbols: Optional[List[int]] = None
        last_bus_tokens: Optional[torch.Tensor] = None
        last_bus_tokens_b: Optional[torch.Tensor] = None
        first_jepa_pred: Optional[torch.Tensor] = None
        last_verifier_prob: float = 0.5
        last_colony_share: float = 1.0
        last_fp_residual: float = 0.0
        last_tissue_shares: Optional[List[float]] = None
        last_speaker_idx: int = 0
        last_responder_idx: int = 0
        active_cells: List[int] = [0]

        phase = "pre"
        think_tokens = 0
        ans_tokens = 0
        avail_budget = max(16, min(eff_max_new, self.max_seq_len - prompt_len))
        max_think_tokens = min(140 if self.vocab_size == BYTE_VOCAB_SIZE else 44, max(24, avail_budget // 2 - 4))
        streamed_think_len = 0
        streamed_ans_len = 0
        adaptive_temps: List[float] = []

        def _flush_stream() -> None:
            nonlocal streamed_think_len, streamed_ans_len
            if stream_callback is None:
                return
            partial = tokenizer.decode(seq[prompt_len:], skip_special=False)
            cur_think, cur_ans = tokenizer.split_reasoning_and_answer(partial)
            if phase == "think" and len(cur_think) > streamed_think_len:
                stream_callback("think", cur_think[streamed_think_len:])
                streamed_think_len = len(cur_think)
            elif phase == "ans" and len(cur_ans) > streamed_ans_len:
                stream_callback("answer", cur_ans[streamed_ans_len:])
                streamed_ans_len = len(cur_ans)

        decode_cache: Dict[str, Any] = {}
        for step_i in range(eff_max_new):
            if len(seq) >= self.max_seq_len:
                # Sliding infinite-context fallback: carry recent window seamlessly!
                seq = [tokenizer.BOS_ID] + seq[-(self.max_seq_len - 1) :]
                decode_cache.clear()
            if phase == "think" and think_tokens >= max_think_tokens:
                _flush_stream()
                seq.append(end_think_id)
                if stream_callback is not None:
                    stream_callback("phase", "end_think")
                seq.append(ans_id)
                phase = "ans"
                if stream_callback is not None:
                    stream_callback("phase", "answer")
                continue

            if phase == "between":
                seq.append(ans_id)
                phase = "ans"
                if stream_callback is not None:
                    stream_callback("phase", "answer")
                continue

            inp = torch.tensor([seq], dtype=torch.long, device=device)
            logits_last, meta = self._forward_decode_step_cached(
                input_ids=inp,
                cached_vis=cached_vis,
                prompt_lens=torch.tensor([min(prompt_len, len(seq))], dtype=torch.long, device=device),
                loops=loops,
                forced_cell_idx=forced_cell_idx,
                record_trace=(step_i == 0),
                latent_steps=0,
                cache=decode_cache,
                eq_breadth=eq_breadth if (step_i == 0) else 1,
            )
            active_cells = meta["active_cells"]
            last_colony_share = float(meta["colony_primary_share"])
            last_fp_residual = float(meta.get("fixed_point_residual", 0.0))
            if meta.get("tissue_alive_shares") is not None:
                last_tissue_shares = meta["tissue_alive_shares"]
            if meta["verifier_logit"] is not None:
                last_verifier_prob = float(torch.sigmoid(meta["verifier_logit"][0]).item())
            if meta["emergent_symbols"] is not None:
                raw_syms = meta["emergent_symbols"][0].detach().cpu().tolist()
                last_symbols = [int(s) for s in raw_syms if int(s) >= 0]
                last_bus_tokens = meta["bus_tokens"]
                last_bus_tokens_b = meta.get("bus_tokens_b")
                last_speaker_idx = int(meta.get("speaker_cell_idx", active_cells[0] if active_cells else 0))
                last_responder_idx = int(meta.get("responder_cell_idx", active_cells[1] if len(active_cells) >= 2 else last_speaker_idx))
            if step_i == 0:
                first_step_traces = meta["cell_traces"]
                first_jepa_pred = meta["jepa_pred"][0].detach().cpu()
                if stream_callback is not None:
                    ut = self.fsq_bus.render_utterance(last_symbols or []) if hasattr(self.fsq_bus, "render_utterance") else {}
                    liv_0 = (
                        self.fsq_bus.decode_living_utterance(
                            last_bus_tokens, self.token_emb.weight, tokenizer, coda_fn=self.run_arcuate_coda
                        )
                        if (last_bus_tokens is not None and hasattr(self.fsq_bus, "decode_living_utterance"))
                        else ""
                    )
                    stream_callback(
                        "meta",
                        {
                            "loop_traces": first_step_traces,
                            "active_cells": active_cells,
                            "fsq_symbols": last_symbols or [],
                            "emergent": ut,
                            "living_utterance": liv_0,
                            "language_stage": getattr(self.fsq_bus, "language_stage", "proto"),
                            "speaker_cell_idx": last_speaker_idx,
                            "responder_cell_idx": last_responder_idx,
                            "fixed_point_residual": round(last_fp_residual, 4),
                            "tissue_alive_shares": last_tissue_shares,
                        },
                    )

            block = set(base_block)
            if phase == "pre":
                block.update({end_think_id, end_ans_id})
                if step_i == 0:
                    block.add(tokenizer.EOS_ID)
            elif phase == "think":
                block.update({think_id, ans_id, end_ans_id, tokenizer.EOS_ID})
                if think_tokens < 4:
                    block.add(end_think_id)
            elif phase == "ans":
                block.update({think_id, end_think_id, ans_id})
                if ans_tokens < 2:
                    block.update({end_ans_id, tokenizer.EOS_ID})

            step_logits = self._apply_repetition_penalty(
                logits_last[0], seq[prompt_len:], penalty=repetition_penalty, block_tokens=block
            )
            # Biological Lateral Inhibition (ACC Backtracking): suppress opening tokens of dead branches!
            if inhibited_token_ids and phase == "think" and think_tokens < 6:
                for itok in inhibited_token_ids:
                    if 0 <= itok < step_logits.shape[0]:
                        step_logits[itok] = step_logits[itok] - 1.5
            if temperature is None or temperature < 0.0:
                next_tok, eff_t = self._sample_adaptive_token(step_logits, phase=phase, temp_mult=temp_mult)
                adaptive_temps.append(eff_t)
            else:
                step_temp = (temperature * 0.40) if (phase == "think" and temperature > 0.0) else temperature
                next_tok = self._sample_next_token(step_logits, temperature=step_temp * float(temp_mult) if step_temp > 0.0 else 0.0, top_p=top_p)
            if next_tok == tokenizer.EOS_ID:
                break
            seq.append(next_tok)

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
            self.translate_fsq_with_broca(last_bus_tokens, tokenizer, max_new_tokens=72, loops=loops, repetition_penalty=repetition_penalty)
            if include_broca
            else ""
        )
        emergent_info = (
            self.fsq_bus.render_utterance(last_symbols or [])
            if hasattr(self.fsq_bus, "render_utterance")
            else {"ids": last_symbols or [], "script": str(last_symbols), "phonetic": "", "active_vocab": 256}
        )

        living_utt_a = (
            self.fsq_bus.decode_living_utterance(
                last_bus_tokens, self.token_emb.weight, tokenizer, coda_fn=self.run_arcuate_coda
            )
            if (last_bus_tokens is not None and hasattr(self.fsq_bus, "decode_living_utterance"))
            else ""
        )
        living_utt_b = (
            self.fsq_bus.decode_living_utterance(
                last_bus_tokens_b, self.token_emb.weight, tokenizer, coda_fn=self.run_arcuate_coda
            )
            if (last_bus_tokens_b is not None and hasattr(self.fsq_bus, "decode_living_utterance"))
            else ""
        )
        debate_lines: List[str] = []
        if self.nca_tissue is not None and self.nca_tissue.num_tissue_cells >= 2 and (living_utt_a or living_utt_b):
            spk_c = max(0, min(last_speaker_idx, self.nca_tissue.num_tissue_cells - 1))
            rsp_c = max(0, min(last_responder_idx, self.nca_tissue.num_tissue_cells - 1))
            s0_name = self.nca_tissue.cell_specialties[spk_c]
            s1_name = self.nca_tissue.cell_specialties[rsp_c]
            debate_lines.append(f"TissueCell {spk_c} ({s0_name}) proposes: \"{living_utt_a}\"")
            if living_utt_b and rsp_c != spk_c:
                debate_lines.append(f"TissueCell {rsp_c} ({s1_name}) responds: \"{living_utt_b}\"")
        elif len(active_cells) >= 2 and (living_utt_a or living_utt_b):
            c0_name = self.cells[active_cells[0]].specialty if active_cells[0] < len(self.cells) else "cell"
            c1_name = self.cells[active_cells[1]].specialty if active_cells[1] < len(self.cells) else "cell"
            debate_lines.append(f"Cell {active_cells[0]} ({c0_name}) proposes: \"{living_utt_a}\"")
            debate_lines.append(f"Cell {active_cells[1]} ({c1_name}) responds: \"{living_utt_b}\"")

        return {
            "raw": raw_tagged,
            "gen_ids": gen_ids,
            "thinking": thinking,
            "answer": answer,
            "fsq_symbols": last_symbols or [],
            "emergent_script": emergent_info.get("script", ""),
            "emergent_phonetic": emergent_info.get("phonetic", ""),
            "emergent_vocab": emergent_info.get("active_vocab", 256),
            "living_utterance": living_utt_a,
            "responder_utterance": living_utt_b,
            "speaker_cell_idx": last_speaker_idx,
            "responder_cell_idx": last_responder_idx,
            "language_stage": getattr(self.fsq_bus, "language_stage", "proto"),
            "debate_transcript": debate_lines,
            "broca_translation": broca_en,
            "active_cells": active_cells,
            "loop_traces": first_step_traces,
            "jepa_vec": jepa_vec,
            "jepa_pred": first_jepa_pred,
            "verifier_prob": round(last_verifier_prob, 3),
            "colony_primary_share": round(last_colony_share, 3),
            "fixed_point_residual": round(last_fp_residual, 4),
            "tissue_alive_shares": last_tissue_shares,
            "avg_adaptive_temp": (sum(adaptive_temps) / len(adaptive_temps)) if adaptive_temps else None,
        }

    @torch.no_grad()
    def generate_batch_rollouts(
        self,
        image: torch.Tensor,
        prompt: str,
        tokenizer: SymbolTokenizer,
        num_rollouts: int = 4,
        max_new_tokens: int = 160,
        loops: Optional[int] = None,
        repetition_penalty: float = 1.10,
        temps: Optional[Sequence[float]] = None,
        forced_cell_idx: Optional[int] = None,
    ) -> List[Dict[str, object]]:
        """VRAM-Safe Batched Parallel Rollouts with Self-Verifier Confidence Scores (powers GRPO & Best-of-N!)."""
        self.eval()
        g = max(1, min(int(num_rollouts), 16))
        device = next(self.parameters()).device
        img = image.unsqueeze(0).to(device) if image.dim() == 3 else image.to(device)

        cached_vis_1, _ = self._encode_retinal_tokens(img)
        jepa_vec = cached_vis_1.mean(dim=1).squeeze(0).detach().cpu()
        cached_vis = cached_vis_1.expand(g, -1, -1).contiguous()

        eff_max_new = max_new_tokens if self.vocab_size == BYTE_VOCAB_SIZE else min(max_new_tokens, 80)
        prompt_ids = tokenizer.encode(prompt, max_len=max(32, self.max_seq_len - 32), add_bos=True, add_eos=False)
        base_prompt = [tok for tok in prompt_ids if tok != tokenizer.PAD_ID] or [tokenizer.BOS_ID]
        lat_tid = getattr(tokenizer, "latent_id", tokenizer.special_tags.get("<LATENT>"))
        if self.train_latent_steps > 0 and lat_tid is not None and len(base_prompt) + self.train_latent_steps < self.max_seq_len - 16:
            base_prompt.extend([int(lat_tid)] * self.train_latent_steps)
        prompt_len = len(base_prompt)

        think_id = tokenizer.special_tags["<THINK>"]
        end_think_id = tokenizer.special_tags["</THINK>"]
        ans_id = tokenizer.special_tags["<ANS>"]
        end_ans_id = tokenizer.end_ans_id

        base_block = {tokenizer.PAD_ID, tokenizer.BOS_ID, tokenizer.SEP_ID}
        for tag_name in (
            "<MEM>", "</MEM>", "<ERR>", "</ERR>", "<LANG>", "<MATH>", "<PHYS>",
            "<BIO>", "<CS>", "<PROOF>", "<EQ>", "<CODE>", "<LEAN>", "<TRANS>", "<LATENT>",
        ):
            tid = tokenizer.special_tags.get(tag_name)
            if tid is not None:
                base_block.add(tid)

        if temps is not None and len(temps) >= g:
            roll_temps = [float(temps[i]) for i in range(g)]
        else:
            roll_temps = [0.0 if i == 0 else min(0.85, 0.35 + 0.12 * i) for i in range(g)]

        seqs: List[List[int]] = [list(base_prompt) for _ in range(g)]
        finished = [False] * g
        phases = ["pre"] * g
        think_cnt = [0] * g
        ans_cnt = [0] * g
        avail_budget = max(16, min(eff_max_new, self.max_seq_len - prompt_len))
        max_think_tokens = min(120 if self.vocab_size == BYTE_VOCAB_SIZE else 40, max(20, avail_budget // 2 - 4))
        plens_t = torch.full((g,), prompt_len, dtype=torch.long, device=device)

        last_symbols: List[List[int]] = [[] for _ in range(g)]
        verifier_probs: List[float] = [0.5] * g
        fp_residuals: List[float] = [0.0] * g
        active_cells: List[int] = [0]

        decode_cache: Dict[str, Any] = {}
        for step_i in range(eff_max_new):
            if all(finished) or (prompt_len + step_i) >= self.max_seq_len:
                break
            inp = torch.tensor(seqs, dtype=torch.long, device=device)
            step_logits_b, meta = self._forward_decode_step_cached(
                input_ids=inp,
                cached_vis=cached_vis,
                prompt_lens=plens_t,
                loops=loops,
                forced_cell_idx=forced_cell_idx,
                record_trace=False,
                latent_steps=0,
                cache=decode_cache,
            )
            active_cells = meta["active_cells"]
            if meta["verifier_logit"] is not None:
                verifier_probs = torch.sigmoid(meta["verifier_logit"]).detach().cpu().tolist()
            if meta.get("fixed_point_residual_per_sample") is not None:
                fp_residuals = list(meta["fixed_point_residual_per_sample"])
            if step_i == 0 and meta["emergent_symbols"] is not None:
                sym_mat = meta["emergent_symbols"].detach().cpu().tolist()
                last_symbols = [[int(s) for s in row if int(s) >= 0] for row in sym_mat]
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
                    if think_cnt[b_i] < 4:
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
                    "verifier_prob": round(float(verifier_probs[b_i]), 3),
                    "fixed_point_residual": round(float(fp_residuals[b_i]), 4) if b_i < len(fp_residuals) else 0.0,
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
        max_new_tokens: int = 180,
        loops: Optional[int] = None,
        include_broca: bool = True,
    ) -> Dict[str, object]:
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

        prev_ans = str(gen1["answer"])[:24]
        short_err = note1[:32]
        reflect_prompt = f"<ERR>{prev_ans}|{short_err}</ERR>{base_prompt}"
        deeper_loops = min(self.max_loops, (loops if loops is not None else self.default_loops) + 2)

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
