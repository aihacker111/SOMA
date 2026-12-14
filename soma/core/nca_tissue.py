"""SOMA v3.3 Two-Scale Equilibrium Neural Cellular Tissue (arXiv:2605.21488 + arXiv:2609.36126).

Grows a single pretrained Language Cell 0 organically into a K-cell (1 -> 8+) decentralized
Neural Cellular Automata (NCA) Language Tissue within <= 5,000,000 total organism parameters:

  1. Two-Scale Biological Architecture:
       - Micro (inside each cell): shares Mother Cell 0's pretrained FlashAttention + Gated DeltaNet
         trunk so every newborn cell immediately inherits fluent 1D long-range English comprehension.
       - Macro (across cells): each budded daughter owns a private SwiGLU specialization core,
         private sensory lens, Morphogen DNA, and local sparse tissue connectivity (`deg <= 4`).

  2. Exact Zero-Disruption Budding Theorem:
       - Newborn daughter `out_gate = 0`, `in_up = 0`, `persona = 0`, and `perc_proj = 0`.
       - At the exact instant of budding (`eval()`, `noise = 0`), every cell trajectory equals
         Mother Cell 0 identically -> `max|logits_tissue - logits_cell0| == 0.0` (zero English shock!).
       - From Step 1 of training, randomized Stream-1 noise + distinct orthogonal Morphogen DNA +
         distinct random SwiGLU weights break symmetry cleanly with rich gradients to ALL cells!

  3. Strictly-Causal Local Tissue Perception & Interaction (ZERO future-byte leakage!):
       - Per-chunk Morphogen affinity `A_{ij}(c)` over local sparse neighbors `j in N(i)` ONLY at chunk `c`:
           Diffusion D_i(c) = sum_{j in N(i)} A_{ij}(c) H_j(c)
           Laplacian L_i(c) = D_i(c) - H_i(c)   (detects inter-cell disagreement at chunk c!)
       - Asynchronous stochastic firing (train) + Adaptive Local Idling (eval).
       - Notch-Delta Lateral Inhibition (edge-wise cosine repulsion) + Alive Load-Balance.
       - Decentralized Alive Consensus Readout: each cell votes per-chunk with `alive_i(c)`!

  4. Equilibrium Attractor Scaling (arXiv:2605.21488) + NCA Replay & Self-Healing (arXiv:2609.36126):
       - Autonomous fixed-point contraction loss + arbitrary depth extrapolation (`T = 8..128+`).
       - Test-time Breadth Scaling (`eq_breadth > 1`) with NCA Niche-Capped Diversity Pruning.
       - Paired `TissueReplayPool` with mid-rollout cell-knockout damage for genuine Self-Healing!
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cell import (
    CellOutput,
    LoopedCell,
    LoopStepTrace,
    RMSNorm,
    _build_rope_cache,
    _sinkhorn_knopp_2x2,
)
from .genome import describe_temperament


def build_local_tissue_graph(num_cells: int, max_degree: int = 4) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Construct a sparse, strictly local biological tissue graph G = (V, E) with degree <= `max_degree`:
      - K == 1 : self-isolated stem cell (no neighbor edges).
      - K == 2 : mutual pair (0 <-> 1).
      - K >= 3 : Small-world biological cortex — daughters `1..K-1` form a closed ring (`left`, `right`)
                 plus connect to Mother hub `0`; Mother `0` connects to up to `max_degree` evenly spaced
                 anchor daughters on the ring (diameter <= 2, degree <= 4).
    Returns:
        neighbor_idx  : LongTensor (K, deg)
        neighbor_mask : BoolTensor (K, deg) — True for real edges, False for padding slots.
    """
    k = max(1, int(num_cells))
    if k == 1:
        return torch.zeros((1, 1), dtype=torch.long), torch.zeros((1, 1), dtype=torch.bool)
    if k == 2:
        return (
            torch.tensor([[1], [0]], dtype=torch.long),
            torch.tensor([[True], [True]], dtype=torch.bool),
        )

    deg = min(max(2, int(max_degree)), k - 1)
    adj: List[List[int]] = [[] for _ in range(k)]

    # Mother 0 connects to up to `deg` evenly spaced daughters around the ring
    n_d = k - 1
    if n_d <= deg:
        adj[0] = list(range(1, k))
    else:
        anchors = sorted({1 + int(round(i * (n_d - 1) / max(deg - 1, 1))) for i in range(deg)})
        for extra in range(1, k):
            if len(anchors) >= deg:
                break
            if extra not in anchors:
                anchors.append(extra)
        adj[0] = anchors[:deg]

    # Daughters form a local ring + connect to Mother 0
    for d_idx in range(1, k):
        left = k - 1 if d_idx == 1 else d_idx - 1
        right = 1 if d_idx == k - 1 else d_idx + 1
        nbs = [0]
        if left != d_idx and left not in nbs:
            nbs.append(left)
        if right != d_idx and right not in nbs:
            nbs.append(right)
        adj[d_idx] = nbs[:deg]

    idx_t = torch.zeros((k, deg), dtype=torch.long)
    mask_t = torch.zeros((k, deg), dtype=torch.bool)
    for node_i, nbs in enumerate(adj):
        for slot_j, nb in enumerate(nbs):
            idx_t[node_i, slot_j] = nb
            mask_t[node_i, slot_j] = True
    return idx_t, mask_t


def _make_orthogonal_dna(num_rows: int, dim: int, seed: int = 1337) -> torch.Tensor:
    """Create unit-norm mutually distinct chemical morphogen DNA vectors for tissue cells."""
    gen = torch.Generator()
    gen.manual_seed(seed)
    raw = torch.randn((max(num_rows, dim), dim), generator=gen, dtype=torch.float32)
    q, _ = torch.linalg.qr(raw)
    if num_rows <= dim:
        return F.normalize(q[:num_rows], dim=-1)
    # If more cells than morph_dim, cycle with deterministic perturbations
    extra = F.normalize(torch.randn((num_rows - dim, dim), generator=gen, dtype=torch.float32), dim=-1)
    return torch.cat([F.normalize(q[:dim], dim=-1), extra], dim=0)


class NCALanguageTissue(nn.Module):
    """
    Two-Scale Equilibrium Neural Cellular Automata (NCA) Language Tissue:
      - Grows smoothly from 1 pretrained Mother Cell 0 -> K (up to 12) specialized Language cells.
      - Runs ALL K cells in ONE batched FlashAttention pass + ONE batched einsum SwiGLU pass!
      - Strictly causal per-chunk Laplacian diffusion, asynchronous firing, self-healing knockout,
        Notch-Delta lateral inhibition, and decentralized Alive Consensus readout!
    """

    def __init__(
        self,
        d_model: int = 224,
        niche_mlp: int = 320,
        num_cells: int = 1,
        max_tissue_cells: int = 8,
        morph_dim: int = 32,
        lens_rank: int = 24,
        max_degree: int = 4,
        async_fire_prob: float = 0.78,
        knockout_prob: float = 0.15,
        eq_noise_std: float = 0.12,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.niche_mlp = int(niche_mlp)
        self.max_tissue_cells = max(1, int(max_tissue_cells))
        self.morph_dim = int(morph_dim)
        self.lens_rank = max(8, int(lens_rank))
        self.max_degree = max(2, int(max_degree))
        self.async_fire_prob = max(0.35, min(1.0, float(async_fire_prob)))
        self.knockout_prob = max(0.0, min(0.5, float(knockout_prob)))
        self.eq_noise_std = max(0.0, float(eq_noise_std))

        # Shared NCA Local Perception & Coupling Engine (~110K params for d=224!)
        self.morph_proj = nn.Linear(self.d_model, self.morph_dim, bias=False)
        self.morph_q = nn.Linear(self.morph_dim, self.morph_dim, bias=False)
        self.morph_k = nn.Linear(self.morph_dim, self.morph_dim, bias=False)
        nn.init.normal_(self.morph_proj.weight, mean=0.0, std=0.02)
        nn.init.orthogonal_(self.morph_q.weight, gain=1.0)
        nn.init.orthogonal_(self.morph_k.weight, gain=1.0)

        self.perc_norm = RMSNorm(self.d_model)
        # ZERO-INITIALIZED for exact Zero-Disruption Budding Theorem!
        self.perc_proj = nn.Linear(2 * self.d_model, self.d_model, bias=False)
        nn.init.zeros_(self.perc_proj.weight)

        # Decentralized per-chunk Alive / Confidence consensus head
        self.alive_head = nn.Linear(self.d_model + self.morph_dim, 1)
        nn.init.normal_(self.alive_head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.alive_head.bias)

        # ZERO-INITIALIZED Inter-Cellular Emergent Bus Coupling Gate (Exact Zero-Disruption Budding!):
        # Broadcasts mid-loop Speaker/Responder discrete messages into Round-2 NCA loops via shared `bus_cross_attn`.
        self.bus_broadcast_gate = nn.Parameter(torch.zeros(self.d_model))

        # Initialize tissue population (1 = Mother only; >1 = Mother + K-1 specialized daughters)
        k0 = max(1, min(int(num_cells), self.max_tissue_cells))
        self.num_tissue_cells: int = k0
        self.cell_specialties: List[str] = ["broca_mother"] + [f"nca_lang_{i}" for i in range(1, k0)]

        dna_init = _make_orthogonal_dna(k0, self.morph_dim, seed=1337)
        self.morphogen_dna = nn.Parameter(dna_init)
        alive_b = torch.zeros(k0, dtype=torch.float32)
        alive_b[0] = 0.25
        self.alive_bias = nn.Parameter(alive_b)

        # Batched private specialization cores for daughters 1..K-1 (0 params when K == 1!)
        n_d = max(0, k0 - 1)
        self._init_daughter_tensors(n_d)

        nb_idx, nb_mask = build_local_tissue_graph(k0, max_degree=self.max_degree)
        self.register_buffer("neighbor_idx", nb_idx)
        self.register_buffer("neighbor_mask", nb_mask)
        self.register_buffer("cell_usage_ema", torch.full((k0,), 1.0 / float(k0), dtype=torch.float32))
        self.register_buffer("cell_atp", torch.ones(k0, dtype=torch.float32))
        # Per-cell 4D Biological Temperament DNA `[curiosity, empowerment, precision, skepticism]` (+0 trainable params!)
        self.register_buffer("cell_temperament_dna", self._init_temperament_dna(k0))
        self.register_buffer("last_residual_ema", torch.tensor(0.0, dtype=torch.float32))
        self._last_bud_remap: List[Tuple[nn.Parameter, nn.Parameter]] = []

    @staticmethod
    def _init_temperament_dna(k: int, seed: int = 1337) -> torch.Tensor:
        """Create distinct evolutionary Temperament DNA `[curiosity, empowerment, precision, skepticism]` per tissue cell."""
        gen = torch.Generator()
        gen.manual_seed(seed)
        dna = torch.full((k, 4), 0.55, dtype=torch.float32)
        for idx in range(k):
            if idx == 0:
                # Mother root starts balanced with slight communication & precision poise
                dna[0] = torch.tensor([0.55, 0.62, 0.60, 0.48], dtype=torch.float32)
            else:
                # Complementary evolutionary cognitive archetypes + stochastic Darwinian variation!
                bias = torch.zeros(4, dtype=torch.float32)
                bias[(idx - 1) % 4] = 0.28
                noise = torch.randn(4, generator=gen, dtype=torch.float32) * 0.12
                dna[idx] = (0.52 + bias + noise).clamp(0.15, 1.45)
        return dna

    def cell_cognitive_profile(self, cell_idx: int) -> Tuple[Dict[str, float], str, float, int]:
        """
        Return `(temperament_dict, archetype_label, sampling_temp_mult, deliberation_loop_delta)` derived purely
        from TissueCell `cell_idx`'s biological Temperament DNA (0 hardcoded rules, 0 extra trainable params!).
        """
        cid = max(0, min(int(cell_idx), self.num_tissue_cells - 1))
        dna_row = self.cell_temperament_dna[cid]
        t_map, arch = describe_temperament(dna_row)
        curiosity = float(t_map["curiosity"])
        empowerment = float(t_map["empowerment"])
        precision = float(t_map["precision"])
        skepticism = float(t_map["skepticism"])
        # High curiosity explores wider entropy; high precision sharpens distribution
        temp_mult = round(max(0.65, min(1.35, 1.0 + 0.35 * (curiosity - precision))), 3)
        # High skepticism deliberates deeper (+loops); high empowerment speaks more fluidly
        loop_delta = max(-4, min(8, int(round((skepticism - empowerment) * 6.0))))
        return t_map, arch, temp_mult, loop_delta

    @torch.no_grad()
    def step_tissue_metabolism(
        self,
        alive_weights: Optional[torch.Tensor],
        lm_loss: float,
        lp_val: float,
        emp_mi: float,
    ) -> List[float]:
        """Update per-cell biological ATP energy weighted by each TissueCell's alive contribution & Temperament DNA."""
        k = self.num_tissue_cells
        if alive_weights is not None and alive_weights.ndim == 3 and alive_weights.shape[1] == k:
            shares = alive_weights.detach().float().mean(dim=(0, 2)).to(self.cell_atp.device)
        else:
            shares = self.cell_usage_ema.detach().float().to(self.cell_atp.device)
        fit = math.exp(-min(max(float(lm_loss), 0.0), 8.0))
        dna = self.cell_temperament_dna.float().to(self.cell_atp.device)
        # Temperament-modulated reward sensitivity: curiosity values LP, empowerment values MI, precision values fitness
        cur_w = dna[:, 0]
        emp_w = dna[:, 1]
        prec_w = dna[:, 2]
        gain = (0.04 * prec_w * fit + 0.03 * cur_w * max(0.0, float(lp_val)) + 0.015 * emp_w * min(float(emp_mi), 3.0))
        # Active leaders earn proportionally more ATP; basal metabolic cost keeps inactive cells hungry!
        rel_share = (shares * float(k)).clamp(0.25, 2.5)
        delta = rel_share * gain - 0.025
        self.cell_atp.add_(delta.to(self.cell_atp.dtype)).clamp_(0.20, 2.50)
        self.cell_atp[0].clamp_(min=0.50)
        return [round(float(v), 3) for v in self.cell_atp.detach().cpu().tolist()]

    def _init_daughter_tensors(self, n_d: int) -> None:
        self.d_norm_w = nn.Parameter(torch.ones(n_d, self.d_model))
        w_gate = torch.empty(n_d, self.d_model, self.niche_mlp)
        w_up = torch.empty(n_d, self.d_model, self.niche_mlp)
        w_down = torch.empty(n_d, self.niche_mlp, self.d_model)
        in_down = torch.empty(n_d, self.d_model, self.lens_rank)
        if n_d > 0:
            scale_in = 1.0 / math.sqrt(self.d_model)
            scale_out = 1.0 / math.sqrt(self.niche_mlp)
            for i in range(n_d):
                nn.init.normal_(w_gate[i], mean=0.0, std=scale_in * 0.5)
                nn.init.normal_(w_up[i], mean=0.0, std=scale_in * 0.5)
                nn.init.normal_(w_down[i], mean=0.0, std=scale_out * 0.5)
                nn.init.normal_(in_down[i], mean=0.0, std=scale_in * 0.5)
        self.d_w_gate = nn.Parameter(w_gate)
        self.d_w_up = nn.Parameter(w_up)
        self.d_w_down = nn.Parameter(w_down)
        self.d_in_down = nn.Parameter(in_down)
        # ZERO-INIT output gates & lens_up & persona -> Exact Zero-Disruption Budding!
        self.d_in_up = nn.Parameter(torch.zeros(n_d, self.lens_rank, self.d_model))
        self.d_out_gate = nn.Parameter(torch.zeros(n_d, self.d_model))
        self.d_persona = nn.Parameter(torch.zeros(n_d, self.d_model))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def projected_parameters_at(self, target_cells: int) -> int:
        """Exact parameter count if tissue grows to `target_cells` cells (for <= 5M hard-cap checks!)."""
        shared = (
            self.morph_proj.weight.numel()
            + self.morph_q.weight.numel()
            + self.morph_k.weight.numel()
            + self.perc_norm.weight.numel()
            + self.perc_proj.weight.numel()
            + self.alive_head.weight.numel()
            + self.alive_head.bias.numel()
            + self.bus_broadcast_gate.numel()
        )
        tc = max(1, int(target_cells))
        per_cell_meta = self.morph_dim + 1  # morphogen_dna + alive_bias
        per_daughter = (
            self.d_model
            + 3 * self.d_model * self.niche_mlp
            + 2 * self.d_model * self.lens_rank
            + 2 * self.d_model
        )
        return shared + tc * per_cell_meta + max(0, tc - 1) * per_daughter

    @torch.no_grad()
    def bud_cell(self, specialty: Optional[str] = None) -> int:
        """
        Morphogenetic Zero-Disruption Budding: grow the tissue from K -> K + 1 cells while
        preserving 100% of existing cells' weights and keeping initial output identical to before!
        Returns the new cell index `K`.
        """
        if self.num_tissue_cells >= self.max_tissue_cells:
            return self.num_tissue_cells - 1
        device = self.morph_proj.weight.device
        dtype = self.morph_proj.weight.dtype
        new_idx = self.num_tissue_cells
        new_k = new_idx + 1
        spec = specialty or f"nca_lang_{new_idx}"

        # Construct a new Morphogen DNA vector orthogonal to existing cells' DNA!
        existing_dna = self.morphogen_dna.data.float()
        cand = torch.randn(self.morph_dim, device=device, dtype=torch.float32)
        for row in existing_dna:
            r_n = F.normalize(row, dim=0)
            cand = cand - torch.dot(cand, r_n) * r_n
        if cand.norm().item() < 1e-4:
            cand = torch.randn(self.morph_dim, device=device, dtype=torch.float32)
        new_dna = F.normalize(cand, dim=0).to(dtype).unsqueeze(0)

        # Snapshot old Parameter handles BEFORE expansion so optimizer inherits 100% of surviving daughters'
        # AdamW momentum & second-moment states (Biological Zero-Amnesia Mitotic State Inheritance!).
        old_params: Dict[str, nn.Parameter] = {
            "morphogen_dna": self.morphogen_dna,
            "alive_bias": self.alive_bias,
            "d_norm_w": self.d_norm_w,
            "d_w_gate": self.d_w_gate,
            "d_w_up": self.d_w_up,
            "d_w_down": self.d_w_down,
            "d_in_down": self.d_in_down,
            "d_in_up": self.d_in_up,
            "d_out_gate": self.d_out_gate,
            "d_persona": self.d_persona,
        }

        self.morphogen_dna = nn.Parameter(torch.cat([self.morphogen_dna.data, new_dna], dim=0))
        self.alive_bias = nn.Parameter(
            torch.cat([self.alive_bias.data, torch.zeros(1, device=device, dtype=self.alive_bias.dtype)], dim=0)
        )

        # Append one freshly initialized daughter core (zero-init out_gate & in_up & persona!)
        s_in = 0.5 / math.sqrt(self.d_model)
        s_out = 0.5 / math.sqrt(self.niche_mlp)
        self.d_norm_w = nn.Parameter(
            torch.cat([self.d_norm_w.data, torch.ones(1, self.d_model, device=device, dtype=dtype)], dim=0)
        )
        self.d_w_gate = nn.Parameter(
            torch.cat([self.d_w_gate.data, torch.randn(1, self.d_model, self.niche_mlp, device=device, dtype=dtype) * s_in], dim=0)
        )
        self.d_w_up = nn.Parameter(
            torch.cat([self.d_w_up.data, torch.randn(1, self.d_model, self.niche_mlp, device=device, dtype=dtype) * s_in], dim=0)
        )
        self.d_w_down = nn.Parameter(
            torch.cat([self.d_w_down.data, torch.randn(1, self.niche_mlp, self.d_model, device=device, dtype=dtype) * s_out], dim=0)
        )
        self.d_in_down = nn.Parameter(
            torch.cat([self.d_in_down.data, torch.randn(1, self.d_model, self.lens_rank, device=device, dtype=dtype) * s_in], dim=0)
        )
        self.d_in_up = nn.Parameter(
            torch.cat([self.d_in_up.data, torch.zeros(1, self.lens_rank, self.d_model, device=device, dtype=dtype)], dim=0)
        )
        self.d_out_gate = nn.Parameter(
            torch.cat([self.d_out_gate.data, torch.zeros(1, self.d_model, device=device, dtype=dtype)], dim=0)
        )
        self.d_persona = nn.Parameter(
            torch.cat([self.d_persona.data, torch.zeros(1, self.d_model, device=device, dtype=dtype)], dim=0)
        )
        self._last_bud_remap = [(old_p, getattr(self, attr_name)) for attr_name, old_p in old_params.items()]

        self.num_tissue_cells = new_k
        self.cell_specialties.append(spec)
        nb_idx, nb_mask = build_local_tissue_graph(new_k, max_degree=self.max_degree)
        self.neighbor_idx = nb_idx.to(device)
        self.neighbor_mask = nb_mask.to(device)
        self.cell_usage_ema = torch.cat(
            [self.cell_usage_ema.to(device), torch.tensor([1.0 / float(new_k)], device=device)], dim=0
        )
        self.cell_atp = torch.cat([self.cell_atp.to(device), torch.tensor([1.0], device=device)], dim=0)
        # Mutate distinct biological Temperament DNA for the newborn daughter cell (+0 trainable params!)
        new_t_dna = torch.full((1, 4), 0.52, device=device, dtype=torch.float32)
        new_t_dna[0, (new_idx - 1) % 4] += 0.28
        new_t_dna.add_(torch.randn((1, 4), device=device, dtype=torch.float32) * 0.14).clamp_(0.15, 1.45)
        self.cell_temperament_dna = torch.cat([self.cell_temperament_dna.to(device), new_t_dna], dim=0)
        return new_idx

    def _local_perception(self, h_all: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Strictly-Causal Per-Chunk Local Tissue Perception (ZERO future-chunk pooling!):
          For every cell i and chunk position l:
            m_i(l)     = morph_proj(H_i(l)) + morphogen_dna_i
            A_{ij}(l)  = softmax_{j in N(i)}( <q(m_i(l)), k(m_j(l))> / sqrt(D_m) )
            D_i(l)     = sum_{j in N(i)} A_{ij}(l) H_j(l)          (Local Diffusion)
            L_i(l)     = D_i(l) - H_i(l)                           (Laplacian Disagreement!)
            comm_i(l)  = perc_proj([RMSNorm(D_i(l)) || RMSNorm(L_i(l))])
        Returns `(comm: (B, K, L, D), morph: (B, K, L, D_m))`.
        """
        bsz, k, seqlen, dim = h_all.shape
        morph = self.morph_proj(h_all) + self.morphogen_dna.view(1, k, 1, self.morph_dim).to(h_all.dtype)
        if k <= 1 or not bool(self.neighbor_mask.any().item()):
            return torch.zeros_like(h_all), morph

        nb_idx = self.neighbor_idx.to(h_all.device)       # (K, deg)
        nb_mask = self.neighbor_mask.to(h_all.device)     # (K, deg)
        has_nb = nb_mask.any(dim=-1).to(h_all.dtype).view(1, k, 1, 1)  # (1, K, 1, 1)

        # Vectorized neighbor gather across all K cells simultaneously!
        h_nb = h_all[:, nb_idx, :, :]                     # (B, K, deg, L, D)
        m_nb = morph[:, nb_idx, :, :]                     # (B, K, deg, L, D_m)

        q = self.morph_q(morph).unsqueeze(2)              # (B, K, 1, L, D_m)
        k_v = self.morph_k(m_nb)                          # (B, K, deg, L, D_m)
        scores = (q.float() * k_v.float()).sum(dim=-1) / math.sqrt(float(self.morph_dim))  # (B, K, deg, L)
        scores = scores.masked_fill(~nb_mask.view(1, k, -1, 1), -1e4)
        attn_nb = F.softmax(scores, dim=2) * nb_mask.float().view(1, k, -1, 1)             # (B, K, deg, L)
        attn_nb = attn_nb.to(h_all.dtype)

        diff_mean = (attn_nb.unsqueeze(-1) * h_nb).sum(dim=2)                              # (B, K, L, D)
        laplacian = (diff_mean - h_all) * has_nb                                           # (B, K, L, D)
        diff_mean = diff_mean * has_nb

        # Bounded-gain RMS stabilization on Laplacian (eps=1e-2): prevents 1000x FP32 rounding/gradient blowup
        # right after zero-disruption budding when `diff_mean - h_all ~= 0`, while matching unit RMSNorm at maturity!
        lap_rms = laplacian.pow(2).mean(dim=-1, keepdim=True).add(1e-2).rsqrt()
        lap_norm = laplacian * lap_rms * self.perc_norm.weight.to(laplacian.dtype)
        perc_in = torch.cat([self.perc_norm(diff_mean), lap_norm], dim=-1)  # (B, K, L, 2D)
        comm = self.perc_proj(perc_in)
        return comm, morph

    def _tissue_step(
        self,
        mother_cell: LoopedCell,
        streams: torch.Tensor,          # (B, K, 2, L, D)
        anchors: torch.Tensor,          # (B, K, L, D)
        a_gate: torch.Tensor,           # (1, 1, 1, D)
        step: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
        bus_tokens_bk: Optional[torch.Tensor],
        res_scale: float,
        run_deltanet: bool,
        p_mix: Optional[torch.Tensor] = None,
        r_w: Optional[torch.Tensor] = None,
        w_w: Optional[torch.Tensor] = None,
        mid_bus_bk: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Execute ONE vectorized NCA Tissue recurrent step across ALL K cells in parallel!"""
        bsz, k, _, seqlen, dim = streams.shape
        dtype = streams.dtype

        if p_mix is None:
            p_mix = _sinkhorn_knopp_2x2(mother_cell.mhc_logits.float()).to(dtype)
        if r_w is None:
            r_w = F.softmax(mother_cell.mhc_read.float(), dim=0).to(dtype)
        if w_w is None:
            w_w = torch.sigmoid(mother_cell.mhc_write.float()).to(dtype)

        s0 = p_mix[0, 0] * streams[:, :, 0] + p_mix[0, 1] * streams[:, :, 1]  # (B, K, L, D)
        s1 = p_mix[1, 0] * streams[:, :, 0] + p_mix[1, 1] * streams[:, :, 1]
        h_in = r_w[0] * s0 + r_w[1] * s1                                      # (B, K, L, D)

        # 1. Local Sparse NCA Perception (Diffusion + Laplacian Disagreement)
        comm, _ = self._local_perception(h_in)

        # 2. Autonomous (or annealed) step embedding + Input Injection + Local NCA signal
        s_scale = float(getattr(mother_cell, "step_emb_scale", 0.0))
        h_work = h_in + a_gate * anchors + comm
        if s_scale > 0.0:
            s_idx = min(int(step), mother_cell.loop_step_emb.num_embeddings - 1)
            s_vec = (0.22 * s_scale * F.normalize(mother_cell.loop_step_emb.weight[s_idx], dim=-1)).view(1, 1, 1, dim)
            h_work = h_work + s_vec

        # 3. ONE Batched Shared Attention Pass across ALL K cells (`B * K`)!
        h_flat = h_work.reshape(bsz * k, seqlen, dim)
        eff_attn_mask = (
            attn_mask.repeat_interleave(k, dim=0)
            if (attn_mask is not None and attn_mask.ndim == 4 and attn_mask.shape[0] == bsz)
            else attn_mask
        )
        if bus_tokens_bk is not None:
            h_flat = mother_cell.bus_cross_attn(h_flat, bus_tokens_bk)
        bus_gate_active = self.training or bool(self.bus_broadcast_gate.detach().abs().max().item() > 1e-6)
        if mid_bus_bk is not None and bus_gate_active:
            # Zero-Disruption Causal Mid-Loop Broadcast: tanh(0) == 0 at birth, live gradients from Step 1!
            bus_delta = mother_cell.bus_cross_attn(h_flat, mid_bus_bk) - h_flat
            h_flat = h_flat + torch.tanh(self.bus_broadcast_gate).view(1, 1, dim).to(dtype) * bus_delta
        for blk in mother_cell.blocks:
            h_flat = blk(
                h_flat,
                cos=cos,
                sin=sin,
                attn_mask=eff_attn_mask,
                residual_scale=res_scale,
                delta_state=None,
                decay_bias=mother_cell.decay_gene,
                return_state=False,
                run_deltanet=run_deltanet,
                mem_mix_bias=mother_cell.mem_mix_bias,
                swiglu_mask=mother_cell.swiglu_plasticity_mask,
            )
        h_blk = h_flat.view(bsz, k, seqlen, dim)

        # 4. ONE Batched Private Daughter SwiGLU Pass across all K-1 specialized daughters!
        if k > 1 and self.d_w_gate.shape[0] == k - 1:
            h_d = h_blk[:, 1:, :, :]  # (B, K-1, L, D)
            rms = h_d.pow(2).mean(dim=-1, keepdim=True).add(1e-6).rsqrt()
            h_n = h_d * rms * self.d_norm_w.view(1, k - 1, 1, dim).to(dtype)
            g = torch.einsum("bkld,kdh->bklh", h_n, self.d_w_gate.to(dtype))
            u = torch.einsum("bkld,kdh->bklh", h_n, self.d_w_up.to(dtype))
            swi = torch.einsum("bklh,khd->bkld", F.silu(g) * u, self.d_w_down.to(dtype))
            gate_d = (res_scale * self.d_out_gate.view(1, k - 1, 1, dim)).to(dtype)
            h_blk = torch.cat([h_blk[:, :1, :, :], h_d + gate_d * swi], dim=1)

        delta_h = mother_cell.loop_norm(h_blk) - h_in
        new_s0 = mother_cell.loop_norm(s0 + w_w[0] * delta_h)
        new_s1 = mother_cell.loop_norm(s1 + w_w[1] * delta_h)
        new_streams = torch.stack([new_s0, new_s1], dim=2)  # (B, K, 2, L, D)
        h_view = r_w[0] * new_s0 + r_w[1] * new_s1          # (B, K, L, D)
        return new_streams, h_view

    def _build_cell_inputs(
        self,
        mother_cell: LoopedCell,
        x_in: torch.Tensor,
        add_persona: bool,
    ) -> torch.Tensor:
        """Build per-cell sensory inputs `(B, K, L, D)` cleanly (shared by `forward` & `forward_with_breadth`)."""
        bsz, seqlen, dim = x_in.shape
        dtype = x_in.dtype
        k = self.num_tissue_cells
        x_m = (x_in + mother_cell.cell_persona.view(1, 1, dim)) if add_persona else x_in
        if k > 1 and self.d_in_down.shape[0] == k - 1:
            x_exp = x_m.unsqueeze(1).expand(bsz, k - 1, seqlen, dim)
            lens_h = torch.einsum("bkld,kdr->bklr", x_exp, self.d_in_down.to(dtype))
            lens_delta = torch.einsum("bklr,krd->bkld", F.gelu(lens_h), self.d_in_up.to(dtype))
            p_d = self.d_persona.view(1, k - 1, 1, dim).to(dtype) if add_persona else 0.0
            x_d = x_exp + lens_delta + p_d
            return torch.cat([x_m.unsqueeze(1), x_d], dim=1)
        return x_m.unsqueeze(1)

    def forward(
        self,
        mother_cell: LoopedCell,
        x_in: torch.Tensor,
        num_visual_tokens: int,
        loops: Optional[int] = None,
        attn_mask: Optional[torch.Tensor] = None,
        bus_tokens: Optional[torch.Tensor] = None,
        record_trace: bool = False,
        summary_token_idx: Optional[torch.Tensor] = None,
        add_persona: bool = False,
        last_valid_idx: Optional[torch.Tensor] = None,
        init_streams: Optional[torch.Tensor] = None,
        init_noise_std: Optional[float] = None,
        enable_knockout: Optional[bool] = None,
        forced_tissue_cell: Optional[int] = None,
        fsq_bus: Optional[nn.Module] = None,
        vision_encoder: Optional[nn.Module] = None,
        asymmetric_tissue: bool = False,
        override_mid_bus: Optional[torch.Tensor] = None,
    ) -> CellOutput:
        """
        Run the Two-Scale Equilibrium NCA Tissue over `x_in: (B, L, D)` and return a unified `CellOutput`.
        When `init_streams` is passed from `TissueReplayPool`, resumes directly from saved tissue states!
        """
        bsz, seqlen, dim = x_in.shape
        device, dtype = x_in.device, x_in.dtype
        k = self.num_tissue_cells

        req_loops = int(loops) if loops is not None else int(mother_cell.default_loops)
        is_autonomous = bool(getattr(mother_cell, "equilibrium_mode", False)) and float(getattr(mother_cell, "step_emb_scale", 1.0)) <= 0.0
        total_loops = max(1, req_loops) if is_autonomous else max(1, min(req_loops, mother_cell.max_loops))

        cos, sin = _build_rope_cache(seqlen, mother_cell.head_dim, device, dtype)
        res_scale = 1.0 / math.sqrt(max(int(mother_cell.default_loops), 1))

        # Per-cell sensory input (Mother uses `cell_persona`; daughters add zero-init private lens + persona!)
        x_all = self._build_cell_inputs(mother_cell, x_in, add_persona=add_persona)  # (B, K, L, D)

        # Strictly-causal Asymmetric Tissue Information Ecology (Lewis Signaling Pressure!):
        # During training with K >= 2 and active `fsq_bus`, odd-indexed Listener daughters see a ~33% masked view
        # strictly INSIDE the prompt prefix (NEVER touches Mother Cell 0 or future tokens > summary_token_idx!)
        # so Listener cells genuinely benefit from decoding Speaker's mid-loop discrete broadcast in Round 2!
        vis_n_eff = max(1, min(int(num_visual_tokens), seqlen))
        if (
            self.training
            and asymmetric_tissue
            and fsq_bus is not None
            and k >= 2
            and summary_token_idx is not None
            and seqlen > vis_n_eff + 2
        ):
            pos_a = torch.arange(seqlen, device=device).unsqueeze(0)
            end_a = summary_token_idx.long().clamp(min=vis_n_eff, max=seqlen - 1).unsqueeze(1)
            eff_end_a = torch.where(end_a > vis_n_eff, end_a - 1, end_a)
            in_p_a = (pos_a > vis_n_eff) & (pos_a <= eff_end_a)
            hide_a = in_p_a & (((pos_a - vis_n_eff) % 3) == 1)
            keep_d = (~hide_a).to(dtype).view(bsz, 1, seqlen, 1)
            odd_m = torch.zeros((1, k, 1, 1), device=device, dtype=dtype)
            odd_m[:, 1::2, :, :] = 1.0
            x_all = x_all * (1.0 - odd_m * (1.0 - keep_d))

        anchors = mother_cell.inject_norm(mother_cell.input_inject(x_all))  # (B, K, L, D)
        a_gate = torch.sigmoid(mother_cell.anchor_gate).view(1, 1, 1, dim)

        # Initialize tissue streams `(B, K, 2, L, D)` (either from Replay Pool or EqR randomized Stream-1!)
        eff_noise = (
            float(init_noise_std)
            if init_noise_std is not None
            else (self.eq_noise_std if (self.training and bool(getattr(mother_cell, "equilibrium_mode", False))) else 0.0)
        )
        r_w = F.softmax(mother_cell.mhc_read.float(), dim=0).to(dtype)
        if (
            init_streams is not None
            and init_streams.ndim == 5
            and init_streams.shape[:3] == (bsz, k, 2)
            and init_streams.shape[4] == dim
        ):
            l_old = int(init_streams.shape[3])
            if l_old == seqlen:
                streams = init_streams.to(device=device, dtype=dtype)
            elif l_old > seqlen:
                # Strictly-causal right-truncate when H-Net compressed fewer chunks on replay!
                streams = init_streams[:, :, :, :seqlen, :].to(device=device, dtype=dtype)
            else:
                # Strictly-causal right-pad with fresh sensory state when H-Net opened extra chunk(s) on replay!
                h0_pad = mother_cell.loop_norm(x_all[:, :, l_old:, :])
                pad_s = torch.stack([h0_pad, h0_pad], dim=2)
                streams = torch.cat([init_streams.to(device=device, dtype=dtype), pad_s], dim=3)
            if eff_noise > 0.0:
                s1_p = mother_cell.loop_norm(streams[:, :, 1] + torch.randn_like(streams[:, :, 1]) * eff_noise)
                streams = torch.stack([streams[:, :, 0], s1_p], dim=2)
            h = r_w[0] * streams[:, :, 0] + r_w[1] * streams[:, :, 1]
        else:
            h0 = mother_cell.loop_norm(x_all)  # (B, K, L, D)
            if eff_noise > 0.0:
                # Distinct random Gaussian noise per cell breaks symmetry immediately & carves wide attractors!
                s1_0 = mother_cell.loop_norm(h0 + torch.randn_like(h0) * eff_noise)
                streams = torch.stack([h0, s1_0], dim=2)
                h = r_w[0] * h0 + r_w[1] * s1_0
            else:
                streams = torch.stack([h0, h0], dim=2)
                h = h0

        bus_tokens_bk: Optional[torch.Tensor] = None
        if bus_tokens is not None:
            bus_tokens_bk = (
                bus_tokens.unsqueeze(1)
                .expand(bsz, k, bus_tokens.shape[1], dim)
                .reshape(bsz * k, bus_tokens.shape[1], dim)
            )

        eff_bptt = int(getattr(mother_cell, "bptt_loops", 0))
        grad_start = max(0, total_loops - eff_bptt) if (self.training and eff_bptt > 0 and total_loops > eff_bptt) else 0
        # Decouple deep-supervision midpoint (`mid_sup_idx`) from unified train/eval emergent bus emission
        # (`bus_emit_idx`), eliminating train/eval timing shift under `bptt_loops > 0`!
        mid_sup_idx = (
            max(grad_start, grad_start + ((total_loops - grad_start) // 2) - 1)
            if grad_start > 0
            else max(0, (total_loops // 2) - 1)
        )
        bus_emit_idx = max(grad_start, total_loops - min(4, max(2, total_loops // 2)))
        bus_emit_idx = min(bus_emit_idx, max(0, total_loops - 1))

        delta_mode = str(getattr(mother_cell, "deltanet_loop_mode", "ends"))
        fire_p = self.async_fire_prob if self.training else 1.0
        do_knockout = (
            (enable_knockout if enable_knockout is not None else self.training)
            and k >= 3
            and self.knockout_prob > 0.0
            and total_loops >= 4
        )
        knockout_step = max(1, total_loops // 2 - 1)

        def _use_delta_at(loop_step: int) -> bool:
            if not mother_cell.use_deltanet or delta_mode == "none":
                return False
            if delta_mode == "all" or total_loops <= 2:
                return True
            return loop_step == 0 or loop_step == (total_loops - 1)

        def _apply_async(old_s: torch.Tensor, old_h: torch.Tensor, new_s: torch.Tensor, new_h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            if fire_p >= 0.999:
                return new_s, new_h
            # Strictly causal per-(cell, chunk) stochastic firing (NCA arXiv:2609.36126)!
            u = (torch.rand(bsz, k, seqlen, 1, device=device) < fire_p).to(dtype)
            return old_s + u.unsqueeze(2) * (new_s - old_s), old_h + u * (new_h - old_h)

        trace: List[LoopStepTrace] = []
        mid_h = h
        mid_res: Optional[torch.Tensor] = None
        last_res: Optional[torch.Tensor] = None
        steps_executed = 0
        ee_tol = float(getattr(mother_cell, "early_exit_tol", 0.0))

        # Hoist mHC Sinkhorn/read/write weights ONCE outside the loop (saves 23x Sinkhorn iterations!)
        p_mix_g = _sinkhorn_knopp_2x2(mother_cell.mhc_logits.float()).to(dtype)
        r_w_g = F.softmax(mother_cell.mhc_read.float(), dim=0).to(dtype)
        w_w_g = torch.sigmoid(mother_cell.mhc_write.float()).to(dtype)

        # Strictly-causal prompt mask for mid-loop Bio-Linguistic Speaker -> Listener signaling
        if summary_token_idx is not None:
            pos_p = torch.arange(seqlen, device=device).unsqueeze(0)
            end_p = summary_token_idx.long().clamp(min=vis_n_eff, max=seqlen - 1).unsqueeze(1)
            eff_end_p = torch.where(end_p > vis_n_eff, end_p - 1, end_p)
            prompt_mask_bool = (pos_p >= vis_n_eff) & (pos_p <= eff_end_p)  # (B, L)
        else:
            pos_p = torch.arange(seqlen, device=device).unsqueeze(0)
            prompt_mask_bool = (pos_p >= vis_n_eff) if seqlen > vis_n_eff else torch.ones((bsz, seqlen), dtype=torch.bool, device=device)
        prompt_mask_f = prompt_mask_bool.to(dtype)  # (B, L)

        mid_bus_bk: Optional[torch.Tensor] = None
        mid_bt_a: Optional[torch.Tensor] = None
        mid_bt_b: Optional[torch.Tensor] = None
        mid_sym_a: Optional[torch.Tensor] = None
        mid_bc_loss: Optional[torch.Tensor] = None
        mid_ref_loss: Optional[torch.Tensor] = None
        mid_ref_acc: float = 0.0
        mid_concept_tgt: Optional[torch.Tensor] = None
        spk_id_0: int = int(forced_tissue_cell) if (forced_tissue_cell is not None and 0 <= int(forced_tissue_cell) < k) else 0
        rsp_id_0: int = 1 if k >= 2 else 0

        def _run_mid_loop_signaling(h_cur: torch.Tensor) -> None:
            nonlocal mid_bus_bk, mid_bt_a, mid_bt_b, mid_sym_a, mid_bc_loss, mid_ref_loss, mid_ref_acc, mid_concept_tgt, spk_id_0, rsp_id_0
            if k < 2:
                return
            # Fast Exact Cache / Counterfactual Path: when `override_mid_bus` is supplied (cached autoregressive decode
            # or counterfactual causal KL), inject directly without redundantly re-running `fsq_bus`!
            if override_mid_bus is not None:
                ws = override_mid_bus.to(device=device, dtype=dtype)
                mid_bus_bk = ws.unsqueeze(1).expand(bsz, k, ws.shape[1], dim).reshape(bsz * k, ws.shape[1], dim)
                return
            if fsq_bus is None:
                return
            pm_k = prompt_mask_f.view(bsz, 1, seqlen, 1)
            denom_p = pm_k.sum(dim=2).clamp(min=1.0)
            h_cell_p = (h_cur * pm_k).sum(dim=2) / denom_p  # (B, K, D) strictly causal prompt summary per cell!

            # Identify Speaker (dominant alive cell on prompt) & Responder (2nd most active distinct cell)
            m_mid = self.morph_proj(h_cell_p) + self.morphogen_dna.view(1, k, self.morph_dim).to(dtype)
            al_mid = self.alive_head(torch.cat([h_cell_p, m_mid], dim=-1)).squeeze(-1) + self.alive_bias.view(1, k).to(dtype)  # (B, K)
            if forced_tissue_cell is not None and 0 <= int(forced_tissue_cell) < k:
                spk_idx = torch.full((bsz,), int(forced_tissue_cell), dtype=torch.long, device=device)
            else:
                spk_idx = al_mid.detach().argmax(dim=-1)  # (B,)
            al_rsp = al_mid.detach().clone()
            b_ar = torch.arange(bsz, device=device)
            al_rsp[b_ar, spk_idx] = -1e4
            rsp_idx = al_rsp.argmax(dim=-1)  # (B,)
            spk_id_0 = int(spk_idx[0].item())
            rsp_id_0 = int(rsp_idx[0].item())

            sum_spk = mother_cell.bus_out_proj(h_cell_p[b_ar, spk_idx])  # (B, D)
            sum_rsp = mother_cell.bus_out_proj(h_cell_p[b_ar, rsp_idx])  # (B, D)
            seq_spk = h_cur[b_ar, spk_idx]                                # (B, L, D)
            seq_rsp = h_cur[b_ar, rsp_idx]                                # (B, L, D)

            bt_a, sym_a, bc_a, _ = fsq_bus(
                sum_spk,
                vision_encoder=vision_encoder,
                context_seq=seq_spk,
                context_mask=prompt_mask_bool,
            )
            bt_b, _, bc_b, _ = fsq_bus(
                sum_rsp,
                vision_encoder=vision_encoder,
                context_seq=seq_rsp,
                context_mask=prompt_mask_bool,
            )

            # Grounding concept vector: Mother Cell 0's unmasked strictly-causal prompt representation!
            concept_tgt = h_cell_p[:, 0, :].detach()  # (B, D)
            mid_concept_tgt = concept_tgt
            if hasattr(fsq_bus, "compute_referential_loss") and bsz >= 2:
                rl_a, acc_a = fsq_bus.compute_referential_loss(bt_a, concept_tgt)
                rl_b, acc_b = fsq_bus.compute_referential_loss(bt_b, concept_tgt)
                mid_ref_loss = 0.5 * (rl_a + rl_b)
                mid_ref_acc = 0.5 * (acc_a + acc_b)

            mid_bt_a = bt_a
            mid_bt_b = bt_b
            mid_sym_a = sym_a
            mid_bc_loss = 0.5 * (bc_a + bc_b)
            ws = torch.cat([bt_a, bt_b], dim=1)
            mid_bus_bk = ws.unsqueeze(1).expand(bsz, k, ws.shape[1], dim).reshape(bsz * k, ws.shape[1], dim)

        # Early no-grad warmup loops (Truncated Loop BPTT)
        if grad_start > 0:
            anc_ng = anchors.detach()
            ag_ng = a_gate.detach()
            bus_ng = bus_tokens_bk.detach() if bus_tokens_bk is not None else None
            p_mix_ng, r_w_ng, w_w_ng = p_mix_g.detach(), r_w_g.detach(), w_w_g.detach()
            with torch.no_grad():
                for step in range(0, grad_start):
                    s_prev, h_prev = streams, h
                    new_s, new_h = self._tissue_step(
                        mother_cell, streams, anc_ng, ag_ng, step, cos, sin, attn_mask, bus_ng, res_scale, _use_delta_at(step),
                        p_mix=p_mix_ng, r_w=r_w_ng, w_w=w_w_ng,
                    )
                    streams, h = _apply_async(s_prev, h_prev, new_s, new_h)
                    steps_executed += 1
                    if do_knockout and step == knockout_step:
                        # Self-Healing Knockout (arXiv:2609.36126): disable 1 random daughter cell mid-rollout!
                        for b_i in range(bsz):
                            if random.random() < self.knockout_prob:
                                victim_k = random.randint(1, k - 1)
                                streams[b_i, victim_k].zero_()
                                h[b_i, victim_k].zero_()
                    if record_trace:
                        d_val = float((new_h - h_prev).float().pow(2).mean(dim=-1).sqrt().mean().item())
                        trace.append(LoopStepTrace(loop_idx=step + 1, halt_prob=0.0, state_delta=round(d_val, 4)))
            streams = streams.detach()
            h = h.detach()
            mid_h = h

        # Active gradient loops (or full eval rollout with Adaptive Local Idling!)
        for step in range(grad_start, total_loops):
            s_prev, h_prev = streams, h
            is_last = step == (total_loops - 1)
            new_s, new_h = self._tissue_step(
                mother_cell, streams, anchors, a_gate, step, cos, sin, attn_mask, bus_tokens_bk, res_scale, _use_delta_at(step),
                p_mix=p_mix_g, r_w=r_w_g, w_w=w_w_g, mid_bus_bk=mid_bus_bk,
            )
            step_res = (new_h - h_prev).float().pow(2).mean(dim=-1).add(1e-8).sqrt()  # (B, K, L)

            if (not self.training) and ee_tol > 0.0 and steps_executed >= 3:
                # NCA Adaptive Local Idling: already-converged (cell, chunk) sites idle cleanly!
                active_site = (step_res >= (ee_tol * 0.5)).to(dtype).unsqueeze(-1)
                streams = s_prev + active_site.unsqueeze(2) * (new_s - s_prev)
                h = h_prev + active_site * (new_h - h_prev)
            else:
                streams, h = (new_s, new_h) if is_last else _apply_async(s_prev, h_prev, new_s, new_h)
            steps_executed += 1

            if do_knockout and step == knockout_step:
                ko_mask = torch.ones((bsz, k, 1, 1), device=device, dtype=dtype)
                for b_i in range(bsz):
                    if random.random() < self.knockout_prob:
                        ko_mask[b_i, random.randint(1, k - 1)] = 0.0
                streams = streams * ko_mask.unsqueeze(2)
                h = h * ko_mask

            if step == mid_sup_idx:
                mid_h = h
                mid_res = step_res
            if step == bus_emit_idx:
                _run_mid_loop_signaling(h)
            if is_last:
                last_res = step_res

            if record_trace:
                with torch.no_grad():
                    trace.append(
                        LoopStepTrace(
                            loop_idx=step + 1,
                            halt_prob=round(float((step_res < max(ee_tol, 0.05)).float().mean().item()), 3),
                            state_delta=round(float(step_res.mean().item()), 4),
                        )
                    )

            can_exit_after_bus = (fsq_bus is None) or (k < 2) or (step > bus_emit_idx)
            if (not self.training) and ee_tol > 0.0 and steps_executed >= 4 and is_autonomous and can_exit_after_bus:
                # Causality-Preserving Global Early Exit Theorem:
                # Breaking ONLY when every (b, k, l) site is already idled (`step_res < 0.5 * ee_tol`)
                # is bit-identical to continuing with zero updates, guaranteeing 100% strict causality!
                if float(step_res.max().item()) < (ee_tol * 0.5):
                    last_res = step_res
                    break

        # Decentralized Per-Chunk Alive Consensus Readout (100% strictly causal!)
        # When `forced_tissue_cell` is specified (e.g. GOD `/talk <0..7>`), grant 100% speech readout authority
        # directly to that individual TissueCell so the user interacts with its unique brain, lens & personality!
        morph_final = self.morph_proj(h) + self.morphogen_dna.view(1, k, 1, self.morph_dim).to(dtype)
        alive_logits = (
            self.alive_head(torch.cat([h, morph_final], dim=-1)).squeeze(-1)
            + self.alive_bias.view(1, k, 1).to(dtype)
        )  # (B, K, L)
        if forced_tissue_cell is not None and 0 <= int(forced_tissue_cell) < k:
            fc_id = int(forced_tissue_cell)
            alive_w = torch.zeros((bsz, k, seqlen), device=device, dtype=dtype)
            alive_w[:, fc_id, :] = 1.0
        else:
            alive_w = F.softmax(alive_logits.float(), dim=1).to(dtype)  # (B, K, L)

        h_consensus = (alive_w.unsqueeze(-1) * h).sum(dim=1)         # (B, L, D)
        mid_consensus = (alive_w.detach().unsqueeze(-1) * mid_h).sum(dim=1)  # (B, L, D)

        # Preserve exact Mother residual out_gate scaling (`out_hidden = x_in + gate * (h - x_in)`)
        gate = mother_cell.out_gate.view(1, 1, dim)
        out_hidden = x_in + gate * (h_consensus - x_in)
        mid_out_hidden = x_in + gate * (mid_consensus - x_in)

        # Equilibrium Contraction Loss (arXiv:2605.21488)
        eq_res_loss = torch.zeros((), device=device, dtype=dtype)
        fp_res_chunks: Optional[torch.Tensor] = None
        if last_res is not None:
            fp_res_chunks = (alive_w.detach().float() * last_res).sum(dim=1)  # (B, L)
            if total_loops >= 2:
                eq_l = last_res.pow(2).mean()
                if mid_res is not None:
                    eq_l = eq_l + 0.5 * F.relu(last_res - mid_res.detach()).mean()
                eq_res_loss = eq_l.to(dtype)
            with torch.no_grad():
                self.last_residual_ema.mul_(0.95).add_(0.05 * fp_res_chunks.mean().detach())

        # Notch-Delta Lateral Inhibition + Exact Information-Theoretic Context-Cell Specialization I(X; C)!
        #   - Lateral Inhibition pushes neighboring cells' representations apart (cos < 0.85).
        #   - I(X; C) = H(mean_alive) - E[H(alive | x)] simultaneously keeps ALL K cells alive across the
        #     population AND sharpens per-context leadership (Winner-Take-More trophic niche specialization ->
        #     each cell organically evolves a distinct specialty & personality without any hardcoded rules!).
        tissue_div_loss = torch.zeros((), device=device, dtype=dtype)
        if k > 1 and forced_tissue_cell is None:
            txt_start = min(max(0, num_visual_tokens), seqlen - 1)
            h_txt = h[:, :, txt_start:, :].float()  # (B, K, L_t, D)
            nb_idx = self.neighbor_idx.to(device)
            nb_mask = self.neighbor_mask.to(device)
            h_nb_txt = h_txt[:, nb_idx, :, :]       # (B, K, deg, L_t, D)
            cos_nb = F.cosine_similarity(h_txt.unsqueeze(2), h_nb_txt, dim=-1)  # (B, K, deg, L_t)
            # Push neighboring cells below 0.85 cosine similarity on text tokens
            lat_pen = F.relu(cos_nb - 0.85).pow(2) * nb_mask.float().view(1, k, -1, 1)
            lat_loss = lat_pen.sum() / (nb_mask.float().sum().clamp(min=1.0) * max(h_txt.shape[0] * h_txt.shape[2], 1))
            # Population Alive Balance + Homeostatic Log-Barrier (prevents 0% dead cells!) + Exact I(X; C)
            p_txt = alive_w[:, :, txt_start:].float().clamp(min=1e-6)  # (B, K, L_t)
            mean_alive = p_txt.mean(dim=(0, 2))                        # (K,)
            lb_tissue = (float(k) * mean_alive.pow(2).sum() - 1.0).clamp(min=0.0)
            # Reverse KL-to-Uniform barrier: 0.0 at uniform 1/K, explodes as -log(K*p_i) if ANY cell drops toward 0%!
            kl_uniform = (-torch.log((float(k) * mean_alive).clamp(min=1e-4)).mean()).clamp(min=0.0)
            cond_ent = -(p_txt * p_txt.log()).sum(dim=1).mean()
            marg_ent = -(mean_alive * mean_alive.clamp(min=1e-6).log()).sum()
            max_ent = math.log(float(k))
            # Normalized specialization deficit `1 - I(X; C) / log(K)` in [0, 1] (0 = perfect specialist separation!)
            spec_deficit = (1.0 - (marg_ent - cond_ent) / max(max_ent, 1e-4)).clamp(0.0, 1.0)
            tissue_div_loss = (lat_loss + 0.30 * lb_tissue + 0.25 * kl_uniform + 0.18 * spec_deficit).to(dtype)
            with torch.no_grad():
                self.cell_usage_ema.mul_(0.95).add_(0.05 * mean_alive.detach())

        # Shared Mother heads (JEPA, cell_summary, confidence, verifier) from consensus state
        vis_n = max(1, min(num_visual_tokens, seqlen))
        vis_summary = out_hidden[:, :vis_n, :].mean(dim=1)
        jepa_pred, jepa_logvar = mother_cell.predict_gaussian_dynamics(vis_summary)

        # Thalamic visual-gated cell summary: 100% pure prompt semantics when eyes are closed!
        vis_active = (x_in[:, :vis_n, :].detach().abs().amax(dim=(1, 2)) > 1e-4).to(dtype).unsqueeze(-1)
        if summary_token_idx is not None:
            pos = torch.arange(seqlen, device=device).unsqueeze(0)
            end_pos = summary_token_idx.long().clamp(min=vis_n, max=seqlen - 1).unsqueeze(1)
            eff_end = torch.where(end_pos > vis_n, end_pos - 1, end_pos)
            p_mask = ((pos >= vis_n) & (pos <= eff_end)).to(dtype).unsqueeze(-1)
            prompt_mean = (out_hidden * p_mask).sum(dim=1) / p_mask.sum(dim=1).clamp(min=1.0)
            vw = 0.20 * vis_active
            cell_summary = mother_cell.bus_out_proj(vw * vis_summary + (1.0 - vw) * prompt_mean)
        else:
            txt_mean = out_hidden[:, vis_n:, :].mean(dim=1) if seqlen > vis_n else vis_summary
            cell_summary = mother_cell.bus_out_proj(vis_active * vis_summary + (1.0 - vis_active) * txt_mean)

        conf_logits = mother_cell.confidence_head(out_hidden)
        if last_valid_idx is not None:
            idx_v = last_valid_idx.long().clamp(min=0, max=seqlen - 1)
            last_h = out_hidden[torch.arange(bsz, device=device), idx_v, :]
        else:
            last_h = out_hidden[:, -1, :]
        ver_logit = mother_cell.verifier_head(last_h).squeeze(-1)

        return CellOutput(
            hidden=out_hidden,
            mid_hidden=mid_out_hidden,
            jepa_pred=jepa_pred,
            jepa_logvar=jepa_logvar,
            halt_kl_loss=torch.zeros((), device=device, dtype=dtype),
            effective_loops=torch.tensor(float(steps_executed), device=device, dtype=torch.float32),
            cell_summary=cell_summary,
            loop_trace=trace,
            confidence_logits=conf_logits,
            verifier_logit=ver_logit,
            streams_out=streams.detach(),
            delta_states=None,
            vis_summary=vis_summary,
            fixed_point_residual=fp_res_chunks.detach() if fp_res_chunks is not None else None,
            eq_residual_loss=eq_res_loss,
            tissue_div_loss=tissue_div_loss,
            tissue_alive_weights=alive_w.detach(),
            mid_bus_tokens=mid_bt_a,
            mid_bus_tokens_b=mid_bt_b,
            mid_emergent_symbols=mid_sym_a,
            mid_bus_commit_loss=mid_bc_loss,
            mid_ref_loss=mid_ref_loss,
            mid_ref_acc=mid_ref_acc,
            mid_concept_target=mid_concept_tgt,
            speaker_cell_idx=spk_id_0,
            responder_cell_idx=rsp_id_0,
        )

    @torch.no_grad()
    def forward_with_breadth(
        self,
        mother_cell: LoopedCell,
        x_in: torch.Tensor,
        num_visual_tokens: int,
        loops: Optional[int] = None,
        attn_mask: Optional[torch.Tensor] = None,
        bus_tokens: Optional[torch.Tensor] = None,
        summary_token_idx: Optional[torch.Tensor] = None,
        add_persona: bool = False,
        last_valid_idx: Optional[torch.Tensor] = None,
        eq_breadth: int = 4,
        noise_std: float = 0.18,
        prune_cos_thresh: float = 0.96,
        forced_tissue_cell: Optional[int] = None,
        fsq_bus: Optional[nn.Module] = None,
        vision_encoder: Optional[nn.Module] = None,
        record_trace: bool = False,
    ) -> CellOutput:
        """
        Test-Time EqR Breadth Scaling (arXiv:2605.21488) + NCA Niche-Capped Diversity Pruning (arXiv:2609.36126):
          - Spawns `eq_breadth` parallel stochastic initializations (0: clean deterministic, 1..B_k-1: noisy Stream 1).
          - Runs Phase 1 (half loops) in ONE batched pass, prunes redundant trajectories converging to the same basin
            (`cos > prune_cos_thresh`), runs Phase 2 to equilibrium, and picks the lowest fixed-point residual attractor!
        """
        b_k = max(1, min(int(eq_breadth), 8))
        if b_k == 1 or x_in.shape[0] != 1:
            return self.forward(
                mother_cell=mother_cell,
                x_in=x_in,
                num_visual_tokens=num_visual_tokens,
                loops=loops,
                attn_mask=attn_mask,
                bus_tokens=bus_tokens,
                record_trace=record_trace,
                summary_token_idx=summary_token_idx,
                add_persona=add_persona,
                last_valid_idx=last_valid_idx,
                forced_tissue_cell=forced_tissue_cell,
                fsq_bus=fsq_bus,
                vision_encoder=vision_encoder,
            )

        device, dtype = x_in.device, x_in.dtype
        _, seqlen, dim = x_in.shape
        k = self.num_tissue_cells
        tot_l = max(2, int(loops if loops is not None else mother_cell.default_loops))
        half_l = max(1, tot_l // 2)
        rem_l = max(1, tot_l - half_l)

        x_rep = x_in.expand(b_k, seqlen, dim).contiguous()
        am_rep = attn_mask.expand(b_k, *attn_mask.shape[1:]).contiguous() if (attn_mask is not None and attn_mask.shape[0] == 1) else attn_mask
        bus_rep = bus_tokens.expand(b_k, -1, -1).contiguous() if bus_tokens is not None else None
        sum_rep = summary_token_idx.expand(b_k) if summary_token_idx is not None else None
        lvi_rep = last_valid_idx.expand(b_k) if last_valid_idx is not None else None

        # Build K_b distinct initializations: branch 0 clean, branches 1..K_b-1 randomized Stream 1!
        x_all_rep = self._build_cell_inputs(mother_cell, x_rep, add_persona=add_persona)
        h0 = mother_cell.loop_norm(x_all_rep)  # (B_k, K, L, D)
        s1 = h0.clone()
        if noise_std > 0.0 and b_k > 1:
            s1[1:] = mother_cell.loop_norm(h0[1:] + torch.randn_like(h0[1:]) * float(noise_std))
        init_st = torch.stack([h0, s1], dim=2)  # (B_k, K, 2, L, D)

        # Phase 1: Explore basins in parallel (suppress fsq_bus here so bus fires cleanly ONCE in Phase 2!)
        out1 = self.forward(
            mother_cell=mother_cell,
            x_in=x_rep,
            num_visual_tokens=num_visual_tokens,
            loops=half_l,
            attn_mask=am_rep,
            bus_tokens=bus_rep,
            record_trace=record_trace,
            summary_token_idx=sum_rep,
            add_persona=add_persona,
            last_valid_idx=lvi_rep,
            init_streams=init_st,
            init_noise_std=0.0,
            enable_knockout=False,
            forced_tissue_cell=forced_tissue_cell,
            fsq_bus=None,
            vision_encoder=vision_encoder,
        )

        # NCA Niche-Capped Diversity Pruning: drop near-duplicate trajectories before Phase 2!
        res1 = out1.fixed_point_residual.mean(dim=-1) if out1.fixed_point_residual is not None else torch.zeros(b_k, device=device)
        order = torch.argsort(res1).tolist()
        t_start = min(max(0, int(num_visual_tokens)), max(int(out1.hidden.shape[1]) - 1, 0))
        flat_h = F.normalize(out1.hidden[:, t_start:, :].float().reshape(b_k, -1), dim=-1)
        kept: List[int] = []
        for idx_i in order:
            if not kept:
                kept.append(idx_i)
                continue
            sims = [float(torch.dot(flat_h[idx_i], flat_h[j]).item()) for j in kept]
            if max(sims) < prune_cos_thresh:
                kept.append(idx_i)
        if not kept:
            kept = [0]
        keep_t = torch.tensor(kept, dtype=torch.long, device=device)

        # Phase 2: Refine surviving distinct niches to equilibrium
        am_keep = am_rep.index_select(0, keep_t) if (am_rep is not None and am_rep.shape[0] == b_k) else am_rep
        out2 = self.forward(
            mother_cell=mother_cell,
            x_in=x_rep.index_select(0, keep_t),
            num_visual_tokens=num_visual_tokens,
            loops=rem_l,
            attn_mask=am_keep,
            bus_tokens=bus_rep.index_select(0, keep_t) if bus_rep is not None else None,
            record_trace=record_trace,
            summary_token_idx=sum_rep.index_select(0, keep_t) if sum_rep is not None else None,
            add_persona=add_persona,
            last_valid_idx=lvi_rep.index_select(0, keep_t) if lvi_rep is not None else None,
            init_streams=out1.streams_out.index_select(0, keep_t) if out1.streams_out is not None else None,
            init_noise_std=0.0,
            enable_knockout=False,
            forced_tissue_cell=forced_tissue_cell,
            fsq_bus=fsq_bus,
            vision_encoder=vision_encoder,
        )

        # Select winning attractor with lowest fixed-point residual (ZERO external verifier needed!)
        if out2.fixed_point_residual is not None:
            res2 = out2.fixed_point_residual.mean(dim=-1)
            best_i = int(res2.argmin().item())
        else:
            best_i = 0

        combined_trace: List[LoopStepTrace] = []
        if record_trace:
            combined_trace = list(out1.loop_trace) + [
                LoopStepTrace(
                    loop_idx=half_l + t.loop_idx,
                    halt_prob=t.halt_prob,
                    state_delta=t.state_delta,
                )
                for t in out2.loop_trace
            ]

        sl = slice(best_i, best_i + 1)
        return CellOutput(
            hidden=out2.hidden[sl],
            mid_hidden=out2.mid_hidden[sl],
            jepa_pred=out2.jepa_pred[sl],
            jepa_logvar=out2.jepa_logvar[sl] if out2.jepa_logvar is not None else None,
            halt_kl_loss=out2.halt_kl_loss,
            effective_loops=torch.tensor(float(half_l) + float(out2.effective_loops.item()), device=device),
            cell_summary=out2.cell_summary[sl],
            loop_trace=combined_trace if record_trace else out2.loop_trace,
            confidence_logits=out2.confidence_logits[sl] if out2.confidence_logits is not None else None,
            verifier_logit=out2.verifier_logit[sl] if out2.verifier_logit is not None else None,
            streams_out=out2.streams_out[sl] if out2.streams_out is not None else None,
            delta_states=None,
            vis_summary=out2.vis_summary[sl] if out2.vis_summary is not None else None,
            fixed_point_residual=out2.fixed_point_residual[sl] if out2.fixed_point_residual is not None else None,
            eq_residual_loss=out2.eq_residual_loss,
            tissue_div_loss=out2.tissue_div_loss,
            tissue_alive_weights=out2.tissue_alive_weights[sl] if out2.tissue_alive_weights is not None else None,
            mid_bus_tokens=out2.mid_bus_tokens[sl] if out2.mid_bus_tokens is not None else None,
            mid_bus_tokens_b=out2.mid_bus_tokens_b[sl] if out2.mid_bus_tokens_b is not None else None,
            mid_emergent_symbols=out2.mid_emergent_symbols[sl] if out2.mid_emergent_symbols is not None else None,
            mid_bus_commit_loss=out2.mid_bus_commit_loss,
            mid_ref_loss=out2.mid_ref_loss,
            mid_ref_acc=out2.mid_ref_acc,
            mid_concept_target=out2.mid_concept_target[sl] if out2.mid_concept_target is not None else None,
            speaker_cell_idx=out2.speaker_cell_idx,
            responder_cell_idx=out2.responder_cell_idx,
        )


@dataclass
class _ReplaySlot:
    images: torch.Tensor
    next_images: torch.Tensor
    input_ids: torch.Tensor
    target_ids: torch.Tensor
    prompt_lens: torch.Tensor
    streams_fp16: torch.Tensor  # (1, K, 2, L_total, D) on CPU FP16
    age: int = 0


class TissueReplayPool:
    """
    Paired Sample-State Replay Pool (arXiv:2609.36126 — Reasoning with Neural Cellular Automata):
      - Stores recent converged tissue trajectories in compact CPU FP16 (~20-30 MB RAM for 64 samples).
      - Re-feeds saved states back into the tissue (with optional self-healing cell-knockout / noise damage!)
        so a model trained with short Truncated BPTT learns rock-solid attractors across 2T, 3T, 4T+ loops!
      - Strictly paired per sample -> 100% mathematically causal with ZERO cross-sample leakage!
    """

    def __init__(self, capacity: int = 64, max_age: int = 4) -> None:
        self.capacity = max(4, int(capacity))
        self.max_age = max(1, int(max_age))
        self._slots: List[_ReplaySlot] = []
        self._cursor: int = 0

    def __len__(self) -> int:
        return len(self._slots)

    def clear(self) -> None:
        self._slots.clear()
        self._cursor = 0

    def count_eligible(self, num_cells: int) -> int:
        """Number of distinct unconsolidated awake episodes matching current `num_cells`."""
        return sum(1 for sl in self._slots if sl.streams_fp16.shape[1] == num_cells and sl.age < self.max_age)

    @torch.no_grad()
    def push(
        self,
        images: torch.Tensor,
        next_images: torch.Tensor,
        input_ids: torch.Tensor,
        target_ids: torch.Tensor,
        prompt_lens: torch.Tensor,
        streams_out: Optional[torch.Tensor],
        max_store: int = 4,
    ) -> None:
        """
        Complementary Learning Systems (Awake-Only Hippocampal Encoding):
        Store diverse fresh awake trajectories (NEVER call this on replayed batches — re-encoding
        replay echoes violates biological refractory consolidation and causes clone collapse!).
        """
        if streams_out is None or streams_out.ndim != 5:
            return
        bsz = min(int(images.shape[0]), int(streams_out.shape[0]), int(max_store))
        # Prune fully consolidated refractory slots first so fresh awake episodes always replace expired ones
        self._slots = [sl for sl in self._slots if sl.age < self.max_age]
        for i in range(bsz):
            slot = _ReplaySlot(
                images=images[i : i + 1].detach().cpu(),
                next_images=next_images[i : i + 1].detach().cpu(),
                input_ids=input_ids[i : i + 1].detach().cpu(),
                target_ids=target_ids[i : i + 1].detach().cpu(),
                prompt_lens=prompt_lens[i : i + 1].detach().cpu(),
                streams_fp16=streams_out[i : i + 1].detach().to(device="cpu", dtype=torch.float16),
                age=0,
            )
            if len(self._slots) < self.capacity:
                self._slots.append(slot)
            else:
                self._slots[self._cursor % self.capacity] = slot
                self._cursor = (self._cursor + 1) % self.capacity

    def sample_batch(
        self,
        batch_size: int,
        num_cells: int,
        device: torch.device,
        rng: random.Random,
        damage_prob: float = 0.50,
        damage_noise_std: float = 0.15,
        min_batch: int = 1,
    ) -> Optional[Dict[str, torch.Tensor]]:
        """
        Biological Hippocampal Sharp-Wave Ripple (SWR) Consolidation Sampling:
          1. Samples UNIFORMLY across distinct awake episodes (prioritizing freshest `age == 0`),
             eliminating shape-bucket monopoly completely!
          2. Causally right-pads variable-length `(input_ids, target_ids, init_streams)` to the mini-batch
             maximum (`PAD_ID=0`, `ignore_index=-100`, trailing zero stream slots — 100% strictly causal!).
          3. Applies Self-Healing damage (daughter knockout or Stream-1 perturbation) and immediately
             evicts refractory episodes reaching `age >= max_age` (ZERO clone overfitting!).
        """
        eligible = [
            idx for idx, sl in enumerate(self._slots)
            if sl.streams_fp16.shape[1] == num_cells and sl.age < self.max_age
        ]
        if len(eligible) < max(1, int(min_batch)):
            return None

        # Prioritize freshest awake memories (age == 0) first, then older unconsolidated memories uniformly
        fresh = [idx for idx in eligible if self._slots[idx].age == 0]
        older = [idx for idx in eligible if self._slots[idx].age > 0]
        rng.shuffle(fresh)
        rng.shuffle(older)
        ordered = fresh + older
        take_n = min(max(1, int(batch_size)), len(ordered))
        picked_idxs = ordered[:take_n]

        max_t = max(int(self._slots[idx].input_ids.shape[1]) for idx in picked_idxs)
        max_l = max(int(self._slots[idx].streams_fp16.shape[3]) for idx in picked_idxs)

        imgs, nxts, inps, tgts, plens, sts = [], [], [], [], [], []
        for idx in picked_idxs:
            sl = self._slots[idx]
            sl.age += 1
            st = sl.streams_fp16.float().clone()  # (1, K, 2, L_i, D)
            if rng.random() < damage_prob:
                if num_cells >= 3 and rng.random() < 0.5:
                    # Self-Healing Cell Knockout: erase 1 random daughter cell state!
                    victim_k = rng.randint(1, num_cells - 1)
                    st[:, victim_k].zero_()
                else:
                    # Self-Healing Noise Damage: perturb latent scratchpad Stream 1!
                    st[:, :, 1].add_(torch.randn_like(st[:, :, 1]) * float(damage_noise_std))

            # Strictly-causal right padding to mini-batch `(max_t, max_l)` so ANY distinct episodes mix cleanly!
            pad_t = max_t - int(sl.input_ids.shape[1])
            inp_i = F.pad(sl.input_ids, (0, pad_t), value=0) if pad_t > 0 else sl.input_ids
            tgt_i = F.pad(sl.target_ids, (0, pad_t), value=-100) if pad_t > 0 else sl.target_ids
            pad_l = max_l - int(st.shape[3])
            st_i = F.pad(st, (0, 0, 0, pad_l), value=0.0) if pad_l > 0 else st

            imgs.append(sl.images)
            nxts.append(sl.next_images)
            inps.append(inp_i)
            tgts.append(tgt_i)
            plens.append(sl.prompt_lens)
            sts.append(st_i)

        # Refractory clearance: immediately remove episodes that completed consolidation (`age >= max_age`)
        self._slots = [sl for sl in self._slots if sl.age < self.max_age]
        self._cursor = self._cursor % max(len(self._slots), 1) if self._slots else 0

        return {
            "images": torch.cat(imgs, dim=0).to(device),
            "next_images": torch.cat(nxts, dim=0).to(device),
            "input_ids": torch.cat(inps, dim=0).to(device),
            "target_ids": torch.cat(tgts, dim=0).to(device),
            "prompt_lens": torch.cat(plens, dim=0).to(device),
            "init_streams": torch.cat(sts, dim=0).to(device),
        }
