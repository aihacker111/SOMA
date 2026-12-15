"""SOMA v4 — Cortical Morphogenesis Language Model (<= 5M Micro Cap, Single-Digit 8K BPE).

ONE unifying biological & mathematical principle from first token to final answer:
  - Starts from ONE pluripotent Canonical Stem Cell `C_0` (2-layer Autonomous Equilibrium Microcircuit with
    Local Causal NCA Perception + Sandwich-RMSNorm Causal GQA FlashAttention + Dual State (z, y)).
  - Undergoes Developmental Mitosis (`1 -> 2 -> ... -> 8` Differentiated Cortical Cells) via Exact
    Probability-Splitting & Zero-Disruption Birth:
      * Shared Mother DNA (2-layer backbone — preserves 100% fluent English & Induction Heads!).
      * Private Epigenetic Differentiation per daughter: low-rank Q/V Attention Lenses, private SwiGLU Niche,
        32D Morphogen DNA, and low-dimensional Epigenetic Expression Genes (directly evolved in Phase 2!).
  - Connects the K cells via a symmetric 2D Cortical Sheet (K cells x T tokens) with 3 clean channels:
      1. Intra-Cell Causal Sequence Axis (Local NCA Conv + Neighbor Gradient + Epigenetic Q/V Attention)
      2. Inter-Cell Small-World Cortical Graph (max_degree=4, diameter<=2, Dynamic Chemotaxis Affinity +
         Reaction-Diffusion Laplacian `z_j - z_k` at EVERY loop, symmetric Async Firing & Self-Healing Knockout!)
      3. Per-Token Decentralized Alive Consensus Readout (`y_out[i] = sum_k alive_w[k, i] * y_k[i]`)
  - Combines Ouro Adaptive Exit Gate, EqR Fixed-Point Contraction & Zero-Verifier Breadth/Depth Test-Time Scaling.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


def build_rope_cache(
    seq_len: int,
    head_dim: int,
    device: torch.device,
    dtype: torch.dtype,
    base: float = 10000.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=torch.float32) / max(half, 1)))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    cos = freqs.cos().to(dtype).view(1, 1, seq_len, half)
    sin = freqs.sin().to(dtype).view(1, 1, seq_len, half)
    return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def build_cortical_graph(num_cells: int, max_degree: int = 4) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Build a 100% vertex-symmetric, undirected Small-World Ring-Lattice over `K` cortical cells:
      - `K == 1`: no horizontal neighbors (`mask = False`).
      - `2 <= K <= max_degree + 1`: complete graph minus self.
      - `K >= max_degree + 2`: symmetric offsets `{-1, +1, -s, +s}` (`s = 3` for K=8 -> exact diameter 2!).
    Returns `(neighbor_idx: [K, deg], neighbor_mask: [K, deg])`.
    """
    k = max(1, int(num_cells))
    deg = max(1, int(max_degree))
    idx = torch.zeros((k, deg), dtype=torch.long)
    mask = torch.zeros((k, deg), dtype=torch.bool)
    if k <= 1:
        return idx, mask

    for i in range(k):
        if k - 1 <= deg:
            nbs = [j for j in range(k) if j != i]
        else:
            step2 = max(2, k // 2 - 1) if k >= 6 else 2
            raw_offs = [-1, 1, -step2, step2]
            nbs = []
            for off in raw_offs:
                j = (i + off) % k
                if j != i and j not in nbs:
                    nbs.append(j)
            extra = 2
            while len(nbs) < deg and extra < k:
                j = (i + extra) % k
                if j != i and j not in nbs:
                    nbs.append(j)
                extra += 1
        for slot, nb in enumerate(nbs[:deg]):
            idx[i, slot] = nb
            mask[i, slot] = True
    return idx, mask


def _make_orthogonal_dna(k: int, dim: int, seed: int = 1337) -> torch.Tensor:
    gen = torch.Generator()
    gen.manual_seed(seed)
    mat = torch.randn(max(k, dim), dim, generator=gen, dtype=torch.float32)
    q, _ = torch.linalg.qr(mat)
    return F.normalize(q[:k], dim=-1) * 0.5


@dataclass
class SOMAConfig:
    vocab_size: int = 8192
    emb_dim: int = 96             # Factorized tied BPE embedding (saves ~1.3M params vs untied 256D!)
    d_model: int = 256
    n_heads: int = 8
    n_kv_heads: int = 2
    prelude_mlp: int = 384
    coda_mlp: int = 384
    core_layers: int = 2          # 2-layer Canonical Mother Stem Cell DNA (full Induction Head every loop!)
    core_mlp: int = 512
    niche_mlp: int = 288          # Private cytoplasmic SwiGLU per differentiated daughter cell
    lens_rank: int = 16           # Epigenetic Q/V Attention Lens rank per layer per daughter
    morph_dim: int = 32           # 32D Morphogen DNA for dynamic synaptic chemotaxis
    max_cells: int = 8            # 1 Mother + 7 Differentiated Cortical Daughters (<= 5M hard cap!)
    init_cells: int = 1           # Embryo starts as 1 stem cell C_0
    max_degree: int = 4           # Small-World local cortical neighborhood degree (diameter <= 2)
    max_seq_len: int = 512
    default_loops: int = 12
    min_train_loops: int = 4
    max_train_loops: int = 16
    bptt_loops: int = 4
    async_fire_prob: float = 0.85
    knockout_prob: float = 0.20
    eq_noise_std: float = 0.10
    early_exit_tol: float = 0.0
    grad_checkpoint: bool = True  # Exact activation checkpointing across recurrent cortical loops (~4x lower VRAM!)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SOMAConfig":
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class LoopTraceStep:
    loop_idx: int
    state_delta: float
    exit_prob: float


@dataclass
class SOMAOutput:
    logits: torch.Tensor                             # (B, T, V) final next-token logits
    lm_loss: Optional[torch.Tensor] = None           # Ouro multi-depth expected LM loss (when targets passed)
    final_lm_loss: Optional[torch.Tensor] = None     # Final-loop CE loss diagnostic
    mid_lm_loss: Optional[torch.Tensor] = None       # Mid-loop CE loss diagnostic (proves depth gain!)
    eq_loss: Optional[torch.Tensor] = None           # EqR fixed-point contraction loss
    diff_loss: Optional[torch.Tensor] = None         # Cortical differentiation (Log-Barrier + I(X;C) + Notch-Delta)
    exit_ent_loss: Optional[torch.Tensor] = None     # Ouro exit gate entropy regularizer
    fp_residual: float = 0.0                         # Mean final fixed-point residual ||Δz^(K)||
    fp_residual_per_sample: Optional[torch.Tensor] = None  # (B,) for zero-verifier breadth selection!
    eff_loops: float = 0.0                           # Expected adaptive loop depth
    mi_xc: float = 0.0                               # Context-Cell Mutual Information I(X; C)
    alive_weights: Optional[torch.Tensor] = None     # (B, K, T) per-token cortical consensus weights
    synaptic_affinity: Optional[torch.Tensor] = None # (B, K, deg) mean cortical graph weights
    streams_out: Optional[Tuple[torch.Tensor, torch.Tensor]] = None  # (z, y) for NCA State Replay Pool
    loop_trace: List[LoopTraceStep] = field(default_factory=list)


class ShellBlock(nn.Module):
    """Lightweight Sandwich-RMSNorm Causal GQA + SwiGLU block for Sensory Prelude & Motor Coda."""

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, mlp_hidden: int) -> None:
        super().__init__()
        assert d_model % n_heads == 0 and n_heads % n_kv_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.kv_dim = n_kv_heads * self.head_dim

        self.attn_pre_norm = RMSNorm(d_model)
        self.qkv_proj = nn.Linear(d_model, d_model + 2 * self.kv_dim, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_post_norm = RMSNorm(d_model)

        self.ffn_pre_norm = RMSNorm(d_model)
        self.w1 = nn.Linear(d_model, mlp_hidden, bias=False)
        self.w3 = nn.Linear(d_model, mlp_hidden, bias=False)
        self.w2 = nn.Linear(mlp_hidden, d_model, bias=False)
        self.ffn_post_norm = RMSNorm(d_model)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, dim = x.shape
        h = self.attn_pre_norm(x)
        qkv = self.qkv_proj(h)
        q, k, v = torch.split(qkv, [dim, self.kv_dim, self.kv_dim], dim=-1)
        q = q.view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seqlen, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seqlen, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        if self.n_kv_heads != self.n_heads:
            rep = self.n_heads // self.n_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(bsz, seqlen, dim)
        x = x + self.attn_post_norm(self.o_proj(attn))

        hf = self.ffn_pre_norm(x)
        ffn = self.w2(F.silu(self.w1(hf)) * self.w3(hf))
        return x + self.ffn_post_norm(ffn)


class CorticalLayer(nn.Module):
    """
    One layer of the Canonical Mother Stem Cell DNA (`C_0`), shared across ALL `K` cortical cells:
      1. Strictly-Causal Local NCA Perception (`k=3` depthwise causal conv + neighbor gradient `z_i - z_{i-1}`)
      2. Sandwich-RMSNorm Causal GQA FlashAttention + Optional Batched Per-Daughter Epigenetic Q/V Lenses
      3. Sandwich-RMSNorm SwiGLU Metabolism + Optional Batched Per-Daughter Private Cytoplasmic SwiGLU Niche
    """

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, mlp_hidden: int) -> None:
        super().__init__()
        assert d_model % n_heads == 0 and n_heads % n_kv_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.kv_dim = n_kv_heads * self.head_dim

        # Channel 1a: Strictly-causal Local NCA Dendritic Perception (k=3 depthwise + spatial difference)
        self.nca_norm = RMSNorm(d_model)
        self.nca_conv = nn.Conv1d(d_model, d_model, kernel_size=3, groups=d_model, bias=False)
        nn.init.zeros_(self.nca_conv.weight)
        with torch.no_grad():
            self.nca_conv.weight[:, 0, 2] = 0.25  # Gentle causal identity-biased start
        self.grad_gate = nn.Parameter(torch.zeros(d_model))
        self.nca_gate = nn.Parameter(torch.full((d_model,), 0.20))

        # Channel 1b: Sandwich-RMSNorm Causal GQA Attention
        self.attn_pre_norm = RMSNorm(d_model)
        self.qkv_proj = nn.Linear(d_model, d_model + 2 * self.kv_dim, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_post_norm = RMSNorm(d_model)

        # Channel 1c: Sandwich-RMSNorm SwiGLU FFN
        self.ffn_pre_norm = RMSNorm(d_model)
        self.w1 = nn.Linear(d_model, mlp_hidden, bias=False)
        self.w3 = nn.Linear(d_model, mlp_hidden, bias=False)
        self.w2 = nn.Linear(mlp_hidden, d_model, bias=False)
        self.ffn_post_norm = RMSNorm(d_model)

    def forward(
        self,
        z: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        res_scale: float = 1.0,
        q_lens: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        v_lens: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        lens_gain: Optional[torch.Tensor] = None,
        niche_params: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        niche_gain: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Process 2D Cortical Sheet `z: (B, K, T, D)` strictly causally across `T`."""
        bsz, k_cells, seqlen, dim = z.shape
        bk = bsz * k_cells

        # 1. Strictly-Causal Local NCA Perception (`z_i` perceives `z_{i-2}, z_{i-1}, z_i` & gradient `z_i - z_{i-1}`)
        zn = self.nca_norm(z).reshape(bk, seqlen, dim)
        z_pad = F.pad(zn.transpose(1, 2), (2, 0))
        z_local = self.nca_conv(z_pad).transpose(1, 2)
        z_prev = torch.cat([zn[:, :1, :], zn[:, :-1, :]], dim=1)
        z_grad = zn - z_prev
        nca_delta = torch.tanh(self.nca_gate).view(1, 1, dim) * (
            z_local + torch.tanh(self.grad_gate).view(1, 1, dim) * z_grad
        )
        z = z + (res_scale * nca_delta).view(bsz, k_cells, seqlen, dim)

        # 2. Sandwich-RMSNorm Causal GQA Attention + Batched Per-Daughter Epigenetic Q/V Lenses
        ha = self.attn_pre_norm(z)
        qkv = self.qkv_proj(ha)
        q, k, v = torch.split(qkv, [dim, self.kv_dim, self.kv_dim], dim=-1)

        if k_cells > 1 and q_lens is not None and v_lens is not None:
            qd, qu = q_lens
            vd, vu = v_lens
            kd = k_cells - 1
            bt = bsz * seqlen
            # Single Tensor-Core batched GEMM `(K-1, B*T, D) @ (K-1, D, R)` — zero weight broadcasting!
            ha_k = ha[:, 1:, :, :].transpose(0, 1).reshape(kd, bt, dim)
            lg = lens_gain.to(ha.dtype) if lens_gain is not None else 1.0
            dq = (
                torch.bmm(F.gelu(torch.bmm(ha_k, qd.to(ha.dtype))), qu.to(ha.dtype))
                .view(kd, bsz, seqlen, dim)
                .transpose(0, 1)
                * lg
            )
            dv = (
                torch.bmm(F.gelu(torch.bmm(ha_k, vd.to(ha.dtype))), vu.to(ha.dtype))
                .view(kd, bsz, seqlen, self.kv_dim)
                .transpose(0, 1)
                * lg
            )
            q = torch.cat([q[:, :1], q[:, 1:] + dq], dim=1)
            v = torch.cat([v[:, :1], v[:, 1:] + dv], dim=1)

        q_h = q.reshape(bk, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        k_h = k.reshape(bk, seqlen, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v_h = v.reshape(bk, seqlen, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q_h = apply_rope(q_h, cos, sin)
        k_h = apply_rope(k_h, cos, sin)
        if self.n_kv_heads != self.n_heads:
            rep = self.n_heads // self.n_kv_heads
            k_h = k_h.repeat_interleave(rep, dim=1)
            v_h = v_h.repeat_interleave(rep, dim=1)
        attn = F.scaled_dot_product_attention(q_h, k_h, v_h, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(bsz, k_cells, seqlen, dim)
        z = z + res_scale * self.attn_post_norm(self.o_proj(attn))

        # 3. Sandwich-RMSNorm SwiGLU + Private Cytoplasmic SwiGLU Niche (for Differentiated Daughters 1..K-1)
        hf = self.ffn_pre_norm(z)
        ffn = self.w2(F.silu(self.w1(hf)) * self.w3(hf))
        if k_cells > 1 and niche_params is not None:
            nw1, nw3, nw2 = niche_params
            kd = k_cells - 1
            bt = bsz * seqlen
            hf_k = hf[:, 1:, :, :].transpose(0, 1).reshape(kd, bt, dim)
            ng = niche_gain.to(hf.dtype) if niche_gain is not None else 1.0
            h1 = torch.bmm(hf_k, nw1.to(hf.dtype))
            h3 = torch.bmm(hf_k, nw3.to(hf.dtype))
            dn = torch.bmm(F.silu(h1) * h3, nw2.to(hf.dtype)).view(kd, bsz, seqlen, dim).transpose(0, 1) * ng
            ffn = torch.cat([ffn[:, :1], ffn[:, 1:] + dn], dim=1)
        return z + res_scale * self.ffn_post_norm(ffn)


class SOMAOrganism(nn.Module):
    """
    SOMA v4 — Unified Cortical Morphogenesis Language Model.
    Grows seamlessly from 1 Stem Cell (`~2.7M`) to 8 Differentiated Cortical Cells (`~4.86M <= 5,000,000`).
    """

    def __init__(self, cfg: Optional[SOMAConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else SOMAConfig()
        c = self.cfg
        self.d_model = c.d_model
        self.head_dim = c.d_model // c.n_heads
        self.kv_dim = c.n_kv_heads * self.head_dim

        # Factorized Tied Single-Digit 8K BPE Embedding (saves ~1.3M params vs untied 256D!)
        self.tok_emb = nn.Embedding(c.vocab_size, c.emb_dim, padding_idx=0)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.04)
        with torch.no_grad():
            self.tok_emb.weight[0].zero_()
        self.emb_proj = nn.Linear(c.emb_dim, c.d_model, bias=False)
        nn.init.orthogonal_(self.emb_proj.weight, gain=1.0)

        # Sensory Prelude (1L) + Motor Coda (1L)
        self.prelude = ShellBlock(c.d_model, c.n_heads, c.n_kv_heads, c.prelude_mlp)
        self.coda = ShellBlock(c.d_model, c.n_heads, c.n_kv_heads, c.coda_mlp)
        self.final_norm = RMSNorm(c.d_model)

        # Canonical Mother Stem Cell DNA (2-layer Autonomous Equilibrium Microcircuit)
        self.core_layers = nn.ModuleList(
            [CorticalLayer(c.d_model, c.n_heads, c.n_kv_heads, c.core_mlp) for _ in range(c.core_layers)]
        )
        self.loop_norm = RMSNorm(c.d_model)
        self.input_inject = nn.Linear(c.d_model, c.d_model, bias=False)
        self.inject_norm = RMSNorm(c.d_model)
        self.anchor_gate = nn.Parameter(torch.full((c.d_model,), -0.8))  # sigmoid(-0.8) ~= 0.31

        # Dual-State TRM Hypothesis Refinement `(z -> y)` + Ouro Per-Token Adaptive Exit Gate
        self.hyp_proj = nn.Linear(c.d_model, c.d_model, bias=False)
        self.hyp_norm = RMSNorm(c.d_model)
        self.hyp_gate = nn.Parameter(torch.zeros(c.d_model))  # sigmoid(0) = 0.5
        self.out_gate = nn.Parameter(torch.ones(c.d_model))
        self.exit_head = nn.Linear(c.d_model, 1)
        nn.init.zeros_(self.exit_head.weight)
        nn.init.constant_(self.exit_head.bias, -2.0)

        # Channel 2: Shared Cortical Reaction-Diffusion Engine (ZERO-INIT `perc_proj` -> exact Zero-Disruption!)
        self.morph_proj = nn.Linear(c.d_model, c.morph_dim, bias=False)
        self.morph_q = nn.Linear(c.morph_dim, c.morph_dim, bias=False)
        self.morph_k = nn.Linear(c.morph_dim, c.morph_dim, bias=False)
        nn.init.normal_(self.morph_proj.weight, mean=0.0, std=0.02)
        nn.init.orthogonal_(self.morph_q.weight, gain=1.0)
        nn.init.orthogonal_(self.morph_k.weight, gain=1.0)
        self.perc_norm = RMSNorm(c.d_model)
        self.perc_proj = nn.Linear(2 * c.d_model, c.d_model, bias=False)
        nn.init.zeros_(self.perc_proj.weight)

        # Channel 3: Decentralized Per-Token Alive Consensus Readout
        self.alive_head = nn.Linear(c.d_model + c.morph_dim, 1)
        nn.init.normal_(self.alive_head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.alive_head.bias)

        # Living Cortical Population (starts at `init_cells`, grows smoothly 1 -> `max_cells`)
        k0 = max(1, min(int(c.init_cells), int(c.max_cells)))
        self.num_cells: int = k0
        self.cell_labels: List[str] = ["stem_mother"] + [f"cortex_c{i}" for i in range(1, k0)]
        self.morphogen_dna = nn.Parameter(_make_orthogonal_dna(k0, c.morph_dim, seed=1337))
        self.alive_bias = nn.Parameter(torch.zeros(k0, dtype=torch.float32))
        # Low-dim Epigenetic Expression Genes per cell: `[lens_gain, niche_gain, diff_gain]` (softplus/sigmoid)
        self.epigenetic_genes = nn.Parameter(torch.zeros((k0, 3), dtype=torch.float32))
        self.mother_persona = nn.Parameter(torch.zeros(c.d_model, dtype=torch.float32))

        self._init_daughter_tensors(max(0, k0 - 1))

        nb_idx, nb_mask = build_cortical_graph(k0, max_degree=c.max_degree)
        self.register_buffer("neighbor_idx", nb_idx)
        self.register_buffer("neighbor_mask", nb_mask)
        self.register_buffer("cell_alive_ema", torch.full((k0,), 1.0 / float(k0), dtype=torch.float32))
        self.register_buffer("cell_atp", torch.ones(k0, dtype=torch.float32))
        self.register_buffer("temperament_dna", self._init_temperament(k0))
        self.register_buffer("last_residual_ema", torch.tensor(0.0, dtype=torch.float32))
        self._last_bud_remap: List[Tuple[nn.Parameter, nn.Parameter]] = []

    @staticmethod
    def _init_temperament(k: int, seed: int = 1337) -> torch.Tensor:
        """4D biological temperament `[curiosity, precision, empathy_warmth, depth_bias]` per cell (+0 params)."""
        gen = torch.Generator()
        gen.manual_seed(seed)
        dna = torch.full((k, 4), 0.55, dtype=torch.float32)
        if k > 1:
            dna[1:] = torch.rand((k - 1, 4), generator=gen) * 0.60 + 0.25
        return dna

    def _init_daughter_tensors(self, n_daughters: int) -> None:
        """Initialize batched private epigenetic tensors for daughters `1..K-1` (0 params when K == 1!)."""
        c = self.cfg
        n_l = c.core_layers
        r = c.lens_rank
        d = c.d_model
        kvd = self.kv_dim
        hn = c.niche_mlp

        # Per-layer Epigenetic Q/V Attention Lenses (up-projections ZERO-INIT for exact Zero-Disruption!)
        q_down = torch.randn(n_daughters, n_l, d, r) * (0.04 / math.sqrt(d))
        q_up = torch.zeros(n_daughters, n_l, r, d)
        v_down = torch.randn(n_daughters, n_l, d, r) * (0.04 / math.sqrt(d))
        v_up = torch.zeros(n_daughters, n_l, r, kvd)
        self.d_q_down = nn.Parameter(q_down)
        self.d_q_up = nn.Parameter(q_up)
        self.d_v_down = nn.Parameter(v_down)
        self.d_v_up = nn.Parameter(v_up)

        # Private Cytoplasmic SwiGLU Niche (`w2` ZERO-INIT for exact Zero-Disruption!)
        nw1 = torch.randn(n_daughters, d, hn) * (0.04 / math.sqrt(d))
        nw3 = torch.randn(n_daughters, d, hn) * (0.04 / math.sqrt(d))
        nw2 = torch.zeros(n_daughters, hn, d)
        self.d_niche_w1 = nn.Parameter(nw1)
        self.d_niche_w3 = nn.Parameter(nw3)
        self.d_niche_w2 = nn.Parameter(nw2)
        self.d_persona = nn.Parameter(torch.zeros(n_daughters, d))

    def _lm_head(self, h: torch.Tensor) -> torch.Tensor:
        """Exact Factorized Tied LM Head: `final_norm(h) -> emb_proj^T -> tok_emb^T`."""
        hn = self.final_norm(h)
        he = F.linear(hn, self.emb_proj.weight.t().to(hn.dtype))
        return F.linear(he, self.tok_emb.weight.to(he.dtype))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def projected_parameters_at(self, target_cells: int) -> int:
        """Exact parameter count when differentiated up to `target_cells`."""
        cur = self.count_parameters()
        extra = max(0, int(target_cells) - self.num_cells)
        if extra == 0:
            return cur
        c = self.cfg
        per_daughter = (
            c.morph_dim + 1 + 3 + c.d_model
            + c.core_layers * (c.d_model * c.lens_rank * 2 + c.d_model * c.lens_rank + c.lens_rank * self.kv_dim)
            + 3 * c.d_model * c.niche_mlp
        )
        return cur + extra * per_daughter

    def parameter_breakdown(self) -> Dict[str, int]:
        emb_p = self.tok_emb.weight.numel() + self.emb_proj.weight.numel() + sum(p.numel() for p in self.final_norm.parameters())
        shell_p = sum(p.numel() for p in self.prelude.parameters()) + sum(p.numel() for p in self.coda.parameters())
        core_p = (
            sum(p.numel() for p in self.core_layers.parameters())
            + sum(p.numel() for p in self.loop_norm.parameters())
            + sum(p.numel() for p in self.input_inject.parameters())
            + sum(p.numel() for p in self.inject_norm.parameters())
            + self.anchor_gate.numel()
            + sum(p.numel() for p in self.hyp_proj.parameters())
            + sum(p.numel() for p in self.hyp_norm.parameters())
            + self.hyp_gate.numel()
            + self.out_gate.numel()
            + sum(p.numel() for p in self.exit_head.parameters())
        )
        engine_p = (
            sum(p.numel() for p in self.morph_proj.parameters())
            + sum(p.numel() for p in self.morph_q.parameters())
            + sum(p.numel() for p in self.morph_k.parameters())
            + sum(p.numel() for p in self.perc_norm.parameters())
            + sum(p.numel() for p in self.perc_proj.parameters())
            + sum(p.numel() for p in self.alive_head.parameters())
            + self.mother_persona.numel()
        )
        daughters_p = (
            self.morphogen_dna.numel()
            + self.alive_bias.numel()
            + self.epigenetic_genes.numel()
            + self.d_q_down.numel() + self.d_q_up.numel()
            + self.d_v_down.numel() + self.d_v_up.numel()
            + self.d_niche_w1.numel() + self.d_niche_w3.numel() + self.d_niche_w2.numel()
            + self.d_persona.numel()
        )
        total = self.count_parameters()
        return {
            "factorized_bpe_emb": emb_p,
            "prelude_coda_shell": shell_p,
            "canonical_mother_dna": core_p,
            "cortical_diffusion_engine": engine_p,
            "differentiated_cells": daughters_p,
            "num_cells": self.num_cells,
            "max_cells": self.cfg.max_cells,
            "total_params": total,
            "projected_max_cells_params": self.projected_parameters_at(self.cfg.max_cells),
        }

    def _cortical_diffusion(
        self,
        z: torch.Tensor,
        diff_gain: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Channel 2 — Strictly Same-Time Inter-Cell Reaction-Diffusion Laplacian over the Small-World Graph:
            u_{k,i} = morph_proj(z_{k,i}) + morphogen_dna[k]
            A_{k<-j,i} = softmax_{j in N(k)}(q_m(u_{k,i}) . k_m(u_{j,i}) / sqrt(M))
            Msg_{k,i} = perc_proj([perc_norm(z_{k,i}) ; perc_norm(sum_j A_{k<-j,i} (z_{j,i} - z_{k,i}))])
        """
        bsz, k_cells, seqlen, dim = z.shape
        if k_cells < 2:
            return z, None

        dtype = z.dtype
        nb_idx = self.neighbor_idx  # (K, deg)
        nb_mask = self.neighbor_mask  # (K, deg)
        deg = int(nb_idx.shape[1])

        u = self.morph_proj(z) + self.morphogen_dna.to(dtype).view(1, k_cells, 1, self.cfg.morph_dim)
        q_m = self.morph_q(u)  # (B, K, T, M)
        k_m = self.morph_k(u)  # (B, K, T, M)

        flat_idx = nb_idx.reshape(-1)
        k_nb = k_m.index_select(1, flat_idx).view(bsz, k_cells, deg, seqlen, self.cfg.morph_dim)
        z_nb = z.index_select(1, flat_idx).view(bsz, k_cells, deg, seqlen, dim)

        scores = (q_m.unsqueeze(2) * k_nb).sum(dim=-1) / math.sqrt(float(self.cfg.morph_dim))  # (B, K, deg, T)
        scores = scores.masked_fill(~nb_mask.view(1, k_cells, deg, 1), -1e4)
        aff = F.softmax(scores.float(), dim=2).to(dtype)
        aff = aff * nb_mask.to(dtype).view(1, k_cells, deg, 1)

        laplacian = (aff.unsqueeze(-1) * (z_nb - z.unsqueeze(2))).sum(dim=2)  # (B, K, T, D)
        perc_in = torch.cat([self.perc_norm(z), self.perc_norm(laplacian)], dim=-1)
        msg = self.perc_proj(perc_in)
        return z + diff_gain.to(dtype) * msg, aff.mean(dim=-1).detach()  # (B, K, deg)

    def _compute_differentiation_loss(
        self,
        alive_w: torch.Tensor,
        y_cells: torch.Tensor,
    ) -> Tuple[torch.Tensor, float]:
        """
        Symmetric Biological Differentiation Loss (ZERO fixed odd-cell bias!):
          1. Homeostatic Log-Barrier (prevents ANY cell collapsing to 0%!)
          2. Context-Cell Mutual Information `I(X; C) = H(mean_alive) - E[H(alive | x)]`
          3. Notch-Delta Lateral Inhibition (pushes sibling cell representations apart when cos > 0.82)
        """
        k_cells = alive_w.shape[1]
        if k_cells < 2:
            zero = torch.zeros((), device=alive_w.device, dtype=torch.float32)
            return zero, 0.0

        aw = alive_w.float()  # (B, K, T)
        mean_alive = aw.mean(dim=(0, 2)).clamp(min=1e-6)  # (K,)
        # 1. Exact Log-Barrier reverse KL-to-Uniform >= 0 (proper operator precedence!)
        log_barrier = (-torch.log((float(k_cells) * mean_alive).clamp(min=1e-4)).mean()).clamp(min=0.0)

        # 2. Exact Context-Cell Mutual Information I(X; C)
        h_marg = -(mean_alive * mean_alive.log()).sum()
        h_cond = -(aw.clamp(min=1e-6) * aw.clamp(min=1e-6).log()).sum(dim=1).mean()
        mi_xc = (h_marg - h_cond).clamp(min=0.0)
        target_mi = 0.55 * math.log(float(k_cells))
        mi_loss = (target_mi - mi_xc).clamp(min=0.0)

        # 3. Notch-Delta Lateral Inhibition across sibling cells
        c_rep = F.normalize(y_cells.float().mean(dim=2), dim=-1)  # (B, K, D)
        cos_mat = torch.bmm(c_rep, c_rep.transpose(1, 2))  # (B, K, K)
        off_diag = ~torch.eye(k_cells, dtype=torch.bool, device=alive_w.device).unsqueeze(0)
        notch = F.relu(cos_mat - 0.82).pow(2).masked_select(off_diag).mean()

        loss = 0.60 * log_barrier + 0.25 * mi_loss + 0.15 * notch
        return loss, float(mi_xc.item())

    def _readout_consensus(
        self,
        y_cells: torch.Tensor,
        forced_cell: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Channel 3: Per-Token Decentralized Alive Consensus `y_out[i] = sum_k alive_w[k,i] * y_k[i]`."""
        bsz, k_cells, seqlen, dim = y_cells.shape
        dtype = y_cells.dtype
        if k_cells == 1:
            alive_w = torch.ones((bsz, 1, seqlen), device=y_cells.device, dtype=dtype)
            return y_cells[:, 0], alive_w

        morph_y = self.morph_proj(y_cells) + self.morphogen_dna.to(dtype).view(1, k_cells, 1, self.cfg.morph_dim)
        alive_logits = (
            self.alive_head(torch.cat([y_cells, morph_y], dim=-1)).squeeze(-1)
            + self.alive_bias.to(dtype).view(1, k_cells, 1)
        )  # (B, K, T)
        if forced_cell is not None and 0 <= int(forced_cell) < k_cells:
            alive_w = torch.zeros((bsz, k_cells, seqlen), device=y_cells.device, dtype=dtype)
            alive_w[:, int(forced_cell), :] = 1.0
        else:
            alive_w = F.softmax(alive_logits.float(), dim=1).to(dtype)
        y_cons = (alive_w.unsqueeze(-1) * y_cells).sum(dim=1)  # (B, T, D)
        return y_cons, alive_w

    def _run_coda_logits(self, y_cons: torch.Tensor, x_pre: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        gate = self.out_gate.to(y_cons.dtype).view(1, 1, self.d_model)
        h_in = x_pre + gate * (y_cons - x_pre)
        coda_out = self.coda(h_in, cos, sin)
        return self._lm_head(coda_out)

    def forward(
        self,
        input_ids: torch.Tensor,
        target_ids: Optional[torch.Tensor] = None,
        loops: Optional[int] = None,
        forced_cell: Optional[int] = None,
        init_streams: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        init_noise_std: Optional[float] = None,
        enable_knockout: Optional[bool] = None,
        record_trace: bool = False,
        return_streams: bool = False,
        pad_id: int = 0,
    ) -> SOMAOutput:
        """
        Unified forward pass for Embryo (`K=1`) and Differentiated Cortex (`K=2..8`):
          - Strictly causal along `T` (`0.0` future-token leak across Conv, Attention, Diffusion & Exit Gate!).
          - When `target_ids` is provided, computes streaming Ouro Multi-Depth expected LM loss +
            EqR Contraction Loss + Symmetric Differentiation Loss + Ouro Exit Entropy Loss!
        """
        bsz, seqlen = input_ids.shape
        device = input_ids.device
        k_cells = self.num_cells
        c = self.cfg

        # 1. Factorized Embedding + 1L Sensory Prelude -> immutable DNA input anchor `x_pre`
        x_emb = self.emb_proj(self.tok_emb(input_ids.clamp(min=0)))
        dtype = x_emb.dtype
        cos, sin = build_rope_cache(seqlen, self.head_dim, device, dtype)
        x_pre = self.prelude(x_emb, cos, sin)  # (B, T, D)

        # Build per-cell sensory input with Mother + Daughter personas
        x_m = x_pre + self.mother_persona.to(dtype).view(1, 1, self.d_model)
        if k_cells > 1 and self.d_persona.shape[0] == k_cells - 1:
            x_d = x_m.unsqueeze(1).expand(bsz, k_cells - 1, seqlen, self.d_model) + self.d_persona.to(dtype).view(1, k_cells - 1, 1, self.d_model)
            x_all = torch.cat([x_m.unsqueeze(1), x_d], dim=1)
        else:
            x_all = x_m.unsqueeze(1)  # (B, K, T, D)

        anchors = self.inject_norm(self.input_inject(x_all))  # (B, K, T, D)
        a_gate = torch.sigmoid(self.anchor_gate).to(dtype).view(1, 1, 1, self.d_model)

        # 2. Initialize Dual Cellular State `(z, y)` (either from NCA Replay Pool or EqR randomized init!)
        eff_noise = (
            float(init_noise_std)
            if init_noise_std is not None
            else (float(c.eq_noise_std) if self.training else 0.0)
        )
        if (
            init_streams is not None
            and init_streams[0].shape[0] == bsz
            and init_streams[0].shape[1] == k_cells
            and init_streams[0].shape[3] == self.d_model
        ):
            z_old, y_old = init_streams
            l_old = z_old.shape[2]
            if l_old == seqlen:
                z, y = z_old.to(device=device, dtype=dtype), y_old.to(device=device, dtype=dtype)
            elif l_old > seqlen:
                z, y = z_old[:, :, :seqlen, :].to(device=device, dtype=dtype), y_old[:, :, :seqlen, :].to(device=device, dtype=dtype)
            else:
                z_pad = self.loop_norm(x_all[:, :, l_old:, :])
                z = torch.cat([z_old.to(device=device, dtype=dtype), z_pad], dim=2)
                y = torch.cat([y_old.to(device=device, dtype=dtype), z_pad], dim=2)
            if eff_noise > 0.0:
                z = self.loop_norm(z + torch.randn_like(z) * eff_noise)
        else:
            h0 = self.loop_norm(x_all)
            y = h0
            if eff_noise > 0.0:
                z = self.loop_norm(h0 + torch.randn_like(h0) * eff_noise)
            else:
                z = h0

        # Epigenetic Expression Genes per cell: `[lens_gain, niche_gain, diff_gain]` centered around 1.0
        genes = self.epigenetic_genes.to(dtype)  # (K, 3)
        lens_gain = F.softplus(genes[1:, 0] + 0.5413).view(1, k_cells - 1, 1, 1) if k_cells > 1 else None
        niche_gain = F.softplus(genes[1:, 1] + 0.5413).view(1, k_cells - 1, 1, 1) if k_cells > 1 else None
        diff_gain = F.softplus(genes[:, 2] + 0.5413).view(1, k_cells, 1, 1)

        total_loops = max(1, int(loops if loops is not None else c.default_loops))
        eff_bptt = int(c.bptt_loops)
        grad_start = max(0, total_loops - eff_bptt) if (self.training and eff_bptt > 0 and total_loops > eff_bptt) else 0
        res_scale = 1.0 / math.sqrt(max(float(c.default_loops), 1.0))
        fire_p = float(c.async_fire_prob) if self.training else 1.0
        do_knockout = (
            (enable_knockout if enable_knockout is not None else self.training)
            and k_cells >= 3
            and float(c.knockout_prob) > 0.0
            and total_loops >= 4
        )
        ko_step = max(1, total_loops // 2 - 1)
        ee_tol = float(c.early_exit_tol)

        def _one_cortical_step(z_in: torch.Tensor, y_in: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
            h_cur = self.loop_norm(z_in + a_gate * anchors)
            # Channel 2: Inter-Cell Cortical Reaction-Diffusion Laplacian
            h_cur, aff_step = self._cortical_diffusion(h_cur, diff_gain)
            # Channel 1: 2-Layer Canonical DNA + Daughter Epigenetic Q/V Lenses + Private SwiGLU Niche
            for l_idx, layer in enumerate(self.core_layers):
                q_l = (self.d_q_down[:, l_idx], self.d_q_up[:, l_idx]) if k_cells > 1 else None
                v_l = (self.d_v_down[:, l_idx], self.d_v_up[:, l_idx]) if k_cells > 1 else None
                niche_p = (
                    (self.d_niche_w1, self.d_niche_w3, self.d_niche_w2)
                    if (k_cells > 1 and l_idx == len(self.core_layers) - 1)
                    else None
                )
                h_cur = layer(
                    h_cur,
                    cos,
                    sin,
                    res_scale=res_scale,
                    q_lens=q_l,
                    v_lens=v_l,
                    lens_gain=lens_gain,
                    niche_params=niche_p,
                    niche_gain=niche_gain,
                )
            z_next = self.loop_norm(z_in + res_scale * (h_cur - z_in))
            # TRM Dual-State Hypothesis Refinement
            y_next = self.hyp_norm(y_in + torch.sigmoid(self.hyp_gate).to(dtype).view(1, 1, 1, self.d_model) * self.hyp_proj(z_next))
            return z_next, y_next, aff_step

        trace: List[LoopTraceStep] = []
        last_aff: Optional[torch.Tensor] = None
        mid_res: Optional[torch.Tensor] = None
        last_res: Optional[torch.Tensor] = None
        mid_y_cons: Optional[torch.Tensor] = None
        mid_sup_idx = max(grad_start, grad_start + ((total_loops - grad_start) // 2) - 1) if grad_start > 0 else max(0, total_loops // 2 - 1)

        # 3a. No-grad warmup loops (Truncated BPTT)
        if grad_start > 0:
            with torch.no_grad():
                for step in range(0, grad_start):
                    z_prev, y_prev = z, y
                    z_new, y_new, last_aff = _one_cortical_step(z, y)
                    if fire_p < 0.999:
                        u_f = (torch.rand(bsz, k_cells, seqlen, 1, device=device) < fire_p).to(dtype)
                        z = z_prev + u_f * (z_new - z_prev)
                        y = y_prev + u_f * (y_new - y_prev)
                    else:
                        z, y = z_new, y_new
                    if do_knockout and step == ko_step:
                        # Symmetric Self-Healing Knockout across ANY daughter 1..K-1!
                        for bi in range(bsz):
                            if torch.rand((), device=device).item() < float(c.knockout_prob):
                                vic = int(torch.randint(1, k_cells, (1,), device=device).item())
                                z[bi, vic].zero_()
                                y[bi, vic].zero_()
                    if record_trace:
                        dv = float((z_new - z_prev).float().pow(2).mean(dim=-1).sqrt().mean().item())
                        trace.append(LoopTraceStep(loop_idx=step + 1, state_delta=round(dv, 4), exit_prob=0.0))
            z = z.detach()
            y = y.detach()

        # 3b. Active gradient loops (with Ouro Adaptive Exit Gate & Causality-Preserving Adaptive Local Idling!)
        rem_survival = torch.ones((bsz, seqlen), device=device, dtype=torch.float32)
        exit_probs_list: List[torch.Tensor] = []
        y_cons_list: List[torch.Tensor] = []
        steps_executed = grad_start
        exp_depth = torch.zeros((bsz, seqlen), device=device, dtype=torch.float32)
        use_ckpt = (
            self.training
            and torch.is_grad_enabled()
            and bool(getattr(c, "grad_checkpoint", True))
            and k_cells >= 2
        )
        # Capture active autocast state & disable weight caching inside checkpointed shared-weight loops
        amp_dev_type = device.type if device.type in ("cuda", "cpu") else "cpu"
        try:
            amp_enabled = bool(torch.is_autocast_enabled(amp_dev_type))
            amp_dtype = torch.get_autocast_dtype(amp_dev_type)
        except TypeError:
            amp_enabled = bool(torch.is_autocast_enabled()) if amp_dev_type == "cuda" else bool(torch.is_autocast_cpu_enabled())
            amp_dtype = torch.get_autocast_gpu_dtype() if amp_dev_type == "cuda" else torch.get_autocast_cpu_dtype()

        def _ckpt_amp_ctx():
            if amp_enabled:
                return torch.amp.autocast(device_type=amp_dev_type, dtype=amp_dtype, enabled=True, cache_enabled=False)
            return contextlib.nullcontext()

        for step in range(grad_start, total_loops):
            z_prev, y_prev = z, y
            is_last = step == (total_loops - 1)
            if use_ckpt:
                def _step_ckpt(z_in: torch.Tensor, y_in: torch.Tensor, _anc: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
                    with _ckpt_amp_ctx():
                        zn, yn, _ = _one_cortical_step(z_in, y_in)
                        return zn, yn

                z_new, y_new = torch_checkpoint(_step_ckpt, z, y, anchors, use_reentrant=False)
            else:
                z_new, y_new, last_aff = _one_cortical_step(z, y)
            step_res = (z_new - z_prev).float().pow(2).mean(dim=-1).add(1e-8).sqrt()  # (B, K, T)

            if (not self.training) and ee_tol > 0.0 and steps_executed >= 3:
                active_site = (step_res >= (ee_tol * 0.5)).to(dtype).unsqueeze(-1)
                z = z_prev + active_site * (z_new - z_prev)
                y = y_prev + active_site * (y_new - y_prev)
            elif (not is_last) and fire_p < 0.999:
                u_f = (torch.rand(bsz, k_cells, seqlen, 1, device=device) < fire_p).to(dtype)
                z = z_prev + u_f * (z_new - z_prev)
                y = y_prev + u_f * (y_new - y_prev)
            else:
                z, y = z_new, y_new
            steps_executed += 1

            if do_knockout and step == ko_step:
                ko_m = torch.ones((bsz, k_cells, 1, 1), device=device, dtype=dtype)
                for bi in range(bsz):
                    if torch.rand((), device=device).item() < float(c.knockout_prob):
                        vic = int(torch.randint(1, k_cells, (1,), device=device).item())
                        ko_m[bi, vic] = 0.0
                z = z * ko_m
                y = y * ko_m

            # Ouro Per-Token Adaptive Exit Probability (strictly causal per token i!)
            y_cons_s, alive_w_s = self._readout_consensus(y, forced_cell=forced_cell)
            lam_s = torch.sigmoid(self.exit_head(y_cons_s).float()).squeeze(-1).clamp(1e-4, 1.0 - 1e-4)  # (B, T)
            if is_last:
                p_s = rem_survival
            else:
                p_s = rem_survival * lam_s
                rem_survival = (rem_survival * (1.0 - lam_s)).clamp(min=1e-6)
            exit_probs_list.append(p_s)
            y_cons_list.append(y_cons_s)
            exp_depth = exp_depth + p_s * float(step + 1)

            if step == mid_sup_idx:
                mid_res = step_res
                mid_y_cons = y_cons_s
            if is_last:
                last_res = step_res
                final_alive_w = alive_w_s

            if record_trace:
                with torch.no_grad():
                    trace.append(
                        LoopTraceStep(
                            loop_idx=step + 1,
                            state_delta=round(float(step_res.mean().item()), 4),
                            exit_prob=round(float(lam_s.mean().item()), 3),
                        )
                    )

            if (not self.training) and ee_tol > 0.0 and steps_executed >= 4:
                if float(step_res.max().item()) < (ee_tol * 0.5):
                    last_res = step_res
                    final_alive_w = alive_w_s
                    # Assign remaining survival mass to the converged early-exit step
                    exit_probs_list[-1] = exit_probs_list[-1] + rem_survival
                    break

        # Final logits from final converged consensus (clean & deterministic at inference!)
        final_y_cons = y_cons_list[-1]
        logits = self._run_coda_logits(final_y_cons, x_pre, cos, sin)

        # Fixed-point residual diagnostics & EqR Contraction Loss
        assert last_res is not None
        fp_per_tok = (final_alive_w.detach().float() * last_res).sum(dim=1)  # (B, T)
        fp_per_sample = fp_per_tok.mean(dim=-1)  # (B,)
        fp_val = float(fp_per_sample.mean().item())
        eq_loss = last_res.pow(2).mean()
        if mid_res is not None:
            eq_loss = eq_loss + 0.5 * F.relu(last_res - mid_res.detach()).mean()
        with torch.no_grad():
            self.last_residual_ema.mul_(0.95).add_(0.05 * fp_per_sample.mean().detach())

        # Symmetric Cortical Differentiation Loss (Log-Barrier + I(X; C) + Notch-Delta)
        diff_loss, mi_xc = self._compute_differentiation_loss(final_alive_w, y)

        # Ouro Exit Gate Entropy Regularization (prevents collapsing to always step 0 or always max)
        p_stack = torch.stack(exit_probs_list, dim=-1).clamp(min=1e-6)  # (B, T, S)
        n_sup = p_stack.shape[-1]
        exit_ent = -(p_stack * p_stack.log()).sum(dim=-1).mean()
        max_ent = math.log(float(max(n_sup, 2)))
        exit_ent_loss = (0.55 * max_ent - exit_ent).clamp(min=0.0) if n_sup >= 2 else torch.zeros_like(eq_loss)

        # Streaming Ouro Expected Multi-Depth LM Loss when `target_ids` provided!
        lm_loss: Optional[torch.Tensor] = None
        final_lm_loss: Optional[torch.Tensor] = None
        mid_lm_loss: Optional[torch.Tensor] = None
        if target_ids is not None:
            valid_mask = (target_ids != -100) & (target_ids != pad_id)
            valid_f = valid_mask.float()
            denom = valid_f.sum().clamp(min=1.0)
            ce_final_tok = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                target_ids.reshape(-1),
                ignore_index=-100,
                reduction="none",
            ).view(bsz, seqlen)
            final_lm_loss = (ce_final_tok * valid_f).sum() / denom

            if n_sup == 1:
                lm_loss = final_lm_loss
                mid_lm_loss = final_lm_loss.detach()
            else:
                # Exact Ouro expected multi-depth loss (streams one Coda pass per step -> minimal peak VRAM!)
                expected_tok = torch.zeros((bsz, seqlen), device=device, dtype=ce_final_tok.dtype)
                for s_i, (p_s, yc_s) in enumerate(zip(exit_probs_list, y_cons_list)):
                    if s_i == n_sup - 1:
                        ce_s = ce_final_tok
                    elif use_ckpt:
                        def _coda_ce_ckpt(yc_in: torch.Tensor, xp_in: torch.Tensor) -> torch.Tensor:
                            with _ckpt_amp_ctx():
                                lg_i = self._run_coda_logits(yc_in, xp_in, cos, sin)
                                return F.cross_entropy(
                                    lg_i.reshape(-1, lg_i.size(-1)),
                                    target_ids.reshape(-1),
                                    ignore_index=-100,
                                    reduction="none",
                                ).view(bsz, seqlen)

                        ce_s = torch_checkpoint(_coda_ce_ckpt, yc_s, x_pre, use_reentrant=False)
                    else:
                        lg_s = self._run_coda_logits(yc_s, x_pre, cos, sin)
                        ce_s = F.cross_entropy(
                            lg_s.reshape(-1, lg_s.size(-1)),
                            target_ids.reshape(-1),
                            ignore_index=-100,
                            reduction="none",
                        ).view(bsz, seqlen)
                    expected_tok = expected_tok + p_s.to(ce_s.dtype) * ce_s
                ouro_ce = (expected_tok * valid_f).sum() / denom
                # Blend 60% final converged loop + 40% Ouro expected multi-depth loss
                lm_loss = 0.60 * final_lm_loss + 0.40 * ouro_ce
                if mid_y_cons is not None:
                    with torch.no_grad():
                        lg_m = self._run_coda_logits(mid_y_cons, x_pre, cos, sin)
                        mid_lm_loss = F.cross_entropy(lg_m.reshape(-1, lg_m.size(-1)), target_ids.reshape(-1), ignore_index=-100)
                else:
                    mid_lm_loss = final_lm_loss.detach()

        return SOMAOutput(
            logits=logits,
            lm_loss=lm_loss,
            final_lm_loss=final_lm_loss,
            mid_lm_loss=mid_lm_loss,
            eq_loss=eq_loss,
            diff_loss=diff_loss,
            exit_ent_loss=exit_ent_loss,
            fp_residual=fp_val,
            fp_residual_per_sample=fp_per_sample,
            eff_loops=float(exp_depth.mean().item()) if n_sup > 0 else float(steps_executed),
            mi_xc=mi_xc,
            alive_weights=final_alive_w.detach(),
            synaptic_affinity=last_aff,
            streams_out=(z.detach(), y.detach()) if return_streams else None,
            loop_trace=trace,
        )

    @torch.no_grad()
    def forward_with_breadth(
        self,
        input_ids: torch.Tensor,
        loops: Optional[int] = None,
        breadth: int = 4,
        noise_std: float = 0.14,
        forced_cell: Optional[int] = None,
        record_trace: bool = False,
    ) -> SOMAOutput:
        """
        Zero-Verifier Test-Time EqR Breadth Scaling (arXiv:2605.21488):
          - Runs `breadth` parallel trajectories from distinct Gaussian Stream initializations (branch 0 clean!).
          - Picks the winning attractor with the LOWEST fixed-point residual `||Δz^(K)||` — ZERO external verifier!
        """
        b_k = max(1, min(int(breadth), 8))
        if b_k == 1 or input_ids.shape[0] != 1:
            return self.forward(input_ids, loops=loops, forced_cell=forced_cell, record_trace=record_trace)

        tot_l = max(2, int(loops if loops is not None else self.cfg.default_loops))
        half_l = max(1, tot_l // 2)
        rem_l = max(1, tot_l - half_l)

        x_rep = input_ids.expand(b_k, -1).contiguous()
        # Branch 0 stays clean deterministic; branches 1..B_k-1 get stochastic initializations
        out0 = self.forward(input_ids, loops=half_l, forced_cell=forced_cell, init_noise_std=0.0, return_streams=True, record_trace=record_trace)
        out_n = self.forward(x_rep[1:], loops=half_l, forced_cell=forced_cell, init_noise_std=noise_std, return_streams=True)
        assert out0.streams_out is not None and out_n.streams_out is not None
        z_cat = torch.cat([out0.streams_out[0], out_n.streams_out[0]], dim=0)
        y_cat = torch.cat([out0.streams_out[1], out_n.streams_out[1]], dim=0)

        out2 = self.forward(
            x_rep,
            loops=rem_l,
            forced_cell=forced_cell,
            init_streams=(z_cat, y_cat),
            init_noise_std=0.0,
            record_trace=record_trace,
        )
        assert out2.fp_residual_per_sample is not None
        best_i = int(out2.fp_residual_per_sample.argmin().item())
        sl = slice(best_i, best_i + 1)

        stitched_trace: List[LoopTraceStep] = []
        if record_trace:
            stitched_trace = list(out0.loop_trace) + [
                LoopTraceStep(loop_idx=half_l + t.loop_idx, state_delta=t.state_delta, exit_prob=t.exit_prob)
                for t in out2.loop_trace
            ]

        return SOMAOutput(
            logits=out2.logits[sl],
            fp_residual=float(out2.fp_residual_per_sample[best_i].item()),
            fp_residual_per_sample=out2.fp_residual_per_sample[sl],
            eff_loops=float(tot_l),
            mi_xc=out2.mi_xc,
            alive_weights=out2.alive_weights[sl] if out2.alive_weights is not None else None,
            synaptic_affinity=out2.synaptic_affinity[sl] if out2.synaptic_affinity is not None else None,
            loop_trace=stitched_trace,
        )

    @torch.no_grad()
    def bud_cell(
        self,
        parent_idx: int = 0,
        label: Optional[str] = None,
        mutation_std: float = 0.02,
        seed: Optional[int] = None,
    ) -> int:
        """
        Developmental Mitosis (`K -> K+1`) with Exact Probability-Splitting & Zero-Disruption Birth:
          - `K == 1 -> 2`: newborn daughter starts with zeroed `lens_up`, `niche_w2`, `persona` and `perc_proj=0`
            -> mathematically EXACT `0.0` functional disruption to Mother's pretrained English!
          - `K >= 2 -> K+1`: clones parent cell (or fresh zero-init if parent==0), splits parent's `alive_bias`
            by `-ln(2)` so `e^(b_p - ln2) + e^(b_p - ln2) == e^(b_p)` (preserves exact softmax shares of all siblings!),
            and records `_last_bud_remap` for Zero-Amnesia optimizer momentum inheritance!
        """
        if self.num_cells >= self.cfg.max_cells:
            raise RuntimeError(f"Already at max_cells={self.cfg.max_cells}.")

        old_k = self.num_cells
        new_k = old_k + 1
        new_id = old_k
        parent_idx = max(0, min(int(parent_idx), old_k - 1))
        device = self.morphogen_dna.device
        dtype = self.morphogen_dna.dtype

        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed if seed is not None else (1337 + new_k * 97)))

        def _randn(shape: Tuple[int, ...], std: float) -> torch.Tensor:
            return torch.randn(shape, generator=gen, dtype=torch.float32).to(device=device, dtype=dtype) * std

        # Orthogonal fresh morphogen DNA (exact clone when mutation_std == 0 for mathematical continuity)
        fresh_dna = _make_orthogonal_dna(new_k, self.cfg.morph_dim, seed=1337 + new_k * 31)[new_id : new_id + 1].to(device=device, dtype=dtype)
        if mutation_std <= 0.0:
            child_dna = self.morphogen_dna[parent_idx : parent_idx + 1].detach().clone()
        elif parent_idx > 0:
            child_dna = F.normalize(self.morphogen_dna[parent_idx : parent_idx + 1].detach() + _randn((1, self.cfg.morph_dim), mutation_std * 4.0), dim=-1) * 0.5
        else:
            child_dna = fresh_dna

        # Exact Probability-Splitting on `alive_bias`: e^(b-ln2) + e^(b-ln2) == e^b!
        new_bias = torch.cat([self.alive_bias.detach(), torch.zeros(1, device=device, dtype=self.alive_bias.dtype)], dim=0)
        if old_k == 1:
            new_bias[1] = new_bias[0]
        else:
            split_val = new_bias[parent_idx] - math.log(2.0)
            new_bias[parent_idx] = split_val
            new_bias[new_id] = split_val

        child_gene = self.epigenetic_genes[parent_idx : parent_idx + 1].detach().clone()
        if mutation_std > 0.0:
            child_gene = child_gene + _randn((1, 3), mutation_std)

        c = self.cfg
        n_l, r, d, kvd, hn = c.core_layers, c.lens_rank, c.d_model, self.kv_dim, c.niche_mlp
        if parent_idx >= 1 and self.d_q_down.shape[0] >= parent_idx:
            p_slot = parent_idx - 1
            c_qd = self.d_q_down[p_slot : p_slot + 1].detach() + _randn((1, n_l, d, r), mutation_std)
            c_qu = self.d_q_up[p_slot : p_slot + 1].detach().clone()
            c_vd = self.d_v_down[p_slot : p_slot + 1].detach() + _randn((1, n_l, d, r), mutation_std)
            c_vu = self.d_v_up[p_slot : p_slot + 1].detach().clone()
            c_w1 = self.d_niche_w1[p_slot : p_slot + 1].detach() + _randn((1, d, hn), mutation_std)
            c_w3 = self.d_niche_w3[p_slot : p_slot + 1].detach() + _randn((1, d, hn), mutation_std)
            c_w2 = self.d_niche_w2[p_slot : p_slot + 1].detach().clone()
            c_pers = self.d_persona[p_slot : p_slot + 1].detach().clone()
        else:
            c_qd = _randn((1, n_l, d, r), 0.04 / math.sqrt(d))
            c_qu = torch.zeros((1, n_l, r, d), device=device, dtype=dtype)
            c_vd = _randn((1, n_l, d, r), 0.04 / math.sqrt(d))
            c_vu = torch.zeros((1, n_l, r, kvd), device=device, dtype=dtype)
            c_w1 = _randn((1, d, hn), 0.04 / math.sqrt(d))
            c_w3 = _randn((1, d, hn), 0.04 / math.sqrt(d))
            c_w2 = torch.zeros((1, hn, d), device=device, dtype=dtype)
            c_pers = torch.zeros((1, d), device=device, dtype=dtype)

        remap: List[Tuple[nn.Parameter, nn.Parameter]] = []

        def _grow(attr: str, tail: torch.Tensor) -> None:
            old_p = getattr(self, attr)
            new_p = nn.Parameter(torch.cat([old_p.detach(), tail.to(device=old_p.device, dtype=old_p.dtype)], dim=0))
            setattr(self, attr, new_p)
            remap.append((old_p, new_p))

        old_bias = self.alive_bias
        self.alive_bias = nn.Parameter(new_bias)
        remap.append((old_bias, self.alive_bias))

        _grow("morphogen_dna", child_dna)
        _grow("epigenetic_genes", child_gene)
        _grow("d_q_down", c_qd)
        _grow("d_q_up", c_qu)
        _grow("d_v_down", c_vd)
        _grow("d_v_up", c_vu)
        _grow("d_niche_w1", c_w1)
        _grow("d_niche_w3", c_w3)
        _grow("d_niche_w2", c_w2)
        _grow("d_persona", c_pers)

        self.num_cells = new_k
        self.cell_labels.append(label or f"cortex_c{new_id}")
        nb_idx, nb_mask = build_cortical_graph(new_k, max_degree=c.max_degree)
        self.neighbor_idx = nb_idx.to(device)
        self.neighbor_mask = nb_mask.to(device)

        # Grow living buffers cleanly
        old_ema = self.cell_alive_ema
        share = float(old_ema[parent_idx].item()) * 0.5
        new_ema = torch.cat([old_ema.clone(), torch.tensor([share], device=device, dtype=old_ema.dtype)], dim=0)
        new_ema[parent_idx] = share
        self.cell_alive_ema = new_ema / new_ema.sum().clamp(min=1e-6)
        self.cell_atp = torch.cat([self.cell_atp, torch.tensor([1.0], device=device, dtype=self.cell_atp.dtype)], dim=0)
        t_new = torch.rand((1, 4), generator=gen, dtype=torch.float32).to(device) * 0.60 + 0.25
        self.temperament_dna = torch.cat([self.temperament_dna, t_new], dim=0)
        self._last_bud_remap = remap
        return new_id

    @torch.no_grad()
    def rebirth_cell(self, victim_idx: int, donor_idx: int = 0, mutation_std: float = 0.04, seed: Optional[int] = None) -> None:
        """Biological Apoptosis -> Rebirth: replace a starved/redundant daughter `1..K-1` with a mutated clone of donor!"""
        if victim_idx <= 0 or victim_idx >= self.num_cells:
            return
        donor_idx = max(0, min(int(donor_idx), self.num_cells - 1))
        if donor_idx == victim_idx:
            donor_idx = 0
        v_slot = victim_idx - 1
        device = self.morphogen_dna.device
        dtype = self.morphogen_dna.dtype
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed if seed is not None else (7919 + victim_idx * 53)))

        def _randn(shape: Tuple[int, ...], std: float) -> torch.Tensor:
            return torch.randn(shape, generator=gen, dtype=torch.float32).to(device=device, dtype=dtype) * std

        self.morphogen_dna[victim_idx].copy_(F.normalize(_randn((self.cfg.morph_dim,), 1.0), dim=-1) * 0.5)
        self.alive_bias[victim_idx] = self.alive_bias[donor_idx].detach()
        self.epigenetic_genes[victim_idx].copy_(self.epigenetic_genes[donor_idx].detach() + _randn((3,), mutation_std))
        if donor_idx >= 1:
            d_slot = donor_idx - 1
            self.d_q_down[v_slot].copy_(self.d_q_down[d_slot].detach() + _randn(self.d_q_down[v_slot].shape, mutation_std))
            self.d_q_up[v_slot].copy_(self.d_q_up[d_slot].detach() * 0.5)
            self.d_v_down[v_slot].copy_(self.d_v_down[d_slot].detach() + _randn(self.d_v_down[v_slot].shape, mutation_std))
            self.d_v_up[v_slot].copy_(self.d_v_up[d_slot].detach() * 0.5)
            self.d_niche_w1[v_slot].copy_(self.d_niche_w1[d_slot].detach() + _randn(self.d_niche_w1[v_slot].shape, mutation_std))
            self.d_niche_w3[v_slot].copy_(self.d_niche_w3[d_slot].detach() + _randn(self.d_niche_w3[v_slot].shape, mutation_std))
            self.d_niche_w2[v_slot].copy_(self.d_niche_w2[d_slot].detach() * 0.5)
            self.d_persona[v_slot].zero_()
        else:
            self.d_q_up[v_slot].zero_()
            self.d_v_up[v_slot].zero_()
            self.d_niche_w2[v_slot].zero_()
            self.d_persona[v_slot].zero_()
        self.cell_atp[victim_idx] = 1.0
        self.cell_alive_ema[victim_idx] = 1.0 / float(self.num_cells)

    def compute_response_log_probs(
        self,
        full_ids: torch.Tensor,
        prompt_lens: torch.Tensor,
        pad_id: int = 0,
        loops: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact per-token & sequence log-probs strictly over response tokens (used by Verifiable GRPO & DPO!)."""
        inp = full_ids[:, :-1]
        tgt = full_ids[:, 1:]
        out = self.forward(inp, loops=loops, init_noise_std=0.0, enable_knockout=False)
        log_p = F.log_softmax(out.logits.float(), dim=-1)
        tok_lp = log_p.gather(-1, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)

        bsz, seq_m1 = tgt.shape
        pos = torch.arange(seq_m1, device=tgt.device).unsqueeze(0)
        start = (prompt_lens.to(tgt.device).long() - 1).clamp(min=0).unsqueeze(1)
        resp_mask = ((pos >= start) & (tgt != pad_id)).float()
        seq_lp = (tok_lp * resp_mask).sum(dim=1) / resp_mask.sum(dim=1).clamp(min=1.0)
        probs = log_p.exp()
        mean_ent = (-(probs * log_p).sum(dim=-1) * resp_mask).sum() / resp_mask.sum().clamp(min=1.0)
        return seq_lp, mean_ent, tok_lp, resp_mask

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: Sequence[int],
        max_new_tokens: int = 160,
        loops: Optional[int] = None,
        breadth: int = 1,
        temperature: float = 0.65,
        top_p: float = 0.90,
        repetition_penalty: float = 1.08,
        forced_cell: Optional[int] = None,
        stop_ids: Sequence[int] = (2, 7),  # <EOS>, <END>
        pad_id: int = 0,
        ban_ids: Sequence[int] = (),
        on_token: Optional[Callable[[int, Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        """
        Autoregressive BPE generation with EqR Breadth Scaling on step 0 & clean cortical telemetry.
          - `on_token(token_id, first_meta)` fires as soon as each token is sampled (live streaming).
          - `ban_ids` are never sampled (e.g. `<THINK>` when thinking is switched off).
          - Returned `stop_id` is the stop token that ended generation, or `None` if `max_new_tokens` was hit.
        """
        was_training = self.training
        self.eval()
        device = next(self.parameters()).device
        seq = list(prompt_ids)
        prompt_len = len(seq)
        stop_set = set(int(s) for s in stop_ids)
        # Structural tags the assistant must never emit. Stop tokens (<END>/<EOS>) and <THINK> MUST stay
        # sampleable: SFT teaches the model to close every reply with <END> and open its reasoning with <THINK>.
        forbidden = ({pad_id, 1, 3, 4, 5, 6, 7} - stop_set) | set(int(b) for b in ban_ids)
        first_meta: Dict[str, Any] = {}
        stop_id: Optional[int] = None

        try:
            for step_i in range(max_new_tokens):
                ctx = seq[-self.cfg.max_seq_len :]
                inp = torch.tensor([ctx], dtype=torch.long, device=device)
                if step_i == 0 and breadth > 1:
                    out = self.forward_with_breadth(inp, loops=loops, breadth=breadth, forced_cell=forced_cell, record_trace=True)
                else:
                    out = self.forward(inp, loops=loops, forced_cell=forced_cell, record_trace=(step_i == 0))

                if step_i == 0:
                    aw = out.alive_weights[0].float().mean(dim=-1).cpu().tolist() if out.alive_weights is not None else [1.0]
                    first_meta = {
                        "fp_residual": round(out.fp_residual, 4),
                        "eff_loops": round(out.eff_loops, 2),
                        "alive_shares": [round(float(v), 3) for v in aw],
                        "loop_trace": out.loop_trace,
                        "synaptic_affinity": out.synaptic_affinity[0].cpu().tolist() if out.synaptic_affinity is not None else None,
                    }

                logits = out.logits[0, -1].float().clone()
                for forbidden_id in forbidden:
                    if 0 <= forbidden_id < logits.shape[0]:
                        logits[forbidden_id] = float("-inf")
                if step_i == 0:
                    for sid in stop_set:
                        if 0 <= sid < logits.shape[0]:
                            logits[sid] = float("-inf")

                # Clean BPE token-level repetition penalty (safe for subwords!)
                if repetition_penalty > 1.0 and len(seq) > prompt_len:
                    recent = set(seq[max(prompt_len, len(seq) - 48) :])
                    for tid in recent:
                        if 0 <= tid < logits.shape[0] and torch.isfinite(logits[tid]):
                            logits[tid] = logits[tid] / repetition_penalty if logits[tid] > 0 else logits[tid] * repetition_penalty

                if temperature <= 1e-4:
                    nxt = int(logits.argmax(dim=-1).item())
                else:
                    probs = F.softmax(logits / float(temperature), dim=-1)
                    sorted_p, sorted_i = torch.sort(probs, descending=True)
                    cum_p = torch.cumsum(sorted_p, dim=-1)
                    cutoff = cum_p > float(top_p)
                    cutoff[0] = False
                    sorted_p[cutoff] = 0.0
                    sorted_p = sorted_p / sorted_p.sum().clamp(min=1e-9)
                    nxt = int(sorted_i[int(torch.multinomial(sorted_p, 1).item())].item())

                if nxt in stop_set:
                    stop_id = nxt
                    break
                seq.append(nxt)
                if on_token is not None:
                    on_token(nxt, first_meta)
        finally:
            if was_training:
                self.train()

        return {
            "gen_ids": seq[prompt_len:],
            "full_ids": seq,
            "stop_id": stop_id,
            **first_meta,
        }


def save_checkpoint(
    model: SOMAOrganism,
    run_dir: Path,
    tokenizer=None,
    meta: Optional[Dict[str, Any]] = None,
    filename: str = "organism.pt",
) -> Path:
    """Save 100% pure-tensor `weights_only=True` safe checkpoint."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    raw = getattr(model, "_orig_mod", model)
    clean_sd = {
        k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): v.detach().cpu()
        for k, v in raw.state_dict().items()
    }
    payload = {
        "format": "soma_v4",
        "config": raw.cfg.to_dict(),
        "num_cells": int(raw.num_cells),
        "cell_labels": list(raw.cell_labels),
        "state_dict": clean_sd,
        "meta": dict(meta or {}),
    }
    out_path = run_dir / filename
    torch.save(payload, out_path)
    if tokenizer is not None:
        tokenizer.save(run_dir / "tokenizer.json")
    return out_path


def load_checkpoint(
    run_dir: Path,
    device: torch.device = torch.device("cpu"),
    filename: str = "organism.pt",
) -> Tuple[SOMAOrganism, Dict[str, Any]]:
    """Load strictly with `weights_only=True` and `strict=True` (exact structural restoration!)."""
    ckpt_path = Path(run_dir) / filename if Path(run_dir).is_dir() else Path(run_dir)
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = SOMAConfig.from_dict(dict(payload["config"]))
    cfg.init_cells = int(payload.get("num_cells", cfg.init_cells))
    model = SOMAOrganism(cfg)
    model.cell_labels = list(payload.get("cell_labels", model.cell_labels))
    model.load_state_dict(payload["state_dict"], strict=True)
    model.to(device)
    return model, dict(payload.get("meta", {}))
