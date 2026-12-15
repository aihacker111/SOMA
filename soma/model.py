"""SOMA v4.5 — Cortical Engram Morphogenesis LM (4,509,575 at K=1 -> 4,978,934 < 5M at K=4).

Memory-Reasoning Separation:
  - Recurrent EqR Cortex (4..24+ loops): PURE semantic reasoning anchored on clean Prelude `x_pre`.
  - DeepSeek Multi-Branch Engram: queried AFTER reasoning by each cell's converged hypothesis `y_k`
    before Decentralized Alive Consensus -> Motor Coda (0 extra params, 100% strict causality).
"""

from __future__ import annotations

import contextlib
import math
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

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
    base: float = 50000.0,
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


def build_doc_causal_mask(input_ids: torch.Tensor, bos_id: int = 1) -> Optional[torch.Tensor]:
    """Exact intra-document causal mask (B, 1, T, T) for packed pretraining; None if single-doc."""
    seqlen = input_ids.shape[1]
    if seqlen <= 1:
        return None
    is_bos = input_ids == bos_id
    if not bool(is_bos[:, 1:].any().item()):
        return None
    doc_ids = is_bos.to(torch.int32).cumsum(dim=1)
    same_doc = doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)
    causal = torch.tril(torch.ones((seqlen, seqlen), device=input_ids.device, dtype=torch.bool))
    return (same_doc & causal.unsqueeze(0)).unsqueeze(1)


def build_cortical_graph(num_cells: int, max_degree: int = 3) -> Tuple[torch.Tensor, torch.Tensor]:
    """Vertex-symmetric undirected Small-World Ring-Lattice (for K=4, deg=3 -> Complete Graph K4)."""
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
            nbs = []
            for off in (-1, 1, -step2, step2):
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
    emb_dim: int = 128
    d_model: int = 256
    n_heads: int = 8
    n_kv_heads: int = 2
    prelude_mlp: int = 384
    coda_mlp: int = 448
    core_layers: int = 2
    core_mlp: int = 640
    niche_mlp: int = 128
    lens_rank: int = 20
    morph_dim: int = 32
    engram_head_dim: int = 16
    use_engram: bool = True
    max_cells: int = 4
    init_cells: int = 1
    max_degree: int = 3
    max_seq_len: int = 1024
    rope_base: float = 50000.0
    default_loops: int = 12
    min_train_loops: int = 4
    max_train_loops: int = 16
    bptt_loops: int = 4
    async_fire_prob: float = 0.85
    knockout_prob: float = 0.20
    eq_noise_std: float = 0.10
    early_exit_tol: float = 0.0
    grad_checkpoint: bool = True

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
    logits: torch.Tensor
    lm_loss: Optional[torch.Tensor] = None
    final_lm_loss: Optional[torch.Tensor] = None
    mid_lm_loss: Optional[torch.Tensor] = None
    eq_loss: Optional[torch.Tensor] = None
    diff_loss: Optional[torch.Tensor] = None
    exit_ent_loss: Optional[torch.Tensor] = None
    fp_residual: float = 0.0
    fp_residual_per_sample: Optional[torch.Tensor] = None
    eff_loops: float = 0.0
    mi_xc: float = 0.0
    engram_gate_mean: float = 0.0
    alive_weights: Optional[torch.Tensor] = None
    synaptic_affinity: Optional[torch.Tensor] = None
    streams_out: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    loop_trace: List[LoopTraceStep] = field(default_factory=list)


class MultiBranchEngram(nn.Module):
    """DeepSeek Conditional Memory (2026) queried post-reasoning by each cell's hypothesis `y_k`."""

    PRIMES_2G: Tuple[int, ...] = (6007, 6011, 6029)
    PRIMES_3G: Tuple[int, ...] = (11003, 11027, 11047)
    MULTS_2G: Tuple[Tuple[int, int], ...] = (
        (1315423911, 2654435761),
        (2246822519, 3266489917),
        (374761393, 668265263),
    )
    MULTS_3G: Tuple[Tuple[int, int, int], ...] = (
        (2654435761, 2246822519, 3266489917),
        (1597334677, 3812015801, 2971215073),
        (1402946737, 2521490391, 1013904223),
    )

    def __init__(self, vocab_size: int, d_model: int, init_cells: int = 1, head_dim: int = 16) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.head_dim = int(head_dim)
        self.d_engram = (len(self.PRIMES_2G) + len(self.PRIMES_3G)) * self.head_dim

        self.register_buffer("canonical_id", torch.arange(self.vocab_size, dtype=torch.long))
        self.tables = nn.ModuleList(
            [nn.Embedding(p, self.head_dim) for p in (self.PRIMES_2G + self.PRIMES_3G)]
        )
        for tbl in self.tables:
            nn.init.normal_(tbl.weight, mean=0.0, std=0.02)

        self.v_proj = nn.Linear(self.d_engram, d_model, bias=False)
        nn.init.normal_(self.v_proj.weight, mean=0.0, std=0.02)
        k_init = torch.randn(init_cells, self.d_engram, d_model) * (0.04 / math.sqrt(self.d_engram))
        self.k_proj = nn.Parameter(k_init)

        self.q_norm = RMSNorm(d_model)
        self.k_norm = RMSNorm(d_model)
        self.v_norm = RMSNorm(d_model)
        self.gamma = nn.Parameter(torch.full((d_model,), 0.20))

    @torch.no_grad()
    def fit_tokenizer_compression(self, tokenizer, num_special: int = 12) -> int:
        """Map lexically equivalent tokens (case/whitespace/accents) to shared canonical IDs."""
        mapping = torch.arange(self.vocab_size, dtype=torch.long, device=self.canonical_id.device)
        str_to_cid: Dict[str, int] = {}
        next_cid = num_special
        for tid in range(num_special, min(self.vocab_size, tokenizer.vocab_size)):
            raw = tokenizer.decode([tid], skip_special=False)
            if len(raw.strip()) == 1 and "0" <= raw.strip() <= "9":
                key = f"__DIGIT_{raw.strip()}__"
            else:
                norm = unicodedata.normalize("NFKC", raw)
                norm = "".join(
                    ch for ch in unicodedata.normalize("NFD", norm) if unicodedata.category(ch) != "Mn"
                )
                norm = " ".join(norm.lower().split())
                key = norm if norm else f"__WS_{tid}__"
            cid = str_to_cid.get(key)
            if cid is None:
                cid = next_cid
                str_to_cid[key] = cid
                next_cid += 1
            mapping[tid] = cid
        self.canonical_id.copy_(mapping)
        return next_cid

    def _lookup_ngrams(self, input_ids: torch.Tensor, pad_id: int = 0) -> torch.Tensor:
        ids = input_ids.clamp(0, self.vocab_size - 1)
        c0 = self.canonical_id[ids]
        c1 = F.pad(c0[:, :-1], (1, 0), value=0)
        c2 = F.pad(c0[:, :-2], (2, 0), value=0)

        parts: List[torch.Tensor] = []
        t_i = 0
        for p, (m0, m1) in zip(self.PRIMES_2G, self.MULTS_2G):
            idx = (((c0 * m0) ^ (c1 * m1)) & 0x7FFFFFFF) % p
            parts.append(self.tables[t_i](idx))
            t_i += 1
        for p, (m0, m1, m2) in zip(self.PRIMES_3G, self.MULTS_3G):
            idx = (((c0 * m0) ^ (c1 * m1) ^ (c2 * m2)) & 0x7FFFFFFF) % p
            parts.append(self.tables[t_i](idx))
            t_i += 1

        e = torch.cat(parts, dim=-1)
        return e * (input_ids != pad_id).to(e.dtype).unsqueeze(-1)

    def prepare_kv(
        self,
        input_ids: torch.Tensor,
        dtype: torch.dtype,
        pad_id: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute shared Value `v: (B, T, D)` and per-cell normalized Keys `k_all: (B, K, T, D)` once."""
        e = self._lookup_ngrams(input_ids, pad_id=pad_id).to(dtype)
        v = self.v_norm(self.v_proj(e))
        k_all = self.k_norm(torch.einsum("bte,ked->bktd", e, self.k_proj.to(dtype)))
        return v, k_all

    def apply_gate(
        self,
        h_cells: torch.Tensor,
        v: torch.Tensor,
        k_all: torch.Tensor,
        engram_gain: torch.Tensor,
    ) -> Tuple[torch.Tensor, float]:
        """Query precomputed Engram memory using reasoned cell states `h_cells: (B, K, T, D)`."""
        dtype = h_cells.dtype
        q_n = self.q_norm(h_cells)
        alpha = torch.sigmoid(
            (q_n.float() * k_all.float()).sum(dim=-1, keepdim=True) / math.sqrt(float(self.d_model))
        ).to(dtype)
        delta = (
            engram_gain.to(dtype)
            * self.gamma.to(dtype).view(1, 1, 1, self.d_model)
            * (alpha * v.unsqueeze(1))
        )
        return h_cells + delta, float(alpha.detach().float().mean().item())

    def forward(
        self,
        h_cells: torch.Tensor,
        input_ids: torch.Tensor,
        engram_gain: torch.Tensor,
        pad_id: int = 0,
    ) -> Tuple[torch.Tensor, float]:
        v, k_all = self.prepare_kv(input_ids, dtype=h_cells.dtype, pad_id=pad_id)
        return self.apply_gate(h_cells, v, k_all, engram_gain)

    @torch.no_grad()
    def grow_cell(
        self,
        parent_idx: int,
        mutation_std: float = 0.0,
        gen: Optional[torch.Generator] = None,
    ) -> Tuple[nn.Parameter, nn.Parameter]:
        old_p = self.k_proj
        child = old_p[parent_idx : parent_idx + 1].detach().clone()
        if mutation_std > 0.0:
            noise = (
                torch.randn(child.shape, generator=gen, dtype=torch.float32).to(
                    device=old_p.device, dtype=old_p.dtype
                )
                * mutation_std
            )
            child = child + noise
        new_p = nn.Parameter(torch.cat([old_p.detach(), child], dim=0))
        self.k_proj = new_p
        return (old_p, new_p)


class ShellBlock(nn.Module):
    """Sandwich-RMSNorm + Per-Head QK-RMSNorm Causal GQA + SwiGLU block."""

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, mlp_hidden: int) -> None:
        super().__init__()
        assert d_model % n_heads == 0 and n_heads % n_kv_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.kv_dim = n_kv_heads * self.head_dim

        self.attn_pre_norm = RMSNorm(d_model)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.qkv_proj = nn.Linear(d_model, d_model + 2 * self.kv_dim, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_post_norm = RMSNorm(d_model)

        self.ffn_pre_norm = RMSNorm(d_model)
        self.w1 = nn.Linear(d_model, mlp_hidden, bias=False)
        self.w3 = nn.Linear(d_model, mlp_hidden, bias=False)
        self.w2 = nn.Linear(mlp_hidden, d_model, bias=False)
        self.ffn_post_norm = RMSNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seqlen, dim = x.shape
        h = self.attn_pre_norm(x)
        q, k, v = torch.split(self.qkv_proj(h), [dim, self.kv_dim, self.kv_dim], dim=-1)
        q = q.view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seqlen, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seqlen, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(self.q_norm(q), cos, sin)
        k = apply_rope(self.k_norm(k), cos, sin)
        if self.n_kv_heads != self.n_heads:
            rep = self.n_heads // self.n_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        if attn_mask is not None:
            attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        else:
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(bsz, seqlen, dim)
        x = x + self.attn_post_norm(self.o_proj(attn))

        hf = self.ffn_pre_norm(x)
        ffn = self.w2(F.silu(self.w1(hf)) * self.w3(hf))
        return x + self.ffn_post_norm(ffn)


class CorticalLayer(nn.Module):
    """Canonical Mother DNA layer: Causal NCA + QK-Norm GQA + Daughter Epigenetic Lenses & Niche."""

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, mlp_hidden: int) -> None:
        super().__init__()
        assert d_model % n_heads == 0 and n_heads % n_kv_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.kv_dim = n_kv_heads * self.head_dim

        self.nca_norm = RMSNorm(d_model)
        self.nca_conv = nn.Conv1d(d_model, d_model, kernel_size=3, groups=d_model, bias=False)
        nn.init.zeros_(self.nca_conv.weight)
        with torch.no_grad():
            self.nca_conv.weight[:, 0, 2] = 0.25
        self.grad_gate = nn.Parameter(torch.zeros(d_model))
        self.nca_gate = nn.Parameter(torch.full((d_model,), 0.20))

        self.attn_pre_norm = RMSNorm(d_model)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.qkv_proj = nn.Linear(d_model, d_model + 2 * self.kv_dim, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_post_norm = RMSNorm(d_model)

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
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, k_cells, seqlen, dim = z.shape
        bk = bsz * k_cells

        # 1. Strictly-Causal Local NCA Perception
        zn = self.nca_norm(z).reshape(bk, seqlen, dim)
        z_local = self.nca_conv(F.pad(zn.transpose(1, 2), (2, 0))).transpose(1, 2)
        z_prev = torch.cat([zn[:, :1, :], zn[:, :-1, :]], dim=1)
        nca_delta = torch.tanh(self.nca_gate).view(1, 1, dim) * (
            z_local + torch.tanh(self.grad_gate).view(1, 1, dim) * (zn - z_prev)
        )
        z = z + (res_scale * nca_delta).view(bsz, k_cells, seqlen, dim)

        # 2. QK-Norm Causal GQA + Batched Epigenetic Q/V Lenses
        ha = self.attn_pre_norm(z)
        q, k, v = torch.split(self.qkv_proj(ha), [dim, self.kv_dim, self.kv_dim], dim=-1)
        if k_cells > 1 and q_lens is not None and v_lens is not None:
            qd, qu = q_lens
            vd, vu = v_lens
            kd = k_cells - 1
            bt = bsz * seqlen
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
        q_h = apply_rope(self.q_norm(q_h), cos, sin)
        k_h = apply_rope(self.k_norm(k_h), cos, sin)
        if self.n_kv_heads != self.n_heads:
            rep = self.n_heads // self.n_kv_heads
            k_h = k_h.repeat_interleave(rep, dim=1)
            v_h = v_h.repeat_interleave(rep, dim=1)

        if attn_mask is not None:
            am = attn_mask.unsqueeze(1).expand(bsz, k_cells, 1, seqlen, seqlen).reshape(bk, 1, seqlen, seqlen)
            attn = F.scaled_dot_product_attention(q_h, k_h, v_h, attn_mask=am, is_causal=False)
        else:
            attn = F.scaled_dot_product_attention(q_h, k_h, v_h, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(bsz, k_cells, seqlen, dim)
        z = z + res_scale * self.attn_post_norm(self.o_proj(attn))

        # 3. Sandwich-RMSNorm SwiGLU + Private Cytoplasmic Niche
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
    """SOMA v4.5 — Cortical Engram Morphogenesis LM (4,509,575 at K=1 -> 4,978,934 < 5M at K=4)."""

    def __init__(self, cfg: Optional[SOMAConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else SOMAConfig()
        c = self.cfg
        self.d_model = c.d_model
        self.head_dim = c.d_model // c.n_heads
        self.kv_dim = c.n_kv_heads * self.head_dim

        k0 = max(1, min(int(c.init_cells), int(c.max_cells)))
        self.num_cells: int = k0
        self.cell_labels: List[str] = ["stem_mother"] + [f"cortex_c{i}" for i in range(1, k0)]

        # 1. Factorized Tied Single-Digit 8K BPE (emb_dim=128)
        self.tok_emb = nn.Embedding(c.vocab_size, c.emb_dim, padding_idx=0)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.04)
        with torch.no_grad():
            self.tok_emb.weight[0].zero_()
        self.emb_proj = nn.Linear(c.emb_dim, c.d_model, bias=False)
        nn.init.orthogonal_(self.emb_proj.weight, gain=1.0)

        # 2. Sensory Prelude (1L) + Motor Coda (1L) with QK-RMSNorm
        self.prelude = ShellBlock(c.d_model, c.n_heads, c.n_kv_heads, c.prelude_mlp)
        self.coda = ShellBlock(c.d_model, c.n_heads, c.n_kv_heads, c.coda_mlp)
        self.final_norm = RMSNorm(c.d_model)

        # 3. DeepSeek Multi-Branch Engram (queried AFTER recurrent reasoning loops!)
        self.engram: Optional[MultiBranchEngram] = (
            MultiBranchEngram(c.vocab_size, c.d_model, init_cells=k0, head_dim=c.engram_head_dim)
            if c.use_engram
            else None
        )

        # 4. Canonical Mother DNA (2L, core_mlp=640, QK-RMSNorm) + TRM Dual-State + Ouro Exit
        self.core_layers = nn.ModuleList(
            [CorticalLayer(c.d_model, c.n_heads, c.n_kv_heads, c.core_mlp) for _ in range(c.core_layers)]
        )
        self.loop_norm = RMSNorm(c.d_model)
        self.input_inject = nn.Linear(c.d_model, c.d_model, bias=False)
        self.inject_norm = RMSNorm(c.d_model)
        self.anchor_gate = nn.Parameter(torch.full((c.d_model,), -0.8))

        self.hyp_proj = nn.Linear(c.d_model, c.d_model, bias=False)
        self.hyp_norm = RMSNorm(c.d_model)
        self.hyp_gate = nn.Parameter(torch.zeros(c.d_model))
        self.out_gate = nn.Parameter(torch.ones(c.d_model))
        self.exit_head = nn.Linear(c.d_model, 1)
        nn.init.zeros_(self.exit_head.weight)
        nn.init.constant_(self.exit_head.bias, -2.0)

        # 5. Cortical Reaction-Diffusion Engine (zero-init perc_proj -> Zero-Disruption Birth)
        self.morph_proj = nn.Linear(c.d_model, c.morph_dim, bias=False)
        self.morph_q = nn.Linear(c.morph_dim, c.morph_dim, bias=False)
        self.morph_k = nn.Linear(c.morph_dim, c.morph_dim, bias=False)
        nn.init.normal_(self.morph_proj.weight, mean=0.0, std=0.02)
        nn.init.orthogonal_(self.morph_q.weight, gain=1.0)
        nn.init.orthogonal_(self.morph_k.weight, gain=1.0)
        self.perc_norm = RMSNorm(c.d_model)
        self.perc_proj = nn.Linear(2 * c.d_model, c.d_model, bias=False)
        nn.init.zeros_(self.perc_proj.weight)
        self.alive_head = nn.Linear(c.d_model + c.morph_dim, 1)
        nn.init.normal_(self.alive_head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.alive_head.bias)
        self.mother_persona = nn.Parameter(torch.zeros(c.d_model, dtype=torch.float32))

        # 6. Living Cortical Genome (4D Genes: [lens_gain, niche_gain, diff_gain, engram_gain])
        self.morphogen_dna = nn.Parameter(_make_orthogonal_dna(k0, c.morph_dim, seed=1337))
        self.alive_bias = nn.Parameter(torch.zeros(k0, dtype=torch.float32))
        self.epigenetic_genes = nn.Parameter(torch.zeros((k0, 4), dtype=torch.float32))
        self._init_daughter_tensors(max(0, k0 - 1))

        nb_idx, nb_mask = build_cortical_graph(k0, max_degree=c.max_degree)
        self.register_buffer("neighbor_idx", nb_idx)
        self.register_buffer("neighbor_mask", nb_mask)
        self.register_buffer("cell_alive_ema", torch.full((k0,), 1.0 / float(k0), dtype=torch.float32))
        self.register_buffer("cell_atp", torch.ones(k0, dtype=torch.float32))
        self.register_buffer("last_residual_ema", torch.tensor(0.0, dtype=torch.float32))
        self._last_bud_remap: List[Tuple[nn.Parameter, nn.Parameter]] = []

    def _init_daughter_tensors(self, n_daughters: int) -> None:
        c = self.cfg
        n_l, r, d, kvd, hn = c.core_layers, c.lens_rank, c.d_model, self.kv_dim, c.niche_mlp
        self.d_q_down = nn.Parameter(torch.randn(n_daughters, n_l, d, r) * (0.04 / math.sqrt(d)))
        self.d_q_up = nn.Parameter(torch.zeros(n_daughters, n_l, r, d))
        self.d_v_down = nn.Parameter(torch.randn(n_daughters, n_l, d, r) * (0.04 / math.sqrt(d)))
        self.d_v_up = nn.Parameter(torch.zeros(n_daughters, n_l, r, kvd))
        self.d_niche_w1 = nn.Parameter(torch.randn(n_daughters, d, hn) * (0.04 / math.sqrt(d)))
        self.d_niche_w3 = nn.Parameter(torch.randn(n_daughters, d, hn) * (0.04 / math.sqrt(d)))
        self.d_niche_w2 = nn.Parameter(torch.zeros(n_daughters, hn, d))
        self.d_persona = nn.Parameter(torch.zeros(n_daughters, d))

    @torch.no_grad()
    def fit_engram_compression(self, tokenizer) -> int:
        if self.engram is None:
            return 0
        return self.engram.fit_tokenizer_compression(tokenizer)

    def _lm_head(self, h: torch.Tensor) -> torch.Tensor:
        hn = self.final_norm(h)
        he = F.linear(hn, self.emb_proj.weight.t().to(hn.dtype))
        return F.linear(he, self.tok_emb.weight.to(he.dtype))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def projected_parameters_at(self, target_cells: int) -> int:
        cur = self.count_parameters()
        extra = max(0, int(target_cells) - self.num_cells)
        if extra == 0:
            return cur
        c = self.cfg
        engram_k_extra = (self.engram.d_engram * c.d_model) if self.engram is not None else 0
        per_daughter = (
            c.morph_dim
            + 1
            + 4
            + c.d_model
            + c.core_layers * (2 * c.d_model * c.lens_rank + c.d_model * c.lens_rank + c.lens_rank * self.kv_dim)
            + 3 * c.d_model * c.niche_mlp
            + engram_k_extra
        )
        return cur + extra * per_daughter

    def parameter_breakdown(self) -> Dict[str, int]:
        emb_p = (
            self.tok_emb.weight.numel()
            + self.emb_proj.weight.numel()
            + sum(p.numel() for p in self.final_norm.parameters())
        )
        shell_p = sum(p.numel() for p in self.prelude.parameters()) + sum(p.numel() for p in self.coda.parameters())
        engram_p = sum(p.numel() for p in self.engram.parameters()) if self.engram is not None else 0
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
            + self.d_q_down.numel()
            + self.d_q_up.numel()
            + self.d_v_down.numel()
            + self.d_v_up.numel()
            + self.d_niche_w1.numel()
            + self.d_niche_w3.numel()
            + self.d_niche_w2.numel()
            + self.d_persona.numel()
        )
        return {
            "factorized_bpe_emb": emb_p,
            "prelude_coda_shell": shell_p,
            "deepseek_engram_memory": engram_p,
            "canonical_mother_dna": core_p,
            "cortical_diffusion_engine": engine_p,
            "differentiated_cells": daughters_p,
            "num_cells": self.num_cells,
            "max_cells": self.cfg.max_cells,
            "total_params": self.count_parameters(),
            "projected_max_cells_params": self.projected_parameters_at(self.cfg.max_cells),
        }

    @torch.no_grad()
    def update_alive_bias_balance(
        self,
        alive_weights: Optional[torch.Tensor],
        input_ids: torch.Tensor,
        pad_id: int = 0,
        step_size: float = 0.015,
    ) -> None:
        """Aux-Loss-Free Load Balancing (DeepSeek-V3 style) strictly over non-PAD tokens."""
        if alive_weights is None or self.num_cells < 2:
            return
        valid = (input_ids != pad_id).float().to(alive_weights.device)
        denom = valid.sum().clamp(min=1.0)
        mean_alive = (alive_weights.float() * valid.unsqueeze(1)).sum(dim=(0, 2)) / denom
        err = (1.0 / float(self.num_cells)) - mean_alive.to(self.alive_bias.device)
        self.alive_bias.add_(step_size * err.clamp(-0.25, 0.25))
        self.alive_bias.sub_(self.alive_bias.mean())

    def _cortical_diffusion(
        self,
        z: torch.Tensor,
        diff_gain: torch.Tensor,
        live_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        bsz, k_cells, seqlen, dim = z.shape
        if k_cells < 2:
            return z, None
        dtype = z.dtype
        nb_idx = self.neighbor_idx
        nb_mask = self.neighbor_mask
        if live_mask is not None:
            nb_mask = nb_mask & live_mask[nb_idx] & live_mask.unsqueeze(1)
        deg = int(nb_idx.shape[1])

        u = self.morph_proj(z) + self.morphogen_dna.to(dtype).view(1, k_cells, 1, self.cfg.morph_dim)
        q_m = self.morph_q(u)
        k_m = self.morph_k(u)

        flat_idx = nb_idx.reshape(-1)
        k_nb = k_m.index_select(1, flat_idx).view(bsz, k_cells, deg, seqlen, self.cfg.morph_dim)
        z_nb = z.index_select(1, flat_idx).view(bsz, k_cells, deg, seqlen, dim)

        scores = (q_m.unsqueeze(2) * k_nb).sum(dim=-1) / math.sqrt(float(self.cfg.morph_dim))
        scores = scores.masked_fill(~nb_mask.view(1, k_cells, deg, 1), -1e4)
        aff = F.softmax(scores.float(), dim=2).to(dtype) * nb_mask.to(dtype).view(1, k_cells, deg, 1)

        laplacian = (aff.unsqueeze(-1) * (z_nb - z.unsqueeze(2))).sum(dim=2)
        msg = self.perc_proj(torch.cat([self.perc_norm(z), self.perc_norm(laplacian)], dim=-1))
        if live_mask is not None:
            msg = msg * live_mask.to(dtype).view(1, k_cells, 1, 1)
        return z + diff_gain.to(dtype) * msg, aff.mean(dim=-1).detach()

    def _compute_differentiation_loss(
        self,
        alive_w: torch.Tensor,
        y_cells: torch.Tensor,
        tok_valid: torch.Tensor,
    ) -> Tuple[torch.Tensor, float]:
        """PAD-masked Homeostatic Log-Barrier + Mutual Information I(X; C) + Notch-Delta."""
        k_cells = alive_w.shape[1]
        if k_cells < 2:
            return torch.zeros((), device=alive_w.device, dtype=torch.float32), 0.0

        aw = alive_w.float()
        vm = tok_valid.float()
        denom = vm.sum().clamp(min=1.0)
        mean_alive = ((aw * vm.unsqueeze(1)).sum(dim=(0, 2)) / denom).clamp(min=1e-6)

        log_barrier = (-torch.log((float(k_cells) * mean_alive).clamp(min=1e-4)).mean()).clamp(min=0.0)
        h_marg = -(mean_alive * mean_alive.log()).sum()
        h_tok = -(aw.clamp(min=1e-6) * aw.clamp(min=1e-6).log()).sum(dim=1)
        h_cond = (h_tok * vm).sum() / denom
        mi_xc = (h_marg - h_cond).clamp(min=0.0)
        mi_loss = (0.55 * math.log(float(k_cells)) - mi_xc).clamp(min=0.0)

        vm_b = vm.unsqueeze(1).unsqueeze(-1)
        y_mean = (y_cells.float() * vm_b).sum(dim=2) / vm.sum(dim=1).clamp(min=1.0).view(-1, 1, 1)
        c_rep = F.normalize(y_mean, dim=-1)
        cos_mat = torch.bmm(c_rep, c_rep.transpose(1, 2))
        off_diag = ~torch.eye(k_cells, dtype=torch.bool, device=alive_w.device).unsqueeze(0)
        notch = F.relu(cos_mat - 0.80).pow(2).masked_select(off_diag).mean()

        return 0.50 * log_barrier + 0.30 * mi_loss + 0.20 * notch, float(mi_xc.item())

    def _readout_consensus(
        self,
        y_cells: torch.Tensor,
        forced_cell: Optional[int] = None,
        live_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, k_cells, seqlen, _ = y_cells.shape
        dtype = y_cells.dtype
        if k_cells == 1:
            return y_cells[:, 0], torch.ones((bsz, 1, seqlen), device=y_cells.device, dtype=dtype)
        morph_y = self.morph_proj(y_cells) + self.morphogen_dna.to(dtype).view(1, k_cells, 1, self.cfg.morph_dim)
        alive_logits = (
            self.alive_head(torch.cat([y_cells, morph_y], dim=-1)).squeeze(-1)
            + self.alive_bias.to(dtype).view(1, k_cells, 1)
        )
        if live_mask is not None:
            alive_logits = alive_logits.masked_fill(~live_mask.view(1, k_cells, 1), -1e4)
        if forced_cell is not None and 0 <= int(forced_cell) < k_cells:
            alive_w = torch.zeros((bsz, k_cells, seqlen), device=y_cells.device, dtype=dtype)
            alive_w[:, int(forced_cell), :] = 1.0
        else:
            alive_w = F.softmax(alive_logits.float(), dim=1).to(dtype)
        return (alive_w.unsqueeze(-1) * y_cells).sum(dim=1), alive_w

    def _run_coda_logits(
        self,
        y_cons: torch.Tensor,
        x_pre: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h_in = x_pre + self.out_gate.to(y_cons.dtype).view(1, 1, self.d_model) * (y_cons - x_pre)
        return self._lm_head(self.coda(h_in, cos, sin, attn_mask=attn_mask))

    def forward(
        self,
        input_ids: torch.Tensor,
        target_ids: Optional[torch.Tensor] = None,
        loops: Optional[int] = None,
        forced_cell: Optional[int] = None,
        init_streams: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        init_noise_std: Optional[Union[float, torch.Tensor]] = None,
        enable_knockout: Optional[bool] = None,
        ablate_cells: Optional[Sequence[int]] = None,
        ablate_at_step: Optional[int] = None,
        use_doc_mask: bool = False,
        record_trace: bool = False,
        return_streams: bool = False,
        pad_id: int = 0,
        bos_id: int = 1,
    ) -> SOMAOutput:
        bsz, seqlen = input_ids.shape
        device = input_ids.device
        k_cells = self.num_cells
        c = self.cfg
        tok_valid = (input_ids != pad_id).float()

        # 1. Factorized Embedding + Intra-Doc Causal Mask + 1L Sensory Prelude
        doc_mask = build_doc_causal_mask(input_ids, bos_id=bos_id) if use_doc_mask else None
        x_emb = self.emb_proj(self.tok_emb(input_ids.clamp(min=0)))
        dtype = x_emb.dtype
        cos, sin = build_rope_cache(seqlen, self.head_dim, device, dtype, base=c.rope_base)
        x_pre = self.prelude(x_emb, cos, sin, attn_mask=doc_mask)

        x_m = x_pre + self.mother_persona.to(dtype).view(1, 1, self.d_model)
        if k_cells > 1 and self.d_persona.shape[0] == k_cells - 1:
            x_d = (
                x_m.unsqueeze(1).expand(bsz, k_cells - 1, seqlen, self.d_model)
                + self.d_persona.to(dtype).view(1, k_cells - 1, 1, self.d_model)
            )
            x_all = torch.cat([x_m.unsqueeze(1), x_d], dim=1)
        else:
            x_all = x_m.unsqueeze(1)

        # 4D Epigenetic Genes: [lens_gain, niche_gain, diff_gain, engram_gain]
        genes = self.epigenetic_genes.to(dtype)
        lens_gain = F.softplus(genes[1:, 0] + 0.5413).view(1, k_cells - 1, 1, 1) if k_cells > 1 else None
        niche_gain = F.softplus(genes[1:, 1] + 0.5413).view(1, k_cells - 1, 1, 1) if k_cells > 1 else None
        diff_gain = F.softplus(genes[:, 2] + 0.5413).view(1, k_cells, 1, 1)
        engram_gain = F.softplus(genes[:, 3] + 0.5413).view(1, k_cells, 1, 1)

        # 2. Precompute Engram KV once (strictly SEPARATED from recurrent reasoning anchors!)
        engram_kv = (
            self.engram.prepare_kv(input_ids, dtype=dtype, pad_id=pad_id)
            if self.engram is not None
            else None
        )
        engram_gate_mean = 0.0
        anchors = self.inject_norm(self.input_inject(x_all))
        a_gate = torch.sigmoid(self.anchor_gate).to(dtype).view(1, 1, 1, self.d_model)

        # 3. Initialize Dual Cellular State (z, y) strictly on clean contextualized Prelude
        if isinstance(init_noise_std, torch.Tensor):
            noise_scale: Optional[torch.Tensor] = init_noise_std.to(device=device, dtype=dtype).view(bsz, 1, 1, 1)
            has_noise = bool((noise_scale > 0).any().item())
        else:
            ns_f = (
                float(init_noise_std)
                if init_noise_std is not None
                else (float(c.eq_noise_std) if self.training else 0.0)
            )
            noise_scale = torch.full((bsz, 1, 1, 1), ns_f, device=device, dtype=dtype) if ns_f > 0.0 else None
            has_noise = ns_f > 0.0

        if (
            init_streams is not None
            and init_streams[0].shape[0] == bsz
            and init_streams[0].shape[1] == k_cells
            and init_streams[0].shape[3] == self.d_model
        ):
            z_old, y_old = init_streams
            l_old = z_old.shape[2]
            if l_old == seqlen:
                z = z_old.to(device=device, dtype=dtype)
                y = y_old.to(device=device, dtype=dtype)
            elif l_old > seqlen:
                z = z_old[:, :, :seqlen, :].to(device=device, dtype=dtype)
                y = y_old[:, :, :seqlen, :].to(device=device, dtype=dtype)
            else:
                z_pad = self.loop_norm(x_all[:, :, l_old:, :])
                z = torch.cat([z_old.to(device=device, dtype=dtype), z_pad], dim=2)
                y = torch.cat([y_old.to(device=device, dtype=dtype), z_pad], dim=2)
            if has_noise and noise_scale is not None:
                alive_z = (z.abs().sum(dim=-1, keepdim=True) > 1e-6).to(dtype)
                z = self.loop_norm(z + torch.randn_like(z) * noise_scale * alive_z) * alive_z
        else:
            h0 = self.loop_norm(x_all)
            y = h0
            z = self.loop_norm(h0 + torch.randn_like(h0) * noise_scale) if (has_noise and noise_scale is not None) else h0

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

        ablate_set = [int(ci) for ci in (ablate_cells or ()) if 0 <= int(ci) < k_cells]
        ablate_step = int(ablate_at_step) if ablate_at_step is not None else max(0, total_loops // 2 - 1)
        live_mask_full = torch.ones((k_cells,), device=device, dtype=torch.bool)
        if ablate_set:
            live_mask_full[ablate_set] = False

        def _one_cortical_step(
            z_in: torch.Tensor,
            y_in: torch.Tensor,
            cur_live: Optional[torch.Tensor],
        ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
            h_cur = self.loop_norm(z_in + a_gate * anchors)
            h_cur, aff_step = self._cortical_diffusion(h_cur, diff_gain, live_mask=cur_live)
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
                    attn_mask=doc_mask,
                )
            z_next = self.loop_norm(z_in + res_scale * (h_cur - z_in))
            y_next = self.hyp_norm(
                y_in + torch.sigmoid(self.hyp_gate).to(dtype).view(1, 1, 1, self.d_model) * self.hyp_proj(z_next)
            )
            if cur_live is not None:
                lm = cur_live.to(dtype).view(1, k_cells, 1, 1)
                z_next = z_next * lm
                y_next = y_next * lm
            return z_next, y_next, aff_step

        trace: List[LoopTraceStep] = []
        last_aff: Optional[torch.Tensor] = None
        mid_res: Optional[torch.Tensor] = None
        last_res: Optional[torch.Tensor] = None
        mid_y_cons: Optional[torch.Tensor] = None
        mid_sup_idx = (
            max(grad_start, grad_start + ((total_loops - grad_start) // 2) - 1)
            if grad_start > 0
            else max(0, total_loops // 2 - 1)
        )

        # Warmup no-grad loops (Truncated BPTT)
        if grad_start > 0:
            with torch.no_grad():
                for step in range(0, grad_start):
                    cur_live = live_mask_full if (ablate_set and step >= ablate_step) else None
                    z_prev, y_prev = z, y
                    z_new, y_new, last_aff = _one_cortical_step(z, y, cur_live)
                    if fire_p < 0.999:
                        u_f = (torch.rand(bsz, k_cells, seqlen, 1, device=device) < fire_p).to(dtype)
                        z = z_prev + u_f * (z_new - z_prev)
                        y = y_prev + u_f * (y_new - y_prev)
                    else:
                        z, y = z_new, y_new
                    if do_knockout and step == ko_step:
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

        # Active gradient loops
        rem_survival = torch.ones((bsz, seqlen), device=device, dtype=torch.float32)
        exit_probs_list: List[torch.Tensor] = []
        y_cons_list: List[torch.Tensor] = []
        steps_executed = grad_start
        exp_depth = torch.zeros((bsz, seqlen), device=device, dtype=torch.float32)
        use_ckpt = self.training and torch.is_grad_enabled() and bool(c.grad_checkpoint) and k_cells >= 2

        amp_dev_type = device.type if device.type in ("cuda", "cpu") else "cpu"
        try:
            amp_enabled = bool(torch.is_autocast_enabled(amp_dev_type))
            amp_dtype = torch.get_autocast_dtype(amp_dev_type)
        except TypeError:
            amp_enabled = (
                bool(torch.is_autocast_enabled())
                if amp_dev_type == "cuda"
                else bool(torch.is_autocast_cpu_enabled())
            )
            amp_dtype = (
                torch.get_autocast_gpu_dtype()
                if amp_dev_type == "cuda"
                else torch.get_autocast_cpu_dtype()
            )

        def _ckpt_amp_ctx():
            if amp_enabled:
                return torch.amp.autocast(
                    device_type=amp_dev_type, dtype=amp_dtype, enabled=True, cache_enabled=False
                )
            return contextlib.nullcontext()

        final_alive_w: Optional[torch.Tensor] = None
        for step in range(grad_start, total_loops):
            cur_live = live_mask_full if (ablate_set and step >= ablate_step) else None
            z_prev, y_prev = z, y
            is_last = step == (total_loops - 1)

            if use_ckpt:
                def _step_ckpt(
                    z_in: torch.Tensor, y_in: torch.Tensor, _anc: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor]:
                    with _ckpt_amp_ctx():
                        zn, yn, _ = _one_cortical_step(z_in, y_in, cur_live)
                        return zn, yn

                z_new, y_new = torch_checkpoint(_step_ckpt, z, y, anchors, use_reentrant=False)
            else:
                z_new, y_new, last_aff = _one_cortical_step(z, y, cur_live)

            step_res = (z_new - z_prev).float().pow(2).mean(dim=-1).add(1e-8).sqrt()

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

            # Post-Reasoning Engram Readout: reasoned `y` queries specialized Engram memory cleanly!
            if engram_kv is not None and self.engram is not None:
                y_read, engram_gate_mean = self.engram.apply_gate(y, engram_kv[0], engram_kv[1], engram_gain)
            else:
                y_read = y

            y_cons_s, alive_w_s = self._readout_consensus(y_read, forced_cell=forced_cell, live_mask=cur_live)
            lam_s = torch.sigmoid(self.exit_head(y_cons_s).float()).squeeze(-1).clamp(1e-4, 1.0 - 1e-4)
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
                    exit_probs_list[-1] = exit_probs_list[-1] + rem_survival
                    exp_depth = exp_depth + rem_survival * float(step + 1)
                    break

        logits = self._run_coda_logits(y_cons_list[-1], x_pre, cos, sin, attn_mask=doc_mask)
        assert last_res is not None and final_alive_w is not None

        # PAD-masked fixed-point residual & EqR Contraction Loss
        fp_per_tok = (final_alive_w.detach().float() * last_res).sum(dim=1)
        fp_per_sample = (fp_per_tok * tok_valid).sum(dim=-1) / tok_valid.sum(dim=-1).clamp(min=1.0)
        fp_val = float(fp_per_sample.mean().item())

        vm_3d = tok_valid.unsqueeze(1)
        eq_denom = (vm_3d.sum() * float(k_cells)).clamp(min=1.0)
        eq_loss = (last_res.pow(2) * vm_3d).sum() / eq_denom
        if mid_res is not None:
            eq_loss = eq_loss + 0.5 * (F.relu(last_res - mid_res.detach()) * vm_3d).sum() / eq_denom
        with torch.no_grad():
            self.last_residual_ema.mul_(0.95).add_(0.05 * fp_per_sample.mean().detach())

        diff_loss, mi_xc = self._compute_differentiation_loss(final_alive_w, y, tok_valid)

        p_stack = torch.stack(exit_probs_list, dim=-1).clamp(min=1e-6)
        n_sup = p_stack.shape[-1]
        exit_ent_tok = -(p_stack * p_stack.log()).sum(dim=-1)
        exit_ent = (exit_ent_tok * tok_valid).sum() / tok_valid.sum().clamp(min=1.0)
        exit_ent_loss = (
            (0.55 * math.log(float(max(n_sup, 2))) - exit_ent).clamp(min=0.0)
            if n_sup >= 2
            else torch.zeros_like(eq_loss)
        )

        lm_loss: Optional[torch.Tensor] = None
        final_lm_loss: Optional[torch.Tensor] = None
        mid_lm_loss: Optional[torch.Tensor] = None
        if target_ids is not None:
            valid_f = ((target_ids != -100) & (target_ids != pad_id)).float()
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
                expected_tok = torch.zeros((bsz, seqlen), device=device, dtype=ce_final_tok.dtype)
                for s_i, (p_s, yc_s) in enumerate(zip(exit_probs_list, y_cons_list)):
                    if s_i == n_sup - 1:
                        ce_s = ce_final_tok
                    elif use_ckpt:
                        def _coda_ce_ckpt(yc_in: torch.Tensor, xp_in: torch.Tensor) -> torch.Tensor:
                            with _ckpt_amp_ctx():
                                lg_i = self._run_coda_logits(yc_in, xp_in, cos, sin, attn_mask=doc_mask)
                                return F.cross_entropy(
                                    lg_i.reshape(-1, lg_i.size(-1)),
                                    target_ids.reshape(-1),
                                    ignore_index=-100,
                                    reduction="none",
                                ).view(bsz, seqlen)

                        ce_s = torch_checkpoint(_coda_ce_ckpt, yc_s, x_pre, use_reentrant=False)
                    else:
                        lg_s = self._run_coda_logits(yc_s, x_pre, cos, sin, attn_mask=doc_mask)
                        ce_s = F.cross_entropy(
                            lg_s.reshape(-1, lg_s.size(-1)),
                            target_ids.reshape(-1),
                            ignore_index=-100,
                            reduction="none",
                        ).view(bsz, seqlen)
                    expected_tok = expected_tok + p_s.to(ce_s.dtype) * ce_s
                ouro_ce = (expected_tok * valid_f).sum() / denom
                lm_loss = 0.60 * final_lm_loss + 0.40 * ouro_ce

                if mid_y_cons is not None:
                    with torch.no_grad():
                        lg_m = self._run_coda_logits(mid_y_cons, x_pre, cos, sin, attn_mask=doc_mask)
                        mid_lm_loss = F.cross_entropy(
                            lg_m.reshape(-1, lg_m.size(-1)), target_ids.reshape(-1), ignore_index=-100
                        )
                else:
                    mid_lm_loss = final_lm_loss.detach()

        eff_loops = float(((exp_depth * tok_valid).sum() / tok_valid.sum().clamp(min=1.0)).item())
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
            eff_loops=eff_loops,
            mi_xc=mi_xc,
            engram_gate_mean=engram_gate_mean,
            alive_weights=final_alive_w.detach(),
            synaptic_affinity=last_aff,
            streams_out=(z.detach(), y.detach()) if return_streams else None,
            loop_trace=trace,
        )

    @torch.no_grad()
    def bud_cell(
        self,
        parent_idx: int = 0,
        label: Optional[str] = None,
        mutation_std: float = 0.02,
        seed: Optional[int] = None,
    ) -> int:
        """Developmental Mitosis (K -> K+1) with Exact Probability-Splitting & Engram Key Cloning."""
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

        fresh_dna = _make_orthogonal_dna(new_k, self.cfg.morph_dim, seed=1337 + new_k * 31)[
            new_id : new_id + 1
        ].to(device=device, dtype=dtype)
        if mutation_std <= 0.0:
            child_dna = self.morphogen_dna[parent_idx : parent_idx + 1].detach().clone()
        elif parent_idx > 0:
            child_dna = (
                F.normalize(
                    self.morphogen_dna[parent_idx : parent_idx + 1].detach()
                    + _randn((1, self.cfg.morph_dim), mutation_std * 4.0),
                    dim=-1,
                )
                * 0.5
            )
        else:
            child_dna = fresh_dna

        new_bias = torch.cat(
            [self.alive_bias.detach(), torch.zeros(1, device=device, dtype=self.alive_bias.dtype)], dim=0
        )
        if old_k == 1:
            new_bias[1] = new_bias[0]
        else:
            split_val = new_bias[parent_idx] - math.log(2.0)
            new_bias[parent_idx] = split_val
            new_bias[new_id] = split_val

        child_gene = self.epigenetic_genes[parent_idx : parent_idx + 1].detach().clone()
        if mutation_std > 0.0:
            child_gene = child_gene + _randn((1, 4), mutation_std)

        c = self.cfg
        n_l, r, d, kvd, hn = c.core_layers, c.lens_rank, c.d_model, self.kv_dim, c.niche_mlp
        if parent_idx >= 1 and self.d_q_down.shape[0] >= parent_idx:
            ps = parent_idx - 1
            c_qd = self.d_q_down[ps : ps + 1].detach() + _randn((1, n_l, d, r), mutation_std)
            c_qu = self.d_q_up[ps : ps + 1].detach().clone()
            c_vd = self.d_v_down[ps : ps + 1].detach() + _randn((1, n_l, d, r), mutation_std)
            c_vu = self.d_v_up[ps : ps + 1].detach().clone()
            c_w1 = self.d_niche_w1[ps : ps + 1].detach() + _randn((1, d, hn), mutation_std)
            c_w3 = self.d_niche_w3[ps : ps + 1].detach() + _randn((1, d, hn), mutation_std)
            c_w2 = self.d_niche_w2[ps : ps + 1].detach().clone()
            c_pers = self.d_persona[ps : ps + 1].detach().clone()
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
            new_p = nn.Parameter(
                torch.cat([old_p.detach(), tail.to(device=old_p.device, dtype=old_p.dtype)], dim=0)
            )
            setattr(self, attr, new_p)
            remap.append((old_p, new_p))

        old_bias = self.alive_bias
        self.alive_bias = nn.Parameter(new_bias)
        remap.append((old_bias, self.alive_bias))

        for attr, tail in (
            ("morphogen_dna", child_dna),
            ("epigenetic_genes", child_gene),
            ("d_q_down", c_qd),
            ("d_q_up", c_qu),
            ("d_v_down", c_vd),
            ("d_v_up", c_vu),
            ("d_niche_w1", c_w1),
            ("d_niche_w3", c_w3),
            ("d_niche_w2", c_w2),
            ("d_persona", c_pers),
        ):
            _grow(attr, tail)

        if self.engram is not None:
            engram_mut = 0.0 if (old_k == 1 or mutation_std <= 0.0) else (mutation_std * 0.2)
            remap.append(self.engram.grow_cell(parent_idx=parent_idx, mutation_std=engram_mut, gen=gen))

        self.num_cells = new_k
        self.cell_labels.append(label or f"cortex_c{new_id}")
        nb_idx, nb_mask = build_cortical_graph(new_k, max_degree=c.max_degree)
        self.neighbor_idx = nb_idx.to(device)
        self.neighbor_mask = nb_mask.to(device)

        share = float(self.cell_alive_ema[parent_idx].item()) * 0.5
        new_ema = torch.cat(
            [self.cell_alive_ema.clone(), torch.tensor([share], device=device, dtype=self.cell_alive_ema.dtype)],
            dim=0,
        )
        new_ema[parent_idx] = share
        self.cell_alive_ema = new_ema / new_ema.sum().clamp(min=1e-6)
        self.cell_atp = torch.cat(
            [self.cell_atp, torch.tensor([1.0], device=device, dtype=self.cell_atp.dtype)], dim=0
        )
        self._last_bud_remap = remap
        return new_id

    @torch.no_grad()
    def rebirth_cell(
        self,
        victim_idx: int,
        donor_idx: int = 0,
        mutation_std: float = 0.04,
        seed: Optional[int] = None,
    ) -> None:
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
        self.epigenetic_genes[victim_idx].copy_(
            self.epigenetic_genes[donor_idx].detach() + _randn((4,), mutation_std)
        )
        if self.engram is not None:
            self.engram.k_proj[victim_idx].copy_(
                self.engram.k_proj[donor_idx].detach()
                + _randn(self.engram.k_proj[victim_idx].shape, mutation_std * 0.25)
            )
        if donor_idx >= 1:
            ds = donor_idx - 1
            self.d_q_down[v_slot].copy_(self.d_q_down[ds].detach() + _randn(self.d_q_down[v_slot].shape, mutation_std))
            self.d_q_up[v_slot].copy_(self.d_q_up[ds].detach() * 0.5)
            self.d_v_down[v_slot].copy_(self.d_v_down[ds].detach() + _randn(self.d_v_down[v_slot].shape, mutation_std))
            self.d_v_up[v_slot].copy_(self.d_v_up[ds].detach() * 0.5)
            self.d_niche_w1[v_slot].copy_(
                self.d_niche_w1[ds].detach() + _randn(self.d_niche_w1[v_slot].shape, mutation_std)
            )
            self.d_niche_w3[v_slot].copy_(
                self.d_niche_w3[ds].detach() + _randn(self.d_niche_w3[v_slot].shape, mutation_std)
            )
            self.d_niche_w2[v_slot].copy_(self.d_niche_w2[ds].detach() * 0.5)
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
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(seq_lp_mean, seq_lp_sum, mean_ent, tok_lp, resp_mask)` strictly over response tokens."""
        inp = full_ids[:, :-1]
        tgt = full_ids[:, 1:]
        out = self.forward(inp, loops=loops, init_noise_std=0.0, enable_knockout=False, pad_id=pad_id)
        log_p = F.log_softmax(out.logits.float(), dim=-1)
        tok_lp = log_p.gather(-1, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)

        pos = torch.arange(tgt.shape[1], device=tgt.device).unsqueeze(0)
        start = (prompt_lens.to(tgt.device).long() - 1).clamp(min=0).unsqueeze(1)
        resp_mask = ((pos >= start) & (tgt != pad_id)).float()
        seq_lp_sum = (tok_lp * resp_mask).sum(dim=1)
        seq_lp_mean = seq_lp_sum / resp_mask.sum(dim=1).clamp(min=1.0)
        mean_ent = (-(log_p.exp() * log_p).sum(dim=-1) * resp_mask).sum() / resp_mask.sum().clamp(min=1.0)
        return seq_lp_mean, seq_lp_sum, mean_ent, tok_lp, resp_mask

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: Sequence[int],
        max_new_tokens: int = 192,
        loops: Optional[int] = None,
        breadth: int = 1,
        temperature: float = 0.65,
        top_p: float = 0.90,
        repetition_penalty: float = 1.08,
        forced_cell: Optional[int] = None,
        think_mode: str = "auto",
        stop_ids: Sequence[int] = (2, 7),
        pad_id: int = 0,
    ) -> Dict[str, Any]:
        """Autoregressive BPE generation with Sequence-Level Batched EqR Breadth & `/think` control."""
        was_training = self.training
        self.eval()
        device = next(self.parameters()).device
        b_k = max(1, min(int(breadth), 8))
        base_prompt = list(prompt_ids)
        if think_mode == "on":
            base_prompt = base_prompt + [8]
        prompt_len = len(base_prompt)
        stop_set = set(int(s) for s in stop_ids)

        forbidden = [pad_id, 1, 3, 4, 5, 6, 10, 11]
        if think_mode == "off":
            forbidden.extend([8, 9])

        seqs: List[List[int]] = [list(base_prompt) for _ in range(b_k)]
        done: List[bool] = [False] * b_k
        ended_nat: List[bool] = [False] * b_k
        fp_sum: List[float] = [0.0] * b_k
        fp_cnt: List[int] = [0] * b_k
        step0_meta: List[Dict[str, Any]] = [{} for _ in range(b_k)]

        noise_vec = torch.zeros((b_k,), device=device, dtype=torch.float32)
        if b_k > 1:
            noise_vec[1:] = 0.12

        try:
            for step_i in range(max_new_tokens):
                if all(done):
                    break
                ctxs = [s[-self.cfg.max_seq_len :] for s in seqs]
                inp = torch.tensor(ctxs, dtype=torch.long, device=device)
                out = self.forward(
                    inp,
                    loops=loops,
                    forced_cell=forced_cell,
                    init_noise_std=(noise_vec if b_k > 1 else 0.0),
                    enable_knockout=False,
                    record_trace=(step_i == 0),
                    pad_id=pad_id,
                )
                assert out.fp_residual_per_sample is not None
                for bi in range(b_k):
                    if step_i == 0:
                        aw = (
                            out.alive_weights[bi].float().mean(dim=-1).cpu().tolist()
                            if out.alive_weights is not None
                            else [1.0]
                        )
                        step0_meta[bi] = {
                            "eff_loops": round(out.eff_loops, 2),
                            "engram_gate": round(out.engram_gate_mean, 3),
                            "alive_shares": [round(float(v), 3) for v in aw],
                            "loop_trace": out.loop_trace,
                            "synaptic_affinity": (
                                out.synaptic_affinity[bi].cpu().tolist()
                                if out.synaptic_affinity is not None
                                else None
                            ),
                        }
                    if done[bi]:
                        seqs[bi].append(pad_id)
                        continue
                    fp_sum[bi] += float(out.fp_residual_per_sample[bi].item())
                    fp_cnt[bi] += 1

                    logits = out.logits[bi, -1].float().clone()
                    for fid in forbidden:
                        if 0 <= fid < logits.shape[0]:
                            logits[fid] = float("-inf")
                    if step_i == 0:
                        for sid in stop_set:
                            if 0 <= sid < logits.shape[0]:
                                logits[sid] = float("-inf")

                    if repetition_penalty > 1.0 and len(seqs[bi]) > prompt_len:
                        recent = set(seqs[bi][max(prompt_len, len(seqs[bi]) - 48) :])
                        for tid in recent:
                            if 0 <= tid < logits.shape[0] and torch.isfinite(logits[tid]):
                                if logits[tid] > 0:
                                    logits[tid] = logits[tid] / repetition_penalty
                                else:
                                    logits[tid] = logits[tid] * repetition_penalty

                    eff_t = float(temperature) if (bi == 0 or temperature > 1e-4) else 0.0
                    if eff_t <= 1e-4:
                        nxt = int(logits.argmax(dim=-1).item())
                    else:
                        probs = F.softmax(logits / eff_t, dim=-1)
                        sorted_p, sorted_i = torch.sort(probs, descending=True)
                        cutoff = torch.cumsum(sorted_p, dim=-1) > float(top_p)
                        cutoff[0] = False
                        sorted_p[cutoff] = 0.0
                        sorted_p = sorted_p / sorted_p.sum().clamp(min=1e-9)
                        nxt = int(sorted_i[int(torch.multinomial(sorted_p, 1).item())].item())

                    if nxt in stop_set:
                        done[bi] = True
                        ended_nat[bi] = True
                        seqs[bi].append(pad_id)
                    else:
                        seqs[bi].append(nxt)
        finally:
            if was_training:
                self.train()

        best_b = min(range(b_k), key=lambda bi: fp_sum[bi] / max(fp_cnt[bi], 1))
        raw_gen = [t for t in seqs[best_b][prompt_len:] if t != pad_id]
        if think_mode == "on":
            raw_gen = [8] + raw_gen
        return {
            "gen_ids": raw_gen,
            "full_ids": list(prompt_ids) + raw_gen,
            "ended_naturally": ended_nat[best_b],
            "fp_residual": round(fp_sum[best_b] / max(fp_cnt[best_b], 1), 4),
            **step0_meta[best_b],
        }


def save_checkpoint(
    model: SOMAOrganism,
    run_dir: Path,
    tokenizer=None,
    meta: Optional[Dict[str, Any]] = None,
    filename: str = "organism.pt",
) -> Path:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    raw = getattr(model, "_orig_mod", model)
    clean_sd = {
        k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): v.detach().cpu()
        for k, v in raw.state_dict().items()
    }
    payload = {
        "format": "soma_v4.5",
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
    ckpt_path = Path(run_dir) / filename if Path(run_dir).is_dir() else Path(run_dir)
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = SOMAConfig.from_dict(dict(payload["config"]))
    cfg.init_cells = int(payload.get("num_cells", cfg.init_cells))
    model = SOMAOrganism(cfg)
    model.cell_labels = list(payload.get("cell_labels", model.cell_labels))
    model.load_state_dict(payload["state_dict"], strict=True)
    model.to(device)
    return model, dict(payload.get("meta", {}))