"""Strictly-Causal H-Net Dynamic Byte-Chunking Sensory Router (Hwang et al., 2025).

Replaces frozen BPE tokenizers with a living, differentiable boundary perception module:
  1. Reads contextualized raw UTF-8 byte states `h_enc: (B, T, D)` from the Causal Sensory Prelude.
  2. Computes strictly causal boundary probability at every byte t >= 1:
         p_t = 0.5 * (1 - cos(W_q h_t, W_k h_{t-1})),    p_0 = 1.0
     (high cosine similarity -> same word/morpheme -> merge; drop -> new semantic chunk boundary!)
  3. Compresses `T` raw bytes into `M ≈ T / 4` dynamic semantic chunks so the 24-loop LoopedCell
     colony thinks at ~4x shorter sequence length (4-10x faster than naive byte transformers!).
  4. Dechunks converged colony thoughts back to byte-level resolution with a STRICTLY CAUSAL
     EMA chunk smoother + STE confidence gate (MATHEMATICALLY ZERO future-byte leakage!).
  5. Exact H-Net ratio regularization loss pulls average compression toward N = 4.0 bytes/chunk.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cell import RMSNorm


@dataclass
class ChunkingPack:
    chunks: torch.Tensor          # (B, M_max, D) compressed dynamic semantic patches
    chunk_mask: torch.Tensor      # (B, M_max) bool mask: True where chunk slot is real (not pad)
    chunk_idx: torch.Tensor       # (B, T) long index in [0, M_max-1] mapping each byte -> its causal chunk
    p_bound: torch.Tensor         # (B, T) continuous boundary probability in [0, 1]
    b_bound: torch.Tensor         # (B, T) discrete hard boundary indicator {0, 1}
    p_chunk: torch.Tensor         # (B, M_max) boundary probability of each selected chunk's opening byte
    ratio_loss: torch.Tensor      # Scalar exact H-Net compression ratio regularization loss
    compression_ratio: torch.Tensor  # Scalar detached real-bytes/chunk diagnostic (excludes <PAD>!)
    overflow_pct: torch.Tensor       # Scalar detached fraction of real bytes clamped into the final chunk slot


class HNetByteRouter(nn.Module):
    """
    Compact (~25K params) Strictly-Causal H-Net Dynamic Byte-Chunking Router & Dechunker.
    Zero frozen vocabulary; learns word/number/syntax boundaries end-to-end from raw UTF-8 bytes!
    """

    def __init__(
        self,
        d_model: int = 192,
        router_dim: int = 64,
        target_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.router_dim = router_dim
        self.target_ratio = float(target_ratio)

        self.norm = RMSNorm(d_model)
        self.w_q = nn.Linear(d_model, router_dim, bias=False)
        self.w_k = nn.Linear(d_model, router_dim, bias=False)
        nn.init.orthogonal_(self.w_q.weight, gain=1.0)
        with torch.no_grad():
            self.w_k.weight.copy_(self.w_q.weight + 0.08 * torch.randn_like(self.w_q.weight))
        # Learnable sensitivity & cosine-dissimilarity boundary threshold (init 0.33 -> ~4 B/chunk from Step 1!)
        self.bound_scale = nn.Parameter(torch.tensor(6.0))
        self.bound_thresh = nn.Parameter(torch.tensor(0.33))

        self.dechunk_norm = RMSNorm(d_model)
        self.dechunk_gate = nn.Parameter(torch.full((d_model,), 0.35))
        # Strictly-causal previous-chunk interior-byte preservation gate (+d_model params):
        # Fuses completed chunk (c-1)'s byte mean into opening boundary of chunk c (0.0 future leakage!)
        self.prev_pool_gate = nn.Parameter(torch.full((d_model,), 0.25))

    def chunk(
        self,
        h_byte: torch.Tensor,
        max_chunks_cap: Optional[int] = None,
        fixed_chunks: Optional[int] = None,
        valid_mask: Optional[torch.Tensor] = None,
        force_boundary_mask: Optional[torch.Tensor] = None,
    ) -> ChunkingPack:
        """
        Compress strictly-causal byte features `h_byte: (B, T, D)` into dynamic semantic chunks `(B, M, D)`.
        Every chunk c is anchored at its opening boundary byte t_c, guaranteeing ZERO future-byte leakage!
        When `valid_mask: (B, T)` is supplied (`input_ids != PAD_ID`), `<PAD>` positions are excluded from
        boundaries, H-Net ratio loss, compression_ratio, and overflow diagnostics!
        Pass `fixed_chunks` during fixed-length pretraining for ZERO CPU-GPU sync & 100% static torch.compile shapes!
        """
        bsz, seqlen, dim = h_byte.shape
        device, dtype = h_byte.device, h_byte.dtype

        if seqlen <= 1:
            ones = torch.ones(bsz, seqlen, device=device, dtype=dtype)
            return ChunkingPack(
                chunks=h_byte,
                chunk_mask=torch.ones(bsz, seqlen, device=device, dtype=torch.bool),
                chunk_idx=torch.zeros(bsz, seqlen, device=device, dtype=torch.long),
                p_bound=ones,
                b_bound=ones,
                p_chunk=ones.float(),
                ratio_loss=torch.zeros((), device=device, dtype=dtype),
                compression_ratio=torch.ones((), device=device, dtype=torch.float32),
                overflow_pct=torch.zeros((), device=device, dtype=torch.float32),
            )

        # Build strictly-causal valid non-PAD mask (position 0 always valid)
        if valid_mask is not None:
            vm = valid_mask.to(device=device, dtype=torch.bool).clone()
            vm[:, 0] = True
        else:
            vm = torch.ones(bsz, seqlen, device=device, dtype=torch.bool)
        vm_f = vm.float()
        vm_rest_f = vm_f[:, 1:]

        # Zero-mean LayerNorm removes shared DC direction across adjacent bytes before causal cosine dissimilarity!
        h_n = F.layer_norm(self.norm(h_byte), (dim,))
        q = F.normalize(self.w_q(h_n).float(), dim=-1)  # (B, T, r)
        k = F.normalize(self.w_k(h_n).float(), dim=-1)  # (B, T, r)

        # Strictly causal boundary probability from adjacent dissimilarity d_t = 0.5 * (1 - q_t . k_{t-1})
        cos_adj = (q[:, 1:, :] * k[:, :-1, :]).sum(dim=-1).clamp(-1.0, 1.0)  # (B, T-1)
        dissim = 0.5 * (1.0 - cos_adj)                                      # in [0, 1]
        scale = self.bound_scale.float().clamp(1.0, 12.0)
        thresh = self.bound_thresh.float().clamp(0.05, 0.85)
        p_rest = torch.sigmoid(scale * (dissim - thresh)).clamp(1e-4, 1.0 - 1e-4)
        p_first = torch.ones(bsz, 1, device=device, dtype=torch.float32)
        p_bound_raw = torch.cat([p_first, p_rest], dim=1)                   # (B, T)

        if force_boundary_mask is not None:
            fbm = force_boundary_mask.to(device=device, dtype=torch.bool) & vm
        else:
            fbm = torch.zeros_like(vm)

        # Structural boundaries (biological control tags / turn delimiter) cleanly open new chunks
        # without distorting H-Net's learned content compression ratio!
        p_bound = torch.where(fbm, torch.ones_like(p_bound_raw), p_bound_raw)
        b_hard = (((p_bound_raw >= 0.5) | fbm) & vm).float()
        b_hard[:, 0] = 1.0

        # Exact Hwang et al. (2025) H-Net Ratio Loss over non-forced REAL content bytes ONLY!
        n_r = self.target_ratio
        target_rate = 1.0 / max(n_r, 1.5)
        content_rest_f = (vm[:, 1:] & (~fbm[:, 1:])).float()
        use_rest_f = torch.where(content_rest_f.sum() >= 1.0, content_rest_f, vm_rest_f)
        denom_rest = use_rest_f.sum().clamp(min=1.0)
        f_frac = ((b_hard[:, 1:] * use_rest_f).sum() / denom_rest).detach()
        g_prob = (p_bound_raw[:, 1:] * use_rest_f).sum() / denom_rest
        ratio_loss = (n_r / max(n_r - 1.0, 1e-4)) * ((n_r - 1.0) * f_frac * g_prob + (1.0 - f_frac) * (1.0 - g_prob))
        ratio_loss = ratio_loss + 0.5 * (g_prob - target_rate).pow(2)

        # Causal chunk index [0 .. m_b - 1] per byte position (depends ONLY on real boundaries <= t!)
        raw_unclamped = b_hard.long().cumsum(dim=1) - 1                     # (B, T)
        counts = b_hard.long().sum(dim=1).clamp(min=1)                      # (B,)

        if fixed_chunks is not None:
            # Static-shape fast path: ZERO `.item()` GPU sync, ZERO torch.compile recompiles!
            m_max = max(1, min(int(fixed_chunks), seqlen))
            raw_chunk_idx = raw_unclamped.clamp(max=m_max - 1)
            b_eff = torch.zeros_like(b_hard)
            b_eff[:, 0] = 1.0
            b_eff[:, 1:] = ((raw_chunk_idx[:, 1:] != raw_chunk_idx[:, :-1]) & vm[:, 1:]).float()
        else:
            m_max = int(counts.max().item())
            if max_chunks_cap is not None and m_max > max_chunks_cap:
                m_max = max(1, int(max_chunks_cap))
                raw_chunk_idx = raw_unclamped.clamp(max=m_max - 1)
                b_eff = torch.zeros_like(b_hard)
                b_eff[:, 0] = 1.0
                b_eff[:, 1:] = ((raw_chunk_idx[:, 1:] != raw_chunk_idx[:, :-1]) & vm[:, 1:]).float()
            else:
                raw_chunk_idx = raw_unclamped
                b_eff = b_hard

        # Measure real-byte overflow fraction into the final capped chunk slot (0.0 when no truncation!)
        overflow_bytes = ((raw_unclamped >= m_max) & vm).float().sum()
        overflow_pct = (overflow_bytes / vm_f.sum().clamp(min=1.0)).detach()

        # Vectorized scatter of opening boundary bytes into (B, M_max, D)
        chunks = torch.zeros(bsz, m_max, dim, device=device, dtype=dtype)
        idx_exp = raw_chunk_idx.unsqueeze(-1).expand(-1, -1, dim)
        chunks.scatter_add_(1, idx_exp, h_byte * b_eff.to(dtype).unsqueeze(-1))

        p_chunk = torch.zeros(bsz, m_max, device=device, dtype=torch.float32)
        p_chunk.scatter_add_(1, raw_chunk_idx, p_bound * b_eff)
        p_chunk = p_chunk.clamp(1e-4, 1.0)
        p_chunk[:, 0] = 1.0

        pos_m = torch.arange(m_max, device=device).unsqueeze(0)
        chunk_mask = pos_m < counts.clamp(max=m_max).unsqueeze(1)           # (B, M_max)

        # Strictly-Causal Interior-Byte Preservation (v3.3.4):
        # Every chunk c >= 1 fuses its opening byte h_byte[t_c] with the causal mean of ALL bytes
        # inside the just-completed previous chunk (c - 1). Because every byte in chunk (c - 1) has
        # index strictly < t_c, this guarantees MATHEMATICALLY ZERO future-byte leakage, preserves
        # short prompts like "<LANG>hi|" inside the 24-loop NCA core, AND keeps cached decoding exact!
        if m_max > 1:
            vm_d = vm.to(dtype).unsqueeze(-1)
            chunk_sum = torch.zeros(bsz, m_max, dim, device=device, dtype=dtype)
            chunk_sum.scatter_add_(1, idx_exp, h_byte * vm_d)
            chunk_cnt = torch.zeros(bsz, m_max, device=device, dtype=torch.float32)
            chunk_cnt.scatter_add_(1, raw_chunk_idx, vm_f)
            chunk_mean = chunk_sum / chunk_cnt.clamp(min=1.0).unsqueeze(-1).to(dtype)
            prev_mean = torch.zeros_like(chunks)
            prev_mean[:, 1:, :] = chunk_mean[:, :-1, :]
            pg = torch.tanh(self.prev_pool_gate).to(dtype).view(1, 1, dim)
            chunks = chunks + pg * prev_mean * chunk_mask.to(dtype).unsqueeze(-1)

        # True compression ratio: real non-PAD bytes divided by real chunks (never inflated by trailing <PAD>!)
        valid_lens = vm_f.sum(dim=1).clamp(min=1.0)
        comp_ratio = (valid_lens / counts.float().clamp(min=1.0)).mean().detach()
        return ChunkingPack(
            chunks=chunks,
            chunk_mask=chunk_mask,
            chunk_idx=raw_chunk_idx,
            p_bound=p_bound.to(dtype),
            b_bound=b_eff.to(dtype),
            p_chunk=p_chunk,
            ratio_loss=ratio_loss.to(dtype),
            compression_ratio=comp_ratio,
            overflow_pct=overflow_pct,
        )

    def dechunk(
        self,
        h_byte: torch.Tensor,
        z_chunks: torch.Tensor,
        pack: ChunkingPack,
    ) -> torch.Tensor:
        """
        Exact Parallel Strictly-Causal H-Net Dechunking (ZERO Python loop for M <= 512!):
          1. Computes exact causal EMA across chunks `c = 0..M-1`:
                 z_bar[c] = p_c * z_chunks[c] + (1 - p_c) * z_bar[c - 1]
             via closed-form lower-triangular matrix `W_{c,j} = p_j * exp(Q_c - Q_j)` in ONE Tensor Core matmul!
          2. Gathers `z_bar[chunk_idx[t]]` back to byte resolution (strictly causal: chunk_idx[t] <= t!).
          3. Modulates by STE confidence `c_st` and fuses residually into `h_byte`.
        """
        bsz, m_max, dim = z_chunks.shape
        dtype = h_byte.dtype
        zf = z_chunks.float()
        pf = pack.p_chunk.float().clamp(1e-4, 1.0)  # (B, M)

        if m_max == 1:
            z_bar = zf.to(dtype)
        elif m_max <= 512:
            # Closed-form exact parallel causal EMA in ONE GPU matmul (0 loop overhead, 100% torch.compile friendly!)
            p_tail = pf[:, 1:].clamp(1e-4, 1.0 - 1e-4)
            q_log = torch.cat(
                [torch.zeros(bsz, 1, device=h_byte.device, dtype=torch.float32), torch.log1p(-p_tail)],
                dim=1,
            )  # (B, M)
            q_cum = q_log.cumsum(dim=1)                                              # (B, M)
            q_diff = (q_cum.unsqueeze(2) - q_cum.unsqueeze(1)).clamp(min=-30.0, max=0.0)  # (B, M, M)
            tril_m = torch.tril(torch.ones(m_max, m_max, device=h_byte.device, dtype=torch.bool))
            p_eff = torch.cat([torch.ones(bsz, 1, device=h_byte.device, dtype=torch.float32), p_tail], dim=1)
            w_mat = torch.where(tril_m.unsqueeze(0), q_diff.exp() * p_eff.unsqueeze(1), torch.zeros_like(q_diff))
            z_bar = torch.matmul(w_mat, zf).to(dtype)
        else:
            pf_u = pf.unsqueeze(-1)
            z_smooth_list = [zf[:, 0, :]]
            prev = zf[:, 0, :]
            for c in range(1, m_max):
                pc = pf_u[:, c, :]
                prev = pc * zf[:, c, :] + (1.0 - pc) * prev
                z_smooth_list.append(prev)
            z_bar = torch.stack(z_smooth_list, dim=1).to(dtype)

        # Gather causal chunk thought back to byte resolution (B, T, D)
        gather_idx = pack.chunk_idx.unsqueeze(-1).expand(-1, -1, dim)
        z_byte = torch.gather(z_bar, dim=1, index=gather_idx)

        # H-Net STE confidence gate: c_t = p_t if b_t=1 else (1 - p_t), STE straight-through to 1.0
        p_t = pack.p_bound
        b_t = pack.b_bound
        conf = b_t * p_t + (1.0 - b_t) * (1.0 - p_t)
        conf_st = (conf + (1.0 - conf).detach()).unsqueeze(-1)

        gate = torch.tanh(self.dechunk_gate).view(1, 1, -1)
        return h_byte + gate * conf_st * self.dechunk_norm(z_byte)
