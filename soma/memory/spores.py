"""Unbounded Episodic Spore Bank for SOMA v2.0 (Tier-3 Infinite Memory — ZERO Trainable Parameters!).

Biological Artificial-Life Principle (Breaking the Shannon Bound with Fixed <= 5M DNA):
  - Tier 1 (Short-Term Working Memory): Local Chunk FlashAttention (exact local precision).
  - Tier 2 (Infinite Stream Memory): Gated DeltaNet Fast-Weight State S_t (O(1) VRAM, multi-timescale mutated cells).
  - Tier 3 (Unbounded Episodic Spores): When a cell encounters high `Learning Progress (arXiv:1703.01732)` AND
    high `Memory Empowerment`, it buds a compressed latent Spore `(key_vec, 2 x d_model summary tokens)` into
    this external memory pool (0 trainable params, unbounded lifetime growth!).
  - At token #1,000,000, Top-K cosine retrieval recalls exact past spores and injects them directly into
    each LoopedCell's existing `bus_cross_attn` (0 extra parameters!).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F


@dataclass
class SporeMetadata:
    step: int
    epoch: str
    cell_idx: int
    lp_score: float
    emp_score: float
    snippet: str
    recalls: int = 0


class EpisodicSporeBank:
    """
    Unbounded External Episodic Spore Pool (0 trainable parameters!).
    Stores float16 unit keys `(N, D)` and compressed latent tokens `(N, tokens_per_spore, D)` for fast Top-K recall.
    """

    def __init__(
        self,
        d_model: int = 192,
        tokens_per_spore: int = 2,
        dedup_sim_threshold: float = 0.85,
    ) -> None:
        self.d_model = int(d_model)
        self.tokens_per_spore = int(tokens_per_spore)
        self.dedup_sim_threshold = float(dedup_sim_threshold)
        self._keys: List[torch.Tensor] = []     # Each: (D,) float16 CPU unit-normalized
        self._tokens: List[torch.Tensor] = []   # Each: (K_tok, D) float16 CPU
        self._meta: List[SporeMetadata] = []
        self._key_mat_cache: Optional[torch.Tensor] = None
        self._tok_mat_cache: Optional[torch.Tensor] = None
        # Biological Intrinsic Plasticity / Homeostatic Spike Threshold (Welford running mean/var, 0 params!)
        self._sal_count: int = 0
        self._sal_mean: float = 0.0
        self._sal_m2: float = 0.0

    def __len__(self) -> int:
        return len(self._keys)

    def _invalidate_cache(self) -> None:
        self._key_mat_cache = None
        self._tok_mat_cache = None

    def _ensure_cache(self) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._key_mat_cache is None or self._tok_mat_cache is None:
            self._key_mat_cache = torch.stack(self._keys, dim=0).float()     # (N, D)
            self._tok_mat_cache = torch.stack(self._tokens, dim=0).float()   # (N, K_tok, D)
        return self._key_mat_cache, self._tok_mat_cache

    @torch.no_grad()
    def maybe_bud_spore(
        self,
        key_vec: torch.Tensor,
        summary_tokens: torch.Tensor,
        lp_score: float,
        emp_score: float,
        step: int = 0,
        epoch: str = "life",
        cell_idx: int = 0,
        snippet: str = "",
        gate_threshold: Optional[float] = None,
        force: bool = False,
        z_sigma: float = 0.75,
    ) -> bool:
        """
        Bud a new Episodic Spore ONLY when combined ZPD Learning Progress + Memory Empowerment passes gate
        AND the concept is not already duplicated in the spore bank (prevents Noisy-TV memory pollution!).
        When `gate_threshold is None`, uses Biological Intrinsic Plasticity (adaptive running Welford Z-score
        `salience >= mu + z_sigma * sigma`, firing on the top ~20% most informative awake episodes without
        any brittle hardcoded threshold!).
        """
        salience = 0.55 * max(0.0, float(lp_score)) + 0.45 * max(0.0, float(emp_score))
        # Update Welford online mean & variance BEFORE gating (homeostatic firing-rate adaptation!)
        self._sal_count += 1
        delta = salience - self._sal_mean
        self._sal_mean += delta / float(self._sal_count)
        self._sal_m2 += delta * (salience - self._sal_mean)

        if not force:
            if gate_threshold is not None:
                if salience < float(gate_threshold):
                    return False
            else:
                if self._sal_count >= 12:
                    std = (self._sal_m2 / max(self._sal_count - 1, 1)) ** 0.5
                    eff_thresh = self._sal_mean + float(z_sigma) * max(std, 1e-3)
                else:
                    # Initial baseline calibration window: allow genuinely salient episodes (> 0.25)
                    eff_thresh = 0.25
                if salience < eff_thresh:
                    return False

        k_cpu = F.normalize(key_vec.detach().float().cpu().reshape(-1), dim=-1)
        if k_cpu.numel() != self.d_model:
            return False
        t_cpu = summary_tokens.detach().float().cpu()
        if t_cpu.dim() == 1:
            t_cpu = t_cpu.unsqueeze(0).expand(self.tokens_per_spore, -1).clone()
        if t_cpu.shape[0] > self.tokens_per_spore:
            t_cpu = t_cpu[: self.tokens_per_spore]
        elif t_cpu.shape[0] < self.tokens_per_spore:
            pad = t_cpu[-1:].expand(self.tokens_per_spore - t_cpu.shape[0], -1)
            t_cpu = torch.cat([t_cpu, pad], dim=0)

        if len(self._keys) > 0 and (not force):
            k_mat, _ = self._ensure_cache()
            max_sim = float((k_mat @ k_cpu).max().item())
            if max_sim >= self.dedup_sim_threshold:
                return False

        self._keys.append(k_cpu.to(torch.float16))
        self._tokens.append(t_cpu.to(torch.float16))
        self._meta.append(
            SporeMetadata(
                step=int(step),
                epoch=str(epoch),
                cell_idx=int(cell_idx),
                lp_score=round(float(lp_score), 4),
                emp_score=round(float(emp_score), 4),
                snippet=str(snippet)[:80],
            )
        )
        self._invalidate_cache()
        return True

    @torch.no_grad()
    def retrieve_spores(
        self,
        query_vecs: torch.Tensor,
        top_k: int = 2,
        min_sim: float = 0.25,
    ) -> Optional[torch.Tensor]:
        """
        Retrieve Top-K most relevant Episodic Spores for batch `query_vecs: (B, D)`.
        Returns `(B, top_k * tokens_per_spore, D)` on `query_vecs.device` / `query_vecs.dtype`,
        or `None` if no spores match above `min_sim`.
        """
        n_spores = len(self._keys)
        if n_spores == 0:
            return None

        k_mat, t_mat = self._ensure_cache()
        device, dtype = query_vecs.device, query_vecs.dtype
        q_cpu = F.normalize(query_vecs.detach().float().cpu(), dim=-1)       # (B, D)
        sims = q_cpu @ k_mat.t()                                             # (B, N)
        k_eff = min(int(top_k), n_spores)
        top_vals, top_idx = torch.topk(sims, k=k_eff, dim=-1)                # (B, k_eff)

        if float(top_vals.max().item()) < min_sim:
            return None

        # Zero out any slot below min_sim so unrelated memories never pollute cross-attention
        mask = (top_vals >= min_sim).float().unsqueeze(-1).unsqueeze(-1)     # (B, k_eff, 1, 1)
        gathered = t_mat[top_idx] * mask                                     # (B, k_eff, K_tok, D)
        for idx_val in top_idx[0].tolist():
            if 0 <= idx_val < len(self._meta):
                self._meta[idx_val].recalls += 1
        return gathered.reshape(query_vecs.shape[0], k_eff * self.tokens_per_spore, self.d_model).to(device=device, dtype=dtype)

    def stats(self) -> Dict[str, object]:
        return {
            "num_spores": len(self._keys),
            "tokens_per_spore": self.tokens_per_spore,
            "total_recalls": sum(m.recalls for m in self._meta),
        }

    def save(self, path: Path) -> None:
        import os

        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "d_model": int(self.d_model),
            "tokens_per_spore": int(self.tokens_per_spore),
            "dedup_sim_threshold": float(self.dedup_sim_threshold),
            "keys": torch.stack(self._keys, dim=0) if self._keys else torch.empty(0, self.d_model, dtype=torch.float16),
            "tokens": (
                torch.stack(self._tokens, dim=0)
                if self._tokens
                else torch.empty(0, self.tokens_per_spore, self.d_model, dtype=torch.float16)
            ),
            "meta": [
                {
                    "step": int(m.step),
                    "epoch": str(m.epoch),
                    "cell_idx": int(m.cell_idx),
                    "lp_score": float(m.lp_score),
                    "emp_score": float(m.emp_score),
                    "snippet": str(m.snippet),
                    "recalls": int(m.recalls),
                }
                for m in self._meta
            ],
        }
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)

    @classmethod
    def load(cls, path: Path, d_model: int = 192) -> "EpisodicSporeBank":
        if not path.exists():
            return cls(d_model=d_model)
        data = torch.load(path, map_location="cpu", weights_only=True)
        bank = cls(
            d_model=int(data.get("d_model", d_model)),
            tokens_per_spore=int(data.get("tokens_per_spore", 2)),
            dedup_sim_threshold=float(data.get("dedup_sim_threshold", 0.92)),
        )
        keys = data.get("keys")
        toks = data.get("tokens")
        metas = data.get("meta", [])
        if isinstance(keys, torch.Tensor) and keys.numel() > 0:
            for i in range(keys.shape[0]):
                bank._keys.append(keys[i].to(torch.float16))
                bank._tokens.append(toks[i].to(torch.float16))
                m = metas[i] if i < len(metas) else {}
                bank._meta.append(
                    SporeMetadata(
                        step=int(m.get("step", 0)),
                        epoch=str(m.get("epoch", "life")),
                        cell_idx=int(m.get("cell_idx", 0)),
                        lp_score=float(m.get("lp_score", 0.0)),
                        emp_score=float(m.get("emp_score", 0.0)),
                        snippet=str(m.get("snippet", "")),
                        recalls=int(m.get("recalls", 0)),
                    )
                )
        return bank
