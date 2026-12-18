"""NCA-style Sample Replay Pool (Reasoning with NCA, Sep 2026): resume & self-heal from perturbed latent states."""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import Deque, NamedTuple, Optional, Tuple, Union

import torch

from ..corpus.loaders import Batch, pad_rows
from ..corpus.tokenizer import IGNORE_INDEX


@dataclass
class _Episode:
    inputs: torch.Tensor   # (T,)
    targets: torch.Tensor  # (T,)
    z: torch.Tensor        # (1, T, D) float16, on the CPU
    uses: int = 0


class ReplaySample(NamedTuple):
    batch: Batch
    streams: torch.Tensor


class CorticalReplayPool:
    """Stores recent single-stream latent states `(1, T, D)` and applies NCA damage/noise perturbations on reuse."""

    def __init__(self, capacity: int = 64, max_uses: int = 4, damage_prob: float = 0.35, noise_std: float = 0.08) -> None:
        self.max_uses = max_uses
        self.damage_prob = damage_prob
        self.noise_std = noise_std
        self._episodes: Deque[_Episode] = deque(maxlen=capacity)

    def __len__(self) -> int:
        return len(self._episodes)

    @torch.no_grad()
    def push(
        self, batch: Batch, streams: Union[torch.Tensor, Tuple[torch.Tensor, ...]], limit: int = 4
    ) -> None:
        """Store a few samples. Batches with a memory context are refused: their state depends on it."""
        if batch.context is not None:
            raise ValueError("Only batches without a memory context can be replayed.")
        z_src = streams[0] if isinstance(streams, tuple) else streams
        for i in range(min(limit, batch.inputs.shape[0])):
            z = z_src[i].to("cpu", torch.float16, copy=True)
            self._episodes.append(_Episode(batch.inputs[i].cpu(), batch.targets[i].cpu(), z))

    def _damage(self, z: torch.Tensor, rng: random.Random) -> torch.Tensor:
        """Apply NCA-style perturbation: random token-span erasure or additive Gaussian noise."""
        n_s, seq_len = z.shape[:2]
        if rng.random() < 0.5:
            # Gaussian perturbation (Diffusion Curriculum / EqR basin widening)
            return z + torch.randn_like(z) * self.noise_std
        # Spatial/token damage mask (15% masked out -> trains self-healing recovery)
        return z * (torch.rand(n_s, seq_len, 1) >= 0.15)

    @torch.no_grad()
    def sample(
        self, batch_size: int, num_cells: int, device: torch.device, rng: random.Random, pad_id: int = 0
    ) -> Optional[ReplaySample]:
        del num_cells  # Single-stream `(1, T, D)` latents survive GNG mitosis seamlessly!
        usable = [e for e in self._episodes if e.uses < self.max_uses]
        if len(usable) < 2:
            return None
        picks = rng.sample(usable, k=min(batch_size, len(usable)))
        width = max(e.inputs.shape[0] for e in picks)
        n_s, dim = picks[0].z.shape[0], picks[0].z.shape[-1]
        z_all = torch.zeros((len(picks), n_s, width, dim))
        for i, e in enumerate(picks):
            z = e.z.float()
            if rng.random() < self.damage_prob:
                z = self._damage(z, rng)
            z_all[i, :, : z.shape[1]] = z
            e.uses += 1
        batch = Batch(
            pad_rows([e.inputs.tolist() for e in picks], pad_id, device),
            pad_rows([e.targets.tolist() for e in picks], IGNORE_INDEX, device),
        )
        return ReplaySample(batch, z_all.to(device))
