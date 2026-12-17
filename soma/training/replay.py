"""Replay of cell states: resume thinking from a stored, possibly damaged, state of the same sample."""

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
    z: torch.Tensor        # (K, T, D) float16, on the CPU
    uses: int = 0


class ReplaySample(NamedTuple):
    batch: Batch
    streams: torch.Tensor


class CorticalReplayPool:
    """Keeps recent latent `z` states with the tokens that produced them, for a few reuses each."""

    def __init__(self, capacity: int = 64, max_uses: int = 4, damage_prob: float = 0.25) -> None:
        self.max_uses = max_uses
        self.damage_prob = damage_prob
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
        k_cells, seq_len = z.shape[:2]
        if k_cells >= 3 and rng.random() < 0.5:
            victim = rng.randint(1, k_cells - 1)
            z = z.clone()
            z[victim] = 0.0
            return z
        return z * (torch.rand(k_cells, seq_len, 1) >= 0.12)

    @torch.no_grad()
    def sample(
        self, batch_size: int, num_cells: int, device: torch.device, rng: random.Random, pad_id: int = 0
    ) -> Optional[ReplaySample]:
        usable = [e for e in self._episodes if e.z.shape[0] == num_cells and e.uses < self.max_uses]
        if len(usable) < 2:
            return None
        picks = rng.sample(usable, k=min(batch_size, len(usable)))
        width = max(e.inputs.shape[0] for e in picks)
        shape = (len(picks), num_cells, width, picks[0].z.shape[-1])
        z_all = torch.zeros(shape)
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
