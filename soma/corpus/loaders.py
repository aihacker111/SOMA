"""Batch loaders. Training batches may carry a `context`: earlier text the model can reach only through memory."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, Generic, List, NamedTuple, Optional, Sequence, Tuple, TypeVar

import numpy as np
import torch

from .sources import synthetic_conversation
from .tasks import TRAIN_CATEGORIES, VerifiableTask, generate_recall_dialogue, generate_verifiable_task
from .tokenizer import IGNORE_INDEX, SingleDigitBPETokenizer

T = TypeVar("T")
Encoded = Tuple[List[int], List[int]]  # (inputs, targets)


class Batch(NamedTuple):
    inputs: torch.Tensor
    targets: torch.Tensor
    context: Optional[torch.Tensor] = None  # (B, Tc), precedes `inputs`


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def pad_rows(rows: Sequence[Sequence[int]], value: int, device: torch.device, width: int = 0) -> torch.Tensor:
    width = max(width, max(map(len, rows)))
    return torch.tensor([[*r, *([value] * (width - len(r)))] for r in rows], dtype=torch.long, device=device)


class EpochSampler(Generic[T]):
    """Draw items without replacement, reshuffling once every item has been used."""

    def __init__(self, items: Sequence[T]) -> None:
        self.items = list(items)
        self._order: List[int] = []

    def __len__(self) -> int:
        return len(self.items)

    def draw(self, rng: random.Random) -> T:
        if not self._order:
            self._order = list(range(len(self.items)))
            rng.shuffle(self._order)
        return self.items[self._order.pop()]


class PretrainLoader:
    """Windows over a packed uint16 token file.

    The file is packed from simple to broad text. The first epoch keeps that order and shuffles only locally;
    later epochs are shuffled globally.
    """

    _CURRICULUM_BLOCKS = 50

    def __init__(self, bin_path: Path, seq_len: int, device: torch.device, preload_gpu: bool = False) -> None:
        self._tokens = np.memmap(bin_path, dtype=np.uint16, mode="r")
        self.num_tokens = int(self._tokens.shape[0])
        self.device = device
        self.seq_len = min(seq_len, max(8, (self.num_tokens - 1) // 4))
        self._gpu: Optional[torch.Tensor] = None
        if preload_gpu and device.type == "cuda":
            # ids stay below 32,768, so int16 holds them and halves the memory of int32
            self._gpu = torch.from_numpy(np.asarray(self._tokens).astype(np.int16)).to(device)
        self._starts = np.zeros(0, dtype=np.int64)
        self._epoch = 0

    @property
    def windows_per_epoch(self) -> int:
        return max(1, (self.num_tokens - 1) // self.seq_len - 1)

    def _new_epoch(self, rng: random.Random) -> None:
        # The first window is left out of every epoch so that each one has a full window of context before it
        offset = self.seq_len + rng.randrange(self.seq_len)
        starts = np.arange(offset, self.num_tokens - self.seq_len - 1, self.seq_len, dtype=np.int64)
        np_rng = np.random.default_rng(rng.randrange(1 << 30))
        if self._epoch == 0:
            block = max(1, len(starts) // self._CURRICULUM_BLOCKS)
            starts = starts[np.argsort(np.arange(len(starts)) + np_rng.uniform(0, block, len(starts)), kind="stable")]
        else:
            np_rng.shuffle(starts)
        self._starts = starts
        self._epoch += 1

    def _slice(self, starts: np.ndarray, length: int) -> torch.Tensor:
        if self._gpu is not None:
            index = torch.from_numpy(starts).to(self.device).unsqueeze(1) + torch.arange(length, device=self.device)
            return self._gpu[index].long()
        rows = np.stack([self._tokens[s : s + length] for s in starts]).astype(np.int64)
        return torch.from_numpy(rows).to(self.device)

    def _batch(self, starts: np.ndarray, with_context: bool) -> Batch:
        window = self._slice(starts, self.seq_len + 1)
        context = self._slice(starts - self.seq_len, self.seq_len) if with_context else None
        return Batch(window[:, :-1], window[:, 1:], context)

    def next_batch(self, batch_size: int, rng: random.Random, with_context: bool = False) -> Batch:
        """Next training batch. Context is the window right before the inputs; it is read, not predicted."""
        parts: List[np.ndarray] = []
        missing = batch_size
        while missing:
            if not len(self._starts):
                self._new_epoch(rng)
            part, self._starts = self._starts[:missing], self._starts[missing:]
            parts.append(part)
            missing -= len(part)
        return self._batch(np.concatenate(parts), with_context)

    def random_batch(self, batch_size: int, rng: random.Random, with_context: bool = False) -> Batch:
        """Independent random windows, for evaluation."""
        high = self.num_tokens - self.seq_len - 1
        starts = np.asarray([rng.randrange(self.seq_len, high) for _ in range(batch_size)], dtype=np.int64)
        return self._batch(starts, with_context)


class ChatLoader:
    """Chat samples: real conversations mixed with generated tasks, optionally split between memory and window."""

    _BUCKETS = (64, 128, 192, 256, 384)

    def __init__(
        self,
        records: Sequence[Dict[str, Any]],
        tokenizer: SingleDigitBPETokenizer,
        max_seq_len: int,
        task_mix: float = 0.15,
        recall_mix: float = 0.30,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.task_mix = task_mix      # share of generated tasks in ordinary batches
        self.recall_mix = recall_mix  # share of generated recall dialogues in memory batches
        conversations = [r["messages"] for r in records]
        encoded = (tokenizer.encode_conversation(m, max_len=max_seq_len) for m in conversations)
        self.single = EpochSampler([e for e in encoded if e is not None])
        self.multi = EpochSampler([m for m in conversations if len(m) >= 4])
        if not len(self.single):
            raise ValueError("No conversation fits the context window.")

    def __len__(self) -> int:
        return len(self.single)

    def _window_sample(self, rng: random.Random) -> Encoded:
        if rng.random() < self.task_mix:
            task = synthetic_conversation(rng, self.tokenizer, self.max_seq_len)
            if task is not None:
                return task
        return self.single.draw(rng)

    def _split_conversation(self, rng: random.Random) -> Optional[Tuple[List[int], Encoded]]:
        """Cut a real conversation before a user turn: the past goes to memory, the rest is the window."""
        messages = self.multi.draw(rng)
        cuts = [i for i in range(2, len(messages) - 1) if messages[i]["role"] == "user"]
        rng.shuffle(cuts)
        for cut in cuts:
            past = self.tokenizer.encode_history(messages[:cut])
            window = self.tokenizer.encode_conversation(messages[cut:], max_len=self.max_seq_len)
            if window is not None and len(past) <= self.max_seq_len:
                return past, window
        return None

    def _recall_sample(self, rng: random.Random) -> Tuple[List[int], Encoded]:
        while True:
            dialogue = generate_recall_dialogue(rng, n_facts=rng.randint(1, 4), n_filler=rng.randint(0, 4))
            past = self.tokenizer.encode_history(dialogue.past)
            window = self.tokenizer.encode_conversation(
                [dialogue.question, {"role": "assistant", "content": dialogue.reply}], max_len=self.max_seq_len
            )
            if window is not None and len(past) <= self.max_seq_len:
                return past, window

    def _memory_sample(self, rng: random.Random) -> Tuple[List[int], Encoded]:
        if len(self.multi) and rng.random() >= self.recall_mix:
            sample = self._split_conversation(rng)
            if sample is not None:
                return sample
        return self._recall_sample(rng)

    def _pad_width(self, longest: int) -> int:
        """Round up to a few fixed widths, which keeps the CUDA allocator from fragmenting."""
        return next((b for b in self._BUCKETS if longest <= b <= self.max_seq_len), self.max_seq_len)

    def next_batch(self, batch_size: int, device: torch.device, rng: random.Random, with_context: bool = False) -> Batch:
        context = None
        if with_context:
            pasts, samples = zip(*(self._memory_sample(rng) for _ in range(batch_size)))
            width = self._pad_width(max(map(len, pasts)))
            context = pad_rows(pasts, self.tokenizer.PAD_ID, device, width)
        else:
            samples = tuple(self._window_sample(rng) for _ in range(batch_size))
        width = self._pad_width(max(len(x) for x, _ in samples))
        return Batch(
            pad_rows([x for x, _ in samples], self.tokenizer.PAD_ID, device, width),
            pad_rows([y for _, y in samples], IGNORE_INDEX, device, width),
            context,
        )


class PreferenceBatch(NamedTuple):
    prompt_lens: torch.Tensor
    chosen: torch.Tensor
    rejected: torch.Tensor


class PreferenceLoader:
    def __init__(self, path: Path, tokenizer: SingleDigitBPETokenizer, max_seq_len: int) -> None:
        self.tokenizer = tokenizer
        pairs = []
        for record in read_jsonl(path) if Path(path).exists() else []:
            prompt = tokenizer.encode_prompt(record["chosen"][:-1])
            chosen, rejected = (
                [*prompt, *tokenizer.encode_raw(record[side][-1]["content"]), tokenizer.END_ID, tokenizer.EOS_ID]
                for side in ("chosen", "rejected")
            )
            if max(len(chosen), len(rejected)) <= max_seq_len:
                pairs.append((len(prompt), chosen, rejected))
        self.pairs = EpochSampler(pairs)

    def __len__(self) -> int:
        return len(self.pairs)

    def next_batch(self, batch_size: int, device: torch.device, rng: random.Random) -> PreferenceBatch:
        lens, chosen, rejected = zip(*(self.pairs.draw(rng) for _ in range(min(batch_size, len(self.pairs)))))
        pad = self.tokenizer.PAD_ID
        return PreferenceBatch(
            torch.tensor(lens, dtype=torch.long, device=device),
            pad_rows(chosen, pad, device),
            pad_rows(rejected, pad, device),
        )


class ReasoningTaskPool:
    """GSM8K problems mixed with generated tasks, for verifiable reinforcement learning."""

    def __init__(self, path: Path, gsm8k_share: float = 0.45) -> None:
        records = read_jsonl(path) if Path(path).exists() else []
        self.gsm8k = [
            VerifiableTask("gsm8k", r["question"], r["answer"], steps_depth=3, reference_trace=r.get("trace", ""))
            for r in records
        ]
        self.gsm8k_share = gsm8k_share

    def __len__(self) -> int:
        return len(self.gsm8k)

    def sample(self, rng: random.Random) -> VerifiableTask:
        if self.gsm8k and rng.random() < self.gsm8k_share:
            return rng.choice(self.gsm8k)
        return generate_verifiable_task(rng, categories=TRAIN_CATEGORIES)
