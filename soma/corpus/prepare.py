"""Build a data directory: tokenizer, packed pretraining tokens, chat, preference pairs and a manifest."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from ..utils import LiveProgressBar
from .sources import (
    CHAT_SOURCES,
    PRETRAIN_SOURCES,
    SYNTHETIC_SHARE,
    HubDataset,
    Messages,
    SourceStream,
    chat_messages,
    clean_text,
    is_robotic,
    open_sources,
    synthetic_document,
)
from .tasks import TRAIN_CATEGORIES, generate_verifiable_task
from .tokenizer import SingleDigitBPETokenizer

PRETRAIN_TRAIN, PRETRAIN_VAL = "pretrain_train.bin", "pretrain_val.bin"
SFT_TRAIN, SFT_VAL = "sft_train.jsonl", "sft_val.jsonl"
DPO_PAIRS, GSM8K_TASKS = "dpo_pairs.jsonl", "gsm8k_train.jsonl"
MANIFEST, TOKENIZER = "manifest.json", "tokenizer.json"

_DOC_BATCH = 128
_VAL_EVERY = 50  # one document in fifty is held out
_TOKENIZER_CHARS = 25_000_000


def write_jsonl(path: Path, records: Sequence[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


class _Mixer:
    """Serve document batches so that each source reaches its share of tokens, following the curriculum."""

    def __init__(self, streams: List[SourceStream], total_tokens: int) -> None:
        self.streams = {s.source.name: s for s in streams}
        self.total = max(1, total_tokens)
        self.packed: Dict[str, int] = {name: 0 for name in (*self.streams, "synthetic")}
        self._owed = {name: 0.0 for name in self.packed}

    def _weights(self) -> Dict[str, float]:
        progress = min(1.0, sum(self.packed.values()) / self.total)
        raw = {n: s.source.start + (s.source.end - s.source.start) * progress for n, s in self.streams.items()}
        scale = (1.0 - SYNTHETIC_SHARE) / max(sum(raw.values()), 1e-9)
        return {**{n: w * scale for n, w in raw.items()}, "synthetic": SYNTHETIC_SHARE}

    def account(self, name: str, tokens: int) -> None:
        self.packed[name] += tokens
        for other, weight in self._weights().items():
            self._owed[other] += weight * tokens
        self._owed[name] -= tokens

    def batches(self, rng: random.Random) -> Iterator[Tuple[str, List[str]]]:
        while self.streams:
            weights = self._weights()
            name = max(weights, key=lambda n: (self._owed[n], weights[n]))
            if name == "synthetic":
                yield name, [synthetic_document(rng) for _ in range(_DOC_BATCH)]
                continue
            docs = self.streams[name].take(_DOC_BATCH)
            if docs:
                yield name, docs
            else:
                print(f"\n  [note] {name} is exhausted after {self.packed[name]:,} tokens.", flush=True)
                del self.streams[name]


def _train_tokenizer(path: Path, vocab_size: int, streams: List[SourceStream], rng: random.Random):
    if path.exists():
        tokenizer = SingleDigitBPETokenizer.load(path)
        if tokenizer.vocab_size > vocab_size:
            raise ValueError(
                f"{path} has {tokenizer.vocab_size} tokens but the config asks for {vocab_size}. "
                "Use a new --data-dir for SOMA v5."
            )
        print(f"  [Tokenizer] Reusing {path} ({tokenizer.vocab_size} tokens)", flush=True)
        return tokenizer
    print(f"  [Tokenizer] Training a single-digit BPE with {vocab_size} tokens...", flush=True)
    texts = [synthetic_document(rng) for _ in range(2000)]
    per_source = _TOKENIZER_CHARS // len(streams)  # equal parts, so dialogue shapes the vocabulary too
    for stream in streams:
        sample: List[str] = []
        size = 0
        while size < per_source:
            docs = stream.take(_DOC_BATCH)
            if not docs:
                break
            sample += docs
            size += sum(map(len, docs))
        texts += sample
        stream.put_back(sample)
    tokenizer = SingleDigitBPETokenizer(vocab_size)
    tokenizer.train_from_iterator(texts, vocab_size)
    tokenizer.save(path)
    return tokenizer


def _pack_pretraining(
    data_dir: Path, tokenizer: SingleDigitBPETokenizer, streams: List[SourceStream], total: int, rng: random.Random
) -> Dict[str, Any]:
    mixer = _Mixer(streams, total)
    bar = LiveProgressBar("PRETRAIN PACK", total=total, unit="tok")
    counts = {"train": 0, "val": 0}
    seen = 0
    with (data_dir / PRETRAIN_TRAIN).open("wb") as f_train, (data_dir / PRETRAIN_VAL).open("wb") as f_val:
        for name, docs in mixer.batches(rng):
            buffers: Dict[str, List[int]] = {"train": [], "val": []}
            for ids in tokenizer.encode_batch_raw(docs):
                seen += 1
                buffers["val" if seen % _VAL_EVERY == 0 else "train"] += [tokenizer.BOS_ID, *ids, tokenizer.EOS_ID]
            for part, handle in (("train", f_train), ("val", f_val)):
                np.asarray(buffers[part], dtype=np.uint16).tofile(handle)
                counts[part] += len(buffers[part])
            mixer.account(name, sum(map(len, buffers.values())))
            packed = sum(counts.values())
            bar.update(min(total, packed), info=f"{packed / 1e6:.1f}M tokens")
            if packed >= total:
                break
    bar.close(keep_final=True)
    packed = max(1, sum(counts.values()))
    shares = {name: round(n / packed, 3) for name, n in mixer.packed.items()}
    print(f"  [Pretrain] {packed:,} tokens, shares: {shares}", flush=True)
    return {"train_tokens": counts["train"], "val_tokens": counts["val"], "token_shares": shares}


def _usable(tokenizer: SingleDigitBPETokenizer, messages: Messages, max_seq_len: int) -> bool:
    """Short enough for one window, or for a window plus memory when split at a turn boundary."""
    if is_robotic(messages):
        return False
    if tokenizer.encode_conversation(messages, max_len=max_seq_len) is not None:
        return True
    return len(messages) >= 4 and any(
        len(tokenizer.encode_history(messages[:i])) <= max_seq_len
        and tokenizer.encode_conversation(messages[i:], max_len=max_seq_len) is not None
        for i in range(2, len(messages) - 1)
        if messages[i]["role"] == "user"
    )


def _collect_chat(
    data_dir: Path, tokenizer: SingleDigitBPETokenizer, streams: List[SourceStream], total: int,
    max_seq_len: int, rng: random.Random,
) -> Dict[str, Any]:
    weight_sum = sum(s.source.start for s in streams)
    records: List[Dict[str, Any]] = []
    counts: Dict[str, int] = {}
    bar = LiveProgressBar("CHAT", total=total, unit="conv")
    for stream in streams:
        name = stream.source.name
        quota = round(total * stream.source.start / weight_sum)
        kept = 0
        while kept < quota:
            batch = stream.take(_DOC_BATCH)
            if not batch:
                break
            good = [m for m in batch if _usable(tokenizer, m, max_seq_len)][: quota - kept]
            records += [{"messages": m, "source": name} for m in good]
            kept += len(good)
            bar.update(len(records), info=name)
        counts[name] = kept
        if kept < quota:
            print(f"\n  [note] {name} gave {kept:,} of {quota:,} conversations.", flush=True)
    bar.close(keep_final=True)
    rng.shuffle(records)
    n_val = min(4000, max(1, len(records) // 25))
    write_jsonl(data_dir / SFT_VAL, records[:n_val])
    write_jsonl(data_dir / SFT_TRAIN, records[n_val:])
    print(f"  [Chat] {len(records):,} conversations: {counts}", flush=True)
    return {"train": len(records) - n_val, "val": n_val, "per_source": counts}


def _collect_preferences(
    data_dir: Path, tokenizer: SingleDigitBPETokenizer, limit: int, max_seq_len: int
) -> int:
    pairs: List[Dict[str, Any]] = []
    for row in HubDataset("HuggingFaceH4/ultrafeedback_binarized", split="train_prefs").stream():
        chosen = chat_messages({"messages": row.get("chosen")})
        rejected = chat_messages({"messages": row.get("rejected")})
        if not chosen or not rejected or chosen[:-1] != rejected[:-1] or is_robotic(chosen):
            continue
        if any(tokenizer.encode_conversation(m, max_len=max_seq_len) is None for m in (chosen, rejected)):
            continue
        pairs.append({"chosen": chosen, "rejected": rejected})
        if len(pairs) >= limit:
            break
    write_jsonl(data_dir / DPO_PAIRS, pairs)
    return len(pairs)


def _collect_gsm8k(data_dir: Path) -> int:
    tasks = []
    for row in HubDataset("openai/gsm8k", "main").stream():
        trace, _, answer = clean_text(row["answer"]).rpartition("####")
        tasks.append({"question": clean_text(row["question"]), "trace": trace.strip(), "answer": answer.strip()})
    write_jsonl(data_dir / GSM8K_TASKS, tasks)
    return len(tasks)


def prepare_all_datasets(
    data_dir: Path,
    vocab_size: int = 3072,
    pretrain_tokens: int = 300_000_000,
    max_sft_convs: int = 120_000,
    max_dpo_pairs: int = 20_000,
    max_seq_len: int = 512,
    allow_missing: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """Download, filter and pack everything the three training stages need."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    # Open everything first: a missing source should be known before hours of packing
    print("[SOMA v5] Pretraining sources", flush=True)
    pretrain_streams = open_sources(PRETRAIN_SOURCES, allow_missing)
    chat_streams: List[SourceStream] = []
    if max_sft_convs > 0:
        print("[SOMA v5] Chat sources", flush=True)
        chat_streams = open_sources(CHAT_SOURCES, allow_missing)

    tokenizer = _train_tokenizer(data_dir / TOKENIZER, vocab_size, pretrain_streams, rng)
    manifest: Dict[str, Any] = {
        "vocab_size": tokenizer.vocab_size,
        "max_seq_len": max_seq_len,
        "seed": seed,
        "licenses": {s.source.name: s.source.license for s in (*pretrain_streams, *chat_streams)},
    }
    if pretrain_tokens > 0:
        manifest["pretrain"] = _pack_pretraining(data_dir, tokenizer, pretrain_streams, pretrain_tokens, rng)
    if chat_streams:
        manifest["chat"] = _collect_chat(data_dir, tokenizer, chat_streams, max_sft_convs, max_seq_len, rng)
    if max_dpo_pairs > 0:
        manifest["dpo_pairs"] = _collect_preferences(data_dir, tokenizer, max_dpo_pairs, max_seq_len)
    manifest["gsm8k_tasks"] = _collect_gsm8k(data_dir)
    (data_dir / MANIFEST).write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


# ---------------------------------------------------------------------- offline smoke data

_SMOKE_TEXTS = [
    "Tom has a red ball. He likes to play with it in the park.",
    "Water freezes at 0 degrees Celsius and boils at 100 degrees Celsius.",
    "Friends talk about their day, their feelings and their hobbies.",
    "Lily saw a small bird. The bird was sad because it was lost.",
]
_SMOKE_CHATS = [
    ["Hey, how are you doing today?", "Pretty well, thanks! I am enjoying a quiet morning. How about you?"],
    ["What is your name?", "I am SOMA, a small language model. Nice to meet you!"],
    ["I had a rough day at work.", "I am sorry to hear that. What happened?",
     "My boss was angry.", "That sounds stressful. Do you want to talk about it?"],
]


def prepare_smoke_dataset(
    data_dir: Path, vocab_size: int = 1024, max_seq_len: int = 256, seed: int = 42
) -> Dict[str, Any]:
    """Tiny offline dataset with the same files, for tests and CPU smoke runs."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    chats: List[Messages] = [
        [{"role": ("user", "assistant")[i % 2], "content": t} for i, t in enumerate(turns)] for turns in _SMOKE_CHATS
    ]
    for _ in range(60):
        task = generate_verifiable_task(rng, max_depth=3, categories=TRAIN_CATEGORIES)
        question = f"{task.context} {task.question}".strip()
        chats.append(
            [{"role": "user", "content": question}, {"role": "assistant", "content": task.reference_reply}]
        )
    docs = [f"{rng.choice(_SMOKE_TEXTS)} {synthetic_document(rng)}" for _ in range(300)]

    tokenizer = SingleDigitBPETokenizer(vocab_size)
    tokenizer.train_from_iterator(docs + [m["content"] for c in chats for m in c], vocab_size, min_frequency=1)
    tokenizer.save(data_dir / TOKENIZER)

    sizes = {}
    for name, part in ((PRETRAIN_VAL, docs[::10]), (PRETRAIN_TRAIN, [d for i, d in enumerate(docs) if i % 10])):
        ids = [t for d in part for t in (tokenizer.BOS_ID, *tokenizer.encode_raw(d), tokenizer.EOS_ID)]
        np.asarray(ids, dtype=np.uint16).tofile(data_dir / name)
        sizes[name] = len(ids)

    records = [{"messages": m, "source": "smoke"} for m in chats]
    write_jsonl(data_dir / SFT_VAL, records[::6])
    write_jsonl(data_dir / SFT_TRAIN, [r for i, r in enumerate(records) if i % 6])
    write_jsonl(
        data_dir / DPO_PAIRS,
        [{"chosen": c[:2], "rejected": [c[0], {"role": "assistant", "content": "Yes, it is."}]} for c in chats[:20]],
    )
    write_jsonl(data_dir / GSM8K_TASKS, [{"question": "Tom has 2 apples and buys 3. How many?", "trace": "2+3=5", "answer": "5"}])
    manifest = {"smoke": True, "vocab_size": tokenizer.vocab_size, "pretrain": sizes, "chat": len(records)}
    (data_dir / MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_tokenizer(*directories: Optional[Path]) -> SingleDigitBPETokenizer:
    """Load the tokenizer from the first directory that has one."""
    for directory in directories:
        if directory is not None and (Path(directory) / TOKENIZER).exists():
            return SingleDigitBPETokenizer.load(Path(directory) / TOKENIZER)
    searched = ", ".join(str(d) for d in directories if d is not None)
    raise FileNotFoundError(f"No {TOKENIZER} in: {searched}. Run `main.py prepare-data` first.")
