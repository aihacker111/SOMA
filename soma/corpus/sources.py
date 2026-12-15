"""Registry of training sources: where each one lives, how to read it, and how much of it to use.

Pretraining weights move linearly from `start` to `end` while the corpus is packed, so the stream goes from
child-level language towards broader text. Weights are shares of *tokens*, not of documents.
"""

from __future__ import annotations

import itertools
import random
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

from .tasks import TRAIN_CATEGORIES, generate_verifiable_task
from .tokenizer import SingleDigitBPETokenizer

Row = Mapping[str, Any]
Messages = List[Dict[str, str]]

_PROBE_ROWS = 64
_ROBOTIC_PATTERNS = (
    "how can i help you today",
    "how can i assist you today",
    "how may i assist you",
    "as an ai language model",
    "as an artificial intelligence",
    "i am an ai assistant",
    "i'm an ai assistant",
)


@dataclass(frozen=True)
class HubDataset:
    repo: str
    config: Optional[str] = None
    split: str = "train"
    data_files: Optional[str] = None
    skip_rows: int = 0

    def stream(self) -> Iterator[Row]:
        from datasets import load_dataset

        ds = load_dataset(self.repo, self.config, split=self.split, data_files=self.data_files, streaming=True)
        return iter(ds.skip(self.skip_rows) if self.skip_rows else ds)

    def __str__(self) -> str:
        return self.repo + (f" [{self.config or self.data_files}]" if self.config or self.data_files else "")


@dataclass(frozen=True)
class Source:
    name: str
    license: str
    extract: Callable[[Row], Any]        # row -> text (pretraining) or messages (chat); None skips the row
    candidates: Tuple[HubDataset, ...]   # tried in order
    start: float                         # share at the beginning; chat sources use only this one
    end: float = 0.0


def clean_text(text: Any) -> str:
    return re.sub(r"[ \t]+", " ", str(text or "").replace("\r\n", "\n")).strip()


# ---------------------------------------------------------------------- extractors: pretraining text

def plain_text(row: Row) -> Optional[str]:
    text = clean_text(row.get("text"))
    return text if len(text) >= 40 else None


def tiny_dialogues_text(row: Row) -> Optional[str]:
    """`**Mom**: "Look!"\\n\\n**Child**: ...` -> `Mom: Look!`, one turn per line."""
    text = clean_text(row.get("text")).replace("\\n", "\n")
    turns = []
    for speaker, line in re.findall(r"\*\*(.+?)\*\*:\s*(.+)", text):
        line = re.sub(r"\*(.+?)\*", r"(\1)", line).strip().strip('"“”').strip()
        if line:
            turns.append(f"{speaker}: {line}")
    return "\n".join(turns) if len(turns) >= 2 else None


def tiny_chat_text(row: Row) -> Optional[str]:
    turns = _tiny_chat_turns(row)
    return "\n".join(f"{'AB'[i % 2]}: {t}" for i, t in enumerate(turns)) if len(turns) >= 2 else None


def soda_text(row: Row) -> Optional[str]:
    lines = [clean_text(u) for u in row.get("dialogue") or []]
    speakers = row.get("speakers") or []
    if len(lines) < 2 or len(speakers) != len(lines):
        return None
    turns = "\n".join(f"{s}: {u}" for s, u in zip(speakers, lines))
    return f"{clean_text(row.get('narrative'))}\n{turns}".strip()


# ---------------------------------------------------------------------- extractors: chat messages

def _alternate(turns: Sequence[str]) -> Optional[Messages]:
    """User speaks first and the assistant has the last word."""
    turns = list(turns)[: len(turns) // 2 * 2]
    if len(turns) < 2 or not all(turns):
        return None
    return [{"role": ("user", "assistant")[i % 2], "content": t} for i, t in enumerate(turns)]


def _tiny_chat_turns(row: Row) -> List[str]:
    return [t.strip() for t in re.findall(r"<[AB]>\s*(.*?)\s*<end>", str(row.get("text") or ""), flags=re.DOTALL)]


def tiny_chat_messages(row: Row) -> Optional[Messages]:
    return _alternate(_tiny_chat_turns(row))


def soda_messages(row: Row) -> Optional[Messages]:
    """Keep dialogues in which exactly two people strictly alternate, so that roles stay consistent."""
    lines = [clean_text(u) for u in row.get("dialogue") or []]
    speakers = list(row.get("speakers") or [])
    two_alternate = (
        len(speakers) == len(lines)
        and len(set(speakers)) == 2
        and all(a != b for a, b in zip(speakers, speakers[1:]))
    )
    return _alternate(lines) if two_alternate else None


def chat_messages(row: Row) -> Optional[Messages]:
    messages = [
        {"role": str(m.get("role", "")).lower(), "content": clean_text(m.get("content"))}
        for m in row.get("messages") or []
    ]
    messages = [m for m in messages if m["content"]]
    if len(messages) < 2 or messages[-1]["role"] != "assistant":
        return None
    return messages


def math_messages(row: Row) -> Optional[Messages]:
    """Worked solutions become a thought followed by a short conclusion."""
    question, solution = clean_text(row.get("question")), clean_text(row.get("answer"))
    if not question or not solution or len(solution) > 700:
        return None
    if "####" in solution:  # GSM8K marks the final answer explicitly
        thought, answer = (part.strip() for part in solution.rsplit("####", 1))
        thought = re.sub(r"<<.*?>>", "", thought)
        reply = f"The answer is {answer}."
    else:
        thought, reply = solution, re.split(r"(?<=[.!?])\s+", solution)[-1]
    return [
        {"role": "user", "content": question},
        {"role": "assistant", "content": f"<THINK>{thought}</THINK>{reply}"},
    ]


def is_robotic(messages: Messages) -> bool:
    """Stock assistant phrases that a tiny model would otherwise repeat for every input."""
    replies = [m["content"] for m in messages if m["role"] == "assistant"]
    if any(p in r.lower() for r in replies for p in _ROBOTIC_PATTERNS):
        return True
    return len(replies) == 1 and replies[0].lower().strip("!.? ") in {"hello", "hi", "hey", "sure", "ok"}


# ---------------------------------------------------------------------- registry

PRETRAIN_SOURCES: Tuple[Source, ...] = (
    Source("tinystories", "CDLA-Sharing-1.0", plain_text,
           (HubDataset("noanabeshima/TinyStoriesV2"), HubDataset("roneneldan/TinyStories")), 0.50, 0.20),
    Source("tinydialogues", "MIT", tiny_dialogues_text,
           (HubDataset("styfeng/TinyDialogues", data_files="tinydialogue_train_ordered.txt"),), 0.15, 0.15),
    Source("tinychat", "Apache-2.0", tiny_chat_text, (HubDataset("raincandy-u/TinyChat"),), 0.12, 0.04),
    Source("soda", "CC-BY-4.0", soda_text, (HubDataset("allenai/soda"),), 0.08, 0.20),
    Source("cosmopedia", "ODC-BY", plain_text, (HubDataset("HuggingFaceTB/smollm-corpus", "cosmopedia-v2"),),
           0.05, 0.21),
    Source("fineweb-edu", "ODC-BY", plain_text,
           (HubDataset("HuggingFaceTB/smollm-corpus", "fineweb-edu-dedup"),
            HubDataset("HuggingFaceFW/fineweb-edu", "sample-10BT")), 0.05, 0.15),
)
SYNTHETIC_SHARE = 0.05  # generated tasks, mixed in at a constant rate on top of the table above

CHAT_SOURCES: Tuple[Source, ...] = (
    Source("soda", "CC-BY-4.0", soda_messages, (HubDataset("allenai/soda", skip_rows=400_000),), 0.36),
    Source("tinychat", "Apache-2.0", tiny_chat_messages, (HubDataset("raincandy-u/TinyChat"),), 0.22),
    Source("no_robots", "CC-BY-NC-4.0", chat_messages, (HubDataset("HuggingFaceH4/no_robots"),), 0.08),
    Source("oasst2", "Apache-2.0", chat_messages, (HubDataset("Trelis/oasst2_top1_chat_format_en"),), 0.04),
    Source("gsm8k", "MIT", math_messages, (HubDataset("openai/gsm8k", "main"),), 0.07),
    Source("orca-math", "MIT", math_messages, (HubDataset("microsoft/orca-math-word-problems-200k"),), 0.23),
)


class SourceStream:
    """An opened source: yields extracted items, skipping rows the extractor rejects."""

    def __init__(self, source: Source, dataset: HubDataset, rows: Iterator[Row]) -> None:
        self.source = source
        self.dataset = dataset
        self._rows = rows
        self._returned: List[Any] = []

    def put_back(self, items: List[Any]) -> None:
        """Return items that were only looked at, so that a later `take` serves them first."""
        self._returned = [*items, *self._returned]

    def take(self, n: int) -> List[Any]:
        """Up to `n` items; an empty list means the source is exhausted."""
        items, self._returned = self._returned[:n], self._returned[n:]
        if len(items) == n:
            return items
        for row in self._rows:
            item = self.source.extract(row)
            if item:
                items.append(item)
                if len(items) == n:
                    break
        return items


def open_source(source: Source) -> Tuple[Optional[SourceStream], List[str]]:
    """Open the first candidate that really delivers usable rows. Returns `(stream, errors)`."""
    errors: List[str] = []
    for dataset in source.candidates:
        try:
            rows = dataset.stream()
            probe = list(itertools.islice(rows, _PROBE_ROWS))
            if not any(source.extract(r) for r in probe):
                found = sorted(probe[0]) if probe else "no rows"
                raise ValueError(f"none of the first {len(probe)} rows could be used (columns: {found})")
            return SourceStream(source, dataset, itertools.chain(probe, rows)), errors
        except Exception as exc:  # network, missing repo, schema change: reported by the caller
            errors.append(f"{dataset}: {type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}")
    return None, errors


def open_sources(sources: Sequence[Source], allow_missing: bool) -> List[SourceStream]:
    """Open every source and print what was found. A missing source is an error unless allowed."""
    streams: List[SourceStream] = []
    failures: List[str] = []
    for source in sources:
        stream, errors = open_source(source)
        if stream is None:
            failures.append(source.name)
            print(f"  [FAILED] {source.name:14s} {'; '.join(errors)}", flush=True)
        else:
            streams.append(stream)
            print(f"  [ok]     {source.name:14s} {stream.dataset} ({source.license})", flush=True)
    if failures and not allow_missing:
        raise RuntimeError(
            f"Sources not available: {', '.join(failures)}. The mix would silently change, so nothing was written. "
            "Fix the cause above, or pass --allow-missing-sources to renormalize the remaining shares."
        )
    if not streams:
        raise RuntimeError("No data source could be opened.")
    return streams


def synthetic_document(rng: random.Random) -> str:
    """A generated task written out as plain text for pretraining."""
    task = generate_verifiable_task(rng, categories=TRAIN_CATEGORIES)
    lines = [task.context, f"Question: {task.question}", task.reference_trace, f"Answer: {task.answer}"]
    return "\n".join(line for line in lines if line)


def synthetic_conversation(rng: random.Random, tokenizer: SingleDigitBPETokenizer, max_len: int):
    """A generated task encoded as a chat sample, or None if it does not fit."""
    task = generate_verifiable_task(rng, categories=TRAIN_CATEGORIES)
    messages = [*task.messages, {"role": "assistant", "content": task.reference_reply}]
    return tokenizer.encode_conversation(messages, max_len=max_len, context=task.context)
