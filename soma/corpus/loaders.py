"""Batch loaders. Training batches may carry a `context`: earlier text the model can reach only through memory."""

from __future__ import annotations

import json
import math
import random
import re
import zlib
from pathlib import Path
from typing import Any, Dict, Generic, List, NamedTuple, Optional, Sequence, Tuple, TypeVar

import numpy as np
import torch
import torch.nn.functional as F

from .sources import synthetic_chat_sample, synthetic_conversation
from .tasks import (
    TRAIN_CATEGORIES,
    VerifiableTask,
    generate_casual_think_dialogue,
    generate_casual_warmup,
    generate_in_window_memory_switch,
    generate_recall_dialogue,
    generate_verifiable_task,
)
from .tokenizer import IGNORE_INDEX, _ROLES, SingleDigitBPETokenizer

T = TypeVar("T")
Encoded = Tuple[List[int], List[int]]  # (inputs, targets)
_SODA_THINK_MARKER = "<THINK>Plan: understand the social context."
_TOOL_CALL_MARKERS = ("<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>", '"arguments":')
_CASUAL_THINK_SOURCES = frozenset({
    "smoltalk2-everyday-think",
    "smoltalk2-system-think",
    "dolphin-r1-flash",
})
_THINK_BLOCK_RE = re.compile(r"<THINK>(.*?)</THINK>", flags=re.DOTALL)


class Batch(NamedTuple):
    inputs: torch.Tensor
    targets: torch.Tensor
    context: Optional[torch.Tensor] = None
    domains: Optional[Tuple[str, ...]] = None
    token_niches: Optional[torch.Tensor] = None


_SOURCE_TO_DOMAIN: Dict[str, str] = {
    "smoltalk2-think": "dialogue",
    "smoltalk2-everyday-think": "dialogue",
    "smoltalk2-system-think": "dialogue",
    "dolphin-r1-flash": "dialogue",
    "smol-smoltalk": "dialogue",
    "synthetic-persona-chat": "dialogue",
    "soda-social": "dialogue",
    "soda": "dialogue",
    "tinychat": "dialogue",
    "no_robots": "dialogue",
    "oasst2": "dialogue",
    "convomem": "memory",
    "convomem-change": "memory",
    "convomem-abstain": "memory",
    "scienceqa-qa": "qa_logic",
    "ecqa": "qa_logic",
    "strategyqa": "qa_logic",
    "slimorca": "qa_logic",
    "gsm8k": "math",
    "metamath-gsm": "math",
    "openmath2-gsm": "math",
    "orca-math": "math",
    "svamp": "math",
}


NICHE_SPECS: Tuple[Tuple[int, str, str], ...] = (
    (0, "dialogue", "stem_mother"),
    (1, "math", "math_c1"),
    (2, "qa_logic", "logic_c2"),
    (3, "memory", "memory_c3"),
)
DOMAIN_TO_NICHE: Dict[str, int] = {
    "dialogue": 0,
    "casual_chat": 0,
    "math": 1,
    "elementary": 1,
    "arithmetic": 1,
    "word_math": 1,
    "var_track": 1,
    "gsm8k": 1,
    "openmath2_gsm": 1,
    "svamp": 1,
    "qa_logic": 2,
    "logic": 2,
    "strategyqa": 2,
    "memory": 3,
    "recall": 3,
    "grounded_ctx": 3,
}


def map_source_to_domain(source: str) -> str:
    return _SOURCE_TO_DOMAIN.get(source, source or "general")


def domain_to_niche(domain: str) -> int:
    return DOMAIN_TO_NICHE.get(domain, -1)


class HomeostaticDomainBalancer:
    """Self-balancing domain sampler (Stratified temperature prior + Homeostatic Loss-EMA DoReMi-style update)."""

    def __init__(
        self,
        counts: Dict[str, int],
        alpha: float = 0.30,
        eta: float = 1.2,
        ema_decay: float = 0.90,
    ) -> None:
        valid = {k: max(1, int(v)) for k, v in counts.items() if v > 0}
        if not valid:
            raise ValueError("HomeostaticDomainBalancer requires at least one non-empty domain.")
        self.domains = sorted(valid)
        self.eta = float(eta)
        self.ema_decay = float(ema_decay)

        raw = {d: float(valid[d]) ** alpha for d in self.domains}
        total = sum(raw.values())
        self.base_probs: Dict[str, float] = {d: raw[d] / total for d in self.domains}
        self.probs: Dict[str, float] = dict(self.base_probs)
        self.loss_ema: Dict[str, float] = {}

    def sample_domain(self, rng: random.Random) -> str:
        if len(self.domains) == 1:
            return self.domains[0]
        r = rng.random()
        acc = 0.0
        for d in self.domains:
            acc += self.probs[d]
            if r <= acc:
                return d
        return self.domains[-1]

    def observe_loss(self, domain: str, loss: float) -> None:
        if domain not in self.base_probs or not math.isfinite(loss):
            return
        prev = self.loss_ema.get(domain)
        self.loss_ema[domain] = loss if prev is None else (self.ema_decay * prev + (1.0 - self.ema_decay) * loss)
        self._recompute()

    def observe_batch(self, domains: Optional[Sequence[str]], per_sample_losses: Sequence[float]) -> None:
        if not domains:
            return
        grouped: Dict[str, List[float]] = {}
        for dom, val in zip(domains, per_sample_losses):
            if dom in self.base_probs and math.isfinite(val):
                grouped.setdefault(dom, []).append(float(val))
        if not grouped:
            return
        for dom, vals in grouped.items():
            avg = sum(vals) / len(vals)
            prev = self.loss_ema.get(dom)
            self.loss_ema[dom] = avg if prev is None else (self.ema_decay * prev + (1.0 - self.ema_decay) * avg)
        self._recompute()

    def _recompute(self) -> None:
        if len(self.domains) <= 1 or len(self.loss_ema) < 2:
            return
        mean_loss = max(sum(self.loss_ema.values()) / len(self.loss_ema), 1e-4)
        floor = min(0.08, 0.40 / len(self.domains))
        weights: Dict[str, float] = {}
        for d in self.domains:
            if d in self.loss_ema:
                rel = max(-1.0, min(1.0, (self.loss_ema[d] - mean_loss) / mean_loss))
            else:
                rel = 0.25
            w = self.base_probs[d] * math.exp(self.eta * rel)
            cap = min(0.65, 2.5 * self.base_probs[d])
            weights[d] = max(floor, min(cap, w))
        total = sum(weights.values())
        self.probs = {d: weights[d] / total for d in self.domains}


class HomeostaticRLCurriculum:
    """Active Zone-of-Proximal-Development (ZPD) curriculum for verifiable RL tasks."""

    def __init__(self, base_probs: Dict[str, float], ema_decay: float = 0.90) -> None:
        total = max(sum(base_probs.values()), 1e-9)
        self.domains = sorted(base_probs)
        self.base_probs = {d: base_probs[d] / total for d in self.domains}
        self.pass_ema: Dict[str, float] = {d: 0.50 for d in self.domains}
        self._observed: set[str] = set()
        self.probs: Dict[str, float] = dict(self.base_probs)
        self.ema_decay = float(ema_decay)

    def sample_domain(self, rng: random.Random) -> str:
        if len(self.domains) == 1:
            return self.domains[0]
        r = rng.random()
        acc = 0.0
        for d in self.domains:
            acc += self.probs[d]
            if r <= acc:
                return d
        return self.domains[-1]

    def observe(self, domain: str, pass_rate: float) -> None:
        if domain not in self.base_probs or not math.isfinite(pass_rate):
            return
        rate = max(0.0, min(1.0, float(pass_rate)))
        if domain not in self._observed:
            self._observed.add(domain)
            self.pass_ema[domain] = rate
        else:
            self.pass_ema[domain] = self.ema_decay * self.pass_ema[domain] + (1.0 - self.ema_decay) * rate
        floor = min(0.03, 0.35 / max(len(self.domains), 1))
        weights: Dict[str, float] = {}
        for d in self.domains:
            if d in self._observed:
                r = self.pass_ema[d]
                zpd = 3.0 * r * (1.0 - r) + 0.85 * (1.0 - r) + 0.15
            else:
                zpd = 1.0
            weights[d] = max(floor, self.base_probs[d] * zpd)
        total = sum(weights.values())
        self.probs = {d: weights[d] / total for d in self.domains}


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
    """Windows over a packed uint16 token file."""

    _CURRICULUM_BLOCKS = 50

    def __init__(self, bin_path: Path, seq_len: int, device: torch.device, preload_gpu: bool = False) -> None:
        self._tokens = np.memmap(bin_path, dtype=np.uint16, mode="r")
        self.num_tokens = int(self._tokens.shape[0])
        self.device = device
        self.seq_len = min(seq_len, max(8, (self.num_tokens - 1) // 4))
        self._gpu: Optional[torch.Tensor] = None
        if preload_gpu and device.type == "cuda":
            self._gpu = torch.from_numpy(np.asarray(self._tokens).astype(np.int16)).to(device)
        self._starts = np.zeros(0, dtype=np.int64)
        self._epoch = 0

    @property
    def windows_per_epoch(self) -> int:
        return max(1, (self.num_tokens - 1) // self.seq_len - 1)

    def _new_epoch(self, rng: random.Random) -> None:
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
        t = torch.from_numpy(rows)
        if self.device.type == "cuda":
            return t.pin_memory().to(self.device, non_blocking=True)
        return t.to(self.device)

    def _batch(self, starts: np.ndarray, with_context: bool) -> Batch:
        window = self._slice(starts, self.seq_len + 1)
        context = self._slice(starts - self.seq_len, self.seq_len) if with_context else None
        return Batch(window[:, :-1], window[:, 1:], context)

    def next_batch(self, batch_size: int, rng: random.Random, with_context: bool = False) -> Batch:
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
        high = self.num_tokens - self.seq_len - 1
        starts = np.asarray([rng.randrange(self.seq_len, high) for _ in range(batch_size)], dtype=np.int64)
        return self._batch(starts, with_context)


def _clean_soda_messages(messages: Sequence[Dict[str, str]], source: str) -> List[Dict[str, str]]:
    is_soda = source in ("soda-social", "soda")
    if not is_soda and not any(_SODA_THINK_MARKER in str(m.get("content", "")) for m in messages):
        return list(messages)
    cleaned: List[Dict[str, str]] = []
    for m in messages:
        content = str(m.get("content", ""))
        if m.get("role") == "assistant" and _SODA_THINK_MARKER in content:
            content = SingleDigitBPETokenizer.strip_think_tags(content) or content
        cleaned.append({"role": str(m.get("role", "")), "content": content})
    return cleaned


def _trim_casual_think(
    messages: Sequence[Dict[str, str]],
    source: str,
    max_think_chars: int = 240,
    keep_pct: int = 25,
) -> List[Dict[str, str]]:
    """Strip verbose 32B <THINK> monologues on casual chat sources while preserving their natural replies."""
    if source not in _CASUAL_THINK_SOURCES:
        return list(messages)
    out: List[Dict[str, str]] = []
    for m in messages:
        role = str(m.get("role", ""))
        content = str(m.get("content", ""))
        if role == "assistant" and "<THINK>" in content:
            match = _THINK_BLOCK_RE.search(content)
            reply = SingleDigitBPETokenizer.strip_think_tags(content)
            if match and reply:
                thought = match.group(1).strip()
                keep_short = (
                    len(thought) <= max_think_chars
                    and (zlib.crc32(content.encode("utf-8")) % 100) < keep_pct
                )
                if not keep_short:
                    content = reply
        out.append({"role": role, "content": content})
    return out


def encode_conversation_with_niches(
    tokenizer: SingleDigitBPETokenizer,
    messages: Sequence[Dict[str, str]],
    turn_niches: Sequence[int],
    max_len: int = 512,
    context: str = "",
) -> Optional[Tuple[List[int], List[int], List[int]]]:
    if len(messages) != len(turn_niches):
        raise ValueError(f"messages ({len(messages)}) and turn_niches ({len(turn_niches)}) must match in length.")
    roles = [_ROLES.get(str(m.get("role", "")).strip().lower()) for m in messages]
    if "assistant" not in roles:
        return None
    last_reply = len(roles) - 1 - roles[::-1].index("assistant")

    ids = tokenizer._prefix(context)
    prefix_niche = 3 if context else (int(turn_niches[0]) if turn_niches else -1)
    learn = [False] * len(ids)
    niches = [prefix_niche] * len(ids)
    for i, (msg, n_id) in enumerate(zip(messages, turn_niches)):
        role, content = tokenizer._turn(msg, keep_think=i == last_reply)
        if not content:
            continue
        ids += [tokenizer._tag(role), *content, tokenizer.END_ID]
        learn += [False] + [role == "assistant"] * (len(content) + 1)
        niches += [int(n_id)] * (len(content) + 2)
    ids.append(tokenizer.EOS_ID)
    learn.append(True)
    niches.append(int(turn_niches[-1]) if turn_niches else -1)
    if len(ids) > max_len + 1:
        return None
    return ids[:-1], [t if keep else IGNORE_INDEX for t, keep in zip(ids[1:], learn[1:])], niches[:-1]


class ChatLoader:
    """Clean, length-bucketed chat/memory/reasoning loader (zero SODA persona drift, concise <THINK>, clean stitching)."""

    _BUCKETS = (64, 128, 192, 256, 384, 512, 768)
    _LEN_BUCKETS = (192, 384, 640, 1024)

    def __init__(
        self,
        records: Sequence[Dict[str, Any]],
        tokenizer: SingleDigitBPETokenizer,
        max_seq_len: int,
        task_mix: float = 0.12,
        recall_mix: float = 0.25,
        stitch_mix: float = 0.06,
        use_length_buckets: bool = True,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.task_mix = task_mix
        self.recall_mix = recall_mix
        self.stitch_mix = stitch_mix
        self.use_length_buckets = bool(use_length_buckets)

        all_encoded: List[Encoded] = []
        by_domain: Dict[str, List[Encoded]] = {}
        msgs_by_domain: Dict[str, List[List[Dict[str, str]]]] = {}
        multi_convs: List[Tuple[List[Dict[str, str]], bool]] = []
        soda_encoded: List[Encoded] = []
        soda_msgs: List[List[Dict[str, str]]] = []
        clean_dialogue_count = 0

        for r in records:
            src = str(r.get("source") or "general")
            raw_msgs = r["messages"]
            if any(any(tok in str(m.get("content", "")) for tok in _TOOL_CALL_MARKERS) for m in raw_msgs):
                continue
            msgs = _trim_casual_think(_clean_soda_messages(raw_msgs, src), src)
            dom = map_source_to_domain(src)
            is_soda = src in ("soda-social", "soda")
            is_mem_qa = src.startswith("convomem")
            enc = tokenizer.encode_conversation(msgs, max_len=max_seq_len)

            if is_soda:
                if enc is not None:
                    soda_encoded.append(enc)
                    soda_msgs.append(msgs)
                continue

            if enc is None:
                # Keep long multi-turn / ConvoMem dialogues if they fit cleanly as a cross-window memory split
                if len(msgs) >= 4 and msgs[-2]["role"] == "user":
                    if (
                        len(tokenizer.encode_history(msgs[:-2])) <= max_seq_len
                        and tokenizer.encode_conversation(msgs[-2:], max_len=max_seq_len) is not None
                    ):
                        multi_convs.append((msgs, is_mem_qa))
                continue

            all_encoded.append(enc)
            by_domain.setdefault(dom, []).append(enc)
            msgs_by_domain.setdefault(dom, []).append(msgs)
            if dom == "dialogue":
                clean_dialogue_count += 1
            if len(msgs) >= 4:
                multi_convs.append((msgs, is_mem_qa))

        # Drop SODA completely whenever clean dialogue exists (eliminates fictional names like "Lani"!)
        if soda_encoded and clean_dialogue_count == 0:
            for enc, msgs in zip(soda_encoded, soda_msgs):
                all_encoded.append(enc)
                by_domain.setdefault("dialogue", []).append(enc)
                if len(msgs) >= 4:
                    multi_convs.append((msgs, False))

        if not all_encoded:
            raise ValueError("No conversation fits the context window.")
        self.single = EpochSampler(all_encoded)
        self.multi = EpochSampler(multi_convs)
        self._domain_samplers: Dict[str, EpochSampler[Encoded]] = {
            d: EpochSampler(items) for d, items in by_domain.items()
        }
        self._domain_msgs: Dict[str, EpochSampler[List[Dict[str, str]]]] = {
            d: EpochSampler(items) for d, items in msgs_by_domain.items() if items
        }
        self.balancer = HomeostaticDomainBalancer({d: len(s) for d, s in self._domain_samplers.items()}, alpha=0.62)

        self._win_buffers: Dict[int, List[Tuple[str, Encoded]]] = {b: [] for b in self._LEN_BUCKETS}
        self._mem_buffers: Dict[int, List[Tuple[str, List[int], Encoded]]] = {b: [] for b in self._LEN_BUCKETS}

    def __len__(self) -> int:
        return len(self.single)

    @property
    def domain_weights(self) -> Dict[str, float]:
        return {d: round(p, 3) for d, p in self.balancer.probs.items()}

    def _len_bucket(self, seq_len: int) -> int:
        for b in self._LEN_BUCKETS:
            if seq_len <= b:
                return b
        return self._LEN_BUCKETS[-1]

    def _draw_domain_turn(self, domain: str, rng: random.Random) -> Optional[List[Dict[str, str]]]:
        if domain in self._domain_msgs and rng.random() < 0.75:
            for _ in range(4):
                msgs = self._domain_msgs[domain].draw(rng)
                if len(msgs) <= 4 and sum(len(m.get("content", "")) for m in msgs) <= 1300:
                    return list(msgs)
        if domain == "dialogue":
            return generate_casual_think_dialogue(rng)
        if domain == "math":
            cats = ("elementary",) if rng.random() < 0.35 else ("arithmetic", "word_math", "var_track")
            task = generate_verifiable_task(rng, categories=cats, max_depth=3)
            return [*task.messages, {"role": "assistant", "content": task.reference_reply}]
        if domain == "qa_logic":
            task = generate_verifiable_task(rng, category="logic", max_depth=3)
            return [*task.messages, {"role": "assistant", "content": task.reference_reply}]
        return None

    def _real_casual_prefix(self, rng: random.Random) -> List[Dict[str, str]]:
        """Draw 1-2 natural opening exchanges mostly from real dialogues (avoiding 11-template overfitting)."""
        if "dialogue" in self._domain_msgs and rng.random() < 0.95:
            for _ in range(4):
                msgs = self._domain_msgs["dialogue"].draw(rng)
                if len(msgs) >= 2 and len(msgs[0]["content"]) <= 220 and len(msgs[1]["content"]) <= 280:
                    take = 4 if (len(msgs) >= 4 and len(msgs[2]["content"]) <= 220 and rng.random() < 0.45) else 2
                    return list(msgs[:take])
        return generate_casual_warmup(rng, max_turns=2)

    def _stitched_sample(self, rng: random.Random) -> Optional[Tuple[str, Encoded]]:
        """Balanced multi-turn stitching (45% casual->casual so greetings never trigger <THINK> shortcuts)."""
        u = rng.random()
        if u < 0.22:
            # Multi-fact + Contrastive sequential memory switch + abstention + number-bleed inoculation
            msgs, _ = generate_in_window_memory_switch(rng)
            dom = "memory"
        elif u < 0.67:
            # Casual -> Casual continuation (prevents greeting -> hallucinated math/recall!)
            prefix = self._real_casual_prefix(rng)
            tail = self._draw_domain_turn("dialogue", rng)
            if not tail:
                return None
            msgs = [*prefix, *tail]
            dom = "dialogue"
        elif u < 0.85:
            # Casual -> Math or Logic
            prefix = self._real_casual_prefix(rng)
            target_dom = "math" if rng.random() < 0.60 else "qa_logic"
            tail = self._draw_domain_turn(target_dom, rng)
            if not tail:
                return None
            msgs = [*prefix, *tail]
            dom = target_dom
        else:
            # Math/QA -> Casual return
            first_dom = "math" if rng.random() < 0.60 else "qa_logic"
            first = self._draw_domain_turn(first_dom, rng)
            if not first:
                return None
            tail = self._draw_domain_turn("dialogue", rng)
            if not tail:
                return None
            msgs = [*first, *tail]
            dom = "dialogue"

        enc = self.tokenizer.encode_conversation(msgs, max_len=self.max_seq_len)
        return None if enc is None else (dom, enc)

    def _window_sample(self, rng: random.Random, domain: Optional[str] = None) -> Tuple[str, Encoded]:
        if domain is not None:
            if domain in self._domain_samplers:
                return domain, self._domain_samplers[domain].draw(rng)
            for _ in range(12):
                sample = synthetic_chat_sample(rng, self.tokenizer, self.max_seq_len, domain=domain)
                if sample is not None:
                    return sample[0], sample[1]
            return domain, self.single.draw(rng)
        if self.stitch_mix > 0.0 and rng.random() < self.stitch_mix:
            stitched = self._stitched_sample(rng)
            if stitched is not None:
                return stitched
        if self.task_mix > 0.0 and rng.random() < self.task_mix:
            sample = synthetic_chat_sample(rng, self.tokenizer, self.max_seq_len)
            if sample is not None:
                return sample[0], sample[1]
        dom = self.balancer.sample_domain(rng)
        return dom, self._domain_samplers[dom].draw(rng)

    def _split_conversation(self, rng: random.Random) -> Optional[Tuple[List[int], Encoded]]:
        """Cut a multi-turn conversation before a user turn (cutting right before the QA turn for ConvoMem!)."""
        messages, is_mem_qa = self.multi.draw(rng)
        cuts = [i for i in range(2, len(messages) - 1) if messages[i]["role"] == "user"]
        if not cuts:
            return None
        if is_mem_qa and (len(messages) - 2) in cuts and rng.random() < 0.80:
            ordered_cuts = [len(messages) - 2] + [c for c in cuts if c != len(messages) - 2]
        else:
            rng.shuffle(cuts)
            ordered_cuts = cuts
        for cut in ordered_cuts:
            past = self.tokenizer.encode_history(messages[:cut])
            window = self.tokenizer.encode_conversation(messages[cut:], max_len=self.max_seq_len)
            if window is not None and len(past) <= self.max_seq_len:
                return past, window
        return None

    def _recall_sample(self, rng: random.Random) -> Tuple[List[int], Encoded]:
        while True:
            dialogue = generate_recall_dialogue(
                rng, n_facts=rng.randint(2, 4), n_filler=rng.randint(0, 3), abstain_prob=0.15
            )
            past = self.tokenizer.encode_history(dialogue.past)
            window = self.tokenizer.encode_conversation(
                [dialogue.question, {"role": "assistant", "content": dialogue.reply}], max_len=self.max_seq_len
            )
            if window is not None and len(past) <= self.max_seq_len:
                return past, window

    def _memory_sample(self, rng: random.Random) -> Tuple[str, List[int], Encoded]:
        if len(self.multi) and rng.random() >= self.recall_mix:
            sample = self._split_conversation(rng)
            if sample is not None:
                return "memory", sample[0], sample[1]
        past, win = self._recall_sample(rng)
        return "memory", past, win

    def _pop_bucketed_window(self, batch_size: int, rng: random.Random) -> List[Tuple[str, Encoded]]:
        while not any(len(buf) >= batch_size for buf in self._win_buffers.values()):
            dom, enc = self._window_sample(rng)
            self._win_buffers[self._len_bucket(len(enc[0]))].append((dom, enc))
        ready = [(b, len(buf)) for b, buf in self._win_buffers.items() if len(buf) >= batch_size]
        r = rng.randrange(sum(cnt for _, cnt in ready))
        chosen_b = ready[-1][0]
        acc = 0
        for b, cnt in ready:
            acc += cnt
            if r < acc:
                chosen_b = b
                break
        picked = self._win_buffers[chosen_b][:batch_size]
        del self._win_buffers[chosen_b][:batch_size]
        return picked

    def _pop_bucketed_memory(self, batch_size: int, rng: random.Random) -> List[Tuple[str, List[int], Encoded]]:
        while not any(len(buf) >= batch_size for buf in self._mem_buffers.values()):
            dom, past, win = self._memory_sample(rng)
            self._mem_buffers[self._len_bucket(max(len(past), len(win[0])))].append((dom, past, win))
        ready = [(b, len(buf)) for b, buf in self._mem_buffers.items() if len(buf) >= batch_size]
        r = rng.randrange(sum(cnt for _, cnt in ready))
        chosen_b = ready[-1][0]
        acc = 0
        for b, cnt in ready:
            acc += cnt
            if r < acc:
                chosen_b = b
                break
        picked = self._mem_buffers[chosen_b][:batch_size]
        del self._mem_buffers[chosen_b][:batch_size]
        return picked

    def _pad_width(self, longest: int) -> int:
        return next((b for b in self._BUCKETS if longest <= b <= self.max_seq_len), self.max_seq_len)

    def next_batch(
        self,
        batch_size: int,
        device: torch.device,
        rng: random.Random,
        with_context: bool = False,
        domain: Optional[str] = None,
    ) -> Batch:
        context = None
        use_memory = with_context or domain in ("memory", "recall")
        if use_memory:
            if self.use_length_buckets and domain is None and batch_size > 1:
                picked_m = self._pop_bucketed_memory(batch_size, rng)
                domains, pasts, samples = zip(*picked_m)
            else:
                domains, pasts, samples = zip(*(self._memory_sample(rng) for _ in range(batch_size)))
            width = self._pad_width(max(map(len, pasts)))
            context = pad_rows(pasts, self.tokenizer.PAD_ID, device, width)
        else:
            if self.use_length_buckets and domain is None and batch_size > 1:
                picked_w = self._pop_bucketed_window(batch_size, rng)
                domains, samples = zip(*picked_w)
            else:
                domains, samples = zip(*(self._window_sample(rng, domain=domain) for _ in range(batch_size)))
        width = self._pad_width(max(len(x) for x, _ in samples))
        return Batch(
            pad_rows([x for x, _ in samples], self.tokenizer.PAD_ID, device, width),
            pad_rows([y for _, y in samples], IGNORE_INDEX, device, width),
            context,
            tuple(domains),
            None,
        )

    @torch.no_grad()
    def observe_batch_output(
        self,
        batch: Batch,
        logits: Optional[torch.Tensor] = None,
        per_token_ce: Optional[torch.Tensor] = None,
    ) -> None:
        if not batch.domains or len(self._domain_samplers) < 2:
            return
        targets = batch.targets
        if per_token_ce is not None:
            per_tok = per_token_ce.detach().float()
        elif logits is not None:
            per_tok = F.cross_entropy(
                logits.detach().float().transpose(1, 2), targets, ignore_index=IGNORE_INDEX, reduction="none"
            )
        else:
            return
        valid = (targets != IGNORE_INDEX).float()
        sample_losses = ((per_tok * valid).sum(dim=-1) / valid.sum(dim=-1).clamp(min=1.0)).tolist()
        self.balancer.observe_batch(batch.domains, sample_losses)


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
    """Self-balancing verifiable RL task pool: domain-stratified external tasks + programmatic tasks with ZPD curriculum."""

    def __init__(self, path: Path, gsm8k_share: float = 0.55, size_alpha: float = 0.30) -> None:
        records = read_jsonl(path) if Path(path).exists() else []
        self.gsm8k: List[VerifiableTask] = []
        ext_buckets: Dict[str, List[VerifiableTask]] = {}
        for r in records:
            task = VerifiableTask(
                r.get("category", "gsm8k"),
                r["question"],
                r["answer"],
                context=r.get("context", ""),
                steps_depth=3,
                reference_trace=r.get("trace", ""),
            )
            self.gsm8k.append(task)
            bucket = f"ext:{r.get('source') or task.category}"
            ext_buckets.setdefault(bucket, []).append(task)

        self._ext_samplers: Dict[str, EpochSampler[VerifiableTask]] = {
            k: EpochSampler(v) for k, v in ext_buckets.items()
        }
        self.gsm8k_share = gsm8k_share

        base_probs: Dict[str, float] = {}
        ext_mass = gsm8k_share if self._ext_samplers else 0.0
        if self._ext_samplers:
            raw_ext = {k: len(s) ** size_alpha for k, s in self._ext_samplers.items()}
            ext_sum = sum(raw_ext.values())
            for k, w in raw_ext.items():
                base_probs[k] = ext_mass * (w / ext_sum)
        syn_mass = 1.0 - ext_mass
        for cat in TRAIN_CATEGORIES:
            base_probs[f"syn:{cat}"] = syn_mass / len(TRAIN_CATEGORIES)

        self.curriculum = HomeostaticRLCurriculum(base_probs)
        self.last_domain: str = ""

    def __len__(self) -> int:
        return len(self.gsm8k)

    @property
    def domain_weights(self) -> Dict[str, float]:
        return {d: round(p, 3) for d, p in self.curriculum.probs.items()}

    def sample_with_domain(self, rng: random.Random) -> Tuple[str, VerifiableTask]:
        dom = self.curriculum.sample_domain(rng)
        self.last_domain = dom
        if dom.startswith("ext:"):
            return dom, self._ext_samplers[dom].draw(rng)
        cat = dom.split(":", 1)[1]
        return dom, generate_verifiable_task(rng, category=cat)

    def sample(self, rng: random.Random) -> VerifiableTask:
        _, task = self.sample_with_domain(rng)
        return task

    def observe(self, domain: str, pass_rate: float) -> None:
        self.curriculum.observe(domain, pass_rate)