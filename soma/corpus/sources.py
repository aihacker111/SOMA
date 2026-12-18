"""Registry of SOMA v6 Reasoning-First training sources: pretraining, conversational/QA/math reasoning & preferences.

Every dataset registered here is public, Parquet/JSONL-native (no deprecated HF dataset scripts), open-licensed,
and normalized into one consistent planning/reasoning format suited for <= 5M models (`max_seq_len = 1024`).

Pretraining weights move linearly from `start` to `end` while the corpus is packed. Weights are shares of *tokens*.
"""

from __future__ import annotations

import itertools
import random
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

from .tasks import (
    TRAIN_CATEGORIES,
    format_natural_math_reply,
    format_natural_qa_reply,
    format_natural_yesno_reply,
    generate_casual_think_dialogue,
    generate_verifiable_task,
)
from .tokenizer import SingleDigitBPETokenizer

Row = Mapping[str, Any]
Messages = List[Dict[str, str]]

_PROBE_ROWS = 256
_ROBOTIC_PATTERNS = (
    "how can i help you today",
    "how can i assist you today",
    "how may i assist you",
    "as an ai language model",
    "as an artificial intelligence",
    "i am an ai assistant",
    "i'm an ai assistant",
)
_THINK_BLOCK_RE = re.compile(
    r"(?:<think>|<\|begin_of_thought\|>)\s*(.*?)\s*(?:</think>|<\|end_of_thought\|>)",
    flags=re.DOTALL | re.IGNORECASE,
)
_CLEAN_NUM_RE = re.compile(r"^-?\d+(?:\.\d+)?$")


@dataclass(frozen=True)
class HubDataset:
    repo: str
    config: Optional[str] = None
    split: str = "train"
    data_files: Optional[str] = None
    skip_rows: int = 0
    no_decode_columns: Tuple[str, ...] = ()

    def stream(self) -> Iterator[Row]:
        from datasets import load_dataset

        ds = load_dataset(self.repo, self.config, split=self.split, data_files=self.data_files, streaming=True)
        if self.no_decode_columns and hasattr(ds, "cast_column"):
            try:
                from datasets import Image

                for col in self.no_decode_columns:
                    ds = ds.cast_column(col, Image(decode=False))
            except Exception:
                pass
        return iter(ds.skip(self.skip_rows) if self.skip_rows else ds)

    def __str__(self) -> str:
        tag = self.config or self.data_files
        extra = f" [{tag}:{self.split}]" if tag else (f" [{self.split}]" if self.split != "train" else "")
        return f"{self.repo}{extra}"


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


def normalize_math_text(text: Any) -> str:
    """Turn lightweight LaTeX math into crisp plain arithmetic for the 3K Single-Digit BPE tokenizer."""
    s = clean_text(text)
    s = re.sub(r"<<.*?>>", "", s)
    s = re.sub(r"\\boxed\{([^{}]+)\}", r"\1", s)
    s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
    s = re.sub(r"\\text\{([^{}]+)\}", r"\1", s)
    for latex, plain in (
        (r"\times", "*"), (r"\cdot", "*"), (r"\div", "/"), (r"\approx", "~"),
        (r"\leq", "<="), (r"\geq", ">="), (r"\neq", "!="), (r"\%", "%"), (r"\$", "$"),
    ):
        s = s.replace(latex, plain)
    s = re.sub(r"\\[\[\]()]", " ", s)
    s = s.replace("$$", "")
    # Strip LaTeX inline `$...$` delimiters while keeping natural currency amounts like "$2 ... $18"
    s = re.sub(r"\$(?!\s)([^$\n]*[=+\-*/^_{}()a-zA-Z][^$\n]*)(?<!\s)\$(?![\da-zA-Z])", r"\1", s)
    return re.sub(r"[ \t]+", " ", s).strip()


def is_clean_number(value: Any) -> bool:
    s = clean_text(value).replace(",", "").lstrip("$")
    return bool(_CLEAN_NUM_RE.fullmatch(s))


def strip_any_think(text: str) -> str:
    """Remove any `<think>...</think>` or `<THINK>...</THINK>` blocks from earlier conversation turns."""
    return clean_text(_THINK_BLOCK_RE.sub("", text))


def normalize_think_tag(text: str, max_think_chars: int = 950, max_reply_chars: int = 950) -> Optional[str]:
    """Convert `<think>...</think>reply` into SOMA's `<THINK>...</THINK>reply`, rejecting overly verbose traces."""
    raw = clean_text(text)
    match = _THINK_BLOCK_RE.search(raw)
    if not match:
        return raw if raw and len(raw) <= max_reply_chars else None
    thought = clean_text(match.group(1))
    reply = clean_text(raw[match.end() :])
    if not thought or not reply or len(thought) > max_think_chars or len(reply) > max_reply_chars:
        return None
    return f"<THINK>{thought}</THINK>{reply}"


# ---------------------------------------------------------------------- extractors: pretraining text

def plain_text(row: Row) -> Optional[str]:
    text = clean_text(row.get("text"))
    return text if len(text) >= 40 else None


def finemath_text(row: Row) -> Optional[str]:
    """Educational math text from FineMath, skipping heavy raw-LaTeX or overly long articles."""
    text = clean_text(row.get("text"))
    if len(text) < 80 or len(text) > 4500 or text.count("\\") > 35:
        return None
    return text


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


def scienceqa_text(row: Row) -> Optional[str]:
    """Text-only ScienceQA items formatted as concept lecture + question + logical deduction."""
    if row.get("image") is not None:
        return None
    question = clean_text(row.get("question"))
    solution = clean_text(row.get("solution"))
    choices = [clean_text(c) for c in (row.get("choices") or [])]
    ans_idx = row.get("answer")
    if not question or not solution or not choices or not isinstance(ans_idx, int) or not 0 <= ans_idx < len(choices):
        return None
    lecture = clean_text(row.get("lecture"))
    hint = clean_text(row.get("hint"))
    parts = []
    if lecture and len(lecture) <= 900:
        parts.append(f"Concept: {lecture}")
    if hint:
        parts.append(f"Context: {hint}")
    parts.append(f"Question: {question}")
    parts.append("Options: " + "; ".join(choices))
    parts.append(f"Reasoning: {solution}")
    parts.append(f"Answer: {choices[ans_idx]}")
    text = "\n".join(parts)
    return text if len(text) <= 2200 else None


def metamath_text(row: Row) -> Optional[str]:
    """Grade-school MetaMathQA (GSM variants) formatted as worked step-by-step pretraining text."""
    if not str(row.get("type") or "").startswith("GSM"):
        return None
    query = normalize_math_text(row.get("query"))
    resp = normalize_math_text(row.get("response"))
    if not query or not resp or len(resp) > 1100 or "\\" in resp:
        return None
    return f"Question: {query}\nPlan & Steps: {resp}"


def openmath2_text(row: Row) -> Optional[str]:
    """OpenMathInstruct-2 GSM word problems formatted cleanly for Stage 1 mathematical pretraining."""
    if row.get("problem_source") not in ("gsm8k", "augmented_gsm8k"):
        return None
    ans = clean_text(row.get("expected_answer"))
    if not is_clean_number(ans):
        return None
    prob = normalize_math_text(row.get("problem"))
    sol = normalize_math_text(row.get("generated_solution"))
    if not prob or not sol or len(sol) > 1100 or "\\" in sol:
        return None
    return f"Question: {prob}\nPlan & Steps: {sol}\nAnswer: {ans}"


# ---------------------------------------------------------------------- extractors: chat & reasoning messages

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


def soda_social_messages(row: Row) -> Optional[Messages]:
    """Upgraded SODA extractor: turns social `narrative`/`relation`/`tail` into Theory-of-Mind `<THINK>` on 50% of chats."""
    messages = soda_messages(row)
    if not messages:
        return None
    narrative = clean_text(row.get("narrative"))
    # Deterministic 50% mix: half direct natural dialogue, half explicit social-intent reasoning
    if narrative and len(narrative) <= 280 and (sum(ord(ch) for ch in narrative) % 2 == 0):
        tail = clean_text(row.get("tail"))
        hint = f" Goal: {tail}." if tail and len(tail) <= 90 else ""
        reply = messages[-1]["content"]
        messages[-1] = {
            "role": "assistant",
            "content": f"<THINK>Plan: understand the social context. {narrative}{hint}</THINK>{reply}",
        }
    return messages


def chat_messages(row: Row) -> Optional[Messages]:
    raw = [
        {"role": str(m.get("role", "")).lower(), "content": clean_text(m.get("content"))}
        for m in row.get("messages") or []
    ]
    # Drop system turns so SOMA sees pure user/assistant dialogue without ungrounded persona boilerplate
    messages = [m for m in raw if m["role"] in ("user", "assistant") and m["content"]]
    if len(messages) < 2 or messages[0]["role"] != "user" or messages[-1]["role"] != "assistant":
        return None
    # Reject ultra-long single messages that crowd out 1024-token windows
    if any(len(m["content"]) > 1600 for m in messages):
        return None
    return messages


def smoltalk_think_messages(row: Row) -> Optional[Messages]:
    """Extract SmolTalk2 `<think>` multi-turn chats: strip old thoughts, keep final `<THINK>` fitting 1024 tokens."""
    raw = [
        {"role": str(m.get("role", "")).lower(), "content": clean_text(m.get("content"))}
        for m in row.get("messages") or []
    ]
    pairs: List[Tuple[str, str]] = []
    i = 0
    while i + 1 < len(raw):
        if raw[i]["role"] == "user" and raw[i + 1]["role"] == "assistant":
            pairs.append((raw[i]["content"], raw[i + 1]["content"]))
            i += 2
        else:
            i += 1
    if not pairs:
        return None

    # Keep up to 3 recent exchanges whose final turn has a conversational `<think>` trace (tokenizer checks <=1024)
    for end in range(min(len(pairs), 4), 0, -1):
        sub = pairs[max(0, end - 3) : end]
        final_reply = normalize_think_tag(sub[-1][1], max_think_chars=1850, max_reply_chars=1200)
        if final_reply is None or "<THINK>" not in final_reply:
            continue
        out: Messages = []
        for u_txt, a_txt in sub[:-1]:
            clean_a = strip_any_think(a_txt)
            if not u_txt or not clean_a or len(u_txt) > 550 or len(clean_a) > 650:
                out = []
                break
            out.append({"role": "user", "content": u_txt})
            out.append({"role": "assistant", "content": clean_a})
        if len(sub) > 1 and not out:
            continue
        if len(sub[-1][0]) > 650:
            continue
        out.append({"role": "user", "content": sub[-1][0]})
        out.append({"role": "assistant", "content": final_reply})
        if sum(len(m["content"]) for m in out) <= 2750:
            return out
    return None


def dolphin_think_messages(row: Row) -> Optional[Messages]:
    """Extract concise conversational thinking traces from Dolphin-R1 (`reasoning-flash`).

    Live schema uses `columns=['answer', 'messages', 'model', 'reasoning']` where `messages` holds the prompt
    turns (ending with `user`) and the assistant output is split across `reasoning` + `answer`. Also supports
    inline `<think>` / `<|begin_of_thought|>` traces inside a final `assistant` turn.
    """
    raw = [
        {"role": str(m.get("role", "")).lower(), "content": clean_text(m.get("content"))}
        for m in row.get("messages") or []
    ]
    messages = [m for m in raw if m["role"] in ("user", "assistant") and m["content"]]
    if not messages or messages[0]["role"] != "user":
        return None

    sep_reason = clean_text(row.get("reasoning"))
    sep_answer = clean_text(row.get("answer"))

    if messages[-1]["role"] == "user":
        if not sep_reason or not sep_answer:
            return None
        thought = re.sub(r"</?think>", "", sep_reason, flags=re.IGNORECASE).strip()
        reply = strip_any_think(sep_answer)
        if not thought or not reply or len(thought) > 1850 or len(reply) > 1200:
            return None
        prefix = messages
        final_reply = f"<THINK>{thought}</THINK>{reply}"
    else:
        if len(messages) < 2:
            return None
        prefix = messages[:-1]
        last_reply = messages[-1]["content"]
        if sep_reason and not _THINK_BLOCK_RE.search(last_reply):
            thought = re.sub(r"</?think>", "", sep_reason, flags=re.IGNORECASE).strip()
            reply = strip_any_think(sep_answer or last_reply)
            if not thought or not reply or len(thought) > 1850 or len(reply) > 1200:
                return None
            final_reply = f"<THINK>{thought}</THINK>{reply}"
        else:
            norm = normalize_think_tag(last_reply, max_think_chars=1850, max_reply_chars=1200)
            if norm is None or "<THINK>" not in norm:
                return None
            final_reply = norm

    # Keep at most the last 3 exchanges so multi-turn prompts stay within the 1024-token window
    if len(prefix) > 5:
        prefix = prefix[-5:]
        if prefix[0]["role"] != "user":
            prefix = prefix[1:]
    if not prefix or prefix[0]["role"] != "user" or prefix[-1]["role"] != "user":
        return None

    cleaned: Messages = []
    for m in prefix:
        txt = strip_any_think(m["content"]) if m["role"] == "assistant" else m["content"]
        if not txt or len(txt) > 650:
            return None
        cleaned.append({"role": m["role"], "content": txt})

    cleaned.append({"role": "assistant", "content": final_reply})
    if sum(len(m["content"]) for m in cleaned) > 2750:
        return None
    return cleaned


def scienceqa_messages(row: Row) -> Optional[Messages]:
    """Text-only ScienceQA QA with concise step-by-step deduction inside `<THINK>`."""
    if row.get("image") is not None:
        return None
    question = clean_text(row.get("question"))
    solution = clean_text(row.get("solution"))
    choices = [clean_text(c) for c in (row.get("choices") or [])]
    ans_idx = row.get("answer")
    if (
        not question or not solution or len(solution) > 750 or not choices
        or not isinstance(ans_idx, int) or not 0 <= ans_idx < len(choices)
    ):
        return None
    hint = clean_text(row.get("hint"))
    user_parts = ([f"Context: {hint}"] if hint else []) + [question, "Options: " + "; ".join(choices)]
    gold = choices[ans_idx]
    reply = format_natural_qa_reply(question, gold)
    return [
        {"role": "user", "content": "\n".join(user_parts)},
        {"role": "assistant", "content": f"<THINK>Plan: analyze the question and options. {solution}</THINK>{reply}"},
    ]


def ecqa_messages(row: Row) -> Optional[Messages]:
    """Explained CommonsenseQA: positive reasoning + brief distractor elimination inside `<THINK>`."""
    q_text = clean_text(row.get("q_text"))
    ans = clean_text(row.get("q_ans"))
    pos = clean_text(row.get("taskA_pos"))
    options = [clean_text(row.get(f"q_op{i}")) for i in range(1, 6)]
    options = [o for o in options if o]
    if not q_text or not ans or not pos or len(options) < 2 or len(pos) > 500:
        return None
    neg_lines = [clean_text(line) for line in str(row.get("taskA_neg") or "").splitlines() if clean_text(line)]
    thought = f"Plan: compare the options using common sense. {pos}"
    if neg_lines and len(thought) + len(neg_lines[0]) <= 680:
        thought = f"{thought} {neg_lines[0]}"
    reply = format_natural_qa_reply(q_text, ans)
    return [
        {"role": "user", "content": f"{q_text}\nOptions: " + "; ".join(options)},
        {"role": "assistant", "content": f"<THINK>{thought}</THINK>{reply}"},
    ]


def strategyqa_messages(row: Row) -> Optional[Messages]:
    """StrategyQA multi-hop Yes/No planning questions."""
    question = clean_text(row.get("question"))
    facts = clean_text(row.get("facts"))
    ans = row.get("answer")
    if not question or not facts or not isinstance(ans, bool) or len(facts) > 850:
        return None
    reply = format_natural_yesno_reply(question, ans)
    return [
        {"role": "user", "content": f"{question} Answer Yes or No."},
        {"role": "assistant", "content": f"<THINK>Plan: check the relevant facts step by step. {facts}</THINK>{reply}"},
    ]


def slimorca_messages(row: Row) -> Optional[Messages]:
    """ShareGPT `conversations` from SlimOrca-Dedup, keeping concise non-robotic QA turns."""
    convs = row.get("conversations") or []
    messages: Messages = []
    for item in convs:
        sender = str(item.get("from", "")).lower()
        text = clean_text(item.get("value"))
        if sender == "human" and text:
            messages.append({"role": "user", "content": text})
        elif sender == "gpt" and text:
            messages.append({"role": "assistant", "content": text})
    if len(messages) < 2 or messages[0]["role"] != "user" or messages[-1]["role"] != "assistant":
        return None
    if sum(len(m["content"]) for m in messages) > 1500:
        return None
    return messages


def math_messages(row: Row) -> Optional[Messages]:
    """Worked math solutions (GSM8K / Orca-Math) -> `<THINK>` steps + crisp conclusion."""
    question = normalize_math_text(row.get("question"))
    solution = clean_text(row.get("answer"))
    if not question or not solution or len(solution) > 950:
        return None
    if "####" in solution:  # GSM8K marks the final answer explicitly
        thought, answer = (part.strip() for part in solution.rsplit("####", 1))
        thought = normalize_math_text(thought)
        answer = answer.strip()
        reply = format_natural_math_reply(question, thought, answer)
    else:
        thought = normalize_math_text(solution)
        if "\\" in thought:
            return None
        reply = re.split(r"(?<=[.!?])\s+", thought)[-1]
    return [
        {"role": "user", "content": question},
        {"role": "assistant", "content": f"<THINK>{thought}</THINK>{reply}"},
    ]


def metamath_messages(row: Row) -> Optional[Messages]:
    """MetaMathQA GSM variants (Rephrased, FOBAR backward reasoning, Self-Verification)."""
    if not str(row.get("type") or "").startswith("GSM"):
        return None
    query = normalize_math_text(row.get("query"))
    resp = normalize_math_text(row.get("response"))
    if not query or not resp or len(resp) > 950 or "\\" in resp:
        return None
    match = re.search(r"The answer is:\s*([^\n]+)$", resp, flags=re.IGNORECASE)
    if match:
        ans = match.group(1).strip().rstrip(".")
        thought = resp[: match.start()].strip()
        reply = format_natural_math_reply(query, thought, ans)
    else:
        thought, reply = resp, re.split(r"(?<=[.!?])\s+", resp)[-1]
    if not thought:
        return None
    return [
        {"role": "user", "content": query},
        {"role": "assistant", "content": f"<THINK>{thought}</THINK>{reply}"},
    ]


def openmath2_messages(row: Row) -> Optional[Messages]:
    """OpenMathInstruct-2 GSM word problems with verified numeric `expected_answer`."""
    if row.get("problem_source") not in ("gsm8k", "augmented_gsm8k"):
        return None
    ans = clean_text(row.get("expected_answer"))
    if not is_clean_number(ans):
        return None
    prob = normalize_math_text(row.get("problem"))
    sol = normalize_math_text(row.get("generated_solution"))
    if not prob or not sol or len(sol) > 950 or "\\" in sol:
        return None
    reply = format_natural_math_reply(prob, sol, ans)
    return [
        {"role": "user", "content": prob},
        {"role": "assistant", "content": f"<THINK>{sol}</THINK>{reply}"},
    ]


def svamp_messages(row: Row) -> Optional[Messages]:
    """SVAMP anti-shortcut arithmetic word problems with explicit equation planning."""
    body, question = clean_text(row.get("Body")), clean_text(row.get("Question"))
    eq, ans = clean_text(row.get("Equation")), clean_text(row.get("Answer"))
    if not body or not question or not eq or not is_clean_number(ans):
        return None
    prompt = f"{body} {question}"
    thought = f"Plan: identify the relevant values and solve {eq} = {ans}."
    reply = format_natural_math_reply(prompt, thought, ans)
    return [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": f"<THINK>{thought}</THINK>{reply}"},
    ]


def is_robotic(messages: Messages) -> bool:
    """Stock assistant phrases that a tiny model would otherwise repeat for every input."""
    replies = [strip_any_think(m["content"]) for m in messages if m["role"] == "assistant"]
    if any(p in r.lower() for r in replies for p in _ROBOTIC_PATTERNS):
        return True
    return len(replies) == 1 and replies[0].lower().strip("!.? ") in {"hello", "hi", "hey", "sure", "ok", "okay"}


# ---------------------------------------------------------------------- SOMA v6 registry

PRETRAIN_SOURCES: Tuple[Source, ...] = (
    Source("tinystories", "CDLA-Sharing-1.0", plain_text,
           (HubDataset("noanabeshima/TinyStoriesV2"), HubDataset("roneneldan/TinyStories")), 0.26, 0.08),
    Source("tinydialogues", "MIT", tiny_dialogues_text,
           (HubDataset("styfeng/TinyDialogues", data_files="tinydialogue_train_ordered.txt"),), 0.10, 0.06),
    Source("soda", "CC-BY-4.0", soda_text, (HubDataset("allenai/soda"),), 0.10, 0.14),
    Source("cosmopedia", "ODC-BY", plain_text,
           (HubDataset("HuggingFaceTB/smollm-corpus", "cosmopedia-v2"),), 0.12, 0.18),
    Source("fineweb-edu", "ODC-BY", plain_text,
           (HubDataset("HuggingFaceTB/smollm-corpus", "fineweb-edu-dedup"),
            HubDataset("HuggingFaceFW/fineweb-edu", "sample-10BT")), 0.08, 0.14),
    Source("finemath", "ODC-BY", finemath_text,
           (HubDataset("HuggingFaceTB/finemath", "finemath-4plus"),
            HubDataset("HuggingFaceTB/finemath", "infiwebmath-4plus")), 0.10, 0.16),
    Source("scienceqa-text", "MIT", scienceqa_text,
           (HubDataset("derek-thomas/ScienceQA", no_decode_columns=("image",)),), 0.06, 0.06),
    Source("math-reasoning", "MIT/CC-BY-4.0", metamath_text,
           (HubDataset("meta-math/MetaMathQA"),), 0.10, 0.10),
)
SYNTHETIC_SHARE = 0.08  # structured planning tasks (arithmetic, word_math, var_track, logic, grounded_ctx)

CHAT_SOURCES: Tuple[Source, ...] = (
    # C0 Dialogue & C3 Multi-turn Memory pool (52% total; 40% with rich conversational `<THINK>`)
    Source("smoltalk2-everyday-think", "Apache-2.0", smoltalk_think_messages,
           (HubDataset("HuggingFaceTB/smoltalk2", "SFT", split="smoltalk_everyday_convs_reasoning_Qwen3_32B_think"),), 0.08),
    Source("smoltalk2-system-think", "Apache-2.0", smoltalk_think_messages,
           (HubDataset("HuggingFaceTB/smoltalk2", "SFT", split="smoltalk_systemchats_Qwen3_32B_think"),), 0.10),
    Source("dolphin-r1-flash", "Apache-2.0", dolphin_think_messages,
           (HubDataset("cognitivecomputations/dolphin-r1", "reasoning-flash", split="train"),), 0.10),
    Source("smol-smoltalk", "Apache-2.0", chat_messages,
           (HubDataset("HuggingFaceTB/smol-smoltalk"),), 0.12),
    Source("soda-social", "CC-BY-4.0", soda_social_messages,
           (HubDataset("allenai/soda", skip_rows=400_000),), 0.12),
    # C2 QA, commonsense & multi-hop logic with explicit planning (22%)
    Source("scienceqa-qa", "MIT", scienceqa_messages,
           (HubDataset("derek-thomas/ScienceQA", no_decode_columns=("image",)),), 0.06),
    Source("ecqa", "MIT", ecqa_messages, (HubDataset("tasksource/ecqa"),), 0.06),
    Source("strategyqa", "MIT", strategyqa_messages, (HubDataset("ChilleD/StrategyQA"),), 0.04),
    Source("slimorca", "MIT", slimorca_messages, (HubDataset("Open-Orca/SlimOrca-Dedup"),), 0.06),
    # C1 Multi-step word math & quantitative planning (26%; supplemented by GRPO)
    Source("gsm8k", "MIT", math_messages, (HubDataset("openai/gsm8k", "main"),), 0.06),
    Source("metamath-gsm", "MIT", metamath_messages, (HubDataset("meta-math/MetaMathQA"),), 0.07),
    Source("openmath2-gsm", "CC-BY-4.0", openmath2_messages,
           (HubDataset("nvidia/OpenMathInstruct-2", split="train_1M"),), 0.07),
    Source("orca-math", "MIT", math_messages, (HubDataset("microsoft/orca-math-word-problems-200k"),), 0.04),
    Source("svamp", "MIT", svamp_messages, (HubDataset("ChilleD/SVAMP"),), 0.02),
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
            print(f"  [FAILED] {source.name:16s} {'; '.join(errors)}", flush=True)
        else:
            streams.append(stream)
            print(f"  [ok]     {source.name:16s} {stream.dataset} ({source.license})", flush=True)
    if failures and not allow_missing:
        raise RuntimeError(
            f"Sources not available: {', '.join(failures)}. The mix would silently change, so nothing was written. "
            "Fix the cause above, or pass --allow-missing-sources to renormalize the remaining shares."
        )
    if not streams:
        raise RuntimeError("No data source could be opened.")
    return streams


def synthetic_document(rng: random.Random) -> str:
    """A generated planning task written out as plain text for pretraining."""
    task = generate_verifiable_task(rng, categories=TRAIN_CATEGORIES)
    lines = [task.context, f"Question: {task.question}", task.reference_trace, f"Answer: {task.answer}"]
    return "\n".join(line for line in lines if line)


def synthetic_conversation(rng: random.Random, tokenizer: SingleDigitBPETokenizer, max_len: int):
    """A generated planning task encoded as a chat sample, or None if it does not fit."""
    task = generate_verifiable_task(rng, categories=TRAIN_CATEGORIES)
    messages = [*task.messages, {"role": "assistant", "content": task.reference_reply}]
    return tokenizer.encode_conversation(messages, max_len=max_len, context=task.context)


_MATH_SYN_CATEGORIES = ("elementary", "arithmetic", "word_math", "var_track")


def synthetic_chat_sample(
    rng: random.Random,
    tokenizer: SingleDigitBPETokenizer,
    max_len: int,
    domain: Optional[str] = None,
) -> Optional[Tuple[str, Tuple[List[int], List[int]]]]:
    """Domain-tagged synthetic chat sample across all 4 niches (`dialogue`, `math`, `qa_logic`, `memory`)."""
    if domain is None:
        u = rng.random()
        domain = "dialogue" if u < 0.30 else ("math" if u < 0.72 else ("qa_logic" if u < 0.86 else "memory"))
    if domain == "dialogue":
        enc = tokenizer.encode_conversation(generate_casual_think_dialogue(rng), max_len=max_len)
        return ("dialogue", enc) if enc is not None else None
    max_d = 3 if max_len < 256 else 4
    if domain == "math":
        task = generate_verifiable_task(rng, categories=_MATH_SYN_CATEGORIES, max_depth=max_d)
    elif domain == "qa_logic":
        task = generate_verifiable_task(rng, category="logic", max_depth=max_d)
    elif domain == "memory":
        task = generate_verifiable_task(rng, category="grounded_ctx", max_depth=max_d)
    else:
        task = generate_verifiable_task(rng, categories=TRAIN_CATEGORIES, max_depth=max_d)
        domain = "qa_logic" if task.category == "logic" else ("memory" if task.category == "grounded_ctx" else "math")
    messages = [*task.messages, {"role": "assistant", "content": task.reference_reply}]
    enc = tokenizer.encode_conversation(messages, max_len=max_len, context=task.context)
    return (domain, enc) if enc is not None else None
