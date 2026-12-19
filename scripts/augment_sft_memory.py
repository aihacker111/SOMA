"""Augment SOMA SFT datasets (`sft_train.jsonl` / `sft_val.jsonl`) with real Multi-Fact Memory & Persona Chat.

Pulls lightweight subsets without touching Stage 1 pretraining data or the existing tokenizer:
  1. Salesforce/ConvoMem (ONLY `core_benchmark/evidence_questions/`: 2/3-evidence user recall, changing_evidence
     state overwrites, and abstention_evidence — NEVER downloads the 24 GB `pre_mixed_testcases` directory).
  2. google/Synthetic-Persona-Chat (CC-BY-4.0 natural everyday persona dialogues, stripped of `[...]` placeholders).

Safe & idempotent: creates `.bak` once, replaces any previous augmented rows cleanly, and validates every sample
against the existing `tokenizer.json` and `max_seq_len`.

Usage:
    python3 scripts/augment_sft_memory.py --data-dir data/soma_v6_3k_v2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from soma.corpus.prepare import SFT_TRAIN, SFT_VAL, load_tokenizer, write_jsonl
from soma.corpus.sources import clean_text, is_robotic
from soma.corpus.tokenizer import SingleDigitBPETokenizer

AUGMENT_SOURCES = frozenset({
    "convomem",
    "convomem-change",
    "convomem-abstain",
    "synthetic-persona-chat",
})
_BRACKET_PLACEHOLDER_RE = re.compile(r"\[[^\]]*\]")
_SPEAKER_LINE_RE = re.compile(r"^(User\s*[12])\s*:\s*(.+)$", flags=re.IGNORECASE)

_CONVOMEM_TARGET_SUBPATHS = (
    "core_benchmark/evidence_questions/user_evidence/2_evidence/",
    "core_benchmark/evidence_questions/user_evidence/3_evidence/",
    "core_benchmark/evidence_questions/changing_evidence/2_evidence/",
    "core_benchmark/evidence_questions/changing_evidence/3_evidence/",
    "core_benchmark/evidence_questions/abstention_evidence/",
)

_CONVOMEM_STOPWORDS = frozenset({
    "what", "when", "where", "which", "who", "whom", "whose", "how", "why",
    "does", "did", "was", "were", "are", "have", "has", "had", "the", "and",
    "for", "with", "that", "this", "from", "about", "they", "you", "your",
    "can", "could", "would", "should", "will", "there", "here", "been",
})


def _convomem_thought(question: str, src_name: str, rng: random.Random) -> str:
    q_words = [
        w for w in re.findall(r"[A-Za-z0-9]{3,}", question.lower())
        if w not in _CONVOMEM_STOPWORDS
    ]
    topic = " ".join(q_words[:3]) if q_words else "those details"
    if src_name == "convomem-change":
        templates = (
            f"Let me check how {topic} changed in our earlier turns.",
            f"Looking at the updates about {topic}, I need the latest value.",
            f"Tracing earlier mentions of {topic} to see what was updated last.",
            f"Comparing older and newer messages about {topic} to get the current answer.",
        )
    elif src_name == "convomem-abstain":
        templates = (
            f"Checking our earlier chat to see if {topic} was ever mentioned.",
            f"Let me verify whether {topic} actually came up earlier.",
            f"Scanning past messages for {topic}; if absent, I shouldn't guess.",
            f"Looking back through our conversation to see if {topic} was shared.",
        )
    else:
        templates = (
            f"Recalling what came up earlier about {topic}.",
            f"Let me gather the earlier details regarding {topic}.",
            f"Checking back through our chat for {topic}.",
            f"Looking over what was mentioned earlier about {topic}.",
        )
    return rng.choice(templates)


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _fits_soma(tokenizer: SingleDigitBPETokenizer, messages: List[Dict[str, str]], max_seq_len: int) -> bool:
    """Fits either in one active window or as a clean cross-window memory split (past <= max_len, tail <= max_len)."""
    if len(messages) < 2 or messages[0]["role"] != "user" or messages[-1]["role"] != "assistant":
        return False
    if is_robotic(messages):
        return False
    if tokenizer.encode_conversation(messages, max_len=max_seq_len) is not None:
        return True
    if len(messages) >= 4 and messages[-2]["role"] == "user":
        past_ids = tokenizer.encode_history(messages[:-2])
        tail = tokenizer.encode_conversation(messages[-2:], max_len=max_seq_len)
        return len(past_ids) <= max_seq_len and tail is not None
    return False


def _norm_role(raw_speaker: Any, fallback_idx: int) -> str:
    s = str(raw_speaker or "").strip().lower()
    if any(k in s for k in ("user", "human", "person", "client", "speaker_1", "speaker 1")):
        return "user"
    if any(k in s for k in ("assistant", "ai", "bot", "model", "agent", "system", "speaker_2", "speaker 2")):
        return "assistant"
    return "user" if (fallback_idx % 2 == 0) else "assistant"


def _extract_turns_from_conv(conv_obj: Any) -> List[Dict[str, str]]:
    """Parse a ConvoMem conversation dict/list into strictly alternating user/assistant turns."""
    raw_msgs: Any = None
    if isinstance(conv_obj, dict):
        for key in ("messages", "turns", "dialogue", "utterances", "conversation"):
            if isinstance(conv_obj.get(key), list):
                raw_msgs = conv_obj[key]
                break
    elif isinstance(conv_obj, list):
        raw_msgs = conv_obj
    if not raw_msgs:
        return []

    turns: List[Dict[str, str]] = []
    for idx, m in enumerate(raw_msgs):
        if isinstance(m, dict):
            role = _norm_role(m.get("speaker") or m.get("role") or m.get("from"), idx)
            text = clean_text(m.get("text") or m.get("content") or m.get("message") or m.get("value"))
        elif isinstance(m, str):
            role = "user" if (idx % 2 == 0) else "assistant"
            text = clean_text(m)
        else:
            continue
        if not text:
            continue
        if turns and turns[-1]["role"] == role:
            turns[-1]["content"] = f"{turns[-1]['content']} {text}".strip()
        else:
            turns.append({"role": role, "content": text})

    while turns and turns[0]["role"] != "user":
        turns.pop(0)
    if len(turns) % 2 == 1:
        turns.pop()
    return turns


def _iter_convomem_items(obj: Any) -> Iterable[Dict[str, Any]]:
    """Recursively yield ConvoMem QA items containing `question`, `answer`, and `conversations`."""
    if isinstance(obj, list):
        for el in obj:
            yield from _iter_convomem_items(el)
    elif isinstance(obj, dict):
        if "question" in obj and "answer" in obj and ("conversations" in obj or "messages" in obj):
            yield obj
            return
        for key in ("evidence_items", "items", "questions", "examples", "data", "test_cases"):
            if key in obj:
                yield from _iter_convomem_items(obj[key])


def _evidence_texts(item: Dict[str, Any]) -> List[str]:
    ev_list = item.get("message_evidences") or item.get("evidences") or []
    out: List[str] = []
    for ev in ev_list:
        if isinstance(ev, dict):
            t = clean_text(ev.get("text") or ev.get("content") or ev.get("message"))
            if t:
                out.append(t.lower())
        elif isinstance(ev, str) and clean_text(ev):
            out.append(clean_text(ev).lower())
    return out


def _trim_convomem_history(
    convs: Sequence[Any], ev_texts: Sequence[str], max_pairs: int = 8
) -> List[Dict[str, str]]:
    """Keep all evidence-bearing pairs plus concise context turns so total length fits SOMA's 1024-token budget."""
    all_pairs: List[Tuple[Dict[str, str], Dict[str, str], bool]] = []
    for conv in convs:
        turns = _extract_turns_from_conv(conv)
        for i in range(0, len(turns) - 1, 2):
            u_msg, a_msg = turns[i], turns[i + 1]
            u_low, a_low = u_msg["content"].lower(), a_msg["content"].lower()
            is_ev = any((e[:48] in u_low or e[:48] in a_low) for e in ev_texts if len(e) >= 8)
            all_pairs.append((u_msg, a_msg, is_ev))

    if not all_pairs:
        return []
    if len(all_pairs) <= max_pairs:
        selected = all_pairs
    else:
        ev_indices = [idx for idx, (_, _, flag) in enumerate(all_pairs) if flag]
        keep = set(ev_indices)
        # Add neighbor context pairs around evidence turns (and a couple filler turns if abstention has 0 evidences)
        if not keep:
            keep.update(range(min(max_pairs, len(all_pairs))))
        else:
            for idx in ev_indices:
                for nb in (idx - 1, idx + 1):
                    if 0 <= nb < len(all_pairs) and len(keep) < max_pairs:
                        keep.add(nb)
        selected = [all_pairs[i] for i in sorted(keep)][:max_pairs]

    msgs: List[Dict[str, str]] = []
    for u_msg, a_msg, _ in selected:
        if len(u_msg["content"]) <= 500 and len(a_msg["content"]) <= 550:
            msgs.extend([u_msg, a_msg])
    return msgs


def collect_convomem(
    tokenizer: SingleDigitBPETokenizer,
    max_seq_len: int,
    max_items: int,
    rng: random.Random,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Download ONLY lightweight `core_benchmark/evidence_questions/` files from Salesforce/ConvoMem."""
    try:
        from huggingface_hub import hf_hub_download, list_repo_files
    except ImportError:
        print("  [skip] huggingface_hub not installed; skipping Salesforce/ConvoMem.", flush=True)
        return [], []

    repo_id = "Salesforce/ConvoMem"
    print(f"  [ConvoMem] Listing lightweight evidence files in {repo_id}...", flush=True)
    try:
        all_files = list_repo_files(repo_id=repo_id, repo_type="dataset")
    except Exception as exc:
        print(f"  [skip] Could not list {repo_id}: {type(exc).__name__}: {exc}", flush=True)
        return [], []

    target_files = [
        f for f in all_files
        if f.endswith(".json") and any(f.startswith(prefix) for prefix in _CONVOMEM_TARGET_SUBPATHS)
    ]
    if not target_files:
        print("  [skip] No matching evidence_questions/*.json files found in Salesforce/ConvoMem.", flush=True)
        return [], []

    rng.shuffle(target_files)
    train_recs: List[Dict[str, Any]] = []
    val_recs: List[Dict[str, Any]] = []
    per_cat_cap = max(200, max_items // 3)
    cat_counts = {"convomem": 0, "convomem-change": 0, "convomem-abstain": 0}

    for rel_path in target_files:
        if len(train_recs) + len(val_recs) >= max_items:
            break
        if "changing_evidence" in rel_path:
            src_name = "convomem-change"
        elif "abstention_evidence" in rel_path:
            src_name = "convomem-abstain"
        else:
            src_name = "convomem"
        if cat_counts[src_name] >= per_cat_cap:
            continue

        # Deterministic persona/file-level split (10% val, 90% train -> zero persona leakage!)
        is_val_file = (int(hashlib.md5(rel_path.encode("utf-8")).hexdigest()[:8], 16) % 10) == 0
        try:
            local_file = hf_hub_download(repo_id=repo_id, filename=rel_path, repo_type="dataset")
            payload = json.loads(Path(local_file).read_text(encoding="utf-8"))
        except Exception:
            continue

        for item in _iter_convomem_items(payload):
            if cat_counts[src_name] >= per_cat_cap or (len(train_recs) + len(val_recs)) >= max_items:
                break
            question = clean_text(item.get("question"))
            answer = clean_text(item.get("answer"))
            if not question or not answer or len(question) > 350 or len(answer) > 550:
                continue
            convs = item.get("conversations") or ([item["messages"]] if "messages" in item else [])
            history = _trim_convomem_history(convs, _evidence_texts(item), max_pairs=7)
            if len(history) < 2:
                continue

            # 88% direct natural recall; 12% diverse question-grounded <THINK> (never a single static string!)
            if rng.random() < 0.12:
                final_reply = f"<THINK>{_convomem_thought(question, src_name, rng)}</THINK>{answer}"
            else:
                final_reply = answer

            msgs = [*history, {"role": "user", "content": question}, {"role": "assistant", "content": final_reply}]
            if not _fits_soma(tokenizer, msgs, max_seq_len):
                # Retry with tighter history if slightly over 1024 tokens
                history = _trim_convomem_history(convs, _evidence_texts(item), max_pairs=4)
                msgs = [*history, {"role": "user", "content": question}, {"role": "assistant", "content": final_reply}]
                if len(history) < 2 or not _fits_soma(tokenizer, msgs, max_seq_len):
                    continue

            rec = {"messages": msgs, "source": src_name}
            (val_recs if is_val_file else train_recs).append(rec)
            cat_counts[src_name] += 1

    print(f"  [ConvoMem] Collected {len(train_recs):,} train + {len(val_recs):,} val | {cat_counts}", flush=True)
    return train_recs, val_recs


def collect_synthetic_persona_chat(
    tokenizer: SingleDigitBPETokenizer,
    max_seq_len: int,
    max_items: int,
    rng: random.Random,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Stream clean natural everyday persona chats from google/Synthetic-Persona-Chat (CC-BY-4.0)."""
    try:
        from datasets import load_dataset
    except ImportError:
        print("  [skip] datasets library not installed; skipping google/Synthetic-Persona-Chat.", flush=True)
        return [], []

    print("  [PersonaChat] Streaming google/Synthetic-Persona-Chat...", flush=True)
    try:
        ds = load_dataset("google/Synthetic-Persona-Chat", split="train", streaming=True)
    except Exception as exc:
        print(f"  [skip] Could not stream google/Synthetic-Persona-Chat: {type(exc).__name__}: {exc}", flush=True)
        return [], []

    kept: List[Dict[str, Any]] = []
    for row in ds:
        if len(kept) >= max_items:
            break
        raw_conv = str(row.get("Best Generated Conversation") or "")
        # Reject any template bracket placeholders like `[user 1's name]` or `[username]`
        if not raw_conv or _BRACKET_PLACEHOLDER_RE.search(raw_conv):
            continue
        turns: List[Dict[str, str]] = []
        valid_lines = True
        for line in raw_conv.splitlines():
            line = line.strip()
            if not line:
                continue
            m = _SPEAKER_LINE_RE.match(line)
            if not m:
                valid_lines = False
                break
            role = "user" if m.group(1).lower().endswith("1") else "assistant"
            text = clean_text(m.group(2))
            if not text or len(text) > 450:
                valid_lines = False
                break
            if turns and turns[-1]["role"] == role:
                turns[-1]["content"] = f"{turns[-1]['content']} {text}"
            else:
                turns.append({"role": role, "content": text})
        if not valid_lines:
            continue
        while turns and turns[0]["role"] != "user":
            turns.pop(0)
        if len(turns) % 2 == 1:
            turns.pop()
        if not (4 <= len(turns) <= 12):
            continue
        if tokenizer.encode_conversation(turns, max_len=max_seq_len) is None or is_robotic(turns):
            continue
        kept.append({"messages": turns, "source": "synthetic-persona-chat"})

    rng.shuffle(kept)
    n_val = max(1, len(kept) // 12) if kept else 0
    val_recs, train_recs = kept[:n_val], kept[n_val:]
    print(f"  [PersonaChat] Collected {len(train_recs):,} train + {len(val_recs):,} val", flush=True)
    return train_recs, val_recs


def main() -> None:
    p = argparse.ArgumentParser(description="Augment SOMA SFT JSONL with ConvoMem & Synthetic-Persona-Chat.")
    p.add_argument("--data-dir", default="data/soma_v6_3k_v2")
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--max-convomem", type=int, default=8000)
    p.add_argument("--max-persona", type=int, default=10000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    train_path = data_dir / SFT_TRAIN
    val_path = data_dir / SFT_VAL
    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError(f"Expected {train_path} and {val_path} to exist first.")

    tokenizer = load_tokenizer(data_dir)
    rng = random.Random(args.seed)

    # One-time safe backup of original SFT files
    for path in (train_path, val_path):
        bak = path.with_suffix(".jsonl.bak")
        if not bak.exists():
            shutil.copy2(path, bak)
            print(f"  [backup] Saved original to {bak}", flush=True)

    base_train = [r for r in _read_jsonl(train_path) if r.get("source") not in AUGMENT_SOURCES]
    base_val = [r for r in _read_jsonl(val_path) if r.get("source") not in AUGMENT_SOURCES]
    print(f"  [base] Loaded {len(base_train):,} train + {len(base_val):,} val base SFT records", flush=True)

    cm_train, cm_val = collect_convomem(tokenizer, args.max_seq_len, args.max_convomem, rng)
    pc_train, pc_val = collect_synthetic_persona_chat(tokenizer, args.max_seq_len, args.max_persona, rng)

    merged_train = base_train + cm_train + pc_train
    merged_val = base_val + cm_val + pc_val
    rng.shuffle(merged_train)
    rng.shuffle(merged_val)

    write_jsonl(train_path, merged_train)
    write_jsonl(val_path, merged_val)
    print(
        f"\n[Done] Updated {data_dir}: {len(merged_train):,} train (+{len(cm_train) + len(pc_train):,}), "
        f"{len(merged_val):,} val (+{len(cm_val) + len(pc_val):,}). Stage 1 & tokenizer untouched!",
        flush=True,
    )


if __name__ == "__main__":
    main()