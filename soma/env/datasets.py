"""Real Open Scientific Datasets Downloader & Multimodal Loaders for SOMA v0.4:
  - AI Feynman (MIT): 100 classical & modern physics equations
  - MiniF2F Lean 4: Real Math Olympiad formal Lean 4 theorems (IMO, AMC, AIME, MATHD)
  - ARC-AGI: Real 2D visual-algorithmic reasoning grid tasks
  - MBPP: ~974 real Python coding problems with unit tests
  - UCI E. coli DNA Promoters: Real biological nucleotide sequences
"""

from __future__ import annotations

import ast
import csv
import io
import json
import math
import random
import re
import urllib.request
import warnings
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from .prover import LeanTheoremTask, render_goal_graph_32


DATASET_URLS: Dict[str, str] = {
    # --- Language Mother Datasets (12: Everyday + Multi-Turn + Empathy + Verbal Reasoning + <MEM> Grounding) ---
    "sciq": "https://s3-us-west-2.amazonaws.com/ai2-website/data/SciQ.zip",
    "daily_dialog": "hf://OpenRL/daily_dialog",
    "everyday_chat": "hf://HuggingFaceTB/everyday-conversations-llama3.1-2k",
    "no_robots": "hf://HuggingFaceH4/no_robots",
    "smoltalk": "hf://HuggingFaceTB/smol-smoltalk",
    "dolly": "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl",
    "oasst2": "hf://OpenAssistant/oasst2",
    "empathetic": "hf://Estwld/empathetic_dialogues_llm",
    "ultrachat": "hf://HuggingFaceH4/ultrachat_200k",
    "openhermes_lang": "hf://teknium/OpenHermes-2.5",
    "slimorca_verbal": "hf://Open-Orca/SlimOrca-Dedup",
    "squad_mem": "hf://rajpurkar/squad",
    # --- Super-Math Daughter Datasets (6, ZERO test-split contamination!) ---
    "gsm8k": "hf://openai/gsm8k",
    "metamath": "hf://meta-math/MetaMathQA",
    "orca_math": "hf://microsoft/orca-math-word-problems-200k",
    "hendrycks_math": "hf://DigitalLearningGmbH/MATH-lighteval",
    "numina_math": "hf://AI-MO/NuminaMath-TIR",
    "svamp_asdiv": "hf://ChilleD/SVAMP",
    # --- Optional Extra Science & Code Datasets (only downloaded on `--datasets all` or explicit name) ---
    "code_alpaca": "hf://iamtarun/python_code_instructions_18k_alpaca",
    "magicoder": "hf://ise-uiuc/Magicoder-OSS-Instruct-75K",
    "aifeynman": "https://space.mit.edu/home/tegmark/aifeynman/FeynmanEquations.csv",
    "minif2f": "https://github.com/yangky11/miniF2F-lean4/archive/refs/heads/main.zip",
    "arc_agi": "https://github.com/fchollet/ARC-AGI/archive/refs/heads/master.zip",
    "mbpp": "https://raw.githubusercontent.com/google-research/google-research/master/mbpp/mbpp.jsonl",
    "dna_promoters": "https://archive.ics.uci.edu/ml/machine-learning-databases/molecular-biology/promoter-gene-sequences/promoters.data",
}

LANGUAGE_DATASETS: Tuple[str, ...] = (
    "sciq",
    "daily_dialog",
    "everyday_chat",
    "no_robots",
    "smoltalk",
    "dolly",
    "oasst2",
    "empathetic",
    "ultrachat",
    "openhermes_lang",
    "slimorca_verbal",
    "squad_mem",
)

MATH_DATASETS: Tuple[str, ...] = (
    "gsm8k",
    "metamath",
    "orca_math",
    "hendrycks_math",
    "numina_math",
    "svamp_asdiv",
)

LANG_MATH_DATASETS: Tuple[str, ...] = LANGUAGE_DATASETS + MATH_DATASETS

_CHAT_BLOCKLIST = (
    "as an ai",
    "language model",
    "openai",
    "chatgpt",
    "gpt-3",
    "gpt-4",
    "smollm",
    "anthropic",
    "claude",
    "meta ai",
    "rowspan",
    "wikitable",
    "```",
    "||",
    "|}",
    "http://",
    "https://",
    "i'm sorry, but i can't",
    "i am sorry, but i can't",
    "i cannot assist",
    "i can't assist",
    "i cannot fulfill",
    "i'm sorry, i can't",
)


def _clean_chat_text(text: str) -> str:
    s = " ".join(str(text).replace("\r", " ").replace("\n", " ").split()).strip()
    if not s:
        return ""
    if not all(32 <= ord(ch) < 127 for ch in s):
        return ""
    low = s.lower()
    if any(bad in low for bad in _CHAT_BLOCKLIST):
        return ""
    return s


def _is_heavy_latex_or_code(text: str) -> bool:
    """Filter out heavy LaTeX/code dumps so Language-Only SFT stays crisp, fluent natural English."""
    low = text.lower()
    bad_markers = (
        "\\frac", "\\begin{", "\\end{", "\\sum", "\\int", "$$", "\\delta", "\\rho", "\\alpha",
        "def ", "import ", "class ", "#include", "console.log", "select ", "from ", "<html>", "</div>",
    )
    if any(m in low for m in bad_markers):
        return True
    # Reject lines with excessive code/math punctuation (`{`, `}`, `\`, `|`)
    sym_cnt = sum(text.count(ch) for ch in ("{", "}", "\\", "|", ";"))
    return sym_cnt >= 5


def _download_ultrachat_sft(data_dir: Path, max_pairs: int = 25000) -> str:
    """Stream natural multi-turn English conversations from HuggingFaceH4/ultrachat_200k (train_sft)."""
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError:
        return "SKIPPED (install `datasets`: pip install datasets)"

    out = data_dir / "ultrachat_sft.jsonl"
    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
    saved = 0
    multi_cnt = 0
    scanned = 0
    seen_users: set[str] = set()
    with out.open("w", encoding="utf-8") as fout:
        for row in ds:
            scanned += 1
            if saved >= max_pairs or scanned > 200_000:
                break
            msgs = row.get("messages") or []
            if not isinstance(msgs, list) or len(msgs) < 2:
                continue
            prev_u, prev_a = "", ""
            for idx in range(0, min(len(msgs) - 1, 6), 2):
                m_u, m_a = msgs[idx], msgs[idx + 1]
                if not isinstance(m_u, dict) or not isinstance(m_a, dict):
                    continue
                if m_u.get("role") != "user" or m_a.get("role") != "assistant":
                    continue
                u = _clean_chat_text(m_u.get("content", ""))
                a = _clean_chat_text(m_a.get("content", ""))
                if not (4 <= len(u) <= 150 and 12 <= len(a) <= 280):
                    prev_u, prev_a = "", ""
                    continue
                if _is_heavy_latex_or_code(u) or _is_heavy_latex_or_code(a):
                    prev_u, prev_a = "", ""
                    continue
                key = u.lower()
                if key in seen_users:
                    prev_u, prev_a = u, a
                    continue
                seen_users.add(key)
                rec: Dict[str, str] = {"user": u, "assistant": a, "category": "ultrachat"}
                if prev_u and prev_a:
                    rec["prev_user"] = prev_u[:80]
                    rec["prev_assistant"] = prev_a[:110]
                    multi_cnt += 1
                fout.write(json.dumps(rec, ensure_ascii=True) + "\n")
                saved += 1
                prev_u, prev_a = u, a
                if saved >= max_pairs:
                    break
    return f"OK ({saved:,} clean UltraChat-200k turns, multi_turn={multi_cnt:,} -> {out.name})"


def _download_openhermes_lang_sft(data_dir: Path, max_pairs: int = 25000) -> str:
    """Stream articulate English instruction & explanation turns from teknium/OpenHermes-2.5 (no code/LaTeX)."""
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError:
        return "SKIPPED (install `datasets`: pip install datasets)"

    out = data_dir / "openhermes_lang.jsonl"
    ds = load_dataset("teknium/OpenHermes-2.5", split="train", streaming=True)
    saved = 0
    scanned = 0
    seen_users: set[str] = set()
    with out.open("w", encoding="utf-8") as fout:
        for row in ds:
            scanned += 1
            if saved >= max_pairs or scanned > 250_000:
                break
            cat = str(row.get("category") or "general").strip().lower()
            if any(skip in cat for skip in ("code", "coding", "math", "sql", "json")):
                continue
            convs = row.get("conversations") or []
            if not isinstance(convs, list) or len(convs) < 2:
                continue
            prev_u, prev_a = "", ""
            # Collect human/gpt pairs cleanly skipping optional system message
            turns = [m for m in convs if isinstance(m, dict) and m.get("from") in {"human", "gpt"}]
            for idx in range(0, min(len(turns) - 1, 4), 2):
                if turns[idx].get("from") != "human" or turns[idx + 1].get("from") != "gpt":
                    continue
                u = _clean_chat_text(turns[idx].get("value", ""))
                a = _clean_chat_text(turns[idx + 1].get("value", ""))
                if not (6 <= len(u) <= 150 and 16 <= len(a) <= 280):
                    prev_u, prev_a = "", ""
                    continue
                if _is_heavy_latex_or_code(u) or _is_heavy_latex_or_code(a):
                    prev_u, prev_a = "", ""
                    continue
                key = u.lower()
                if key in seen_users:
                    prev_u, prev_a = u, a
                    continue
                seen_users.add(key)
                rec: Dict[str, str] = {"user": u, "assistant": a, "category": f"hermes:{cat[:18]}"}
                if prev_u and prev_a:
                    rec["prev_user"] = prev_u[:80]
                    rec["prev_assistant"] = prev_a[:110]
                fout.write(json.dumps(rec, ensure_ascii=True) + "\n")
                saved += 1
                prev_u, prev_a = u, a
                if saved >= max_pairs:
                    break
    return f"OK ({saved:,} articulate OpenHermes-2.5 English turns -> {out.name})"


def _download_slimorca_verbal_sft(data_dir: Path, max_pairs: int = 20000) -> str:
    """Stream step-by-step verbal reasoning & explanation turns from Open-Orca/SlimOrca-Dedup (zero LaTeX/code)."""
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError:
        return "SKIPPED (install `datasets`: pip install datasets)"

    out = data_dir / "slimorca_verbal.jsonl"
    ds = None
    for hf_repo in ("Open-Orca/SlimOrca-Dedup", "Open-Orca/SlimOrca"):
        try:
            ds = load_dataset(hf_repo, split="train", streaming=True)
            break
        except Exception:
            continue
    if ds is None:
        return "FAILED (could not load SlimOrca from HuggingFace)"

    saved = 0
    scanned = 0
    seen_users: set[str] = set()
    with out.open("w", encoding="utf-8") as fout:
        for row in ds:
            scanned += 1
            if saved >= max_pairs or scanned > 220_000:
                break
            convs = row.get("conversations") or []
            if not isinstance(convs, list):
                continue
            turns = [m for m in convs if isinstance(m, dict) and m.get("from") in {"human", "gpt"}]
            if len(turns) < 2 or turns[0].get("from") != "human" or turns[1].get("from") != "gpt":
                continue
            u = _clean_chat_text(turns[0].get("value", ""))
            a = _clean_chat_text(turns[1].get("value", ""))
            if not (10 <= len(u) <= 155 and 24 <= len(a) <= 280):
                continue
            if _is_heavy_latex_or_code(u) or _is_heavy_latex_or_code(a):
                continue
            key = u.lower()
            if key in seen_users:
                continue
            seen_users.add(key)
            fout.write(json.dumps({"user": u, "assistant": a, "category": "verbal_reasoning"}, ensure_ascii=True) + "\n")
            saved += 1
    return f"OK ({saved:,} clean SlimOrca verbal reasoning turns -> {out.name})"


def _download_squad_mem_sft(data_dir: Path, max_pairs: int = 20000) -> str:
    """Stream TRAIN-ONLY reading-comprehension triples from rajpurkar/squad for <MEM> grounding (ZERO val/test leak!)."""
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError:
        return "SKIPPED (install `datasets`: pip install datasets)"

    out = data_dir / "squad_mem_sft.jsonl"
    ds = load_dataset("rajpurkar/squad", split="train", streaming=True)
    saved = 0
    seen_q: set[str] = set()
    with out.open("w", encoding="utf-8") as fout:
        for row in ds:
            if saved >= max_pairs:
                break
            ctx = _clean_chat_text(row.get("context", ""))
            q = _clean_chat_text(row.get("question", ""))
            ans_dict = row.get("answers") or {}
            ans_texts = ans_dict.get("text") if isinstance(ans_dict, dict) else []
            if not ctx or not q or not ans_texts:
                continue
            a = _clean_chat_text(ans_texts[0])
            if not (6 <= len(q) <= 140 and 2 <= len(a) <= 120):
                continue
            if _is_heavy_latex_or_code(ctx) or _is_heavy_latex_or_code(q):
                continue
            # Extract the exact sentence containing the answer so <MEM> fits cleanly inside 140 chars!
            pos = ctx.lower().find(a.lower())
            if pos >= 0:
                lo = max(0, pos - 65)
                hi = min(len(ctx), pos + len(a) + 75)
                snippet = ctx[lo:hi].strip()
            else:
                snippet = ctx[:140].strip()
            key = q.lower()
            if key in seen_q:
                continue
            seen_q.add(key)
            fout.write(
                json.dumps(
                    {"user": q, "assistant": a, "mem_context": snippet[:150], "category": "squad_mem"},
                    ensure_ascii=True,
                )
                + "\n"
            )
            saved += 1
    return f"OK ({saved:,} TRAIN-ONLY SQuAD <MEM> grounding triples -> {out.name})"


def _download_smoltalk_sft(data_dir: Path, max_pairs: int = 35000) -> str:
    """Stream clean short conversational QA turns from HuggingFaceTB/smol-smoltalk."""
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError:
        return "SKIPPED (install `datasets`: pip install datasets)"

    out = data_dir / "smoltalk_sft.jsonl"
    ds = load_dataset("HuggingFaceTB/smol-smoltalk", split="train", streaming=True)
    saved = 0
    everyday = 0
    scanned = 0
    seen_pairs: set[Tuple[str, str]] = set()
    user_counts: Dict[str, int] = {}

    with out.open("w", encoding="utf-8") as fout:
        for row in ds:
            scanned += 1
            if saved >= max_pairs or scanned > 350_000:
                break
            msgs = row.get("messages") or []
            src = str(row.get("source") or "smoltalk").strip()
            is_everyday = "everyday" in src.lower() or "convers" in src.lower()
            if not isinstance(msgs, list) or len(msgs) < 2:
                continue

            # Extract clean consecutive (user, assistant) turns preserving multi-turn anchors (ZERO orphan turns!)
            limit_turns = len(msgs) - 1 if is_everyday else min(len(msgs) - 1, 2)
            prev_u, prev_a = "", ""
            turn_num = 0
            for idx in range(limit_turns):
                m_u, m_a = msgs[idx], msgs[idx + 1]
                if not (isinstance(m_u, dict) and isinstance(m_a, dict)):
                    continue
                if m_u.get("role") != "user" or m_a.get("role") != "assistant":
                    continue
                u = _clean_chat_text(m_u.get("content", ""))
                a = _clean_chat_text(m_a.get("content", ""))
                if not (2 <= len(u) <= 120 and 4 <= len(a) <= 220):
                    prev_u, prev_a = "", ""
                    turn_num += 1
                    continue
                if turn_num > 0 and not (prev_u and prev_a):
                    turn_num += 1
                    continue
                u_key = u.lower()
                pair_key = (u_key, a.lower())
                max_u = 8 if len(u) <= 32 else 2
                if pair_key in seen_pairs or user_counts.get(u_key, 0) >= max_u:
                    prev_u, prev_a = u, a
                    turn_num += 1
                    continue
                seen_pairs.add(pair_key)
                user_counts[u_key] = user_counts.get(u_key, 0) + 1
                rec: Dict[str, str] = {"user": u, "assistant": a, "category": src}
                if prev_u and prev_a:
                    rec["prev_user"] = prev_u[:80]
                    rec["prev_assistant"] = prev_a[:110]
                fout.write(json.dumps(rec, ensure_ascii=True) + "\n")
                saved += 1
                if is_everyday:
                    everyday += 1
                prev_u, prev_a = u, a
                turn_num += 1
                if saved >= max_pairs:
                    break
    return f"OK ({saved:,} clean Smol-SmolTalk chat turns, everyday={everyday:,} -> {out.name})"


def _download_dolly15k_sft(data_dir: Path, url: str, max_pairs: int = 10000) -> str:
    """Download Databricks Dolly-15k (100% human-written) and extract clean short standalone QA turns."""
    out = data_dir / "dolly15k_sft.jsonl"
    allowed_cats = {"open_qa", "general_qa", "brainstorming", "creative_writing", "closed_qa"}
    rows_iter = None
    try:
        raw = _http_download(url, timeout=60)
        rows_iter = [json.loads(line) for line in raw.decode("utf-8", errors="ignore").splitlines() if line.strip()]
    except Exception:
        try:
            from datasets import load_dataset  # type: ignore

            rows_iter = load_dataset("databricks/databricks-dolly-15k", split="train", streaming=True)
        except Exception as exc:
            return f"FAILED ({exc})"

    saved = 0
    seen_users: set[str] = set()
    with out.open("w", encoding="utf-8") as fout:
        for row in rows_iter:
            if saved >= max_pairs:
                break
            cat = str(row.get("category") or "general_qa").strip().lower()
            ctx = str(row.get("context") or "").strip()
            if cat not in allowed_cats or ctx:
                continue
            u = _clean_chat_text(row.get("instruction", ""))
            a = _clean_chat_text(row.get("response", ""))
            if not (4 <= len(u) <= 120 and 4 <= len(a) <= 220):
                continue
            key = u.lower()
            if key in seen_users:
                continue
            seen_users.add(key)
            fout.write(json.dumps({"user": u, "assistant": a, "category": cat}, ensure_ascii=True) + "\n")
            saved += 1
    return f"OK ({saved:,} human-written Dolly-15k QA turns -> {out.name})"


def _download_oasst2_sft(data_dir: Path, max_pairs: int = 12000) -> str:
    """Download OpenAssistant/oasst2 highest-ranked (`rank == 0`) English human dialogues."""
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError:
        return "SKIPPED (install `datasets`: pip install datasets)"

    out = data_dir / "oasst2_sft.jsonl"
    ds = load_dataset("OpenAssistant/oasst2", split="train")
    by_id: Dict[str, dict] = {}
    for row in ds:
        if row.get("lang") == "en" and not row.get("deleted", False):
            by_id[str(row["message_id"])] = row

    saved = 0
    seen_users: set[str] = set()
    with out.open("w", encoding="utf-8") as fout:
        for row in by_id.values():
            if saved >= max_pairs:
                break
            if row.get("role") != "assistant":
                continue
            rank = row.get("rank")
            if rank is not None and int(rank) != 0:
                continue
            parent = by_id.get(str(row.get("parent_id") or ""))
            if parent is None or parent.get("role") != "prompter":
                continue
            u = _clean_chat_text(parent.get("text", ""))
            a = _clean_chat_text(row.get("text", ""))
            if not (2 <= len(u) <= 130 and 4 <= len(a) <= 220):
                continue
            key = u.lower()
            if key in seen_users:
                continue
            seen_users.add(key)
            fout.write(json.dumps({"user": u, "assistant": a, "category": "oasst2_human"}, ensure_ascii=True) + "\n")
            saved += 1
    return f"OK ({saved:,} top-ranked OpenAssistant oasst2 human turns -> {out.name})"


def _download_empathetic_sft(data_dir: Path, max_pairs: int = 12000) -> str:
    """Download real human empathetic & emotional everyday dialogues for warm human-like conversation."""
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError:
        return "SKIPPED (install `datasets`: pip install datasets)"

    out = data_dir / "empathetic_sft.jsonl"
    ds = None
    for hf_name in ("Estwld/empathetic_dialogues_llm", "empathetic_dialogues", "daily_dialog"):
        try:
            ds = load_dataset(hf_name, split="train", streaming=True)
            break
        except Exception:
            continue
    if ds is None:
        return "FAILED (could not load empathetic_dialogues from HuggingFace)"

    saved = 0
    seen_pairs: set[Tuple[str, str]] = set()
    user_counts: Dict[str, int] = {}
    with out.open("w", encoding="utf-8") as fout:
        for row in ds:
            if saved >= max_pairs:
                break
            emotion = str(row.get("emotion") or row.get("context") or "empathetic").strip()[:24]
            # Handle conversation-list format (`conversations` / `messages` / `dialog`)
            convs = row.get("conversations") or row.get("messages") or row.get("dialog")
            pairs: List[Tuple[str, str]] = []
            if isinstance(convs, list) and len(convs) >= 2:
                if isinstance(convs[0], dict):
                    for idx in range(0, len(convs) - 1, 2):
                        pairs.append((str(convs[idx].get("content", "")), str(convs[idx + 1].get("content", ""))))
                elif isinstance(convs[0], str):
                    for idx in range(0, len(convs) - 1, 2):
                        pairs.append((str(convs[idx]), str(convs[idx + 1])))
            elif row.get("prompt") and row.get("utterance"):
                pairs.append((str(row["prompt"]), str(row["utterance"])))

            prev_u, prev_a = "", ""
            for p_idx, (raw_u, raw_a) in enumerate(pairs):
                u = _clean_chat_text(raw_u.replace("_comma_", ","))
                a = _clean_chat_text(raw_a.replace("_comma_", ","))
                if not (3 <= len(u) <= 130 and 4 <= len(a) <= 220):
                    prev_u, prev_a = "", ""
                    continue
                # Never emit orphaned mid-dialogue turns without their preceding context!
                if p_idx > 0 and not (prev_u and prev_a):
                    continue
                u_key = u.lower()
                pair_key = (u_key, a.lower())
                max_u = 8 if len(u) <= 32 else 2
                if pair_key in seen_pairs or user_counts.get(u_key, 0) >= max_u:
                    prev_u, prev_a = u, a
                    continue
                seen_pairs.add(pair_key)
                user_counts[u_key] = user_counts.get(u_key, 0) + 1
                rec: Dict[str, str] = {"user": u, "assistant": a, "category": f"empathy:{emotion}"}
                if prev_u and prev_a:
                    rec["prev_user"] = prev_u[:80]
                    rec["prev_assistant"] = prev_a[:110]
                fout.write(json.dumps(rec, ensure_ascii=True) + "\n")
                saved += 1
                prev_u, prev_a = u, a
                if saved >= max_pairs:
                    break
    return f"OK ({saved:,} warm human empathetic dialogue turns -> {out.name})"


def _parse_dialog_turns(raw_turns) -> List[str]:
    """Normalize either native list[str] (`OpenRL/daily_dialog`) or numpy-printed string array (`anezatra/dailydialog`)."""
    if isinstance(raw_turns, list):
        return [str(t) for t in raw_turns if str(t).strip()]
    if isinstance(raw_turns, str):
        s = raw_turns.strip()
        # Handle Python/numpy printed list-of-strings: "['Say , Jim ... '\n ' You know ...']"
        quoted = re.findall(r"'(.*?)'|\"(.*?)\"", s, flags=re.DOTALL)
        parsed = [(a or b).strip() for a, b in quoted if (a or b).strip()]
        if len(parsed) >= 2:
            return parsed
    return []


def _download_daily_dialog_sft(data_dir: Path, max_pairs: int = 12000) -> str:
    """Download real human everyday conversations (DailyDialog Parquet mirror — greetings, age, hobbies, daily life)."""
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError:
        return "SKIPPED (install `datasets`: pip install datasets)"

    out = data_dir / "daily_dialog_chat.jsonl"
    ds = None
    last_err = ""
    for hf_repo in (
        "OpenRL/daily_dialog",
        "roskoN/dailydialog",
        "ConvLab/dailydialog",
        "li2017dailydialog/daily_dialog",
        "anezatra/dailydialog",
    ):
        try:
            ds = load_dataset(hf_repo, split="train", streaming=True)
            break
        except Exception as exc:
            last_err = str(exc)
            continue
    if ds is None:
        return f"FAILED (could not load DailyDialog Parquet: {last_err[:120]})"

    saved = 0
    seen_pairs: set[Tuple[str, str]] = set()
    user_counts: Dict[str, int] = {}
    with out.open("w", encoding="utf-8") as fout:
        for row in ds:
            if saved >= max_pairs:
                break
            turns = _parse_dialog_turns(row.get("dialog") or row.get("utterances") or row.get("utterance"))
            if len(turns) < 2:
                continue
            prev_u, prev_a = "", ""
            for idx in range(0, len(turns) - 1, 2):
                raw_u = str(turns[idx]).replace(" ,", ",").replace(" .", ".").replace(" ?", "?").replace(" !", "!").replace(" '", "'")
                raw_a = str(turns[idx + 1]).replace(" ,", ",").replace(" .", ".").replace(" ?", "?").replace(" !", "!").replace(" '", "'")
                u = _clean_chat_text(raw_u)
                a = _clean_chat_text(raw_a)
                if not (2 <= len(u) <= 110 and 3 <= len(a) <= 180):
                    prev_u, prev_a = "", ""
                    continue
                # Preserve natural turn continuity: mid-dialogue turns MUST carry their preceding context!
                if idx > 0 and not (prev_u and prev_a):
                    continue
                u_key = u.lower()
                pair_key = (u_key, a.lower())
                max_u = 8 if len(u) <= 32 else 2
                if pair_key in seen_pairs or user_counts.get(u_key, 0) >= max_u:
                    prev_u, prev_a = u, a
                    continue
                seen_pairs.add(pair_key)
                user_counts[u_key] = user_counts.get(u_key, 0) + 1
                rec: Dict[str, str] = {"user": u, "assistant": a, "category": "daily_dialog"}
                if prev_u and prev_a:
                    rec["prev_user"] = prev_u[:80]
                    rec["prev_assistant"] = prev_a[:110]
                fout.write(json.dumps(rec, ensure_ascii=True) + "\n")
                saved += 1
                prev_u, prev_a = u, a
                if saved >= max_pairs:
                    break
    return f"OK ({saved:,} real human DailyDialog everyday turns -> {out.name})"


def _download_everyday_chat_sft(data_dir: Path, max_pairs: int = 5000) -> str:
    """Download HuggingFaceTB everyday-conversations (designed specifically for small models like SmolLM)."""
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError:
        return "SKIPPED (install `datasets`: pip install datasets)"

    out = data_dir / "everyday_chat.jsonl"
    ds = None
    for split_name in ("train_sft", "train"):
        try:
            ds = load_dataset("HuggingFaceTB/everyday-conversations-llama3.1-2k", split=split_name, streaming=True)
            break
        except Exception:
            continue
    if ds is None:
        return "FAILED (could not load everyday-conversations-llama3.1-2k)"

    saved = 0
    seen_pairs: set[Tuple[str, str]] = set()
    user_counts: Dict[str, int] = {}
    with out.open("w", encoding="utf-8") as fout:
        for row in ds:
            if saved >= max_pairs:
                break
            msgs = row.get("messages") or []
            if not isinstance(msgs, list) or len(msgs) < 2:
                continue
            prev_u, prev_a = "", ""
            turn_num = 0
            for idx in range(len(msgs) - 1):
                if msgs[idx].get("role") == "user" and msgs[idx + 1].get("role") == "assistant":
                    u = _clean_chat_text(msgs[idx].get("content", ""))
                    a = _clean_chat_text(msgs[idx + 1].get("content", ""))
                    if not (2 <= len(u) <= 120 and 4 <= len(a) <= 200):
                        prev_u, prev_a = "", ""
                        turn_num += 1
                        continue
                    if turn_num > 0 and not (prev_u and prev_a):
                        turn_num += 1
                        continue
                    u_key = u.lower()
                    pair_key = (u_key, a.lower())
                    max_u = 8 if len(u) <= 32 else 2
                    if pair_key in seen_pairs or user_counts.get(u_key, 0) >= max_u:
                        prev_u, prev_a = u, a
                        turn_num += 1
                        continue
                    seen_pairs.add(pair_key)
                    user_counts[u_key] = user_counts.get(u_key, 0) + 1
                    rec: Dict[str, str] = {"user": u, "assistant": a, "category": "everyday"}
                    if prev_u and prev_a:
                        rec["prev_user"] = prev_u[:80]
                        rec["prev_assistant"] = prev_a[:110]
                    fout.write(json.dumps(rec, ensure_ascii=True) + "\n")
                    saved += 1
                    prev_u, prev_a = u, a
                    turn_num += 1
                    if saved >= max_pairs:
                        break
    return f"OK ({saved:,} natural everyday-conversation turns -> {out.name})"


def _download_no_robots_sft(data_dir: Path, max_pairs: int = 6000) -> str:
    """Download HuggingFaceH4/no_robots (100% human-written InstructGPT-style chat & Q&A dialogues)."""
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError:
        return "SKIPPED (install `datasets`: pip install datasets)"

    out = data_dir / "no_robots_chat.jsonl"
    ds = load_dataset("HuggingFaceH4/no_robots", split="train", streaming=True)
    saved = 0
    seen_pairs: set[Tuple[str, str]] = set()
    user_counts: Dict[str, int] = {}
    with out.open("w", encoding="utf-8") as fout:
        for row in ds:
            if saved >= max_pairs:
                break
            msgs = row.get("messages") or []
            if not isinstance(msgs, list) or len(msgs) < 2:
                continue
            prev_u, prev_a = "", ""
            turn_num = 0
            for idx in range(len(msgs) - 1):
                if msgs[idx].get("role") == "user" and msgs[idx + 1].get("role") == "assistant":
                    u = _clean_chat_text(msgs[idx].get("content", ""))
                    a = _clean_chat_text(msgs[idx + 1].get("content", ""))
                    if not (3 <= len(u) <= 130 and 4 <= len(a) <= 220):
                        prev_u, prev_a = "", ""
                        turn_num += 1
                        continue
                    if turn_num > 0 and not (prev_u and prev_a):
                        turn_num += 1
                        continue
                    u_key = u.lower()
                    pair_key = (u_key, a.lower())
                    max_u = 6 if len(u) <= 32 else 2
                    if pair_key in seen_pairs or user_counts.get(u_key, 0) >= max_u:
                        prev_u, prev_a = u, a
                        turn_num += 1
                        continue
                    seen_pairs.add(pair_key)
                    user_counts[u_key] = user_counts.get(u_key, 0) + 1
                    cat = str(row.get("category") or "no_robots").lower()[:24]
                    rec: Dict[str, str] = {"user": u, "assistant": a, "category": cat}
                    if prev_u and prev_a:
                        rec["prev_user"] = prev_u[:80]
                        rec["prev_assistant"] = prev_a[:110]
                    fout.write(json.dumps(rec, ensure_ascii=True) + "\n")
                    saved += 1
                    prev_u, prev_a = u, a
                    turn_num += 1
                    if saved >= max_pairs:
                        break
    return f"OK ({saved:,} human-written No-Robots chat turns -> {out.name})"


def _extract_python_code_block(raw: str, max_chars: int = 440, max_lines: int = 20) -> str:
    """Extract clean AST-validated Python `def ...` function preserving newlines & 4-space indentation."""
    text = str(raw).strip()
    fences = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    candidates = fences if fences else [text]
    for cand in candidates:
        code = cand.replace("\r\n", "\n").strip()
        if not code or "def " not in code:
            continue
        if not all(ch in "\n\t" or (32 <= ord(ch) < 127) for ch in code):
            continue
        lines = [ln.replace("\t", "    ").rstrip() for ln in code.splitlines()]
        while lines and not lines[0].strip():
            lines.pop(0)
        while lines and not lines[-1].strip():
            lines.pop()
        code = "\n".join(lines)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(code, mode="exec")
        except SyntaxError:
            continue
        # If the whole block fits cleanly, return it directly
        if 16 <= len(code) <= max_chars and len(lines) <= max_lines:
            return code
        # Otherwise cleanly extract the first compact top-level `def ...` function via AST!
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.lineno and node.end_lineno:
                fn_lines = lines[node.lineno - 1 : node.end_lineno]
                fn_src = "\n".join(fn_lines).strip()
                if 16 <= len(fn_src) <= max_chars and len(fn_lines) <= max_lines:
                    return fn_src
    return ""


def _extract_boxed_answer(text: str) -> str:
    """Extract the final `\\boxed{...}` content cleanly even with nested braces like `\\boxed{\\frac{3}{4}}`."""
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return ""
    i = idx + len("\\boxed{")
    depth = 1
    out: List[str] = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
            out.append(ch)
        elif ch == "}":
            depth -= 1
            if depth > 0:
                out.append(ch)
        else:
            out.append(ch)
        i += 1
    ans = " ".join("".join(out).split()).strip()
    if ans.startswith("$") and ans.endswith("$") and len(ans) >= 2:
        ans = ans[1:-1].strip()
    return ans.replace(",", "") if re.fullmatch(r"-?\d+(?:,\d+)+(?:\.\d+)?", ans) else ans


def _extract_python_pot_from_solution(text: str, max_chars: int = 180) -> str:
    """Extract a safe, compact, AST-validated executable Python Program-of-Thoughts snippet from TIR math solutions."""
    fences = re.findall(r"```(?:python|py)?\s*\n(.*?)```", str(text), flags=re.DOTALL | re.IGNORECASE)
    if not fences:
        return ""
    forbidden = ("import os", "import sys", "subprocess", "open(", "eval(", "exec(", "__", "pathlib", "socket", "urllib", "sympy")
    for raw_block in fences:
        blk = raw_block.replace("\r\n", "\n").strip()
        if not blk or len(blk) > max_chars + 40:
            continue
        low = blk.lower()
        if any(bad in low for bad in forbidden):
            continue
        lines = [ln.strip() for ln in blk.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        # Drop pure `import math` lines (sandbox provides math functions directly)
        lines = [ln for ln in lines if not ln.startswith("import ") and not ln.startswith("from ")]
        if not lines or len(lines) > 6:
            continue
        # Normalize final `print(expr)` into `ans = expr` so eval_pot_python captures it cleanly!
        last = lines[-1]
        m_pr = re.fullmatch(r"print\((.+)\)", last)
        if m_pr:
            lines[-1] = f"ans = {m_pr.group(1).strip()}"
        elif "=" not in last:
            lines[-1] = f"ans = {last}"
        joined = "; ".join(lines)
        if len(joined) > max_chars:
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                ast.parse(joined, mode="exec")
        except SyntaxError:
            continue
        return joined
    return ""


def _extract_gsm8k_pot(raw_steps: str) -> str:
    """Extract executable Program-of-Thoughts Python lines from GSM8K `<<expr=val>>` annotations."""
    annots = re.findall(r"<<([^>=]+)=([^>]+)>>", raw_steps)
    if not annots or len(annots) > 5:
        return ""
    py_lines: List[str] = []
    for idx, (lhs, _) in enumerate(annots):
        expr = lhs.strip().replace("^", "**")
        if not re.fullmatch(r"[\d.\s\+\-\*\/\(\)]+", expr):
            return ""
        var = "ans" if idx == len(annots) - 1 else f"s{idx + 1}"
        py_lines.append(f"{var} = {expr}")
    return "; ".join(py_lines)


def _download_gsm8k_sft(data_dir: Path, max_pairs: int = 7500) -> str:
    """Download OpenAI GSM8K train split (step-by-step + executable Program-of-Thoughts `<PY>`!)."""
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError:
        return "SKIPPED (install `datasets`: pip install datasets)"

    out = data_dir / "gsm8k_train.jsonl"
    ds = load_dataset("openai/gsm8k", "main", split="train")
    saved = 0
    with out.open("w", encoding="utf-8") as fout:
        for row in ds:
            if saved >= max_pairs:
                break
            q = " ".join(str(row.get("question", "")).split()).strip()
            raw_a = str(row.get("answer", "")).strip()
            if not q or "####" not in raw_a:
                continue
            steps_part, final_num = raw_a.rsplit("####", 1)
            pot_py = _extract_gsm8k_pot(steps_part)
            steps_clean = re.sub(r"<<[^>]+>>", "", steps_part)
            steps_clean = " ".join(steps_clean.split()).strip()
            final_clean = final_num.strip().replace(",", "")
            if not steps_clean or not final_clean:
                continue
            fout.write(
                json.dumps(
                    {
                        "question": q[:260],
                        "steps": steps_clean[:280],
                        "pot": pot_py[:160],
                        "answer": final_clean[:32],
                        "category": "gsm8k",
                    },
                    ensure_ascii=True,
                )
                + "\n"
            )
            saved += 1
    return f"OK ({saved:,} step-by-step + PoT GSM8K math problems -> {out.name})"


def _download_metamath_sft(data_dir: Path, max_pairs: int = 50000) -> str:
    """Stream clean MetaMathQA (GSM8K + MATH augmented train branches) with robust answer parsing."""
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError:
        return "SKIPPED (install `datasets`: pip install datasets)"

    out = data_dir / "metamath_sft.jsonl"
    ds = load_dataset("meta-math/MetaMathQA", split="train", streaming=True)
    saved = 0
    seen: set[str] = set()
    with out.open("w", encoding="utf-8") as fout:
        for row in ds:
            if saved >= max_pairs:
                break
            q = " ".join(str(row.get("query", "")).split()).strip()
            resp = str(row.get("response", "")).strip()
            qtype = str(row.get("type", "math")).lower()
            if not q or not resp or not (15 <= len(q) <= 240):
                continue
            if not all(32 <= ord(ch) < 127 or ch in "\n\r\t" for ch in q + resp):
                continue
            steps_clean = ""
            ans_clean = ""
            if "The answer is:" in resp:
                steps_raw, ans_raw = resp.rsplit("The answer is:", 1)
                steps_clean = " ".join(steps_raw.split()).strip()
                ans_lines = [ln.strip() for ln in ans_raw.strip().splitlines() if ln.strip()]
                if ans_lines:
                    ans_clean = ans_lines[0].rstrip(".").strip()
            if not ans_clean:
                boxed = _extract_boxed_answer(resp)
                if boxed:
                    ans_clean = boxed
                    steps_clean = " ".join(resp.split()).strip()
            if ans_clean.startswith("$") and ans_clean.endswith("$") and len(ans_clean) >= 2:
                ans_clean = ans_clean[1:-1].strip()
            if re.fullmatch(r"-?\d+(?:,\d+)+(?:\.\d+)?", ans_clean):
                ans_clean = ans_clean.replace(",", "")
            if not (10 <= len(steps_clean) <= 340 and 1 <= len(ans_clean) <= 36):
                continue
            key = q.lower()
            if key in seen:
                continue
            seen.add(key)
            cat = "metamath_math" if "math" in qtype else "metamath_gsm8k"
            diff = 2 if "math" in qtype else 1
            fout.write(
                json.dumps(
                    {
                        "question": q,
                        "steps": steps_clean,
                        "pot": "",
                        "answer": ans_clean,
                        "category": cat,
                        "difficulty": diff,
                    },
                    ensure_ascii=True,
                )
                + "\n"
            )
            saved += 1
    return f"OK ({saved:,} MetaMathQA GSM8K+MATH problems -> {out.name})"


def _download_orca_math_sft(data_dir: Path, max_pairs: int = 35000) -> str:
    """Stream concise step-by-step Microsoft Orca-Math word problems with clean final-answer extraction."""
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError:
        return "SKIPPED (install `datasets`: pip install datasets)"

    out = data_dir / "orca_math_sft.jsonl"
    ds = load_dataset("microsoft/orca-math-word-problems-200k", split="train", streaming=True)
    saved = 0
    seen: set[str] = set()
    with out.open("w", encoding="utf-8") as fout:
        for row in ds:
            if saved >= max_pairs:
                break
            q = " ".join(str(row.get("question", "")).split()).strip()
            raw_a = str(row.get("answer", "")).strip()
            if not q or not raw_a or not (15 <= len(q) <= 230):
                continue
            if not all(32 <= ord(ch) < 127 or ch in "\n\r\t" for ch in q + raw_a):
                continue
            clean_steps = " ".join(raw_a.split()).strip()
            if not (16 <= len(clean_steps) <= 340):
                continue
            # Clean priority extraction: \boxed{} -> "The answer is ..." / "####" -> last numeric token
            final_ans = _extract_boxed_answer(raw_a)
            if not final_ans and "####" in raw_a:
                final_ans = raw_a.rsplit("####", 1)[-1].strip().replace(",", "")
            if not final_ans:
                m_ans = re.search(
                    r"(?:the\s+(?:final\s+)?answer\s+is|equals|is\s+equal\s+to)\s*[:$]?\s*(-?\d+(?:,\d+)*(?:\.\d+)?)",
                    clean_steps[-120:],
                    flags=re.IGNORECASE,
                )
                if m_ans:
                    final_ans = m_ans.group(1).replace(",", "")
            if not final_ans:
                nums = re.findall(r"-?\d+(?:,\d+)*(?:\.\d+)?", clean_steps[-80:])
                if not nums:
                    continue
                final_ans = nums[-1].replace(",", "")
            if not (1 <= len(final_ans) <= 32):
                continue
            key = q.lower()
            if key in seen:
                continue
            seen.add(key)
            fout.write(
                json.dumps(
                    {
                        "question": q,
                        "steps": clean_steps,
                        "pot": "",
                        "answer": final_ans[:32],
                        "category": "orca_math",
                        "difficulty": 1,
                    },
                    ensure_ascii=True,
                )
                + "\n"
            )
            saved += 1
    return f"OK ({saved:,} Orca-Math word problems -> {out.name})"


def _download_hendrycks_math_train(data_dir: Path, max_pairs: int = 7500) -> str:
    """
    Download Competition MATH **TRAIN SPLIT ONLY** (7,500 problems across 7 subjects, Level 1..5).
    STRICT ANTI-CONTAMINATION: NEVER touches `split='test'` (where HuggingFaceH4/MATH-500 comes from!).
    """
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError:
        return "SKIPPED (install `datasets`: pip install datasets)"

    out = data_dir / "hendrycks_math_train.jsonl"
    rows_iter: List[dict] = []
    loaded_src = ""
    for repo_id, subconfigs in (
        ("DigitalLearningGmbH/MATH-lighteval", [None]),
        ("hendrycks/competition_math", [None]),
        (
            "EleutherAI/hendrycks_math",
            [
                "algebra",
                "counting_and_probability",
                "geometry",
                "intermediate_algebra",
                "number_theory",
                "prealgebra",
                "precalculus",
            ],
        ),
    ):
        try:
            collected: List[dict] = []
            for sub in subconfigs:
                ds_part = load_dataset(repo_id, sub, split="train") if sub else load_dataset(repo_id, split="train")
                for r in ds_part:
                    collected.append(dict(r))
            if collected:
                rows_iter = collected
                loaded_src = repo_id
                break
        except Exception:
            continue
    if not rows_iter:
        return "FAILED (could not load Hendrycks MATH train split from HuggingFace)"

    saved = 0
    seen: set[str] = set()
    with out.open("w", encoding="utf-8") as fout:
        for row in rows_iter:
            if saved >= max_pairs:
                break
            q = " ".join(str(row.get("problem") or row.get("question") or "").split()).strip()
            sol = str(row.get("solution") or row.get("answer") or "").strip()
            if not q or not sol or not (10 <= len(q) <= 260):
                continue
            if not all(32 <= ord(ch) < 127 or ch in "\n\r\t" for ch in q + sol):
                continue
            ans = _extract_boxed_answer(sol)
            if not ans or not (1 <= len(ans) <= 36):
                continue
            steps_clean = " ".join(sol.split()).strip()
            if len(steps_clean) > 360:
                steps_clean = steps_clean[:357].rstrip() + "..."
            lvl_str = str(row.get("level") or "Level 2")
            m_lvl = re.search(r"(\d)", lvl_str)
            diff = max(1, min(5, int(m_lvl.group(1)))) if m_lvl else 2
            subj = str(row.get("type") or row.get("subject") or "math").lower().replace(" ", "_")[:20]
            key = q.lower()
            if key in seen:
                continue
            seen.add(key)
            fout.write(
                json.dumps(
                    {
                        "question": q,
                        "steps": steps_clean,
                        "pot": "",
                        "answer": ans,
                        "category": f"hendrycks_{subj}",
                        "difficulty": diff,
                    },
                    ensure_ascii=True,
                )
                + "\n"
            )
            saved += 1
    return f"OK ({saved:,} Competition MATH TRAIN-ONLY problems [{loaded_src}] -> {out.name})"


def _download_numina_math_sft(data_dir: Path, max_pairs: int = 25000) -> str:
    """
    Stream AI-MO/NuminaMath-TIR (Tool-Integrated Python Reasoning) + NuminaMath-CoT fallback.
    STRICT ANTI-CONTAMINATION: excludes any test/math500/aime_2024 source rows!
    """
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError:
        return "SKIPPED (install `datasets`: pip install datasets)"

    out = data_dir / "numina_math_sft.jsonl"
    saved = 0
    pot_count = 0
    seen: set[str] = set()
    used_sources: List[str] = []

    with out.open("w", encoding="utf-8") as fout:
        for repo_id, tag_lbl in (("AI-MO/NuminaMath-TIR", "numina_tir"), ("AI-MO/NuminaMath-CoT", "numina_cot")):
            if saved >= max_pairs:
                break
            try:
                ds = load_dataset(repo_id, split="train", streaming=True)
            except Exception:
                continue
            added_here = 0
            scanned = 0
            for row in ds:
                scanned += 1
                if saved >= max_pairs or scanned > 180_000:
                    break
                src_tag = str(row.get("source") or "").lower()
                if any(bad in src_tag for bad in ("test", "math500", "math_500", "aime_2024", "amc_2024")):
                    continue
                q = " ".join(str(row.get("problem") or "").split()).strip()
                sol = str(row.get("solution") or "").strip()
                if not q or not sol or not (12 <= len(q) <= 250):
                    continue
                if not all(32 <= ord(ch) < 127 or ch in "\n\r\t" for ch in q + sol):
                    continue
                ans = _extract_boxed_answer(sol)
                if not ans or not (1 <= len(ans) <= 36):
                    continue
                pot_py = _extract_python_pot_from_solution(sol, max_chars=180)
                # Strip markdown fences for compact prose steps
                prose = re.sub(r"```.*?```", " ", sol, flags=re.DOTALL)
                steps_clean = " ".join(prose.split()).strip()
                if len(steps_clean) > 340:
                    steps_clean = steps_clean[:337].rstrip() + "..."
                if not pot_py and len(steps_clean) < 12:
                    continue
                key = q.lower()
                if key in seen:
                    continue
                seen.add(key)
                fout.write(
                    json.dumps(
                        {
                            "question": q,
                            "steps": steps_clean or f"py: {pot_py}",
                            "pot": pot_py,
                            "answer": ans,
                            "category": tag_lbl,
                            "difficulty": 2 if pot_py else 3,
                        },
                        ensure_ascii=True,
                    )
                    + "\n"
                )
                saved += 1
                added_here += 1
                if pot_py:
                    pot_count += 1
            if added_here > 0:
                used_sources.append(f"{tag_lbl}:{added_here:,}")
    return f"OK ({saved:,} NuminaMath problems [with executable PoT={pot_count:,}; {', '.join(used_sources)}] -> {out.name})"


def _download_svamp_asdiv_sft(data_dir: Path, max_pairs: int = 4000) -> str:
    """Download SVAMP (train) + ASDiv elementary arithmetic word problems with exact executable equations."""
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError:
        return "SKIPPED (install `datasets`: pip install datasets)"

    out = data_dir / "svamp_asdiv_sft.jsonl"
    saved = 0
    seen: set[str] = set()
    used: List[str] = []

    with out.open("w", encoding="utf-8") as fout:
        # 1. ChilleD/SVAMP train split ONLY (700 crisp arithmetic word problems with exact Equation!)
        try:
            ds_sv = load_dataset("ChilleD/SVAMP", split="train")
            sv_n = 0
            for row in ds_sv:
                if saved >= max_pairs:
                    break
                body = str(row.get("Body") or "").strip()
                ques = str(row.get("Question") or "").strip()
                q = " ".join(f"{body} {ques}".split()).strip()
                ans = str(row.get("Answer") or "").strip()
                eq = str(row.get("Equation") or "").strip()
                if not q or not ans or len(q) > 240:
                    continue
                # Normalize SVAMP equation into executable Python `ans = ...` if purely arithmetic
                pot = ""
                if eq and re.fullmatch(r"[\d.\s\+\-\*\/\(\)]+", eq):
                    pot = f"ans = {eq}"
                if re.fullmatch(r"-?\d+\.0", ans):
                    ans = ans[:-2]
                key = q.lower()
                if key in seen:
                    continue
                seen.add(key)
                steps = f"Compute {eq} = {ans}." if eq else f"The arithmetic result is {ans}."
                fout.write(
                    json.dumps(
                        {
                            "question": q,
                            "steps": steps,
                            "pot": pot,
                            "answer": ans[:32],
                            "category": "svamp",
                            "difficulty": 1,
                        },
                        ensure_ascii=True,
                    )
                    + "\n"
                )
                saved += 1
                sv_n += 1
            if sv_n:
                used.append(f"SVAMP:{sv_n:,}")
        except Exception:
            pass

        # 2. EleutherAI/asdiv (elementary school word problems with exact arithmetic formula!)
        try:
            ds_as = load_dataset("EleutherAI/asdiv", split="validation")
            as_n = 0
            for row in ds_as:
                if saved >= max_pairs:
                    break
                body = str(row.get("body") or "").strip()
                ques = str(row.get("question") or "").strip()
                q = " ".join(f"{body} {ques}".split()).strip()
                raw_ans = str(row.get("answer") or "").strip()
                formula = str(row.get("formula") or "").strip()
                if not q or not raw_ans or len(q) > 240:
                    continue
                # ASDiv answers look like "9 (apples)" -> extract crisp leading value
                ans = raw_ans.split("(")[0].strip().replace(",", "")
                if not re.fullmatch(r"-?\d+(?:\.\d+)?(?:/\d+)?", ans):
                    continue
                pot = ""
                if "=" in formula:
                    lhs = formula.split("=", 1)[0].strip()
                    if lhs and re.fullmatch(r"[\d.\s\+\-\*\/\(\)]+", lhs):
                        pot = f"ans = {lhs}"
                key = q.lower()
                if key in seen:
                    continue
                seen.add(key)
                steps = f"Formula: {formula}. So the answer is {ans}." if formula else f"Result is {ans}."
                fout.write(
                    json.dumps(
                        {
                            "question": q,
                            "steps": steps,
                            "pot": pot,
                            "answer": ans[:32],
                            "category": "asdiv",
                            "difficulty": 1,
                        },
                        ensure_ascii=True,
                    )
                    + "\n"
                )
                saved += 1
                as_n += 1
            if as_n:
                used.append(f"ASDiv:{as_n:,}")
        except Exception:
            pass
    return f"OK ({saved:,} arithmetic word problems [{', '.join(used)}] -> {out.name})"


def _download_code_alpaca_sft(data_dir: Path, max_pairs: int = 12000) -> str:
    """Download clean explained Python coding instructions & multi-line AST-validated solutions."""
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError:
        return "SKIPPED (install `datasets`: pip install datasets)"

    out = data_dir / "python_code_sft.jsonl"
    ds = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train", streaming=True)
    saved = 0
    seen: set[str] = set()
    with out.open("w", encoding="utf-8") as fout:
        for row in ds:
            if saved >= max_pairs:
                break
            inst = " ".join(str(row.get("instruction", "")).split()).strip()
            code = _extract_python_code_block(str(row.get("output", "")))
            if not inst or not code or not (10 <= len(inst) <= 180):
                continue
            key = inst.lower()
            if key in seen:
                continue
            seen.add(key)
            fout.write(json.dumps({"instruction": inst, "code": code, "source": "Code-Alpaca"}, ensure_ascii=True) + "\n")
            saved += 1
    return f"OK ({saved:,} AST-verified multi-line Python tasks -> {out.name})"


def _download_magicoder_python_sft(data_dir: Path, max_pairs: int = 25000) -> str:
    """Stream clean AST-validated multi-line Python functions from Magicoder-OSS + Evol-Code (~15-20 MB)."""
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError:
        return "SKIPPED (install `datasets`: pip install datasets)"

    out = data_dir / "magicoder_python_sft.jsonl"
    sources = (
        ("ise-uiuc/Magicoder-OSS-Instruct-75K", "problem", "solution", "lang", "Magicoder-OSS"),
        ("nickrosh/Evol-Instruct-Code-80k-v1", "instruction", "output", None, "Evol-Code"),
        ("TokenBender/code_instructions_122k_alpaca_style", "instruction", "output", None, "CodeInst-122k"),
    )

    saved = 0
    seen: set[str] = set()
    used_sources: List[str] = []
    with out.open("w", encoding="utf-8") as fout:
        for hf_id, qf, af, lang_f, lbl in sources:
            if saved >= max_pairs:
                break
            try:
                ds = load_dataset(hf_id, split="train", streaming=True)
            except Exception:
                continue
            added_here = 0
            for row in ds:
                if saved >= max_pairs:
                    break
                if lang_f is not None:
                    lv = str(row.get(lang_f, "")).strip().lower()
                    if lv and lv not in {"python", "py"}:
                        continue
                raw_inst = " ".join(str(row.get(qf, "")).split()).strip()
                raw_sol = str(row.get(af, ""))
                if not raw_inst or len(raw_inst) < 12 or len(raw_inst) > 1200:
                    continue
                if not all(32 <= ord(ch) < 127 for ch in raw_inst[:240]):
                    continue
                code = _extract_python_code_block(raw_sol, max_chars=440, max_lines=20)
                if not code:
                    continue
                # Keep crisp 1-2 sentence instruction summary (fits cleanly inside ctx=384!)
                inst = raw_inst[:220].strip()
                key = inst[:90].lower()
                if key in seen:
                    continue
                seen.add(key)
                fout.write(json.dumps({"instruction": inst, "code": code, "source": lbl}, ensure_ascii=True) + "\n")
                saved += 1
                added_here += 1
            if added_here > 0:
                used_sources.append(f"{lbl}:{added_here:,}")
    return f"OK ({saved:,} AST-verified Python functions [{', '.join(used_sources)}] -> {out.name})"

DATASET_FALLBACK_URLS: Dict[str, str] = {
    "aifeynman": "https://raw.githubusercontent.com/florianBachinger/FeynmanEquations-Python-JDIQ/main/generate/src/FeynmanEquations.csv",
}

# ARC-AGI standard 10-color RGB palette in [0, 1]
_ARC_PALETTE = np.array(
    [
        [0.05, 0.05, 0.05],  # 0: black
        [0.00, 0.45, 0.85],  # 1: blue
        [0.95, 0.25, 0.20],  # 2: red
        [0.18, 0.80, 0.25],  # 3: green
        [0.98, 0.86, 0.05],  # 4: yellow
        [0.65, 0.65, 0.65],  # 5: gray
        [0.94, 0.07, 0.75],  # 6: magenta
        [1.00, 0.52, 0.11],  # 7: orange
        [0.50, 0.85, 1.00],  # 8: sky
        [0.53, 0.05, 0.15],  # 9: maroon
    ],
    dtype=np.float32,
)

# DNA 4-base one-hot RGB color encoding (A, C, G, T)
_DNA_COLORS = {
    "a": np.array([0.95, 0.20, 0.20], dtype=np.float32),
    "c": np.array([0.20, 0.45, 0.95], dtype=np.float32),
    "g": np.array([0.95, 0.82, 0.15], dtype=np.float32),
    "t": np.array([0.20, 0.85, 0.30], dtype=np.float32),
}


def _http_download(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "SOMA/0.4"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def download_real_datasets(data_dir: Path, which: Optional[List[str]] = None) -> Dict[str, str]:
    """
    Download real open datasets into `data_dir`.
    Supports domain presets:
      - `lang_math` (default): ONLY Language Mother + Super-Math Daughter datasets (14 clean datasets)
      - `language`           : ONLY Language Mother datasets (8)
      - `math`               : ONLY Super-Math Daughter datasets (6)
      - `all`                : Full multi-domain scientific + code suite
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    if not which:
        selected = list(LANG_MATH_DATASETS)
    else:
        expanded: List[str] = []
        for token in which:
            t = token.strip().lower()
            if t == "all":
                expanded.extend(DATASET_URLS.keys())
            elif t in {"lang_math", "language_math", "math_lang"}:
                expanded.extend(LANG_MATH_DATASETS)
            elif t == "language":
                expanded.extend(LANGUAGE_DATASETS)
            elif t == "math":
                expanded.extend(MATH_DATASETS)
            elif t:
                expanded.append(t)
        selected = list(dict.fromkeys(expanded))
    from soma.core.progress import LiveProgressBar

    status: Dict[str, str] = {}
    dl_bar = LiveProgressBar("DOWNLOAD", total=max(1, len(selected)), width=18, min_interval=0.1, log_every_non_tty=1, unit="ds")

    for ds_idx, name in enumerate(selected, start=1):
        if name not in DATASET_URLS:
            status[name] = f"unknown dataset '{name}'"
            dl_bar.update(ds_idx, info=f"{name}=unknown", force=True)
            continue
        url = DATASET_URLS[name]
        dl_bar.clear()
        print(f"  [Downloading {ds_idx}/{len(selected)}] {name} <- {url}", flush=True)
        try:
            if name == "daily_dialog":
                status[name] = _download_daily_dialog_sft(data_dir)
                dl_bar.update(ds_idx, info=f"done={name}", force=True)
                continue
            if name == "everyday_chat":
                status[name] = _download_everyday_chat_sft(data_dir)
                dl_bar.update(ds_idx, info=f"done={name}", force=True)
                continue
            if name == "no_robots":
                status[name] = _download_no_robots_sft(data_dir)
                dl_bar.update(ds_idx, info=f"done={name}", force=True)
                continue
            if name == "smoltalk":
                status[name] = _download_smoltalk_sft(data_dir)
                dl_bar.update(ds_idx, info=f"done={name}", force=True)
                continue
            if name == "dolly":
                status[name] = _download_dolly15k_sft(data_dir, url)
                dl_bar.update(ds_idx, info=f"done={name}", force=True)
                continue
            if name == "oasst2":
                status[name] = _download_oasst2_sft(data_dir)
                dl_bar.update(ds_idx, info=f"done={name}", force=True)
                continue
            if name == "empathetic":
                status[name] = _download_empathetic_sft(data_dir)
                dl_bar.update(ds_idx, info=f"done={name}", force=True)
                continue
            if name == "ultrachat":
                status[name] = _download_ultrachat_sft(data_dir)
                dl_bar.update(ds_idx, info=f"done={name}", force=True)
                continue
            if name == "openhermes_lang":
                status[name] = _download_openhermes_lang_sft(data_dir)
                dl_bar.update(ds_idx, info=f"done={name}", force=True)
                continue
            if name == "slimorca_verbal":
                status[name] = _download_slimorca_verbal_sft(data_dir)
                dl_bar.update(ds_idx, info=f"done={name}", force=True)
                continue
            if name == "squad_mem":
                status[name] = _download_squad_mem_sft(data_dir)
                dl_bar.update(ds_idx, info=f"done={name}", force=True)
                continue
            if name == "gsm8k":
                status[name] = _download_gsm8k_sft(data_dir)
                dl_bar.update(ds_idx, info=f"done={name}", force=True)
                continue
            if name == "metamath":
                status[name] = _download_metamath_sft(data_dir)
                dl_bar.update(ds_idx, info=f"done={name}", force=True)
                continue
            if name == "orca_math":
                status[name] = _download_orca_math_sft(data_dir)
                dl_bar.update(ds_idx, info=f"done={name}", force=True)
                continue
            if name == "hendrycks_math":
                status[name] = _download_hendrycks_math_train(data_dir)
                dl_bar.update(ds_idx, info=f"done={name}", force=True)
                continue
            if name == "numina_math":
                status[name] = _download_numina_math_sft(data_dir)
                dl_bar.update(ds_idx, info=f"done={name}", force=True)
                continue
            if name == "svamp_asdiv":
                status[name] = _download_svamp_asdiv_sft(data_dir)
                dl_bar.update(ds_idx, info=f"done={name}", force=True)
                continue
            if name == "code_alpaca":
                status[name] = _download_code_alpaca_sft(data_dir)
                dl_bar.update(ds_idx, info=f"done={name}", force=True)
                continue
            if name == "magicoder":
                status[name] = _download_magicoder_python_sft(data_dir)
                dl_bar.update(ds_idx, info=f"done={name}", force=True)
                continue
            try:
                raw = _http_download(url)
            except Exception:
                if name in DATASET_FALLBACK_URLS:
                    raw = _http_download(DATASET_FALLBACK_URLS[name])
                else:
                    raise
            if name == "sciq":
                extracted = 0
                with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                    for member in zf.namelist():
                        if member.endswith("train.json") and "__MACOSX" not in member:
                            out = data_dir / "sciq_train.json"
                            out.write_bytes(zf.read(member))
                            extracted = len(json.loads(out.read_text(encoding="utf-8")))
                            break
                status[name] = f"OK ({extracted} real SciQ science explanations -> sciq_train.json)"
            elif name == "aifeynman":
                out = data_dir / "FeynmanEquations.csv"
                out.write_bytes(raw)
                status[name] = f"OK ({len(raw) / 1024:.1f} KB -> {out.name})"
            elif name == "minif2f":
                valid_dir = data_dir / "minif2f_lean4" / "valid"
                test_dir = data_dir / "minif2f_lean4" / "test"
                valid_dir.mkdir(parents=True, exist_ok=True)
                test_dir.mkdir(parents=True, exist_ok=True)
                n_valid, n_test = 0, 0
                with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                    for member in zf.namelist():
                        if not member.endswith(".lean"):
                            continue
                        fname = Path(member).name
                        if "/MiniF2F/Valid/" in member:
                            (valid_dir / fname).write_bytes(zf.read(member))
                            n_valid += 1
                        elif "/MiniF2F/Test/" in member:
                            (test_dir / fname).write_bytes(zf.read(member))
                            n_test += 1
                status[name] = f"OK ({n_valid} Valid + {n_test} Test Lean 4 theorems -> minif2f_lean4/valid & test)"
            elif name == "arc_agi":
                arc_dir = data_dir / "arc_agi"
                arc_dir.mkdir(parents=True, exist_ok=True)
                count = 0
                with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                    for member in zf.namelist():
                        if "/data/training/" in member and member.endswith(".json"):
                            fname = Path(member).name
                            (arc_dir / fname).write_bytes(zf.read(member))
                            count += 1
                status[name] = f"OK ({count} real ARC-AGI tasks -> arc_agi/)"
            elif name == "mbpp":
                out = data_dir / "mbpp.jsonl"
                out.write_bytes(raw)
                status[name] = f"OK ({len(raw) / 1024:.1f} KB -> {out.name})"
            elif name == "dna_promoters":
                out = data_dir / "ecoli_promoters.data"
                out.write_bytes(raw)
                status[name] = f"OK ({len(raw) / 1024:.1f} KB -> {out.name})"
        except Exception as exc:
            status[name] = f"FAILED ({exc})"
        dl_bar.update(ds_idx, info=f"done={name}", force=True)
    dl_bar.close(keep_final=True)
    return status


# ---------------------------------------------------------------------------
# Visual Renderers for Real Datasets (32x32x3 pure-NumPy in RAM)
# ---------------------------------------------------------------------------

def render_arc_grid_32(grid: List[List[int]], size: int = 32) -> np.ndarray:
    """Nearest-neighbor upscale any ARC-AGI 2D integer grid into a 32x32x3 RGB tensor."""
    arr = np.asarray(grid, dtype=np.int32)
    h, w = arr.shape
    arr = np.clip(arr, 0, len(_ARC_PALETTE) - 1)
    rgb = _ARC_PALETTE[arr]  # (h, w, 3)

    row_idx = np.clip((np.arange(size) * h) // size, 0, h - 1)
    col_idx = np.clip((np.arange(size) * w) // size, 0, w - 1)
    resized = rgb[row_idx][:, col_idx]  # (size, size, 3)
    return np.transpose(resized, (2, 0, 1)).astype(np.float32)


def render_dna_sequence_32(seq: str, size: int = 32) -> np.ndarray:
    """Render a real E. coli DNA nucleotide sequence as a 2D genomic stripe/k-mer image (32x32x3)."""
    clean = [ch for ch in seq.lower() if ch in _DNA_COLORS]
    img = np.zeros((3, size, size), dtype=np.float32)
    if not clean:
        return img
    n = len(clean)
    # Top half: linear base-by-base color barcode; Bottom half: 2D self-recurrence contact map
    for c in range(size):
        base = clean[(c * n) // size]
        img[:, : size // 2, c] = _DNA_COLORS[base][:, None]
    for r in range(size // 2):
        b1 = clean[(r * n) // (size // 2)]
        for c in range(size):
            b2 = clean[(c * n) // size]
            if b1 == b2:
                img[:, size // 2 + r, c] = 0.85 * _DNA_COLORS[b1]
    return np.clip(img, 0.0, 1.0)


def render_text_structure_32(text: str, accent_channel: int = 2, size: int = 32) -> np.ndarray:
    """Render real code/problem token structure into a deterministic 2D visual matrix for VLM input."""
    img = np.zeros((3, size, size), dtype=np.float32)
    if not text:
        return img
    bs = [ord(ch) % 128 for ch in text[: size * 2]]
    for i, val in enumerate(bs):
        c = i % size
        r = min(size - 1, (val * (size - 1)) // 127)
        img[accent_channel, r, c] = 1.0
        img[(accent_channel + 1) % 3, max(0, r - 1) : min(size, r + 2), c] = np.maximum(
            img[(accent_channel + 1) % 3, max(0, r - 1) : min(size, r + 2), c], 0.35
        )
    return img


def _render_1d_slice_32(xs: np.ndarray, ys: np.ndarray, size: int = 32, ch: int = 0) -> np.ndarray:
    img = np.zeros((3, size, size), dtype=np.float32)
    mid = size // 2
    img[2, mid, :] = 0.15
    img[2, :, mid] = 0.15
    y_min, y_max = float(np.nanmin(ys)), float(np.nanmax(ys))
    span = max(y_max - y_min, 1e-4)
    y_norm = np.clip((ys - y_min) / span, 0.0, 1.0)
    x_norm = (xs - xs[0]) / max(float(xs[-1] - xs[0]), 1e-6)
    px = np.clip((x_norm * (size - 1)).astype(np.int32), 0, size - 1)
    py = np.clip(((1.0 - y_norm) * (size - 1)).astype(np.int32), 0, size - 1)
    for r, c in zip(py, px):
        img[ch, r, c] = 1.0
        if r > 0:
            img[(ch + 1) % 3, r - 1, c] = max(img[(ch + 1) % 3, r - 1, c], 0.4)
    return img


# ---------------------------------------------------------------------------
# Structured Records Parsed from Downloaded Real Datasets
# ---------------------------------------------------------------------------

@dataclass
class FeynmanRecord:
    eq_id: str
    raw_formula: str
    expr_1d: str
    var_name: str
    low: float
    high: float


@dataclass
class ArcRecord:
    task_id: str
    train_in: List[List[int]]
    train_out: List[List[int]]
    test_in: List[List[int]]
    test_out: List[List[int]]
    rule_summary: str
    target_signature: str


@dataclass
class MbppRecord:
    task_id: int
    prompt_text: str
    code: str
    short_expr: str
    tests: List[str]


@dataclass
class DnaRecord:
    name: str
    label: str       # "promoter" or "non_promoter"
    sequence: str
    gc_ratio: float


@dataclass
class SciqRecord:
    question: str
    explanation: str
    answer: str


@dataclass
class ChatRecord:
    user: str
    thinking: str
    assistant: str
    source: str
    prev_user: str = ""
    prev_assistant: str = ""
    mem_context: str = ""


@dataclass
class Gsm8kRecord:
    question: str
    steps: str
    answer: str
    pot: str = ""
    category: str = "gsm8k"
    difficulty: int = 1


@dataclass
class CodeInstructRecord:
    instruction: str
    code: str
    source: str = "Code-Alpaca"


@dataclass
class VoiceWavRecord:
    word: str
    wav_path: Path


class RealDatasetHub:
    """Loads & serves real downloaded datasets (Smol-SmolTalk, Dolly-15k, SciQ, Speech WAVs, AI Feynman, MiniF2F, ARC-AGI, MBPP, DNA)."""

    def __init__(self, data_dir: Path, image_size: int = 32) -> None:
        self.data_dir = data_dir
        self.image_size = image_size
        self.sciq: List[SciqRecord] = []
        self.daily_dialog_chat: List[ChatRecord] = []
        self.everyday_chat: List[ChatRecord] = []
        self.no_robots_chat: List[ChatRecord] = []
        self.smoltalk_chat: List[ChatRecord] = []
        self.dolly_chat: List[ChatRecord] = []
        self.oasst2_chat: List[ChatRecord] = []
        self.empathetic_chat: List[ChatRecord] = []
        self.ultrachat_chat: List[ChatRecord] = []
        self.openhermes_chat: List[ChatRecord] = []
        self.slimorca_chat: List[ChatRecord] = []
        self.squad_mem_chat: List[ChatRecord] = []
        self.gsm8k: List[Gsm8kRecord] = []
        self.math_pools: Dict[str, List[Gsm8kRecord]] = {
            "gsm8k": [],
            "metamath": [],
            "orca_math": [],
            "hendrycks_math": [],
            "numina_math": [],
            "svamp_asdiv": [],
        }
        self.code_instruct: List[CodeInstructRecord] = []
        self.speech_wavs: List[VoiceWavRecord] = []
        self.feynman: List[FeynmanRecord] = []
        self.minif2f_valid: List[LeanTheoremTask] = []  # Train/Valid split ONLY (ZERO test leak!)
        self.minif2f_test: List[LeanTheoremTask] = []   # Official MiniF2F Test split ONLY (benchmark ONLY!)
        self.minif2f: List[LeanTheoremTask] = self.minif2f_valid  # Backward-compatible alias -> train/valid ONLY
        self.arc: List[ArcRecord] = []
        self.mbpp: List[MbppRecord] = []       # Clean TRAIN-ONLY split (task_id < 11 or task_id > 510)
        self.mbpp_test: List[MbppRecord] = []  # Official Google MBPP TEST split (11 <= task_id <= 510, ZERO train leak!)
        self.dna: List[DnaRecord] = []
        self.typo_curriculum_level: float = 0.35  # Adaptive [0..1] typo difficulty driven by cellular fitness
        self.curriculum_progress: float = 1.0     # Adaptive [0..1] Easy -> Hard difficulty schedule for Math & Code!
        self.anneal_purity: float = 0.0           # WSD final-20% Annealing shift [0..1] toward crisp dialogue & grounding!
        self._load_all()

    def summary(self) -> Dict[str, int]:
        return {
            "daily_dialog_chat": len(self.daily_dialog_chat),
            "everyday_chat": len(self.everyday_chat),
            "no_robots_chat": len(self.no_robots_chat),
            "smoltalk_chat": len(self.smoltalk_chat),
            "dolly15k_chat": len(self.dolly_chat),
            "oasst2_human": len(self.oasst2_chat),
            "empathetic_chat": len(self.empathetic_chat),
            "ultrachat_multi": len(self.ultrachat_chat),
            "openhermes_lang": len(self.openhermes_chat),
            "slimorca_verbal": len(self.slimorca_chat),
            "squad_mem_grounding": len(self.squad_mem_chat),
            "sciq_language": len(self.sciq),
            "gsm8k_train": len(self.math_pools["gsm8k"]),
            "metamath_sft": len(self.math_pools["metamath"]),
            "orca_math_sft": len(self.math_pools["orca_math"]),
            "hendrycks_math_train": len(self.math_pools["hendrycks_math"]),
            "numina_math_sft": len(self.math_pools["numina_math"]),
            "svamp_asdiv_sft": len(self.math_pools["svamp_asdiv"]),
            "math_sft_total": len(self.gsm8k),
            "python_code_sft": len(self.code_instruct),
            "speech_wavs": len(self.speech_wavs),
            "aifeynman_physics": len(self.feynman),
            "minif2f_valid_train": len(self.minif2f_valid),
            "minif2f_test_clean": len(self.minif2f_test),
            "arc_agi_visual_cs": len(self.arc),
            "mbpp_train": len(self.mbpp),
            "mbpp_test_clean": len(self.mbpp_test),
            "ecoli_dna_bio": len(self.dna),
        }

    def has_any(self) -> bool:
        return sum(self.summary().values()) > 0

    def _load_all(self) -> None:
        self._load_chat_sft()
        self._load_gsm8k()
        self._load_code_instruct()
        self._load_sciq()
        self._load_speech_wavs()
        self._load_feynman()
        self._load_minif2f()
        self._load_arc()
        self._load_mbpp()
        self._load_dna()

    def _load_chat_sft(self) -> None:
        for fname, target_list, src_label in (
            ("daily_dialog_chat.jsonl", self.daily_dialog_chat, "DailyDialog"),
            ("everyday_chat.jsonl", self.everyday_chat, "Everyday-Chat"),
            ("no_robots_chat.jsonl", self.no_robots_chat, "No-Robots"),
            ("smoltalk_sft.jsonl", self.smoltalk_chat, "Smol-SmolTalk"),
            ("dolly15k_sft.jsonl", self.dolly_chat, "Dolly-15k"),
            ("oasst2_sft.jsonl", self.oasst2_chat, "OASST2-Human"),
            ("empathetic_sft.jsonl", self.empathetic_chat, "Empathetic-Human"),
            ("ultrachat_sft.jsonl", self.ultrachat_chat, "UltraChat-200k"),
            ("openhermes_lang.jsonl", self.openhermes_chat, "OpenHermes-2.5"),
            ("slimorca_verbal.jsonl", self.slimorca_chat, "SlimOrca-Verbal"),
            ("squad_mem_sft.jsonl", self.squad_mem_chat, "SQuAD-MEM"),
        ):
            path = self.data_dir / fname
            if not path.exists():
                continue
            for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                u = _clean_chat_text(r.get("user", ""))
                a = _clean_chat_text(r.get("assistant", ""))
                cat = str(r.get("category") or "chat").strip()[:28]
                if not u or not a:
                    continue
                prev_u = _clean_chat_text(r.get("prev_user", "")) if r.get("prev_user") else ""
                prev_a = _clean_chat_text(r.get("prev_assistant", "")) if r.get("prev_assistant") else ""
                mem_c = _clean_chat_text(r.get("mem_context", "")) if r.get("mem_context") else ""
                think = f"respond clearly ({cat})"
                target_list.append(
                    ChatRecord(
                        user=u[:155],
                        thinking=think,
                        assistant=a[:280],
                        source=src_label,
                        prev_user=prev_u[:80],
                        prev_assistant=prev_a[:110],
                        mem_context=mem_c[:150],
                    )
                )

    def _load_gsm8k(self) -> None:
        """Load all 6 Super-Math SFT pools (GSM8K + MetaMath + Orca + Hendrycks-MATH Train + Numina-TIR + SVAMP/ASDiv)."""
        for fname, bucket, default_cat in (
            ("gsm8k_train.jsonl", "gsm8k", "gsm8k"),
            ("metamath_sft.jsonl", "metamath", "metamath"),
            ("orca_math_sft.jsonl", "orca_math", "orca_math"),
            ("hendrycks_math_train.jsonl", "hendrycks_math", "hendrycks_math"),
            ("numina_math_sft.jsonl", "numina_math", "numina_tir"),
            ("svamp_asdiv_sft.jsonl", "svamp_asdiv", "svamp"),
        ):
            path = self.data_dir / fname
            if not path.exists():
                continue
            for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                    q, st, a = str(r["question"]).strip(), str(r["steps"]).strip(), str(r["answer"]).strip()
                    pot = str(r.get("pot", "")).strip()
                    cat = str(r.get("category", default_cat)).strip()
                    diff = int(r.get("difficulty", 1))
                    if q and st and a:
                        rec = Gsm8kRecord(
                            question=q[:260],
                            steps=st[:340],
                            answer=a[:36],
                            pot=pot[:180],
                            category=cat,
                            difficulty=max(1, min(5, diff)),
                        )
                        self.gsm8k.append(rec)
                        self.math_pools[bucket].append(rec)
                except Exception:
                    continue
        # Sort each pool Easy -> Hard by (difficulty, len(steps)) for clean curriculum progression!
        self.gsm8k.sort(key=lambda rec: (rec.difficulty, len(rec.steps)))
        for pool in self.math_pools.values():
            pool.sort(key=lambda rec: (rec.difficulty, len(rec.steps)))

    def _load_code_instruct(self) -> None:
        """Load AST-verified multi-line Python tasks (Code-Alpaca + Magicoder/Evol-Code), sorted Easy -> Hard."""
        for fname, default_src in (
            ("python_code_sft.jsonl", "Code-Alpaca"),
            ("magicoder_python_sft.jsonl", "Magicoder-OSS"),
        ):
            path = self.data_dir / fname
            if not path.exists():
                continue
            for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                    inst, code = str(r["instruction"]).strip(), str(r["code"]).strip()
                    src = str(r.get("source", default_src)).strip()
                    if inst and code:
                        self.code_instruct.append(
                            CodeInstructRecord(instruction=inst[:220], code=code[:420], source=src)
                        )
                except Exception:
                    continue
        self.code_instruct.sort(key=lambda rec: (rec.code.count("\n"), len(rec.code)))

    def _load_speech_wavs(self) -> None:
        """Scan optional `data/speech_wavs/<word>/*.wav` (e.g. Google Speech Commands or LJSpeech clips)."""
        wav_root = self.data_dir / "speech_wavs"
        if not wav_root.exists():
            return
        for p in sorted(wav_root.rglob("*.wav")):
            label = p.parent.name if p.parent != wav_root else p.stem
            if label.startswith("_"):
                continue
            self.speech_wavs.append(VoiceWavRecord(word=label.lower()[:24], wav_path=p))

    def _load_sciq(self) -> None:
        path = self.data_dir / "sciq_train.json"
        if not path.exists():
            return
        try:
            rows = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            return
        for r in rows:
            q = " ".join(str(r.get("question", "")).split()).strip()
            sup = " ".join(str(r.get("support", "")).split()).strip()
            ans = " ".join(str(r.get("correct_answer", "")).split()).strip()
            if not q or not ans:
                continue
            # Keep compact first sentence of scientific explanation to fit ultra-tiny 128-token context
            first_sent = sup.split(".")[0].strip() if sup else f"scientific answer is {ans}"
            if len(first_sent) < 8:
                first_sent = f"scientific concept related to {ans}"
            self.sciq.append(
                SciqRecord(
                    question=q[:110],
                    explanation=first_sent[:120],
                    answer=ans[:60],
                )
            )

    def _load_feynman(self) -> None:
        path = self.data_dir / "FeynmanEquations.csv"
        if not path.exists():
            return
        with path.open("r", encoding="utf-8-sig", errors="ignore") as f:
            reader = csv.DictReader(f)
            for row in reader:
                formula = (row.get("Formula") or "").strip()
                eq_id = (row.get("Filename") or "").strip()
                if not formula or not eq_id:
                    continue
                v1 = (row.get("v1_name") or "").strip()
                if not v1:
                    continue
                try:
                    low = float(row.get("v1_low") or 1.0)
                    high = float(row.get("v1_high") or 5.0)
                except ValueError:
                    low, high = 1.0, 5.0

                expr = formula.replace("^", "**").replace("pi", "3.14")
                # Substitute secondary variables v2..v10 with their valid physical midpoints (avoids div-by-0 & sqrt(<0))
                other_subs: List[Tuple[str, str]] = []
                for k in range(2, 11):
                    vk = (row.get(f"v{k}_name") or "").strip()
                    if vk and vk != v1:
                        try:
                            lo_k = float(row.get(f"v{k}_low") or 1.0)
                            hi_k = float(row.get(f"v{k}_high") or 3.0)
                            val_k = round(0.5 * (lo_k + hi_k), 2)
                        except ValueError:
                            val_k = 2.0
                        other_subs.append((vk, f"{val_k:g}"))

                for vk, val_str in sorted(other_subs, key=lambda kv: len(kv[0]), reverse=True):
                    expr = re.sub(rf"\b{re.escape(vk)}\b", val_str, expr)
                expr = re.sub(rf"\b{re.escape(v1)}\b", "x", expr)

                if len(expr) <= 68 and self._check_slice_eval(expr, low, high):
                    self.feynman.append(FeynmanRecord(eq_id=eq_id, raw_formula=formula, expr_1d=expr, var_name=v1, low=low, high=high))

    @staticmethod
    def _check_slice_eval(expr: str, low: float, high: float) -> bool:
        from .sandbox import safe_eval_expression

        mid = 0.5 * (low + high)
        for v in (low, mid, high):
            val = safe_eval_expression(expr, v)
            if val is None or abs(val) > 1e5:
                return False
        return True

    @staticmethod
    def _parse_minif2f_file(p: Path) -> Optional[LeanTheoremTask]:
        """Parse a full Lean 4 theorem declaration preserving hypotheses and goal (not truncated to 48 chars)."""
        text = p.read_text(encoding="utf-8", errors="ignore")
        pattern = re.compile(r"(theorem\s+([A-Za-z0-9_']+)\s*(.*?):=\s*)(?:by|sorry)", re.DOTALL)
        m = pattern.search(text)
        if not m:
            return None
        header_prefix = m.group(1).strip()
        name = m.group(2).strip()
        raw_sig = " ".join(m.group(3).split())
        if ":" not in raw_sig:
            return None

        # Find the top-level `:` separating binders/hypotheses from the goal statement
        depth = 0
        split_idx = -1
        for i, ch in enumerate(raw_sig):
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth = max(0, depth - 1)
            elif ch == ":" and depth == 0:
                split_idx = i
        if split_idx < 0:
            split_idx = raw_sig.rfind(":")
        hypotheses = raw_sig[:split_idx].strip()
        goal = raw_sig[split_idx + 1 :].strip()
        if not goal:
            return None

        full_stmt = f"{hypotheses} ⊢ {goal}" if hypotheses else goal
        if len(full_stmt) > 260:
            full_stmt = full_stmt[:257].rstrip() + "..."

        # Preserve imports + exact theorem declaration header for native Lean 4 compiler checks
        import_lines = [ln for ln in text.splitlines() if ln.strip().startswith(("import ", "open ", "set_option "))]
        full_lean_src = ("\n".join(import_lines) + "\n" if import_lines else "") + header_prefix + " by"

        low_name = name.lower()
        if "algebra" in low_name or "poly" in low_name or "+" in goal or "*" in goal:
            ref_tac = "ring"
            accepted = ("ring", "linarith", "nlinarith", "omega", "simp", "norm_num")
            tags = ("proof", "algebra_simp", "ring_tactic")
        elif "numbertheory" in low_name or "mod" in goal or "∣" in goal:
            ref_tac = "omega"
            accepted = ("omega", "norm_num", "simp", "ring")
            tags = ("proof", "modular_cycle", "ring_tactic")
        else:
            ref_tac = "norm_num"
            accepted = ("norm_num", "simp", "linarith", "omega", "ring")
            tags = ("proof", "identity", "algebra_simp")

        return LeanTheoremTask(
            name=name,
            statement=full_stmt,
            thinking_trace=f"minif2f {name[:24]}; analyze hypotheses then try {ref_tac}",
            reference_tactic=ref_tac,
            accepted_tactics=accepted,
            concept_tags=tags,
            goal_complexity=min(4, max(1, len(goal) // 20)),
            source_kind="minif2f",
            full_lean_source=full_lean_src,
        )

    def _load_minif2f(self) -> None:
        """
        Load MiniF2F Lean 4 Olympiad theorems with STRICT Valid/Test isolation (ZERO train/test leak!):
          - `minif2f_lean4/valid/*.lean` -> `self.minif2f_valid` (train/dev ONLY)
          - `minif2f_lean4/test/*.lean`  -> `self.minif2f_test`  (benchmark ONLY)
        Legacy flat layout fallback: deterministically splits flat `minif2f_lean4/*.lean` 50/50 by filename hash
        with zero overlap until re-downloaded.
        """
        lean_dir = self.data_dir / "minif2f_lean4"
        if not lean_dir.exists():
            return
        valid_dir = lean_dir / "valid"
        test_dir = lean_dir / "test"
        if valid_dir.exists() or test_dir.exists():
            if valid_dir.exists():
                for p in sorted(valid_dir.glob("*.lean")):
                    task = self._parse_minif2f_file(p)
                    if task is not None:
                        self.minif2f_valid.append(task)
            if test_dir.exists():
                for p in sorted(test_dir.glob("*.lean")):
                    task = self._parse_minif2f_file(p)
                    if task is not None:
                        self.minif2f_test.append(task)
        else:
            import hashlib

            for p in sorted(lean_dir.glob("*.lean")):
                task = self._parse_minif2f_file(p)
                if task is None:
                    continue
                h = int(hashlib.sha256(p.name.encode("utf-8")).hexdigest()[:8], 16)
                if h % 2 == 0:
                    self.minif2f_valid.append(task)
                else:
                    self.minif2f_test.append(task)
        self.minif2f = self.minif2f_valid

    def _load_arc(self) -> None:
        arc_dir = self.data_dir / "arc_agi"
        if not arc_dir.exists():
            return
        for p in sorted(arc_dir.glob("*.json")):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                train = data.get("train", [])
                test = data.get("test", [])
                if not train or not test:
                    continue
                tin, tout = train[0]["input"], train[0]["output"]
                xin, xout = test[0]["input"], test[0]["output"]
                h_in, w_in = len(tin), len(tin[0])
                h_out, w_out = len(tout), len(tout[0])
                in_colors = sorted({c for row in xin for c in row if c != 0})
                out_colors = sorted({c for row in xout for c in row if c != 0})
                if (h_out, w_out) == (h_in, w_in):
                    rule = f"same_dim {h_out}x{w_out} colors={len(out_colors)}"
                elif h_out > h_in or w_out > w_in:
                    rule = f"expand {h_in}x{w_in}->{h_out}x{w_out}"
                else:
                    rule = f"crop {h_in}x{w_in}->{h_out}x{w_out}"
                # Compact verifiable structural signature of the real ARC output grid:
                # `H,W,dominant_nonzero_color`
                flat_nz = [c for row in xout for c in row if c != 0]
                dom_color = max(set(flat_nz), key=flat_nz.count) if flat_nz else 0
                sig = f"{len(xout)}x{len(xout[0])}:c{dom_color}"
                self.arc.append(
                    ArcRecord(
                        task_id=p.stem,
                        train_in=tin,
                        train_out=tout,
                        test_in=xin,
                        test_out=xout,
                        rule_summary=f"arc {rule} in_c={len(in_colors)}",
                        target_signature=sig,
                    )
                )
            except Exception:
                continue

    def _load_mbpp(self) -> None:
        """
        Load full multi-line MBPP Python tasks with STRICT official split isolation (ZERO contamination!):
          - `self.mbpp`      : Train + Valid split ONLY (`task_id < 11` or `task_id > 510`)
          - `self.mbpp_test` : Official Google MBPP Test split ONLY (`11 <= task_id <= 510`)
        """
        path = self.data_dir / "mbpp.jsonl"
        if not path.exists():
            return
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                task_id = int(row.get("task_id", 0))
                raw_code = str(row.get("code", "")).replace("\r\n", "\n").replace("\t", "    ").strip()
                text = " ".join(str(row.get("text", "")).split()).strip()
                tests = [str(t).strip() for t in row.get("test_list", []) if str(t).strip()]
                if not raw_code or not text or not tests:
                    continue
                is_official_test = 11 <= task_id <= 510
                if not is_official_test:
                    # Validate compact multi-line Python syntax on train split only (never filter official test split!)
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", SyntaxWarning)
                            ast.parse(raw_code, mode="exec")
                    except SyntaxError:
                        continue
                    if len(raw_code) > 420:
                        continue
                rec = MbppRecord(
                    task_id=task_id,
                    prompt_text=text if is_official_test else text[:180],
                    code=raw_code,
                    short_expr=raw_code,
                    tests=tests if is_official_test else tests[:3],
                )
                if is_official_test:
                    self.mbpp_test.append(rec)
                else:
                    self.mbpp.append(rec)
            except Exception:
                continue
        self.mbpp.sort(key=lambda rec: (rec.code.count("\n"), len(rec.code)))

    def _load_dna(self) -> None:
        path = self.data_dir / "ecoli_promoters.data"
        if not path.exists():
            return
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) != 3:
                continue
            raw_lbl, name, seq = parts
            seq_clean = re.sub(r"[^acgt]", "", seq.lower())
            if len(seq_clean) < 20:
                continue
            gc = (seq_clean.count("g") + seq_clean.count("c")) / len(seq_clean)
            label = "promoter" if raw_lbl == "+" else "non_promoter"
            self.dna.append(DnaRecord(name=name, label=label, sequence=seq_clean, gc_ratio=round(gc, 2)))

    # -----------------------------------------------------------------------
    # Real Dataset Samplers -> ScientificSample
    # -----------------------------------------------------------------------

    def sample_real_voice(self, rng: random.Random):
        from .universe import ScientificSample
        from soma.modalities.vocal_tract import load_wav_16k

        if not self.speech_wavs:
            return None
        rec = rng.choice(self.speech_wavs)
        wav_t = load_wav_16k(rec.wav_path)
        return ScientificSample(
            epoch="voice",
            prompt=f"<LANG>speak:{rec.word}|",
            thinking_trace=f"imitate real human voice for {rec.word}",
            target_expr=rec.word,
            image=torch.from_numpy(render_text_structure_32(rec.word, accent_channel=0, size=self.image_size)),
            next_image=torch.from_numpy(render_text_structure_32(rec.word, accent_channel=1, size=self.image_size)),
            ood_x=[],
            ood_y=[],
            concept_tags=("voice", "language"),
            exact_label_target=rec.word,
            target_wav=wav_t,
            source_dataset="Real-Speech-WAV",
        )

    @staticmethod
    def _build_organic_language_think(user_text: str, assistant_text: str) -> str:
        """
        Information-Bottleneck Dual-Process Rule (ZERO copy-paste shortcut!):
          - Never fabricate `<THINK>` by copying the opening sentence of `assistant_text` (which lets
            teacher-forced `<ANS>` achieve fake ~0.05 loss by copying `<THINK>` instead of reading the prompt!).
          - Pure conversational / Q&A `(user -> assistant)` turns with no separate derivation use System-1 +
            silent continuous `<LATENT>` equilibrium loops (`""` -> direct `<ANS>...</ANS>`).
          - Verbal `<THINK>` is reserved strictly for genuinely non-redundant intermediate reasoning
            (e.g. step-by-step arithmetic derivations or true typo repair).
        """
        _ = (user_text, assistant_text)
        return ""

    def sample_real_language(self, rng: random.Random, niche: Optional[str] = None):
        from .typo_mutator import mutate_human_typos
        from .universe import ScientificSample
        from soma.memory.mini_rag import MiniRAGTruthStore

        # Stratified Ecological Niche Sampling:
        # Each dataset species retains its own habitat so a 25K corpus (UltraChat) can NEVER drown out
        # smaller high-value everyday conversation habitats (DailyDialog / Everyday-Chat)!
        if not hasattr(self, "_primary_chat_pool"):
            raw_primary = (
                self.daily_dialog_chat
                + self.everyday_chat
                + self.no_robots_chat
                + self.smoltalk_chat
                + self.oasst2_chat
                + self.dolly_chat
                + self.ultrachat_chat
                + self.openhermes_chat
                + self.slimorca_chat
            )
            self._primary_chat_pool = [c for c in raw_primary if len(c.user) <= 155 and len(c.assistant) <= 280] or raw_primary
            dd_clean = [c for c in self.daily_dialog_chat if len(c.user) <= 120 and len(c.assistant) <= 200]
            ev_clean = [c for c in self.everyday_chat if len(c.user) <= 120 and len(c.assistant) <= 200]
            self._multi_turn_pool = [c for c in self.ultrachat_chat if len(c.user) <= 150 and len(c.assistant) <= 260]
            self._casual_species = [p for p in (dd_clean, ev_clean) if p]
            if not self._casual_species:
                fallback_cas = self._multi_turn_pool or self._primary_chat_pool
                self._casual_species = [fallback_cas] if fallback_cas else []
            self._casual_chat_pool = (dd_clean + ev_clean) or self._multi_turn_pool or self._primary_chat_pool
            self._empathy_chat_pool = [
                c for c in self.empathetic_chat if len(c.user) <= 145 and len(c.assistant) <= 260
            ] or self.empathetic_chat
            self._instruct_species = [
                p
                for p in (
                    [c for c in self.no_robots_chat if len(c.user) <= 155 and len(c.assistant) <= 280],
                    [c for c in self.smoltalk_chat if len(c.user) <= 155 and len(c.assistant) <= 280],
                    [c for c in self.dolly_chat if len(c.user) <= 155 and len(c.assistant) <= 280],
                    [c for c in self.oasst2_chat if len(c.user) <= 155 and len(c.assistant) <= 280],
                    [c for c in self.openhermes_chat if len(c.user) <= 155 and len(c.assistant) <= 280],
                    self._multi_turn_pool,
                )
                if p
            ] or ([self._primary_chat_pool] if self._primary_chat_pool else [])
            self._instruct_chat_pool = [c for p in self._instruct_species for c in p] or self._primary_chat_pool
            self._explain_species = [
                p
                for p in (
                    [c for c in self.dolly_chat if 70 <= len(c.assistant) <= 280],
                    [c for c in self.oasst2_chat if 70 <= len(c.assistant) <= 280],
                    [c for c in self.openhermes_chat if 70 <= len(c.assistant) <= 280],
                    [c for c in self.slimorca_chat if 70 <= len(c.assistant) <= 280],
                    [c for c in self.smoltalk_chat if 70 <= len(c.assistant) <= 280],
                )
                if p
            ] or ([self._primary_chat_pool] if self._primary_chat_pool else [])
            self._explain_chat_pool = [c for p in self._explain_species for c in p] or self._primary_chat_pool
            self._verbal_reason_species = [
                p
                for p in (
                    [c for c in self.slimorca_chat if 48 <= len(c.assistant) <= 280],
                    [c for c in self.openhermes_chat if 48 <= len(c.assistant) <= 280],
                )
                if p
            ] or self._explain_species
            self._verbal_reason_pool = [c for p in self._verbal_reason_species for c in p] or self._explain_chat_pool
            # Data-Capacity-Matched Annealing Pool (MiniCPM/SmolLM2): concise high-clarity turns (<= 185 chars)
            # matched to <=5M brain capacity for the final WSD decay phase!
            self._anneal_clean_species = [
                p
                for p in (
                    dd_clean,
                    ev_clean,
                    [c for c in self.no_robots_chat if len(c.user) <= 120 and len(c.assistant) <= 185],
                    [c for c in self.smoltalk_chat if len(c.user) <= 120 and len(c.assistant) <= 185],
                    [c for c in self.dolly_chat if len(c.user) <= 120 and len(c.assistant) <= 185],
                    [c for c in self.empathetic_chat if len(c.user) <= 120 and len(c.assistant) <= 185],
                )
                if p
            ] or self._casual_species
        has_chat = bool(self._primary_chat_pool or self._empathy_chat_pool)
        if not has_chat and not self.sciq and not self.squad_mem_chat:
            return None

        if not hasattr(self, "_rom_drill_facts"):
            store = MiniRAGTruthStore(rom_path=None)
            # Keep Lean-only tactics in the `proof` specialist cell so `close with rfl/ring` never leaks into casual chat!
            self._rom_drill_facts = [
                (f.key.replace("_", " "), f.fact[:110])
                for f in store.facts
                if f.domain != "proof"
            ]

        lvl = max(0.0, min(1.0, float(getattr(self, "typo_curriculum_level", 0.30))))
        anneal = max(0.0, min(1.0, float(getattr(self, "anneal_purity", 0.0))))
        # Gentle organic typo noise (4-6% default, annealed down cleanly during WSD decay!)
        typo_prob = (0.03 + 0.04 * lvl) * (1.0 - 0.75 * anneal)
        dark_retina = torch.zeros((3, self.image_size, self.image_size), dtype=torch.float32)

        def _pick_species(species_list: List[List[ChatRecord]]) -> ChatRecord:
            habitat = rng.choice(species_list)
            return rng.choice(habitat)

        def _maybe_mutate(clean_q: str, base_think: str, allow_typo: bool = True, force_typo: bool = False) -> Tuple[str, str]:
            if (not allow_typo) or len(clean_q.strip()) < 6:
                return clean_q, base_think
            p_mut = 0.65 if force_typo else min(0.08, typo_prob)
            q_out, was_mut = mutate_human_typos(clean_q, rng, prob=p_mut, intensity=max(lvl, 0.50 if force_typo else lvl))
            if was_mut:
                return q_out, (f"fix: {clean_q} | {base_think}" if base_think else f"fix: {clean_q}")
            return q_out, base_think

        def _augment_case(text: str) -> str:
            mode = rng.random()
            if mode < 0.45:
                return text
            if mode < 0.85:
                return text[0].upper() + text[1:] if text else text
            return text.title() if len(text) <= 16 else text.capitalize()

        def _make_chat_sample(rec_c, force_distractor: bool = False, force_typo: bool = False, tag_extra: str = "conversation"):
            base_think = self._build_organic_language_think(rec_c.user, rec_c.assistant)
            u_in, think_out = _maybe_mutate(rec_c.user, base_think, allow_typo=True, force_typo=force_typo)
            if self._rom_drill_facts and (force_distractor or rng.random() < (0.03 * (1.0 - 0.5 * anneal))):
                # True biological selective attention: silently ignore irrelevant `<MEM>` (ZERO hardcoded boilerplate!)
                _, distractor_fact = rng.choice(self._rom_drill_facts)
                p_str = f"<MEM>ROM:{distractor_fact[:100]}</MEM><LANG>{u_in}|"
            elif rec_c.prev_user and rec_c.prev_assistant:
                # ALWAYS preserve genuine multi-turn anchor when present (eliminates contextless orphan replies!)
                prev_ctx = f"Prev: U:{rec_c.prev_user[:56]} | A:{rec_c.prev_assistant[:72]}"
                p_str = f"<MEM>{prev_ctx}</MEM><LANG>{u_in}|"
            else:
                p_str = f"<LANG>{u_in}|"
            return ScientificSample(
                epoch="language",
                prompt=p_str,
                thinking_trace=think_out,
                target_expr=rec_c.assistant,
                image=dark_retina.clone(),
                next_image=dark_retina.clone(),
                ood_x=[],
                ood_y=[],
                concept_tags=("language", tag_extra),
                exact_label_target=rec_c.assistant,
                source_dataset=rec_c.source,
            )

        # Explicit 8-Niche Ecological Routing (used by Language-Only 8-Planet Ecosystem & balanced default mix!)
        n_key = (niche or "").strip().lower()
        if n_key == "casual_dialogue" and has_chat:
            return _make_chat_sample(_pick_species(self._casual_species), tag_extra="casual_dialogue")
        if n_key == "empathy_tone" and has_chat:
            pool_e = self._empathy_chat_pool or self._primary_chat_pool
            return _make_chat_sample(rng.choice(pool_e), tag_extra="empathy_tone")
        if n_key == "instruction_follow" and has_chat:
            return _make_chat_sample(_pick_species(self._instruct_species), tag_extra="instruction_follow")
        if n_key == "deep_explanation" and has_chat:
            return _make_chat_sample(_pick_species(self._explain_species), tag_extra="deep_explanation")
        if n_key == "raft_immunity" and has_chat:
            return _make_chat_sample(
                rng.choice(self._primary_chat_pool),
                force_distractor=(rng.random() < 0.55),
                force_typo=(rng.random() < 0.55),
                tag_extra="raft_immunity",
            )
        if n_key == "verbal_reasoning":
            if self._verbal_reason_species and (not self.gsm8k or rng.random() < 0.72):
                return _make_chat_sample(_pick_species(self._verbal_reason_species), tag_extra="verbal_reasoning")
            if self.gsm8k:
                rec_g = rng.choice(self.gsm8k)
                q_in, think_out = _maybe_mutate(rec_g.question, rec_g.steps[:140], allow_typo=False)
                # Non-redundant System-2 target: `<THINK>` derives steps, `<ANS>` gives the concise conclusion!
                ans_text = f"The answer is {rec_g.answer}."
                return ScientificSample(
                    epoch="language",
                    prompt=f"<LANG>{q_in}|",
                    thinking_trace=think_out,
                    target_expr=ans_text,
                    image=dark_retina.clone(),
                    next_image=dark_retina.clone(),
                    ood_x=[],
                    ood_y=[],
                    concept_tags=("language", "verbal_reasoning"),
                    exact_label_target=rec_g.answer,
                    source_dataset="GSM8K-VerbalReasoning",
                )
            if has_chat:
                return _make_chat_sample(_pick_species(self._explain_species), tag_extra="verbal_reasoning")

        r = rng.random()
        # WSD Mid-Training Annealing (MiniCPM / SmolLM2): in final 20% LR decay (`anneal > 0`),
        # smoothly sharpen focus onto crisp Data-Capacity-Matched dialogues & SQuAD grounding!
        if n_key == "" and anneal > 0.0 and has_chat and rng.random() < (0.55 * anneal):
            if self.squad_mem_chat and rng.random() < 0.20:
                rec_sq = rng.choice(self.squad_mem_chat)
                p_str = f"<MEM>ROM:{rec_sq.mem_context[:140]}</MEM><LANG>{rec_sq.user}|"
                return ScientificSample(
                    epoch="language",
                    prompt=p_str,
                    thinking_trace="",
                    target_expr=rec_sq.assistant,
                    image=dark_retina.clone(),
                    next_image=dark_retina.clone(),
                    ood_x=[],
                    ood_y=[],
                    concept_tags=("language", "mem_grounding"),
                    exact_label_target=rec_sq.assistant,
                    source_dataset="SQuAD-MEM",
                )
            return _make_chat_sample(_pick_species(self._anneal_clean_species), tag_extra="anneal_clean")

        # 75% Pure Real Human Conversation, Multi-Turn & Stratified Instruction/Explanation SFT (0 copy-cheat!)
        if (n_key == "" and has_chat and ((not self.sciq and not self.squad_mem_chat) or r < 0.75)):
            sub = rng.random()
            if sub < 0.34:
                rec_c = _pick_species(self._casual_species)
            elif sub < 0.50 and self._empathy_chat_pool:
                rec_c = rng.choice(self._empathy_chat_pool)
            elif sub < 0.70 and self._multi_turn_pool:
                rec_c = rng.choice(self._multi_turn_pool)
            elif sub < 0.88:
                rec_c = _pick_species(self._instruct_species)
            else:
                rec_c = _pick_species(self._explain_species)
            return _make_chat_sample(rec_c)

        # 15% Stigmergic 0-Param Organ Reading Drills (SQuAD Reading Comprehension + SciQ + Sandbox <CALC>)
        if (n_key == "mem_grounding" or (n_key == "" and r < 0.90)) and (self.squad_mem_chat or self.sciq or self._rom_drill_facts):
            sub_r = rng.random()
            if self.squad_mem_chat and sub_r < 0.48:
                rec_sq = rng.choice(self.squad_mem_chat)
                q_in, think_out = _maybe_mutate(rec_sq.user, "", allow_typo=True)
                p_str = f"<MEM>ROM:{rec_sq.mem_context[:140]}</MEM><LANG>{q_in}|"
                return ScientificSample(
                    epoch="language",
                    prompt=p_str,
                    thinking_trace=think_out,
                    target_expr=rec_sq.assistant,
                    image=dark_retina.clone(),
                    next_image=dark_retina.clone(),
                    ood_x=[],
                    ood_y=[],
                    concept_tags=("language", "mem_grounding"),
                    exact_label_target=rec_sq.assistant,
                    source_dataset="SQuAD-MEM",
                )
            sub_r = (sub_r - 0.48) / 0.52 if self.squad_mem_chat else sub_r
            if sub_r < 0.25:
                # Procedural Sandbox <CALC> grounding drill (0 neural params memorized -> pure faithful reading!)
                op = rng.choice(["+", "-", "*"])
                a = rng.randint(2, 95)
                b = rng.randint(2, 45)
                res_val = (a + b) if op == "+" else ((a - b) if op == "-" else (a * b))
                expr_s = f"{a} {op} {b}"
                q_clean = rng.choice([f"what is {expr_s}?", f"calculate {expr_s}", f"{expr_s}"])
                fact_txt = f"{expr_s} = {res_val}"
                think_out = ""
                ans = rng.choice(
                    [
                        f"{expr_s} equals {res_val}.",
                        f"The answer to {expr_s} is {res_val}.",
                    ]
                )
                p_str = f"<MEM>ROM:{fact_txt}</MEM><LANG>{_augment_case(q_clean)}|"
                src_name = "Sandbox-CALC-Drill"
                q_in = q_clean
            elif self.sciq and (not self._rom_drill_facts or sub_r < 0.78):
                rec_s = rng.choice(self.sciq)
                q_in, think_out = _maybe_mutate(rec_s.question, "", allow_typo=True)
                fact_txt = f"{rec_s.explanation[:88]} -> {rec_s.answer}"
                ans = f"{rec_s.answer}. {rec_s.explanation[:95]}" if rng.random() < 0.5 else rec_s.answer
                p_str = f"<MEM>ROM:{fact_txt[:110]}</MEM><LANG>{q_in}|"
                src_name = "SciQ-ROM-Drill"
            else:
                key_name, fact_txt = rng.choice(self._rom_drill_facts)
                q_clean = _augment_case(
                    rng.choice(
                        [
                            f"what is {key_name}?",
                            f"can you tell me about {key_name}?",
                            f"can you explain {key_name}?",
                            f"explain {key_name}",
                            f"tell me about {key_name}",
                            f"how does {key_name} work?",
                        ]
                    )
                )
                use_rom = rng.random() < 0.85
                q_in, think_out = _maybe_mutate(q_clean, "", allow_typo=True)
                lead = rng.choice(["Sure! ", "Simply put, ", "Here is the key idea: ", ""])
                ans = f"{lead}{fact_txt}"[:150]
                p_str = f"<MEM>ROM:{fact_txt}</MEM><LANG>{q_in}|" if use_rom else f"<LANG>{q_in}|"
                src_name = "MiniRAG-ROM-Drill"

            return ScientificSample(
                epoch="language",
                prompt=p_str,
                thinking_trace=think_out,
                target_expr=ans,
                image=dark_retina.clone(),
                next_image=dark_retina.clone(),
                ood_x=[],
                ood_y=[],
                concept_tags=("language", "science_explanation"),
                exact_label_target=ans,
                source_dataset=src_name,
            )

        # 5% Genuine System-2 Multi-Step Verbal Arithmetic (non-redundant `<THINK>` steps -> concise `<ANS>`!)
        if n_key != "science_knowledge" and self.gsm8k and r < 0.95:
            rec_g = rng.choice(self.gsm8k)
            q_in, think_out = _maybe_mutate(rec_g.question, rec_g.steps[:140], allow_typo=False)
            ans_text = f"The answer is {rec_g.answer}."
            return ScientificSample(
                epoch="language",
                prompt=f"<LANG>{q_in}|",
                thinking_trace=think_out,
                target_expr=ans_text,
                image=dark_retina.clone(),
                next_image=dark_retina.clone(),
                ood_x=[],
                ood_y=[],
                concept_tags=("language", "math", "reasoning"),
                exact_label_target=rec_g.answer,
                source_dataset="GSM8K-Explained",
            )

        # 5% Clean Science Q&A (SciQ-AllenAI: explanation in `<THINK>`, distinct concise answer in `<ANS>`!)
        rec = rng.choice(self.sciq)
        q_in, think_out = _maybe_mutate(rec.question, rec.explanation[:90], allow_typo=True)
        use_rom = rng.random() < 0.50
        p_str = f"<MEM>ROM:{rec.explanation[:100]}</MEM><LANG>{q_in}|" if use_rom else f"<LANG>{q_in}|"
        return ScientificSample(
            epoch="language",
            prompt=p_str,
            thinking_trace=think_out,
            target_expr=rec.answer,
            image=dark_retina.clone(),
            next_image=dark_retina.clone(),
            ood_x=[],
            ood_y=[],
            concept_tags=("language", "science_explanation"),
            exact_label_target=rec.answer,
            source_dataset="SciQ-AllenAI",
        )

    def _sample_procedural_pot_math(self, rng: random.Random, forced_template: Optional[str] = None):
        """
        12 Infinite Procedural Program-of-Thoughts (`py: ...`) Math families (0 memorized lookup, exact verified!):
        Covers arithmetic word problems, percentages, linear equations, 2x2 systems, ratios, geometry/Pythagoras,
        arithmetic progressions, combined work rates, and modular/combinatorics counting.
        """
        from .universe import ScientificSample

        all_tpls = (
            "rows",
            "shop",
            "speed",
            "split",
            "discount",
            "linear_eq",
            "system_2x2",
            "ratio_prop",
            "geometry_area",
            "arithmetic_seq",
            "fractions_work",
            "combinatorics_mod",
        )
        tpl = forced_template if forced_template in all_tpls else rng.choice(all_tpls)
        if tpl == "rows":
            r = rng.randint(4, 18)
            c = rng.randint(5, 25)
            res = rng.randint(1, min(4, r - 1))
            ans = (r - res) * c
            q = f"There are {r} rows of {c} chairs. The first {res} rows are reserved. How many chairs are left?"
            py = f"total = {r} * {c}; reserved = {res} * {c}; ans = total - reserved"
        elif tpl == "shop":
            n = rng.randint(2, 12)
            p = rng.randint(3, 25)
            extra = rng.randint(4, 40)
            ans = n * p + extra
            q = f"Anna buys {n} books at ${p} each and a bag for ${extra}. How much does she spend in total?"
            py = f"books = {n} * {p}; ans = books + {extra}"
        elif tpl == "speed":
            v = rng.randint(20, 90)
            h1 = rng.randint(1, 5)
            h2 = rng.randint(1, 4)
            ans = v * (h1 + h2)
            q = f"A train travels at {v} km/h for {h1} hours and then {h2} more hours. What total distance does it cover?"
            py = f"hours = {h1} + {h2}; ans = {v} * hours"
        elif tpl == "split":
            g = rng.randint(2, 9)
            each = rng.randint(4, 24)
            rem = rng.randint(1, 15)
            tot = g * each + rem
            ans = each
            q = f"A teacher has {tot} pencils, keeps {rem} for herself, and splits the rest equally among {g} students. How many does each student get?"
            py = f"left = {tot} - {rem}; ans = left // {g}"
        elif tpl == "discount":
            p = rng.randint(5, 30) * 4
            d = rng.choice([25, 50, 75])
            ans = p - (p * d) // 100
            q = f"A jacket costs ${p} and is {d}% off. What is the sale price?"
            py = f"disc = {p} * {d} // 100; ans = {p} - disc"
        elif tpl == "linear_eq":
            a = rng.randint(2, 12)
            x_true = rng.randint(-15, 25)
            b = rng.randint(1, 40)
            c = a * x_true + b
            ans = x_true
            q = f"Solve for x: {a}x + {b} = {c}."
            py = f"rhs = {c} - {b}; ans = rhs // {a}"
        elif tpl == "system_2x2":
            x_true = rng.randint(5, 40)
            y_true = rng.randint(1, x_true - 1)
            s_val = x_true + y_true
            d_val = x_true - y_true
            ans = x_true
            q = f"Two numbers sum to {s_val} and their difference is {d_val}. What is the larger number?"
            py = f"ans = ({s_val} + {d_val}) // 2"
        elif tpl == "ratio_prop":
            a = rng.randint(2, 7)
            b = rng.randint(2, 7)
            k = rng.randint(3, 15)
            total = (a + b) * k
            ans = a * k
            q = f"Red and blue marbles are in the ratio {a}:{b}. If there are {total} marbles in total, how many are red?"
            py = f"unit = {total} // ({a} + {b}); ans = {a} * unit"
        elif tpl == "geometry_area":
            scale = rng.randint(1, 8)
            base_tri = rng.choice([(3, 4, 5), (5, 12, 13), (8, 15, 17)])
            leg1, leg2, hyp = base_tri[0] * scale, base_tri[1] * scale, base_tri[2] * scale
            if rng.random() < 0.5:
                ans = (leg1 * leg2) // 2
                q = f"A right triangle has legs of length {leg1} and {leg2}. What is its area?"
                py = f"ans = ({leg1} * {leg2}) // 2"
            else:
                ans = hyp
                q = f"A right triangle has legs of length {leg1} and {leg2}. What is the length of its hypotenuse?"
                py = f"sq = {leg1} ** 2 + {leg2} ** 2; ans = int(sq ** 0.5)"
        elif tpl == "arithmetic_seq":
            a1 = rng.randint(1, 15)
            d = rng.randint(2, 9)
            n = rng.randint(5, 16)
            an = a1 + (n - 1) * d
            ans = (n * (a1 + an)) // 2
            q = f"Find the sum of the first {n} terms of the arithmetic sequence starting at {a1} with common difference {d}."
            py = f"an = {a1} + ({n} - 1) * {d}; ans = ({n} * ({a1} + an)) // 2"
        elif tpl == "fractions_work":
            m = rng.randint(1, 5)
            a_base, b_base, tog_base = rng.choice([(6, 3, 2), (12, 4, 3), (12, 6, 4), (15, 10, 6), (20, 5, 4), (24, 8, 6)])
            a_t, b_t, together = a_base * m, b_base * m, tog_base * m
            ans = together
            q = f"Pump A fills a tank in {a_t} hours and Pump B fills it in {b_t} hours. How many hours do both pumps together take?"
            py = f"ans = ({a_t} * {b_t}) // ({a_t} + {b_t})"
        else:  # combinatorics_mod
            n = rng.randint(4, 12)
            # Choose 2 pairs: n*(n-1)//2 handshakes / edges
            ans = (n * (n - 1)) // 2
            q = f"In a room of {n} people, everyone shakes hands with every other person exactly once. How many handshakes occur?"
            py = f"ans = ({n} * ({n} - 1)) // 2"

        img = render_text_structure_32(q, accent_channel=0, size=self.image_size)
        nxt = render_text_structure_32(str(ans), accent_channel=1, size=self.image_size)
        return ScientificSample(
            epoch="math",
            prompt=f"<MATH>{q}|",
            thinking_trace=f"py: {py} -> {ans}",
            target_expr=str(ans),
            image=torch.from_numpy(img),
            next_image=torch.from_numpy(nxt),
            ood_x=[],
            ood_y=[],
            concept_tags=("math", "arithmetic", "reasoning"),
            exact_label_target=str(ans),
            source_dataset=f"ProgramOfThoughts-{tpl}",
        )

    def sample_real_physics_or_math(self, epoch: str, rng: random.Random):
        from .sandbox import safe_eval_expression
        from .universe import ScientificSample

        # Pure Super-Math Specialist Epoch (100% Math, ZERO physics curve-fitting bleed!):
        #   - 20% Infinite 12-family Procedural Program-of-Thoughts (`py: ...`)
        #   - 80% Balanced Stratified Real Math (GSM8K, Numina-TIR, Hendrycks-MATH Train, MetaMath, Orca, SVAMP/ASDiv)
        if epoch == "math":
            prog = max(0.15, min(1.0, float(getattr(self, "curriculum_progress", 1.0))))
            if rng.random() < 0.20 or not self.gsm8k:
                return self._sample_procedural_pot_math(rng)

            # Stratified source sampling so large datasets (MetaMath 50K) NEVER drown out GSM8K-PoT or MATH-Train!
            pool_weights = (
                ("gsm8k", 0.22),
                ("numina_math", 0.22),
                ("hendrycks_math", 0.20),
                ("metamath", 0.18),
                ("orca_math", 0.12),
                ("svamp_asdiv", 0.06),
            )
            avail = [(name, w) for name, w in pool_weights if self.math_pools.get(name)]
            if avail:
                tot_w = sum(w for _, w in avail)
                pick = rng.random() * tot_w
                chosen_pool = self.math_pools[avail[0][0]]
                acc_w = 0.0
                for name, w in avail:
                    acc_w += w
                    if pick <= acc_w:
                        chosen_pool = self.math_pools[name]
                        break
            else:
                chosen_pool = self.gsm8k

            pool_end = max(min(128, len(chosen_pool)), int(len(chosen_pool) * min(1.0, 0.25 + 0.75 * prog)))
            rec_g = chosen_pool[rng.randrange(pool_end)]
            think = f"py: {rec_g.pot} -> {rec_g.answer}" if (rec_g.pot and rng.random() < 0.60) else rec_g.steps[:240]
            img = render_text_structure_32(rec_g.question, accent_channel=0, size=self.image_size)
            nxt = render_text_structure_32(rec_g.answer, accent_channel=1, size=self.image_size)
            return ScientificSample(
                epoch="math",
                prompt=f"<MATH>{rec_g.question}|",
                thinking_trace=think,
                target_expr=rec_g.answer,
                image=torch.from_numpy(img),
                next_image=torch.from_numpy(nxt),
                ood_x=[],
                ood_y=[],
                concept_tags=("math", "arithmetic", "reasoning"),
                exact_label_target=rec_g.answer,
                source_dataset=f"Math-{rec_g.category}",
            )

        if not self.feynman:
            return None
        rec = rng.choice(self.feynman)
        xs_now = np.linspace(rec.low, rec.high, self.image_size * 2)
        xs_next = np.linspace(rec.low + 0.25 * (rec.high - rec.low), rec.high + 0.25 * (rec.high - rec.low), self.image_size * 2)

        ys_now = np.array([safe_eval_expression(rec.expr_1d, float(v)) or 0.0 for v in xs_now], dtype=np.float32)
        ys_next = np.array([safe_eval_expression(rec.expr_1d, float(v)) or 0.0 for v in xs_next], dtype=np.float32)
        ch = 0 if epoch == "math" else 1
        img = _render_1d_slice_32(xs_now, ys_now, self.image_size, ch=ch)
        nxt = _render_1d_slice_32(xs_next, ys_next, self.image_size, ch=ch)

        ood_x = [rec.high + k * 0.25 * max(rec.high - rec.low, 1.0) for k in (1, 2, 3)]
        ood_y = [safe_eval_expression(rec.expr_1d, v) or 0.0 for v in ood_x]
        tag = "<MATH><EQ>" if epoch == "math" else "<PHYS><EQ>"
        return ScientificSample(
            epoch=epoch,
            prompt=f"{tag}{rec.eq_id}|",
            thinking_trace=f"feynman {rec.eq_id} var={rec.var_name}",
            target_expr=rec.expr_1d,
            image=torch.from_numpy(img),
            next_image=torch.from_numpy(nxt),
            ood_x=ood_x,
            ood_y=ood_y,
            concept_tags=(epoch, "physics" if epoch == "physics" else "math", "algebra_simp"),
            source_dataset="AI-Feynman",
        )

    def sample_real_proof(self, rng: random.Random):
        from .universe import ScientificSample

        if not self.minif2f_valid:
            return None
        task = rng.choice(self.minif2f_valid)
        img = render_goal_graph_32(task.statement, task.goal_complexity, solved=False, size=self.image_size)
        nxt = render_goal_graph_32(task.statement, task.goal_complexity, solved=True, size=self.image_size)
        return ScientificSample(
            epoch="proof",
            prompt=f"<PROOF><LEAN>{task.statement}|",
            thinking_trace=task.thinking_trace,
            target_expr=task.reference_tactic,
            image=torch.from_numpy(img),
            next_image=torch.from_numpy(nxt),
            ood_x=[],
            ood_y=[],
            concept_tags=task.concept_tags,
            lean_task=task,
            source_dataset="MiniF2F-Lean4",
        )

    def sample_real_biology(self, rng: random.Random):
        from .universe import ScientificSample

        if not self.dna:
            return None
        rec = rng.choice(self.dna)
        # Split real DNA sequence into upstream (image) and downstream (next_image for JEPA!)
        half = len(rec.sequence) // 2
        img = render_dna_sequence_32(rec.sequence[: half + 8], size=self.image_size)
        nxt = render_dna_sequence_32(rec.sequence[half - 8 :], size=self.image_size)
        tata_hint = "tata-like" if ("tata" in rec.sequence or "taa" in rec.sequence) else "no-tata"
        return ScientificSample(
            epoch="biology",
            prompt=f"<BIO>dna:{rec.name[:10]}|",
            thinking_trace=f"gc={rec.gc_ratio} {tata_hint} motif",
            target_expr=rec.label,
            image=torch.from_numpy(img),
            next_image=torch.from_numpy(nxt),
            ood_x=[],
            ood_y=[],
            concept_tags=("biology", "mitosis" if rec.label == "promoter" else "colony", "dna_motif"),
            exact_label_target=rec.label,
            source_dataset="UCI-Ecoli-DNA",
        )

    def sample_real_cs(self, rng: random.Random):
        from .universe import ScientificSample

        prog = max(0.15, min(1.0, float(getattr(self, "curriculum_progress", 1.0))))
        r = rng.random()

        # 45% Multi-line AST-verified Python (Magicoder + Code-Alpaca), including Codex/HumanEval docstring->body drills!
        if self.code_instruct and (r < 0.45 or (not self.mbpp and not self.arc)):
            pool_end = max(min(256, len(self.code_instruct)), int(len(self.code_instruct) * min(1.0, 0.25 + 0.75 * prog)))
            rec_c = self.code_instruct[rng.randrange(pool_end)]
            # 35% of the time, format as HumanEval/Codex docstring->body completion so SOMA masters Codex style!
            m_hdr = re.match(r"^(def\s+[A-Za-z_][A-Za-z0-9_]*\s*\([^)]*\)(?:\s*->\s*[^:]+)?\s*:)\n(.+)$", rec_c.code, flags=re.DOTALL)
            if m_hdr and rng.random() < 0.35:
                hdr, body = m_hdr.group(1), m_hdr.group(2)
                doc_prompt = f'{hdr}\n    """{rec_c.instruction[:120]}"""\n'
                img = render_text_structure_32(rec_c.instruction, accent_channel=2, size=self.image_size)
                nxt = render_text_structure_32(body[:64], accent_channel=1, size=self.image_size)
                return ScientificSample(
                    epoch="cs",
                    prompt=f"<CS><CODE>{doc_prompt}|",
                    thinking_trace=f"implement body for {hdr[:48]}",
                    target_expr=body,
                    image=torch.from_numpy(img),
                    next_image=torch.from_numpy(nxt),
                    ood_x=[],
                    ood_y=[],
                    concept_tags=("cs", "python_code", "algorithm"),
                    exact_label_target=body,
                    source_dataset=f"{rec_c.source}-CodexStyle",
                )
            img = render_text_structure_32(rec_c.instruction, accent_channel=2, size=self.image_size)
            nxt = render_text_structure_32(rec_c.code[:64], accent_channel=1, size=self.image_size)
            return ScientificSample(
                epoch="cs",
                prompt=f"<CS><CODE>{rec_c.instruction}|",
                thinking_trace=f"plan clean Python: {rec_c.instruction[:64]}",
                target_expr=rec_c.code,
                image=torch.from_numpy(img),
                next_image=torch.from_numpy(nxt),
                ood_x=[],
                ood_y=[],
                concept_tags=("cs", "python_code", "algorithm"),
                exact_label_target=rec_c.code,
                source_dataset=rec_c.source,
            )

        # 38% Clean MBPP Train-Only multi-line Python with real executable unit tests (ZERO test-split leak!)
        if self.mbpp and (r < 0.83 or not self.arc):
            pool_end = max(min(64, len(self.mbpp)), int(len(self.mbpp) * min(1.0, 0.35 + 0.65 * prog)))
            rec_m = self.mbpp[rng.randrange(pool_end)]
            # Include function name hint from first test assert so the model knows exact signature (matches MBPP protocol!)
            fn_hint = ""
            m_fn = re.search(r"assert\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", rec_m.tests[0]) if rec_m.tests else None
            if m_fn:
                fn_hint = f" (fn: {m_fn.group(1)})"
            img = render_text_structure_32(rec_m.prompt_text, accent_channel=2, size=self.image_size)
            nxt = render_text_structure_32(rec_m.code[:64], accent_channel=1, size=self.image_size)
            return ScientificSample(
                epoch="cs",
                prompt=f"<CS><CODE>{rec_m.prompt_text}{fn_hint}|",
                thinking_trace=f"implement {m_fn.group(1) if m_fn else 'function'} cleanly",
                target_expr=rec_m.code,
                image=torch.from_numpy(img),
                next_image=torch.from_numpy(nxt),
                ood_x=[],
                ood_y=[],
                concept_tags=("cs", "linear_scan", "python_code"),
                python_tests=rec_m.tests,
                source_dataset="MBPP-TrainOnly",
            )

        if not self.arc:
            return None
        rec = rng.choice(self.arc)
        # JEPA World Model directly predicts the ARC-AGI output 2D grid from the input 2D grid!
        img = render_arc_grid_32(rec.test_in, size=self.image_size)
        nxt = render_arc_grid_32(rec.test_out, size=self.image_size)
        return ScientificSample(
            epoch="cs",
            prompt=f"<CS>arc:{rec.task_id[:8]}|",
            thinking_trace=rec.rule_summary,
            target_expr=rec.target_signature,
            image=torch.from_numpy(img),
            next_image=torch.from_numpy(nxt),
            ood_x=[],
            ood_y=[],
            concept_tags=("cs", "symmetry", "arc_grid"),
            exact_label_target=rec.target_signature,
            source_dataset="ARC-AGI",
        )
