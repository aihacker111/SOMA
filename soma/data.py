"""SOMA v4.5 Hybrid Language + Reasoning Data Pipeline (Parquet-native + True Epoch Shuffling)."""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .progress import LiveProgressBar
from .tokenizer import SingleDigitBPETokenizer

_ROBOTIC_PATTERNS = (
    "how can i help you today",
    "how can i assist you today",
    "how may i assist you",
    "as an ai language model",
    "as an artificial intelligence",
    "i am an ai assistant",
    "i'm an ai assistant",
)


def _is_robotic_boilerplate(messages: Sequence[Dict[str, str]]) -> bool:
    assts = [
        str(m.get("content", "")).strip()
        for m in messages
        if str(m.get("role", "")).lower() in ("assistant", "gpt", "model")
    ]
    if not assts:
        return True
    for txt in assts:
        low = txt.lower()
        if any(pat in low for pat in _ROBOTIC_PATTERNS):
            return True
    if (
        len(assts) == 1
        and len(assts[0].split()) <= 2
        and assts[0].lower().strip("!.?") in ("hello", "hi", "hey", "sure", "ok")
    ):
        return True
    return False


@dataclass
class VerifiableTask:
    category: str
    messages: List[Dict[str, str]]
    answer: str
    context: str = ""
    steps_depth: int = 2
    reference_trace: str = ""


def generate_verifiable_task(
    rng: random.Random,
    category: Optional[str] = None,
    min_depth: int = 2,
    max_depth: int = 4,
) -> VerifiableTask:
    """Zero-shortcut verifiable tasks scaling cleanly from 2..4 (train) to 5..7 steps (OOD Extrapolation)."""
    cat = category or rng.choice(["var_track", "arithmetic", "logic", "grounded_ctx"])
    depth = rng.randint(max(1, min_depth), max(min_depth, max_depth))

    if cat == "var_track":
        var_names = ["a", "b", "c", "d", "e", "f", "g", "h", "p", "q", "r", "s"]
        init_v = rng.randint(1, 9)
        vals: Dict[str, int] = {var_names[0]: init_v}
        stmts = [f"{var_names[0]} = {init_v}"]
        trace = [f"{var_names[0]}={init_v}"]
        for idx in range(1, min(depth + 1, len(var_names))):
            prev = var_names[idx - 1]
            cur = var_names[idx]
            op = rng.choice(["+", "-", "*"]) if abs(vals[prev]) <= 15 else rng.choice(["+", "-"])
            k = rng.randint(1, 5) if op == "*" else rng.randint(1, 9)
            if op == "+":
                nv = vals[prev] + k
            elif op == "-":
                nv = vals[prev] - k
            else:
                nv = vals[prev] * k
            vals[cur] = nv
            stmts.append(f"{cur} = {prev} {op} {k}")
            trace.append(f"{cur}={vals[prev]}{op}{k}={nv}")
        tgt = var_names[min(depth, len(var_names) - 1)]
        return VerifiableTask(
            category="var_track",
            messages=[{"role": "user", "content": f"Track these steps carefully: {'; '.join(stmts)}. What is {tgt}?"}],
            answer=str(vals[tgt]),
            steps_depth=depth,
            reference_trace=" -> ".join(trace),
        )

    if cat == "arithmetic":
        terms = [rng.randint(2, 25)]
        ops: List[str] = []
        running = terms[0]
        trace = [str(running)]
        for _ in range(depth):
            op = rng.choice(["+", "-"])
            val = rng.randint(1, 19)
            ops.append(op)
            terms.append(val)
            running = (running + val) if op == "+" else (running - val)
            trace.append(f"{op}{val}={running}")
        expr = str(terms[0]) + "".join(f" {op} {v}" for op, v in zip(ops, terms[1:]))
        return VerifiableTask(
            category="arithmetic",
            messages=[{"role": "user", "content": f"Compute the exact result step by step: {expr}"}],
            answer=str(running),
            steps_depth=depth,
            reference_trace=" ".join(trace),
        )

    if cat == "logic":
        entities = rng.sample(["Alex", "Maya", "Liam", "Nora", "Owen", "Zara", "Eli", "Tessa", "Kai", "Luna"], k=3)
        all_props = rng.sample(
            ["tall", "fast", "kind", "calm", "bright", "brave", "wise", "quick", "bold", "keen", "agile", "sharp"],
            k=min(depth + 4, 12),
        )
        chain_len = min(depth, len(all_props) - 3)
        chain = all_props[: chain_len + 1]
        distractor_chain = all_props[chain_len + 1 :]

        facts = [f"{entities[0]} is {chain[0]}.", f"{entities[1]} is {distractor_chain[0]}."]
        rules = [f"Everyone who is {chain[i]} is also {chain[i + 1]}." for i in range(chain_len)]
        for j in range(len(distractor_chain) - 1):
            rules.append(f"Everyone who is {distractor_chain[j]} is also {distractor_chain[j + 1]}.")
        rng.shuffle(rules)

        if rng.random() < 0.55:
            tgt_prop, ans = chain[-1], "Yes"
            tr = " -> ".join(chain) + " => Yes"
        else:
            tgt_prop, ans = distractor_chain[-1], "No"
            tr = f"{entities[0]} chain: {' -> '.join(chain)}; {tgt_prop} is on {entities[1]}'s branch => No"

        return VerifiableTask(
            category="logic",
            messages=[
                {"role": "user", "content": f"Based strictly on the rules, is {entities[0]} {tgt_prop}? Answer Yes or No."}
            ],
            context=" ".join(facts + rules),
            answer=ans,
            steps_depth=chain_len,
            reference_trace=tr,
        )

    n_hops = max(2, min(depth, 6))
    people = rng.sample(["Dr. Chen", "Prof. Patel", "Dr. Rossi", "Ms. Novak", "Mr. Sato", "Dr. Park"], k=3)
    nodes_pool = rng.sample(
        [
            "Team-A", "Team-B", "Team-C", "Oslo", "Kyoto", "Lima", "Bern", "Cairo", "Prague",
            "Lab-1", "Lab-2", "Lab-3", "Vault-X", "Vault-Y", "Vault-Z", "Node-7", "Node-8", "Node-9",
        ],
        k=3 * (n_hops - 1),
    )
    codes = [f"{rng.choice(['AX', 'BR', 'KT', 'MZ', 'VL'])}-{rng.randint(10, 99)}" for _ in range(3)]
    sentences: List[str] = []
    chains: List[List[str]] = []
    cursor = 0
    for pi, person in enumerate(people):
        mid = nodes_pool[cursor : cursor + n_hops - 1]
        cursor += n_hops - 1
        ch = [person] + mid + [codes[pi]]
        chains.append(ch)
        sentences.append(f"{ch[0]} is assigned to {ch[1]}.")
        for hi in range(1, len(ch) - 2):
            sentences.append(f"{ch[hi]} links to {ch[hi + 1]}.")
        sentences.append(f"{ch[-2]} uses project code {ch[-1]}.")
    rng.shuffle(sentences)
    pick_i = rng.randrange(len(people))
    return VerifiableTask(
        category="grounded_ctx",
        messages=[{"role": "user", "content": f"Follow the chain in the context: what is {people[pick_i]}'s project code?"}],
        context=" ".join(sentences),
        answer=codes[pick_i],
        steps_depth=n_hops,
        reference_trace=" -> ".join(chains[pick_i]),
    )


def verify_reasoning_answer(pred_text: str, task: VerifiableTask) -> Tuple[bool, float]:
    """100% programmatic exact verifier (fixed trailing `.0` normalization)."""
    pred = SingleDigitBPETokenizer.strip_think_tags(pred_text) or pred_text.strip()
    gold = task.answer.strip()
    if not pred or not gold:
        return False, 0.0

    def _norm_num(s: str) -> str:
        s = s.replace(",", "").strip()
        if "." in s:
            s = s.rstrip("0").rstrip(".") or "0"
        return s

    if task.category in ("arithmetic", "var_track", "gsm8k"):
        gold_clean = _norm_num(gold)
        m_hash = re.search(r"####\s*(-?\d+(?:\.\d+)?)", pred)
        if m_hash:
            ok = _norm_num(m_hash.group(1)) == gold_clean
            return ok, (1.0 if ok else 0.0)
        nums = [_norm_num(x) for x in re.findall(r"-?\d+(?:\.\d+)?", pred.replace(",", ""))]
        if not nums:
            return False, 0.0
        if nums[-1] == gold_clean:
            return True, 1.0
        if gold_clean in nums:
            return False, 0.25
        return False, 0.0

    if task.category == "logic":
        low = pred.lower()
        has_yes = bool(re.search(r"\byes\b", low))
        has_no = bool(re.search(r"\bno\b", low))
        if gold.lower() == "yes" and has_yes and not has_no:
            return True, 1.0
        if gold.lower() == "no" and has_no and not has_yes:
            return True, 1.0
        return False, 0.0

    return (True, 1.0) if gold.lower() in pred.lower() else (False, 0.0)


def _clean_text(s: str) -> str:
    return re.sub(r"[ \t]+", " ", str(s or "").replace("\r\n", "\n")).strip()


def _extract_human_chat_msgs(row: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
    """Normalize Parquet-native human dialogue datasets (`no_robots`, `dailydialog`, `soda`, `smol-smoltalk`)."""
    if isinstance(row.get("messages"), list):
        msgs = [
            {"role": str(m.get("role", "")).lower(), "content": _clean_text(m.get("content", ""))}
            for m in row["messages"]
            if isinstance(m, dict) and _clean_text(m.get("content", ""))
        ]
        return msgs if len(msgs) >= 2 else None

    for col in ("dialog", "dialogue", "utterances"):
        if isinstance(row.get(col), list) and len(row[col]) >= 2:
            turns = [_clean_text(u) for u in row[col] if _clean_text(u)]
            if len(turns) >= 2:
                if len(turns) % 2 == 1:
                    turns = turns[:-1]
                return [{"role": ("user" if i % 2 == 0 else "assistant"), "content": t} for i, t in enumerate(turns)]

    if isinstance(row.get("free_messages"), list) and isinstance(row.get("guided_messages"), list):
        msgs = []
        for u, a in zip(row["free_messages"], row["guided_messages"]):
            ut, at = _clean_text(u), _clean_text(a)
            if ut and at:
                msgs.extend([{"role": "user", "content": ut}, {"role": "assistant", "content": at}])
        return msgs if len(msgs) >= 2 else None

    u = _clean_text(row.get("prompt") or row.get("utterance") or row.get("question") or "")
    a = _clean_text(row.get("response") or row.get("answer") or "")
    if u and a:
        return [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    return None


def prepare_all_datasets(
    data_dir: Path,
    vocab_size: int = 8192,
    pretrain_tokens: int = 120_000_000,
    max_sft_convs: int = 100_000,
    max_dpo_pairs: int = 25_000,
    max_seq_len: int = 1024,
    synthetic_only: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """Prepare SOMA v4.5 Hybrid Pipeline (100% Parquet-native HuggingFace Hub sources)."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    stats: Dict[str, Any] = {}

    if synthetic_only:
        return _prepare_synthetic_smoke_data(
            data_dir, vocab_size=min(vocab_size, 1024), max_seq_len=max_seq_len, seed=seed
        )

    from datasets import load_dataset  # type: ignore

    # 1. Connect 4-pillar Parquet Pretrain Mix (FineWeb-Edu 40%, DCLM 30%, FineMath 15%, Cosmopedia 15%)
    sources: List[Tuple[str, float, Any]] = []
    source_specs = [
        ("fineweb-edu", 0.40, [("HuggingFaceTB/smollm-corpus", "fineweb-edu-dedup"), ("HuggingFaceFW/fineweb-edu", "sample-10BT")]),
        ("dclm-prose", 0.30, [("HuggingFaceFW/dclm_100BT", None), ("mlfoundations/dclm-baseline-1.0-parquet", None), ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2")]),
        ("finemath", 0.15, [("HuggingFaceTB/finemath", "finemath-4plus"), ("HuggingFaceTB/finemath", "finemath-3plus")]),
        ("cosmopedia", 0.15, [("HuggingFaceTB/smollm-corpus", "cosmopedia-v2")]),
    ]
    for label, weight, candidates in source_specs:
        for repo, cfg_name in candidates:
            try:
                ds = (
                    load_dataset(repo, cfg_name, split="train", streaming=True)
                    if cfg_name
                    else load_dataset(repo, split="train", streaming=True)
                )
                sources.append((label, weight, iter(ds)))
                print(
                    f"  [Pretrain {label:11s} {int(weight * 100):2d}%] Connected: {repo} ({cfg_name or 'default'})",
                    flush=True,
                )
                break
            except Exception:
                continue
    if not sources:
        raise RuntimeError("Could not connect to any HuggingFace pretraining dataset.")

    s_weights = [w for _, w, _ in sources]

    def _next_pretrain_doc() -> Optional[str]:
        for _ in range(12):
            idx = rng.choices(range(len(sources)), weights=s_weights, k=1)[0]
            try:
                row = next(sources[idx][2])
                txt = _clean_text(row.get("text") or row.get("content") or "")
                if len(txt) >= 100:
                    return txt
            except StopIteration:
                continue
        return None

    tok_path = data_dir / "tokenizer.json"
    if tok_path.exists():
        tokenizer = SingleDigitBPETokenizer.load(tok_path)
    else:
        print(f"  [Tokenizer] Sampling ~25 MB clean text for Single-Digit {vocab_size} BPE...", flush=True)
        sample_docs: List[str] = []
        sample_bytes = 0
        while sample_bytes < 25_000_000:
            doc = _next_pretrain_doc()
            if doc is None:
                break
            sample_docs.append(doc)
            sample_bytes += len(doc)
        for _ in range(400):
            vt = generate_verifiable_task(rng)
            sample_docs.append(f"{vt.context} {vt.messages[0]['content']} {vt.reference_trace} {vt.answer}")
        tokenizer = SingleDigitBPETokenizer(vocab_size=vocab_size)
        tokenizer.train_from_iterator(sample_docs, vocab_size=vocab_size, min_frequency=2)
        tokenizer.save(tok_path)

    # 2. Pack Continuous Pretrain Memmap (with trailing EOF flush)
    if pretrain_tokens > 0:
        val_target = max(200_000, int(pretrain_tokens * 0.02))
        train_target = max(1_000_000, pretrain_tokens - val_target)
        bar = LiveProgressBar("PRETRAIN PACK", total=pretrain_tokens, unit="tok")
        packed_tr = 0
        packed_va = 0
        batch_docs: List[str] = []

        def _flush(f_tr, f_va) -> None:
            nonlocal packed_tr, packed_va
            if not batch_docs:
                return
            encoded = tokenizer.encode_batch_raw(batch_docs)
            batch_docs.clear()
            tr_buf: List[int] = []
            va_buf: List[int] = []
            for ids in encoded:
                if len(ids) < 16:
                    continue
                seq = [tokenizer.BOS_ID] + ids + [tokenizer.EOS_ID]
                if packed_va < val_target and (packed_tr >= train_target or rng.random() < 0.02):
                    va_buf.extend(seq)
                    packed_va += len(seq)
                elif packed_tr < train_target:
                    tr_buf.extend(seq)
                    packed_tr += len(seq)
            if tr_buf:
                np.asarray(tr_buf, dtype=np.uint16).tofile(f_tr)
            if va_buf:
                np.asarray(va_buf, dtype=np.uint16).tofile(f_va)

        with (data_dir / "pretrain_train.bin").open("wb") as f_tr, (data_dir / "pretrain_val.bin").open("wb") as f_va:
            while packed_tr < train_target or packed_va < val_target:
                doc = _next_pretrain_doc()
                if doc is None:
                    break
                batch_docs.append(doc)
                if len(batch_docs) >= 256:
                    _flush(f_tr, f_va)
                    bar.update(
                        min(pretrain_tokens, packed_tr + packed_va),
                        info=f"tr={packed_tr / 1e6:.1f}M va={packed_va / 1e6:.2f}M",
                    )
            _flush(f_tr, f_va)
        bar.close(keep_final=True)
        stats["pretrain_train_tokens"] = packed_tr
        stats["pretrain_val_tokens"] = packed_va

    # 3. Hybrid SFT: 65% Parquet-native Human Chat (`no_think`) + 35% Concise Reasoning (`think`)
    if max_sft_convs > 0:
        chat_budget = int(max_sft_convs * 0.65)
        chat_streams = []
        for repo, split_name in (
            ("HuggingFaceH4/no_robots", "train"),
            ("roskoN/dailydialog", "train"),
            ("allenai/soda", "train"),
            ("HuggingFaceTB/smol-smoltalk", "train"),
        ):
            try:
                chat_streams.append((repo, iter(load_dataset(repo, split=split_name, streaming=True))))
                print(f"  [Hybrid Chat Source] Connected: {repo}", flush=True)
            except Exception:
                continue

        kept_tr = 0
        kept_va = 0
        bar = LiveProgressBar("HYBRID SFT", total=max_sft_convs, unit="conv")
        with (data_dir / "sft_train.jsonl").open("w", encoding="utf-8") as f_tr, (
            data_dir / "sft_val.jsonl"
        ).open("w", encoding="utf-8") as f_va:
            st_idx = 0
            while chat_streams and (kept_tr + kept_va) < chat_budget:
                name, it = chat_streams[st_idx % len(chat_streams)]
                st_idx += 1
                try:
                    row = next(it)
                except StopIteration:
                    chat_streams = [(n, i) for n, i in chat_streams if n != name]
                    continue
                msgs = _extract_human_chat_msgs(row)
                if not msgs or _is_robotic_boilerplate(msgs):
                    continue
                if tokenizer.encode_conversation(msgs, max_len=max_seq_len) is None:
                    continue
                line = json.dumps({"messages": msgs, "mode": "no_think", "source": name}, ensure_ascii=False) + "\n"
                if kept_va < max(500, int(max_sft_convs * 0.04)) and rng.random() < 0.04:
                    f_va.write(line)
                    kept_va += 1
                else:
                    f_tr.write(line)
                    kept_tr += 1
                bar.update(kept_tr + kept_va, info=f"chat tr={kept_tr:,} va={kept_va:,}")

            for repo, cfg_n, split_n in (
                ("openai/gsm8k", "main", "train"),
                ("microsoft/orca-math-word-problems-200k", None, "train"),
            ):
                if kept_tr + kept_va >= max_sft_convs:
                    break
                try:
                    ds_r = (
                        load_dataset(repo, cfg_n, split=split_n, streaming=True)
                        if cfg_n
                        else load_dataset(repo, split=split_n, streaming=True)
                    )
                    for row in ds_r:
                        if kept_tr + kept_va >= max_sft_convs:
                            break
                        q = _clean_text(row.get("question", ""))
                        a = _clean_text(row.get("answer", ""))
                        if not q or not a or len(a) > 900:
                            continue
                        if "####" in a:
                            tr_p, ans_p = a.rsplit("####", 1)
                            asst = f"<THINK>{tr_p.strip()}</THINK>The answer is {ans_p.strip()}."
                        else:
                            asst = f"<THINK>{a}</THINK>{a.splitlines()[-1].strip()}"
                        msgs = [{"role": "user", "content": q}, {"role": "assistant", "content": asst}]
                        if tokenizer.encode_conversation(msgs, max_len=max_seq_len) is None:
                            continue
                        line = json.dumps({"messages": msgs, "mode": "think", "source": repo}, ensure_ascii=False) + "\n"
                        if kept_va < max(800, int(max_sft_convs * 0.04)) and rng.random() < 0.04:
                            f_va.write(line)
                            kept_va += 1
                        else:
                            f_tr.write(line)
                            kept_tr += 1
                        bar.update(kept_tr + kept_va, info=f"think tr={kept_tr:,} va={kept_va:,}")
                except Exception:
                    continue
        bar.close(keep_final=True)
        stats["sft_train_convs"] = kept_tr
        stats["sft_val_convs"] = kept_va

    # 4. DPO Pairs + GSM8K Pool
    if max_dpo_pairs > 0:
        try:
            dpo_ds = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split="train_prefs", streaming=True)
            kept_dpo = 0
            with (data_dir / "dpo_pairs.jsonl").open("w", encoding="utf-8") as f_dpo:
                for row in dpo_ds:
                    if kept_dpo >= max_dpo_pairs:
                        break
                    c_m = _extract_human_chat_msgs({"messages": row.get("chosen")})
                    r_m = _extract_human_chat_msgs({"messages": row.get("rejected")})
                    if not c_m or not r_m or c_m[:-1] != r_m[:-1] or _is_robotic_boilerplate(c_m):
                        continue
                    if (
                        tokenizer.encode_conversation(c_m, max_len=max_seq_len) is None
                        or tokenizer.encode_conversation(r_m, max_len=max_seq_len) is None
                    ):
                        continue
                    f_dpo.write(json.dumps({"chosen": c_m, "rejected": r_m}, ensure_ascii=False) + "\n")
                    kept_dpo += 1
            stats["dpo_pairs"] = kept_dpo
        except Exception:
            pass

    try:
        gsm_ds = load_dataset("openai/gsm8k", "main", split="train")
        n_gsm = 0
        with (data_dir / "gsm8k_train.jsonl").open("w", encoding="utf-8") as fg:
            for row in gsm_ds:
                q = _clean_text(row.get("question", ""))
                a_full = _clean_text(row.get("answer", ""))
                if "####" in a_full:
                    tr_p, ans_p = a_full.rsplit("####", 1)
                    rec = {"question": q, "trace": tr_p.strip(), "answer": ans_p.strip().replace(",", "")}
                    fg.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    n_gsm += 1
        stats["gsm8k_train"] = n_gsm
    except Exception:
        pass
    return stats


def _prepare_synthetic_smoke_data(
    data_dir: Path,
    vocab_size: int = 1024,
    max_seq_len: int = 256,
    seed: int = 42,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    base_texts = [
        "Language and reasoning grow together when cellular columns cooperate across recurrent loops.",
        "Water freezes at 0 degrees Celsius and boils at 100 degrees Celsius under standard pressure.",
        "Friends talk naturally about their day, feelings, hobbies, and ideas without sounding robotic.",
        "When solving a multi-step equation, track each variable carefully from first step to final answer.",
    ]
    docs: List[str] = []
    for _ in range(300):
        t = generate_verifiable_task(rng)
        docs.append(
            f"{rng.choice(base_texts)} {t.context} {t.messages[0]['content']} {t.reference_trace} Answer: {t.answer}."
        )

    tok = SingleDigitBPETokenizer(vocab_size=vocab_size)
    tok.train_from_iterator(docs, vocab_size=vocab_size, min_frequency=1)
    tok.save(data_dir / "tokenizer.json")

    tr_ids: List[int] = []
    va_ids: List[int] = []
    for i, d in enumerate(docs):
        seq = [tok.BOS_ID] + tok.encode_raw(d) + [tok.EOS_ID]
        if i % 10 == 0:
            va_ids.extend(seq)
        else:
            tr_ids.extend(seq)
    np.asarray(tr_ids, dtype=np.uint16).tofile(data_dir / "pretrain_train.bin")
    np.asarray(va_ids, dtype=np.uint16).tofile(data_dir / "pretrain_val.bin")

    convs = [
        [
            {"role": "user", "content": "Hey, how are you doing today?"},
            {"role": "assistant", "content": "Doing pretty well, thanks! Just enjoying a quiet morning. How is your day going?"},
        ],
        [
            {"role": "user", "content": "What is your name?"},
            {"role": "assistant", "content": "I am SOMA, a small cortical language model. Nice to meet you!"},
        ],
        [
            {"role": "user", "content": "I had a rough day at work."},
            {"role": "assistant", "content": "I am sorry to hear that. Want to vent about what happened?"},
        ],
    ]
    for _ in range(60):
        vt = generate_verifiable_task(rng, min_depth=2, max_depth=3)
        convs.append(
            [
                {"role": "user", "content": (f"{vt.context} " if vt.context else "") + vt.messages[0]["content"]},
                {"role": "assistant", "content": f"<THINK>{vt.reference_trace}</THINK>The answer is {vt.answer}."},
            ]
        )

    with (data_dir / "sft_train.jsonl").open("w", encoding="utf-8") as ftr, (
        data_dir / "sft_val.jsonl"
    ).open("w", encoding="utf-8") as fva:
        for i, m in enumerate(convs):
            line = json.dumps({"messages": m, "source": "synthetic"}, ensure_ascii=False) + "\n"
            if i % 6 == 0:
                fva.write(line)
            else:
                ftr.write(line)

    with (data_dir / "dpo_pairs.jsonl").open("w", encoding="utf-8") as fd:
        for m in convs[:20]:
            bad_a = {"role": "assistant", "content": "Hello! How can I help you today?"}
            fd.write(json.dumps({"chosen": [m[0], m[1]], "rejected": [m[0], bad_a]}, ensure_ascii=False) + "\n")

    return {
        "synthetic": True,
        "vocab_size": tok.vocab_size,
        "pretrain_train_tokens": len(tr_ids),
        "sft_convs": len(convs),
    }


class PretrainMemmapLoader:
    """Zero-copy uint16 pretrain loader with int16 GPU VRAM preload & shuffled non-overlapping epochs."""

    def __init__(self, bin_path: Path, device: torch.device, preload_gpu: bool = False) -> None:
        self.bin_path = Path(bin_path)
        self.device = device
        arr = np.memmap(self.bin_path, dtype=np.uint16, mode="r")
        self.num_tokens = int(arr.shape[0])
        self._memmap = arr
        self._gpu_buf: Optional[torch.Tensor] = None
        self._chunk_starts: Optional[np.ndarray] = None
        self._chunk_seq_len: int = 0
        self._chunk_pos: int = 0
        if preload_gpu and device.type == "cuda":
            self._gpu_buf = torch.from_numpy(np.array(arr, dtype=np.int16)).to(device)

    def _refill_epoch_chunks(self, seq_len: int, rng: random.Random) -> None:
        max_start = max(1, self.num_tokens - seq_len - 1)
        offset = rng.randrange(0, min(seq_len, max_start)) if max_start > 1 else 0
        starts = np.arange(offset, max_start, seq_len, dtype=np.int64)
        if starts.size == 0:
            starts = np.asarray([0], dtype=np.int64)
        np.random.default_rng(rng.randrange(1 << 30)).shuffle(starts)
        self._chunk_starts = starts
        self._chunk_seq_len = seq_len
        self._chunk_pos = 0

    def sample_batch(
        self,
        batch_size: int,
        seq_len: int,
        rng: random.Random,
        without_replacement: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        max_start = max(1, self.num_tokens - seq_len - 1)
        if without_replacement and max_start > seq_len:
            picked: List[int] = []
            while len(picked) < batch_size:
                if (
                    self._chunk_starts is None
                    or self._chunk_seq_len != seq_len
                    or self._chunk_pos >= len(self._chunk_starts)
                ):
                    self._refill_epoch_chunks(seq_len, rng)
                assert self._chunk_starts is not None
                take = min(batch_size - len(picked), len(self._chunk_starts) - self._chunk_pos)
                picked.extend(self._chunk_starts[self._chunk_pos : self._chunk_pos + take].tolist())
                self._chunk_pos += take
            starts_np = np.asarray(picked, dtype=np.int64)
            if self._gpu_buf is not None:
                starts_t = torch.from_numpy(starts_np).to(self.device)
                offs = torch.arange(seq_len + 1, device=self.device).unsqueeze(0)
                chunk = self._gpu_buf[starts_t.unsqueeze(1) + offs].long()
                return chunk[:, :-1], chunk[:, 1:]
        else:
            if self._gpu_buf is not None:
                starts_t = torch.randint(0, max_start, (batch_size,), device=self.device)
                offs = torch.arange(seq_len + 1, device=self.device).unsqueeze(0)
                chunk = self._gpu_buf[starts_t.unsqueeze(1) + offs].long()
                return chunk[:, :-1], chunk[:, 1:]
            starts_np = np.asarray([rng.randrange(0, max_start) for _ in range(batch_size)], dtype=np.int64)

        rows = np.stack([self._memmap[s : s + seq_len + 1] for s in starts_np], axis=0).astype(np.int64)
        t = torch.from_numpy(rows).to(self.device)
        return t[:, :-1], t[:, 1:]


class SFTConversationLoader:
    """Hybrid SFT loader with exact without-replacement epoch shuffling."""

    def __init__(
        self,
        jsonl_path: Path,
        tokenizer: SingleDigitBPETokenizer,
        max_seq_len: int = 1024,
        include_verifiable_mix: float = 0.15,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_seq_len = int(max_seq_len)
        self.include_verifiable_mix = float(include_verifiable_mix)
        self.encoded: List[Tuple[List[int], List[int]]] = []
        self._order: List[int] = []
        self._pos: int = 0
        if jsonl_path.exists():
            with jsonl_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    enc = tokenizer.encode_conversation(
                        obj.get("messages") or [],
                        max_len=self.max_seq_len,
                        context=str(obj.get("context") or ""),
                        strip_history_think=True,
                    )
                    if enc is not None:
                        self.encoded.append(enc)

    def __len__(self) -> int:
        return len(self.encoded)

    def _next_encoded(self, rng: random.Random) -> Tuple[List[int], List[int]]:
        if self._pos >= len(self._order):
            self._order = list(range(len(self.encoded)))
            rng.shuffle(self._order)
            self._pos = 0
        item = self.encoded[self._order[self._pos]]
        self._pos += 1
        return item

    def sample_batch(
        self,
        batch_size: int,
        device: torch.device,
        rng: random.Random,
        without_replacement: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        pairs: List[Tuple[List[int], List[int]]] = []
        for _ in range(batch_size):
            if (not self.encoded) or (self.include_verifiable_mix > 0.0 and rng.random() < self.include_verifiable_mix):
                vt = generate_verifiable_task(rng, min_depth=2, max_depth=4)
                msgs = list(vt.messages) + [
                    {"role": "assistant", "content": f"<THINK>{vt.reference_trace}</THINK>The answer is {vt.answer}."}
                ]
                enc = self.tokenizer.encode_conversation(msgs, max_len=self.max_seq_len, context=vt.context)
                if enc is not None:
                    pairs.append(enc)
                    continue
            if self.encoded:
                pairs.append(self._next_encoded(rng) if without_replacement else rng.choice(self.encoded))

        max_l = max(len(p[0]) for p in pairs)
        pad_l = self.max_seq_len
        for b_len in (128, 256, 384, 512, 768, self.max_seq_len):
            if max_l <= b_len:
                pad_l = min(self.max_seq_len, b_len)
                break
        pad_id = self.tokenizer.PAD_ID
        inps = [p[0][:pad_l] + [pad_id] * max(0, pad_l - len(p[0])) for p in pairs]
        tgts = [p[1][:pad_l] + [-100] * max(0, pad_l - len(p[1])) for p in pairs]
        return (
            torch.tensor(inps, dtype=torch.long, device=device),
            torch.tensor(tgts, dtype=torch.long, device=device),
        )


class DPOPreferenceLoader:
    """DPO preference loader with exact without-replacement epoch shuffling."""

    def __init__(self, jsonl_path: Path, tokenizer: SingleDigitBPETokenizer, max_seq_len: int = 1024) -> None:
        self.pairs: List[Tuple[int, List[int], List[int]]] = []
        self.tokenizer = tokenizer
        self._order: List[int] = []
        self._pos: int = 0
        if jsonl_path.exists():
            with jsonl_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    c_m = obj.get("chosen") or []
                    r_m = obj.get("rejected") or []
                    if len(c_m) < 2 or len(r_m) < 2:
                        continue
                    p_ids = tokenizer.format_chat_prompt(c_m[:-1], max_prompt_tokens=max_seq_len - 32)
                    c_a = tokenizer.encode_raw(str(c_m[-1].get("content", "")).strip()) + [tokenizer.END_ID, tokenizer.EOS_ID]
                    r_a = tokenizer.encode_raw(str(r_m[-1].get("content", "")).strip()) + [tokenizer.END_ID, tokenizer.EOS_ID]
                    if (
                        len(p_ids) + len(c_a) <= max_seq_len
                        and len(p_ids) + len(r_a) <= max_seq_len
                        and len(c_a) >= 3
                        and len(r_a) >= 3
                    ):
                        self.pairs.append((len(p_ids), p_ids + c_a, p_ids + r_a))

    def __len__(self) -> int:
        return len(self.pairs)

    def _next_pair(self, rng: random.Random) -> Tuple[int, List[int], List[int]]:
        if self._pos >= len(self._order):
            self._order = list(range(len(self.pairs)))
            rng.shuffle(self._order)
            self._pos = 0
        item = self.pairs[self._order[self._pos]]
        self._pos += 1
        return item

    def sample_batch(
        self,
        batch_size: int,
        device: torch.device,
        rng: random.Random,
        without_replacement: bool = True,
    ) -> Optional[Dict[str, torch.Tensor]]:
        if not self.pairs:
            return None
        n_pick = min(batch_size, len(self.pairs))
        picks = [self._next_pair(rng) if without_replacement else rng.choice(self.pairs) for _ in range(n_pick)]
        pad_id = self.tokenizer.PAD_ID
        max_c = max(len(x[1]) for x in picks)
        max_r = max(len(x[2]) for x in picks)
        return {
            "prompt_lens": torch.tensor([x[0] for x in picks], dtype=torch.long, device=device),
            "chosen_ids": torch.tensor(
                [x[1] + [pad_id] * (max_c - len(x[1])) for x in picks], dtype=torch.long, device=device
            ),
            "rejected_ids": torch.tensor(
                [x[2] + [pad_id] * (max_r - len(x[2])) for x in picks], dtype=torch.long, device=device
            ),
        }


class GSM8KTaskPool:
    def __init__(self, jsonl_path: Path) -> None:
        self.tasks: List[VerifiableTask] = []
        if jsonl_path.exists():
            with jsonl_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    q = str(obj.get("question", "")).strip()
                    a = str(obj.get("answer", "")).strip()
                    tr = str(obj.get("trace", "")).strip()
                    if q and a:
                        self.tasks.append(
                            VerifiableTask("gsm8k", [{"role": "user", "content": q}], a, steps_depth=3, reference_trace=tr)
                        )

    def __len__(self) -> int:
        return len(self.tasks)

    def sample(self, rng: random.Random) -> VerifiableTask:
        if self.tasks and rng.random() < 0.45:
            return rng.choice(self.tasks)
        return generate_verifiable_task(rng, min_depth=2, max_depth=4)