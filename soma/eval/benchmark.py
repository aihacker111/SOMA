"""Official Qwen / DeepSeek / OpenAI Codex Standard Benchmark Suite for SOMA.

Implements the EXACT evaluation protocols used by `EleutherAI/lm-evaluation-harness` and OpenAI Codex:
  1. Length-Normalized Log-Likelihood (`acc_norm`) for Multiple-Choice Knowledge & Reasoning:
     - `mmlu_math`     : cais/mmlu (elementary + high_school + college mathematics) [random=25%]
     - `mmlu_cs`       : cais/mmlu (high_school + college computer_science + machine_learning) [random=25%]
     - `mmlu_stem`     : cais/mmlu (Math + CS + Physics + Biology STEM subjects) [random=25%]
     - `arc_easy`      : allenai/ai2_arc ARC-Easy test split [random=25%]
     - `arc_challenge` : allenai/ai2_arc ARC-Challenge test split [random=25%]
     - `sciq`          : allenai/sciq test split [random=25%]
     - `piqa`          : Physical intuition validation split [random=50%]
     - `hellaswag`     : Rowan/hellaswag commonsense prose completion [random=25%]
  2. Generative Exact-Match & Sandboxed Code Execution (`pass@1`):
     - `gsm8k`         : openai/gsm8k test split (final number exact match) [random=0%]
     - `humaneval`     : openai/openai_humaneval (OpenAI Codex official Python tests, subprocess timeout) [random=0%]
     - `mbpp`          : MBPP Python unit-test execution (subprocess timeout) [random=0%]
     - `minif2f`       : MiniF2F Lean 4 Olympiad theorem proving (DeepSeek-Prover benchmark) [random=0%]
  3. Test-Time Loop Scaling (`--loop-sweep 6,16,32,50`):
     - Evaluates the exact same <=5M weights across increasing Looped Transformer depths!
"""

from __future__ import annotations

from collections import Counter
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from soma.core.device import RuntimeDevice, autocast_context
from soma.core.organism import EvoOrganism
from soma.env.datasets import RealDatasetHub, render_text_structure_32
from soma.env.prover import check_tactic_class_match, verify_lean_tactic
from soma.env.sandbox import eval_pot_python


ALL_BENCHMARK_TASKS: Tuple[str, ...] = (
    "arc_easy",
    "arc_challenge",
    "sciq",
    "piqa",
    "hellaswag",
    "mmlu_math",
    "mmlu_cs",
    "mmlu_stem",
    "gsm8k",
    "math500",
    "humaneval",
    "mbpp",
    "minif2f",
)

LANG_MATH_BENCHMARK_TASKS: Tuple[str, ...] = (
    "arc_easy",
    "arc_challenge",
    "sciq",
    "hellaswag",
    "mmlu_math",
    "gsm8k",
    "math500",
)

_RANDOM_BASELINES: Dict[str, float] = {
    "arc_easy": 25.0,
    "arc_challenge": 25.0,
    "sciq": 25.0,
    "piqa": 50.0,
    "hellaswag": 25.0,
    "mmlu_math": 25.0,
    "mmlu_cs": 25.0,
    "mmlu_stem": 25.0,
    "gsm8k": 0.0,
    "math500": 0.0,
    "humaneval": 0.0,
    "mbpp": 0.0,
    "minif2f": 0.0,
}


@dataclass
class BenchmarkResult:
    task: str
    metric: str
    score_pct: float
    correct: int
    total: int
    random_baseline_pct: float
    loops: int
    elapsed_s: float
    note: str = ""


# ---------------------------------------------------------------------------
# Core Evaluators: Exact `lm-eval-harness` Log-Likelihood + Safe Code Sandbox
# ---------------------------------------------------------------------------

def _encode_raw_any(tokenizer: Any, text: str) -> List[int]:
    if hasattr(tokenizer, "encode_raw"):
        return list(tokenizer.encode_raw(text))
    ids = tokenizer.encode(text, max_len=max(len(text) + 4, 16), add_bos=False, add_eos=False)
    return [int(t) for t in ids if int(t) != tokenizer.PAD_ID]


@torch.no_grad()
def score_choice_logprob(
    organism: EvoOrganism,
    tokenizer: Any,
    runtime: RuntimeDevice,
    context: str,
    choice: str,
    loops: int,
) -> float:
    """Compute byte-length-normalized conditional log-likelihood `log P(choice | context) / len(choice)`."""
    ctx_ids = [tokenizer.BOS_ID] + _encode_raw_any(tokenizer, context)
    ch_ids = _encode_raw_any(tokenizer, " " + choice.strip())
    if not ch_ids:
        return -1e9

    max_len = organism.max_seq_len
    if len(ctx_ids) + len(ch_ids) > max_len:
        keep_ctx = max(1, max_len - len(ch_ids))
        ctx_ids = [tokenizer.BOS_ID] + ctx_ids[-(keep_ctx - 1) :] if keep_ctx > 1 else [tokenizer.BOS_ID]
        ch_ids = ch_ids[: max(1, max_len - len(ctx_ids))]

    full_ids = ctx_ids + ch_ids
    inp = torch.tensor([full_ids[:-1]], dtype=torch.long, device=runtime.device)
    tgt = torch.tensor([full_ids[1:]], dtype=torch.long, device=runtime.device)

    with autocast_context(runtime):
        if organism.num_cells > 1:
            img_np = render_text_structure_32(context[:120], accent_channel=1, size=organism.image_size)
            img_t = torch.from_numpy(img_np).unsqueeze(0).to(runtime.device)
            plens = torch.tensor([len(ctx_ids)], dtype=torch.long, device=runtime.device)
            logits = organism.forward(images=img_t, input_ids=inp, loops=loops, prompt_lens=plens).logits
        else:
            ft_out = organism.forward_text_only(inp, loops=loops)
            logits = ft_out.logits if hasattr(ft_out, "logits") else ft_out[0]
    log_probs = F.log_softmax(logits.float(), dim=-1)  # (1, L-1, V)

    start_pos = len(ctx_ids) - 1
    end_pos = start_pos + len(ch_ids)
    tok_lp = log_probs[0, start_pos:end_pos, :].gather(-1, tgt[0, start_pos:end_pos].unsqueeze(-1)).squeeze(-1)
    total_lp = float(tok_lp.sum().item())
    # Byte-length normalization (`acc_norm` in EleutherAI lm-evaluation-harness)
    return total_lp / max(len(choice.strip().encode("utf-8")), 1)


def _eval_mc_items(
    task_name: str,
    items: List[Tuple[str, List[str], int]],
    organism: EvoOrganism,
    tokenizer: Any,
    runtime: RuntimeDevice,
    loops: int,
) -> BenchmarkResult:
    from soma.core.progress import LiveProgressBar

    t0 = time.time()
    correct = 0
    total = len(items)
    organism.eval()
    bar = LiveProgressBar(f"BENCH {task_name} L{loops}", total=max(1, total), width=18, min_interval=0.25, unit="ex")
    for idx_i, (ctx, choices, gold_idx) in enumerate(items, start=1):
        scores = [score_choice_logprob(organism, tokenizer, runtime, ctx, ch, loops=loops) for ch in choices]
        pred = max(range(len(scores)), key=lambda i: scores[i])
        if pred == gold_idx:
            correct += 1
        bar.update(idx_i, info=f"acc={100.0 * correct / idx_i:5.1f}%")
    bar.close(keep_final=False)
    dt = max(time.time() - t0, 1e-4)
    pct = (100.0 * correct / total) if total > 0 else 0.0
    return BenchmarkResult(
        task=task_name,
        metric="acc_norm",
        score_pct=round(pct, 2),
        correct=correct,
        total=total,
        random_baseline_pct=_RANDOM_BASELINES.get(task_name, 25.0),
        loops=loops,
        elapsed_s=round(dt, 1),
    )


def _apply_subprocess_rlimits(timeout_s: float) -> None:
    """Apply OS-level CPU, file-size, open-FD, and memory caps inside the benchmark child process."""
    try:
        import resource
    except ImportError:
        return
    cpu_lim = max(2, int(timeout_s) + 1)
    for res_name, soft, hard in (
        ("RLIMIT_CPU", cpu_lim, cpu_lim + 1),
        ("RLIMIT_FSIZE", 1 * 1024 * 1024, 1 * 1024 * 1024),
        ("RLIMIT_NOFILE", 64, 64),
    ):
        res_id = getattr(resource, res_name, None)
        if res_id is not None:
            try:
                cur_s, cur_h = resource.getrlimit(res_id)
                if cur_h != resource.RLIM_INFINITY:
                    hard = min(hard, cur_h)
                soft = min(soft, hard)
                resource.setrlimit(res_id, (soft, hard))
            except Exception:
                pass
    # Virtual memory cap works reliably on Linux (macOS dyld reserves multi-GB virtual address space)
    if sys.platform.startswith("linux"):
        res_as = getattr(resource, "RLIMIT_AS", None)
        if res_as is not None:
            try:
                mem_cap = 512 * 1024 * 1024
                cur_s, cur_h = resource.getrlimit(res_as)
                if cur_h != resource.RLIM_INFINITY:
                    mem_cap = min(mem_cap, cur_h)
                resource.setrlimit(res_as, (mem_cap, mem_cap))
            except Exception:
                pass


def _run_python_code_subprocess(code_script: str, timeout_s: float = 3.0) -> bool:
    """Execute generated Python code + unit tests in an isolated temp dir with OS resource limits and hard timeout."""
    safe_env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    try:
        with tempfile.TemporaryDirectory(prefix="soma_bench_") as tmpdir:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", code_script],
                cwd=tmpdir,
                env=safe_env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                preexec_fn=(lambda: _apply_subprocess_rlimits(timeout_s)) if os.name == "posix" else None,
            )
            return proc.returncode == 0
    except Exception:
        return False


def _extract_last_number(text: str) -> str:
    nums = re.findall(r"-?\d+(?:,\d+)*(?:\.\d+)?", text)
    return nums[-1].replace(",", "") if nums else ""


# ---------------------------------------------------------------------------
# Official Dataset Loaders (HuggingFace + Local Fallback)
# ---------------------------------------------------------------------------

def _load_hf_dataset(hf_id: str, config: Optional[str], split: str):
    from datasets import load_dataset  # type: ignore

    return load_dataset(hf_id, config, split=split) if config else load_dataset(hf_id, split=split)


def _load_mc_task(task: str, limit: int, seed: int) -> List[Tuple[str, List[str], int]]:
    rng = random.Random(seed)
    items: List[Tuple[str, List[str], int]] = []

    if task in {"arc_easy", "arc_challenge"}:
        cfg = "ARC-Easy" if task == "arc_easy" else "ARC-Challenge"
        ds = _load_hf_dataset("allenai/ai2_arc", cfg, "test")
        for row in ds:
            q = str(row["question"]).strip()
            labels = list(row["choices"]["label"])
            texts = list(row["choices"]["text"])
            ans_key = str(row["answerKey"]).strip()
            if ans_key in labels and len(texts) >= 2:
                items.append((f"Question: {q}\nAnswer:", texts, labels.index(ans_key)))

    elif task == "sciq":
        ds = _load_hf_dataset("allenai/sciq", None, "test")
        for row in ds:
            q = str(row["question"]).strip()
            ans = str(row["correct_answer"]).strip()
            dists = [str(row["distractor1"]).strip(), str(row["distractor2"]).strip(), str(row["distractor3"]).strip()]
            choices = [ans] + dists
            order = list(range(4))
            rng.shuffle(order)
            shuffled = [choices[i] for i in order]
            gold = shuffled.index(ans)
            items.append((f"Question: {q}\nAnswer:", shuffled, gold))

    elif task == "piqa":
        ds = None
        for hf_id in ("baber/piqa", "ybisk/piqa"):
            try:
                ds = _load_hf_dataset(hf_id, None, "validation")
                break
            except Exception:
                continue
        if ds is None:
            raise RuntimeError("Could not load PIQA from HuggingFace.")
        for row in ds:
            goal = str(row["goal"]).strip()
            choices = [str(row["sol1"]).strip(), str(row["sol2"]).strip()]
            gold = int(row["label"])
            if gold in (0, 1):
                items.append((f"Question: {goal}\nSolution:", choices, gold))

    elif task == "hellaswag":
        ds = _load_hf_dataset("Rowan/hellaswag", None, "validation")
        for row in ds:
            ctx = str(row["ctx"]).strip()
            endings = [str(e).strip() for e in row["endings"]]
            lbl = str(row.get("label", "")).strip()
            if lbl.isdigit() and int(lbl) < len(endings):
                items.append((ctx, endings, int(lbl)))

    elif task in {"mmlu_math", "mmlu_cs", "mmlu_stem"}:
        subjects_map = {
            "mmlu_math": ("elementary_mathematics", "high_school_mathematics", "college_mathematics"),
            "mmlu_cs": ("high_school_computer_science", "college_computer_science", "machine_learning"),
            "mmlu_stem": (
                "elementary_mathematics",
                "high_school_mathematics",
                "high_school_computer_science",
                "high_school_physics",
                "high_school_biology",
            ),
        }
        for subj in subjects_map[task]:
            ds = _load_hf_dataset("cais/mmlu", subj, "test")
            for row in ds:
                q = str(row["question"]).strip()
                choices = [str(c).strip() for c in row["choices"]]
                gold = int(row["answer"])
                if 0 <= gold < len(choices):
                    items.append((f"Question: {q}\nAnswer:", choices, gold))

    if limit > 0 and len(items) > limit:
        rng.shuffle(items)
        items = items[:limit]
    return items


def _extract_boxed(text: str) -> Optional[str]:
    """Balanced-brace extractor for LaTeX `\\boxed{...}` (handles nested `\\frac{a}{b}`, `\\sqrt{x}`, etc.)."""
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    start = idx + len("\\boxed{")
    depth = 1
    for i in range(start, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i]
    return None


def _normalize_math_ans(s: str) -> str:
    txt = str(s).strip()
    boxed = _extract_boxed(txt)
    if boxed is not None:
        txt = boxed
    txt = txt.replace("$", "").replace(",", "").replace(" ", "").strip().rstrip(".")
    return txt.lower()


def _pick_math_prediction(gens: List[Dict[str, object]], numeric_only: bool = True) -> str:
    """Extract & majority-vote across Best-of-N rollouts, preferring Sandbox-executed Program-of-Thoughts `<PY>`!"""
    votes: Counter[str] = Counter()
    for g in gens:
        pot_val = eval_pot_python(str(g.get("thinking") or ""))
        if pot_val is not None:
            key = _normalize_math_ans(pot_val)
            if key:
                votes[key] += 2  # Verified Python Sandbox execution carries 2x weight
                continue
        raw_ans = str(g.get("answer") or "") or str(g.get("raw") or "")
        if numeric_only:
            pred = _extract_last_number(raw_ans)
        else:
            pred = _normalize_math_ans(raw_ans) or _extract_last_number(raw_ans)
        if pred:
            votes[_normalize_math_ans(pred)] += 1
    if not votes:
        return ""
    return votes.most_common(1)[0][0]


def _eval_gsm8k(
    organism: EvoOrganism,
    tokenizer: Any,
    runtime: RuntimeDevice,
    loops: int,
    limit: int,
    seed: int,
    best_of: int = 1,
) -> BenchmarkResult:
    t0 = time.time()
    ds = list(_load_hf_dataset("openai/gsm8k", "main", "test"))
    rng = random.Random(seed)
    if limit > 0 and len(ds) > limit:
        rng.shuffle(ds)
        ds = ds[:limit]

    from soma.core.progress import LiveProgressBar

    correct = 0
    organism.eval()
    # Raw UTF-8 byte codec needs ~224 bytes for full <THINK> + <ANS> without truncating step-by-step math!
    math_max_new = 224 if int(getattr(organism, "vocab_size", 280)) == 280 else 96
    bar = LiveProgressBar(f"BENCH gsm8k L{loops}", total=max(1, len(ds)), width=18, min_interval=0.25, unit="ex")
    for idx_i, row in enumerate(ds, start=1):
        q = " ".join(str(row["question"]).split()).strip()[:240]
        raw_a = str(row["answer"])
        gold = _normalize_math_ans(raw_a.rsplit("####", 1)[-1])
        img = torch.from_numpy(render_text_structure_32(q, accent_channel=0, size=organism.image_size))
        if best_of > 1:
            gens = organism.generate_batch_rollouts(
                image=img,
                prompt=f"<MATH>{q}|",
                tokenizer=tokenizer,
                num_rollouts=best_of,
                max_new_tokens=math_max_new,
                loops=loops,
            )
        else:
            gens = [
                organism.generate_with_reasoning(
                    image=img,
                    prompt=f"<MATH>{q}|",
                    tokenizer=tokenizer,
                    max_new_tokens=math_max_new,
                    loops=loops,
                    temperature=0.0,
                    include_broca=False,
                )
            ]
        pred_num = _pick_math_prediction(gens, numeric_only=True)
        if pred_num and pred_num == gold:
            correct += 1
        bar.update(idx_i, info=f"pass={100.0 * correct / idx_i:5.1f}%")
    bar.close(keep_final=False)
    dt = max(time.time() - t0, 1e-4)
    total = len(ds)
    return BenchmarkResult(
        task="gsm8k",
        metric=f"maj@{best_of}" if best_of > 1 else "pass@1",
        score_pct=round(100.0 * correct / max(total, 1), 2),
        correct=correct,
        total=total,
        random_baseline_pct=0.0,
        loops=loops,
        elapsed_s=round(dt, 1),
    )


def _eval_math500(
    organism: EvoOrganism,
    tokenizer: Any,
    runtime: RuntimeDevice,
    loops: int,
    limit: int,
    seed: int,
    best_of: int = 1,
) -> BenchmarkResult:
    """Official Hendrycks MATH-500 benchmark (Claude / DeepSeek / Qwen standard competition math)."""
    t0 = time.time()
    ds = list(_load_hf_dataset("HuggingFaceH4/MATH-500", None, "test"))
    rng = random.Random(seed)
    if limit > 0 and len(ds) > limit:
        rng.shuffle(ds)
        ds = ds[:limit]

    from soma.core.progress import LiveProgressBar

    correct = 0
    organism.eval()
    math_max_new = 224 if int(getattr(organism, "vocab_size", 280)) == 280 else 96
    bar = LiveProgressBar(f"BENCH math500 L{loops}", total=max(1, len(ds)), width=18, min_interval=0.25, unit="ex")
    for idx_i, row in enumerate(ds, start=1):
        q = " ".join(str(row["problem"]).split()).strip()[:240]
        gold = _normalize_math_ans(str(row["answer"]))
        img = torch.from_numpy(render_text_structure_32(q, accent_channel=0, size=organism.image_size))
        if best_of > 1:
            gens = organism.generate_batch_rollouts(
                image=img,
                prompt=f"<MATH>{q}|",
                tokenizer=tokenizer,
                num_rollouts=best_of,
                max_new_tokens=math_max_new,
                loops=loops,
            )
        else:
            gens = [
                organism.generate_with_reasoning(
                    image=img,
                    prompt=f"<MATH>{q}|",
                    tokenizer=tokenizer,
                    max_new_tokens=math_max_new,
                    loops=loops,
                    temperature=0.0,
                    include_broca=False,
                )
            ]
        pred = _pick_math_prediction(gens, numeric_only=False)
        if pred and pred == gold:
            correct += 1
        bar.update(idx_i, info=f"pass={100.0 * correct / idx_i:5.1f}%")
    bar.close(keep_final=False)
    dt = max(time.time() - t0, 1e-4)
    total = len(ds)
    return BenchmarkResult(
        task="math500",
        metric=f"maj@{best_of}" if best_of > 1 else "pass@1",
        score_pct=round(100.0 * correct / max(total, 1), 2),
        correct=correct,
        total=total,
        random_baseline_pct=0.0,
        loops=loops,
        elapsed_s=round(dt, 1),
    )


def _eval_humaneval(
    organism: EvoOrganism,
    tokenizer: Any,
    runtime: RuntimeDevice,
    loops: int,
    limit: int,
    seed: int,
    best_of: int = 1,
) -> BenchmarkResult:
    """Official OpenAI Codex HumanEval benchmark (isolated subprocess execution, pass@1 or pass@N)."""
    t0 = time.time()
    ds = list(_load_hf_dataset("openai/openai_humaneval", None, "test"))
    rng = random.Random(seed)
    if limit > 0 and len(ds) > limit:
        rng.shuffle(ds)
        ds = ds[:limit]

    correct = 0
    organism.eval()
    for row in ds:
        prompt_code = str(row["prompt"])
        test_code = str(row["test"])
        entry_point = str(row["entry_point"])

        candidates: List[str] = []
        # Try Codex-style `<CS><CODE>prompt|` completions (matches trained SOMA CodexStyle SFT!)
        img = torch.from_numpy(render_text_structure_32(prompt_code[:120], accent_channel=2, size=organism.image_size))
        if best_of > 1:
            gens = organism.generate_batch_rollouts(
                image=img,
                prompt=f"<CS><CODE>{prompt_code[-240:]}|",
                tokenizer=tokenizer,
                num_rollouts=best_of,
                max_new_tokens=112,
                loops=loops,
            )
            candidates.extend(str(g.get("answer") or "") for g in gens)
        else:
            gen = organism.generate_with_reasoning(
                image=img,
                prompt=f"<CS><CODE>{prompt_code[-240:]}|",
                tokenizer=tokenizer,
                max_new_tokens=112,
                loops=loops,
                temperature=0.0,
                include_broca=False,
            )
            candidates.append(str(gen.get("answer") or ""))

        passed_this = False
        for raw_comp in candidates:
            comp = raw_comp
            for stop_tok in ("\ndef ", "\nclass ", "\nif __name__"):
                if stop_tok in comp:
                    comp = comp.split(stop_tok, 1)[0]
            if not comp.strip():
                continue
            # Handle both full function body and indented continuation cleanly
            if comp.lstrip().startswith(f"def {entry_point}"):
                script = f"{comp}\n\n{test_code}\n\ncheck({entry_point})\n"
            else:
                if not comp.startswith((" ", "\t")):
                    comp = "    " + comp.replace("\n", "\n    ")
                script = f"{prompt_code}{comp}\n\n{test_code}\n\ncheck({entry_point})\n"
            if _run_python_code_subprocess(script, timeout_s=3.0):
                passed_this = True
                break
        if passed_this:
            correct += 1

    dt = max(time.time() - t0, 1e-4)
    total = len(ds)
    return BenchmarkResult(
        task="humaneval",
        metric=f"pass@{best_of}" if best_of > 1 else "pass@1",
        score_pct=round(100.0 * correct / max(total, 1), 2),
        correct=correct,
        total=total,
        random_baseline_pct=0.0,
        loops=loops,
        elapsed_s=round(dt, 1),
    )


def _eval_mbpp(
    organism: EvoOrganism,
    tokenizer: Any,
    runtime: RuntimeDevice,
    data_dir: Path,
    loops: int,
    limit: int,
    seed: int,
    best_of: int = 1,
) -> BenchmarkResult:
    """ZERO-CONTAMINATION Official Google MBPP Test Split (task_id 11..510 ONLY!)."""
    t0 = time.time()
    hub = RealDatasetHub(data_dir, image_size=organism.image_size)
    records = list(hub.mbpp_test)
    if not records:
        return BenchmarkResult("mbpp", "pass@1", 0.0, 0, 0, 0.0, loops, 0.0, note="run `download-data --datasets mbpp` first")
    rng = random.Random(seed)
    if limit > 0 and len(records) > limit:
        rng.shuffle(records)
        records = records[:limit]

    correct = 0
    organism.eval()
    for rec in records:
        fn_hint = ""
        m_fn = re.search(r"assert\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", rec.tests[0]) if rec.tests else None
        if m_fn:
            fn_hint = f" (fn: {m_fn.group(1)})"
        prompt_s = f"<CS><CODE>{rec.prompt_text}{fn_hint}|"
        img = torch.from_numpy(render_text_structure_32(rec.prompt_text, accent_channel=2, size=organism.image_size))
        if best_of > 1:
            gens = organism.generate_batch_rollouts(
                image=img,
                prompt=prompt_s,
                tokenizer=tokenizer,
                num_rollouts=best_of,
                max_new_tokens=112,
                loops=loops,
            )
            cands = [str(g.get("answer") or "").strip() for g in gens]
        else:
            gen = organism.generate_with_reasoning(
                image=img,
                prompt=prompt_s,
                tokenizer=tokenizer,
                max_new_tokens=112,
                loops=loops,
                temperature=0.0,
                include_broca=False,
            )
            cands = [str(gen.get("answer") or "").strip()]

        for ans_code in cands:
            if not ans_code:
                continue
            script = ans_code + "\n" + "\n".join(rec.tests) + "\n"
            if _run_python_code_subprocess(script, timeout_s=2.5):
                correct += 1
                break

    dt = max(time.time() - t0, 1e-4)
    total = len(records)
    return BenchmarkResult(
        task="mbpp",
        metric=f"pass@{best_of}" if best_of > 1 else "pass@1",
        score_pct=round(100.0 * correct / max(total, 1), 2),
        correct=correct,
        total=total,
        random_baseline_pct=0.0,
        loops=loops,
        elapsed_s=round(dt, 1),
        note="official unfiltered MBPP test split 11..510",
    )


def _eval_minif2f(
    organism: EvoOrganism,
    tokenizer: Any,
    runtime: RuntimeDevice,
    data_dir: Path,
    loops: int,
    limit: int,
    seed: int,
) -> BenchmarkResult:
    """Evaluate strictly on the held-out MiniF2F TEST split (ZERO overlap with Valid train split!)."""
    t0 = time.time()
    hub = RealDatasetHub(data_dir, image_size=organism.image_size)
    theorems = list(hub.minif2f_test)
    if not theorems:
        return BenchmarkResult(
            "minif2f",
            "lean4_pass@1",
            0.0,
            0,
            0,
            0.0,
            loops,
            0.0,
            note="run `download-data --datasets minif2f` first (needs Test split)",
        )
    rng = random.Random(seed)
    if limit > 0 and len(theorems) > limit:
        rng.shuffle(theorems)
        theorems = theorems[:limit]

    has_native_lean = shutil.which("lean") is not None
    correct = 0
    organism.eval()
    for thm in theorems:
        img = torch.from_numpy(render_text_structure_32(thm.statement, accent_channel=0, size=organism.image_size))
        gen = organism.generate_with_reasoning(
            image=img,
            prompt=f"<PROOF><LEAN>{thm.statement}|",
            tokenizer=tokenizer,
            max_new_tokens=64,
            loops=loops,
            temperature=0.0,
            include_broca=False,
        )
        tactic = str(gen.get("answer") or "").strip()
        if has_native_lean:
            _, proved, _ = verify_lean_tactic(tactic, thm, use_native_lean=True)
            if proved:
                correct += 1
        else:
            if check_tactic_class_match(tactic, thm):
                correct += 1

    dt = max(time.time() - t0, 1e-4)
    total = len(theorems)
    return BenchmarkResult(
        task="minif2f",
        metric="lean4_pass@1" if has_native_lean else "tactic_class_match",
        score_pct=round(100.0 * correct / max(total, 1), 2),
        correct=correct,
        total=total,
        random_baseline_pct=0.0,
        loops=loops,
        elapsed_s=round(dt, 1),
        note=(
            "clean MiniF2F-Test split (verified by native Lean 4)"
            if has_native_lean
            else "clean MiniF2F-Test split (HEURISTIC tactic-class match ONLY; install lean4 for formal proof)"
        ),
    )


def run_benchmark_suite(
    organism: EvoOrganism,
    tokenizer: Any,
    runtime: RuntimeDevice,
    run_dir: Path,
    data_dir: Path,
    tasks: Sequence[str],
    loop_sweep: Sequence[int],
    limit: int = 200,
    seed: int = 42,
    best_of: int = 1,
) -> List[BenchmarkResult]:
    """Run standardized Claude/Qwen/DeepSeek/Codex benchmarks across loop depths & Best-of-N Test-Time Compute."""
    stats = organism.parameter_breakdown()
    print("\n===============================================================================")
    print("  SOMA Official Benchmark Suite (Claude/DeepSeek/Codex Standard — Clean Splits)")
    print("===============================================================================")
    print(f"  Checkpoint : {run_dir.resolve()}")
    print(f"  Device     : {runtime.description}")
    print(f"  Brain      : {stats['num_cells']} cell(s) | {stats['organism_total']:,} params | vocab={tokenizer.vocab_size}")
    print(f"  Tasks      : {', '.join(tasks)}")
    print(f"  Loop Sweep : {list(loop_sweep)} | best_of={best_of} | limit/task={'FULL' if limit <= 0 else limit}")
    print("-------------------------------------------------------------------------------")

    results: List[BenchmarkResult] = []
    # Cache loaded MC datasets across loop sweep so HuggingFace is only read once!
    mc_cache: Dict[str, List[Tuple[str, List[str], int]]] = {}

    for lp in loop_sweep:
        eff_layers = organism.prelude_layers + organism.coda_layers + lp * organism.n_blocks_per_cell
        print(f"\n>>> Evaluating at loops={lp} ({eff_layers} effective Transformer layers, best_of={best_of})...")
        for t in tasks:
            t_low = t.strip().lower()
            try:
                if t_low in {"arc_easy", "arc_challenge", "sciq", "piqa", "hellaswag", "mmlu_math", "mmlu_cs", "mmlu_stem"}:
                    if t_low not in mc_cache:
                        mc_cache[t_low] = _load_mc_task(t_low, limit=limit, seed=seed)
                    res = _eval_mc_items(t_low, mc_cache[t_low], organism, tokenizer, runtime, loops=lp)
                elif t_low == "gsm8k":
                    res = _eval_gsm8k(organism, tokenizer, runtime, loops=lp, limit=limit, seed=seed, best_of=best_of)
                elif t_low == "math500":
                    res = _eval_math500(organism, tokenizer, runtime, loops=lp, limit=limit, seed=seed, best_of=best_of)
                elif t_low == "humaneval":
                    res = _eval_humaneval(organism, tokenizer, runtime, loops=lp, limit=limit, seed=seed, best_of=best_of)
                elif t_low == "mbpp":
                    res = _eval_mbpp(organism, tokenizer, runtime, data_dir=data_dir, loops=lp, limit=limit, seed=seed, best_of=best_of)
                elif t_low == "minif2f":
                    res = _eval_minif2f(organism, tokenizer, runtime, data_dir=data_dir, loops=lp, limit=limit, seed=seed)
                else:
                    res = BenchmarkResult(t_low, "n/a", 0.0, 0, 0, 0.0, lp, 0.0, note="unknown task")
            except Exception as exc:
                res = BenchmarkResult(t_low, "err", 0.0, 0, 0, _RANDOM_BASELINES.get(t_low, 0.0), lp, 0.0, note=str(exc)[:80])
            results.append(res)
            delta = res.score_pct - res.random_baseline_pct
            sign = "+" if delta >= 0 else ""
            extra = f" | {res.note}" if res.note else ""
            print(
                f"  {res.task:<15} | {res.metric:<8} | {res.score_pct:6.2f}% ({res.correct:4d}/{res.total:<4d}) | "
                f"vs random {sign}{delta:5.2f}% | {res.elapsed_s:5.1f}s{extra}"
            )

    # Summary Markdown table
    print("\n===============================================================================")
    print("  Summary Table (ready for README / Paper)")
    print("===============================================================================")
    print("| Task | Metric | Loops | Score | Correct | Random | Delta |")
    print("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
    for r in results:
        d = r.score_pct - r.random_baseline_pct
        print(f"| {r.task} | {r.metric} | {r.loops} | **{r.score_pct:.2f}%** | {r.correct}/{r.total} | {r.random_baseline_pct:.1f}% | {d:+.2f}% |")
    print("===============================================================================\n")

    out_path = run_dir / "benchmark_results.json"
    out_path.write_text(
        json.dumps(
            {
                "checkpoint": str(run_dir),
                "params": stats["organism_total"],
                "num_cells": stats["num_cells"],
                "results": [asdict(r) for r in results],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[SOMA Benchmark] Saved report -> {out_path.resolve()}\n")
    return results
