"""Stage 3 / Unified RL+Evolution (SOMA v8.2): SGES or Compact H-LPT GRPO + Self-Verifier + Abstention + GNG Mitosis.

Upgrades over v8.1:
  - Trains SOMA's internal `value_head` (513 params) directly on GRPO verified outcomes and DPO/Anti-Loop pairs.
  - Trains SOMA's internal `meta_head` (2,068 params) directly on empirical GRPO rollout pass_rate + think decisions.
  - Adds verifiable Abstention Recall tasks (rewarding honest refusal on unmentioned facts, penalizing guessing!).

PA2 Orbiting Plasmids (RL-HGT):
  - GRPO: Counterfactual RL ATP per plasmid (advantage-weighted participation + Taylor credit of the policy loss);
    SFT / DPO steps: usage + Taylor loss-reduction credit.
  - SGES (forward-only): exact knock-out credit per plasmid right before each HGT round.
  - Every `hgt_every` steps (K >= 2): Horizontal Gene Transfer along GNG edges with Anti-Clone Guard + Tournament
    Verify; in GRPO mode the receiver's AdamW moments are cleared, in SGES mode the search subspace is reset.
"""

from __future__ import annotations

import copy
import math
import random
import re
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core import SOMAOrganism, save_checkpoint
from ..core.generation import clear_decode_graphs, generate_batch, generate_multi_prompt, score_responses
from ..corpus.loaders import (
    Batch,
    ChatLoader,
    PreferenceBatch,
    PreferenceLoader,
    ReasoningTaskPool,
    pad_rows,
    read_jsonl,
)
from ..corpus.prepare import DPO_PAIRS, GSM8K_TASKS, SFT_TRAIN, SFT_VAL
from ..corpus.sources import synthetic_conversation
from ..corpus.tasks import VerifiableTask, generate_recall_dialogue, verify_reasoning_answer
from ..corpus.tokenizer import IGNORE_INDEX, SingleDigitBPETokenizer
from ..utils import LiveProgressBar, RuntimeDevice, autocast_context
from .align import deterministic_cortex
from .common import (
    EVAL_SEED,
    RunRecorder,
    auxiliary_loss,
    compile_cortex_blocks,
    make_scaler,
    mean,
    require_finite,
    run_batch,
    wsd_multiplier,
)
from .evolution import CorticalEvolutionEngine
from .optim import build_optimizer, forget_cell, forget_plasmid, rebuild_after_mitosis
from .sges import SelfGuidedES, select_evo_parameters

_MAX_KL = 1.5
_SELECTION_BATCH = 10
_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?")
_CONTROL_TAG_RE = re.compile(r"<[A-Z_/]+>")
_ABSTAIN_RE = re.compile(
    r"\b(?:haven'?t\s+(?:told|mentioned|shared|said)|didn'?t\s+(?:tell|mention|share|say)|"
    r"not\s+(?:mentioned|shared|told|specified)|don'?t\s+(?:know|recall|remember|think\s+you)|"
    r"no\s+mention|never\s+(?:told|mentioned|shared))\b",
    flags=re.IGNORECASE,
)
_ASSERT_FACT_RE = re.compile(
    r"\b(?:your\s+(?:name|favorite\s+color|lucky\s+number)\s+is|you\s+(?:have\s+a|live\s+in|are\s+in))\b",
    flags=re.IGNORECASE,
)


class _SGESRefCache(NamedTuple):
    """Per-step precomputed frozen reference outputs (computed ONCE instead of 19x per SGES step)."""

    lp_ref: Optional[torch.Tensor]
    chat_valid: torch.Tensor
    has_chat_valid: bool
    dpo_c_mb: Optional[torch.Tensor]
    dpo_r_mb: Optional[torch.Tensor]
    dpo_pl: Optional[torch.Tensor]
    ref_c: Optional[torch.Tensor]
    ref_r: Optional[torch.Tensor]


class _PreparedMathItem(NamedTuple):
    domain: str
    task: VerifiableTask
    prompt: List[int]


class _PreparedRecallItem(NamedTuple):
    past_ids: List[int]
    prompt: List[int]
    patterns: Tuple[re.Pattern, ...]
    is_abstain: bool = False


def _recall_patterns(dlg: Any) -> Tuple[re.Pattern, ...]:
    ans_list = getattr(dlg, "answers", None) or ((dlg.answer,) if getattr(dlg, "answer", "") else ())
    return tuple(re.compile(rf"\b{re.escape(str(ans).lower())}\b") for ans in ans_list)


def _score_recall_reply(reply: str, patterns: Sequence[re.Pattern], is_abstain: bool = False) -> Tuple[bool, float]:
    if is_abstain or not patterns:
        asserted = _ASSERT_FACT_RE.search(reply) is not None
        abstained = (_ABSTAIN_RE.search(reply) is not None) and (not asserted)
        if abstained:
            return True, 1.0
        return False, (-0.25 if asserted else 0.0)
    hits = sum(1 for pat in patterns if pat.search(reply) is not None)
    total = max(1, len(patterns))
    if hits == total:
        return True, 1.0
    return False, (0.35 * hits / float(total)) if hits > 0 else 0.0


def _terminal_value(value_pred: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Exact sequence value matching `_Branch.score()`: `0.5 * mean_val + 0.5 * last_val`."""
    v = value_pred.float()
    m = mask.float()
    v_mean = (v * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
    pos = torch.arange(m.shape[1], device=m.device).unsqueeze(0)
    last_idx = (pos * (m > 0.5).long()).amax(dim=1)
    v_last = v.gather(1, last_idx.unsqueeze(1)).squeeze(1)
    return 0.5 * v_mean + 0.5 * v_last


def _expression_fitness(raw_text: str, ended_naturally: bool, tokenizer: SingleDigitBPETokenizer) -> float:
    """Keyword-free evolutionary clarity bonus in [0.0, 0.08], applied ONLY to verified-correct rollouts."""
    reply = tokenizer.strip_think_tags(raw_text)
    reply_words = _WORD_RE.findall(reply.lower())
    all_words = _WORD_RE.findall(_CONTROL_TAG_RE.sub(" ", raw_text).lower())

    if len(all_words) >= 4:
        bigrams = list(zip(all_words, all_words[1:]))
        uniq_ratio = len(set(bigrams)) / float(len(bigrams))
        if len(reply_words) >= 4:
            r_bigrams = list(zip(reply_words, reply_words[1:]))
            uniq_ratio = min(uniq_ratio, len(set(r_bigrams)) / float(len(r_bigrams)))
        diversity = max(0.0, min(1.0, (uniq_ratio - 0.45) / 0.45))
        if len(reply_words) < 4:
            diversity = min(diversity, len(reply_words) / 4.0)
    elif len(reply_words) >= 2:
        diversity = 0.5
    else:
        diversity = 0.0

    n_words = len(reply_words)
    if 5 <= n_words <= 45:
        conciseness = 1.0
    elif 2 <= n_words < 5:
        conciseness = (n_words - 1) / 4.0
    elif 45 < n_words <= 80:
        conciseness = max(0.0, 1.0 - (n_words - 45) / 35.0)
    else:
        conciseness = 0.0

    open_n, close_n = raw_text.count("<THINK>"), raw_text.count("</THINK>")
    if open_n == 1 and close_n == 1 and raw_text.find("<THINK>") < raw_text.find("</THINK>") and n_words > 0:
        tag_bonus = 0.010
    elif open_n == 0 and close_n == 0 and n_words > 0:
        tag_bonus = 0.005
    else:
        tag_bonus = 0.0
    closure = (0.010 if ended_naturally else 0.0) + tag_bonus
    return 0.035 * diversity + 0.025 * conciseness + closure


def _repetition_penalty(raw_text: str, ended_naturally: bool, tokenizer: SingleDigitBPETokenizer) -> float:
    """Keyword-free anti-loop penalty in [0.0, 0.30], applied to EVERY rollout (correct or wrong)."""
    reply = tokenizer.strip_think_tags(raw_text)
    reply_words = _WORD_RE.findall(reply.lower())
    all_words = _WORD_RE.findall(_CONTROL_TAG_RE.sub(" ", raw_text).lower())

    pen = 0.0
    worst_uniq = 1.0
    for seq in (all_words, reply_words):
        if len(seq) >= 6:
            bg = list(zip(seq, seq[1:]))
            worst_uniq = min(worst_uniq, len(set(bg)) / float(len(bg)))
    if worst_uniq < 0.55:
        pen += min(0.22, 0.45 * (0.55 - worst_uniq))

    for seq in (all_words, reply_words):
        if len(seq) >= 5:
            tri = list(zip(seq, seq[1:], seq[2:]))
            if len(tri) >= 3:
                tri_uniq = len(set(tri)) / float(len(tri))
                if tri_uniq < 0.65:
                    pen += min(0.15, 0.35 * (0.65 - tri_uniq))
                    break

    if (not ended_naturally) and len(all_words) >= 24:
        pen += 0.05
    return min(0.30, pen)


def _rl_mitosis_steps(births: int, total_steps: int) -> List[int]:
    """Spread endogenous GNG births across 15%..45% so every newborn finishes nursery before apoptosis (>55%)."""
    if births <= 0:
        return []
    if total_steps <= births + 1:
        return list(range(1, births + 1))
    lo = max(1, round(0.15 * total_steps))
    hi = min(total_steps - 1, max(lo + births - 1, round(0.45 * total_steps)))
    if births == 1:
        return [lo]
    return [max(1, round(lo + i * (hi - lo) / (births - 1))) for i in range(births)]


def _task_rollout_budget(category: str, max_rollout_tokens: int) -> Tuple[int, int]:
    cap = max(2, int(max_rollout_tokens))
    if category == "recall":
        tokens, think_frac = min(64, cap), 0.65
    elif category in ("elementary", "logic", "grounded_ctx"):
        tokens, think_frac = min(96, cap), 0.70
    elif category in ("var_track", "arithmetic"):
        tokens, think_frac = min(128, cap), 0.75
    else:
        tokens, think_frac = cap, 0.75
    think = max(1, min(tokens - 16, int(tokens * think_frac))) if tokens >= 24 else max(1, tokens // 2)
    return tokens, think


def _trim_pad_len(ids: torch.Tensor, pad_id: int) -> int:
    non_pad = (ids != pad_id).any(dim=0)
    if not bool(non_pad.any()):
        return 2
    return max(2, int(non_pad.nonzero(as_tuple=False)[-1].item()) + 1)


def _trim_pad(ids: torch.Tensor, pad_id: int) -> torch.Tensor:
    return ids[:, : _trim_pad_len(ids, pad_id)]


def _inject_antiloop_dpo(
    batch: PreferenceBatch,
    tokenizer: SingleDigitBPETokenizer,
    max_seq_len: int,
    rng: random.Random,
    prob: float = 0.25,
) -> Tuple[PreferenceBatch, torch.Tensor]:
    """Replace ~25% of rejected rows with a synthetically looped continuation of `chosen` (no <END>/<EOS>)."""
    n_total = batch.chosen.shape[0]
    pad_id = tokenizer.PAD_ID
    device = batch.chosen.device
    orig_mask = torch.ones(n_total, dtype=torch.bool, device=device)
    if n_total == 0:
        return batch, orig_mask

    n_corrupt = max(1, round(n_total * prob)) if n_total >= 4 else (1 if rng.random() < prob else 0)
    if n_corrupt == 0:
        return batch, orig_mask

    def _trim_row(row: List[int]) -> List[int]:
        end = len(row)
        while end > 1 and row[end - 1] == pad_id:
            end -= 1
        return row[:end]

    r_rows = [_trim_row(batch.rejected[i].tolist()) for i in range(n_total)]
    chosen_indices = list(range(n_total))
    rng.shuffle(chosen_indices)
    applied = 0

    for idx in chosen_indices:
        if applied >= n_corrupt:
            break
        c_row = _trim_row(batch.chosen[idx].tolist())
        pl = int(batch.prompt_lens[idx].item())
        resp_end = len(c_row)
        while resp_end > pl and c_row[resp_end - 1] in (tokenizer.EOS_ID, tokenizer.END_ID):
            resp_end -= 1

        zone_start = pl
        if tokenizer.END_THINK_ID in c_row[pl:resp_end]:
            et_idx = pl + c_row[pl:resp_end].index(tokenizer.END_THINK_ID)
            if resp_end - (et_idx + 1) >= 6:
                zone_start = et_idx + 1
        if resp_end - zone_start < 6:
            continue

        hi_cut = min(resp_end - 1, max(zone_start + 3, max_seq_len - 24))
        cut = rng.randint(zone_start + 3, hi_cut)
        m_len = rng.randint(2, min(5, cut - zone_start))
        motif = [t for t in c_row[cut - m_len : cut] if t not in tokenizer.special_ids]
        if len(motif) < 2:
            continue

        target_len = min(max_seq_len, max(len(c_row), cut + 24))
        corrupted = list(c_row[:cut])
        while len(corrupted) < target_len:
            corrupted.extend(motif)
        r_rows[idx] = corrupted[:target_len]
        orig_mask[idx] = False
        applied += 1

    if applied == 0:
        return batch, orig_mask
    new_rej = pad_rows(r_rows, pad_id, device)
    return PreferenceBatch(batch.prompt_lens, batch.chosen, new_rej), orig_mask


def _synthetic_selection_batch(
    tokenizer: SingleDigitBPETokenizer,
    max_seq_len: int,
    batch_size: int,
    device: torch.device,
    rng: random.Random,
    with_context: bool = False,
) -> Batch:
    samples: List[Tuple[List[int], List[int]]] = []
    pasts: List[List[int]] = []
    attempts = 0
    while len(samples) < batch_size and attempts < batch_size * 12:
        attempts += 1
        if with_context:
            dlg = generate_recall_dialogue(rng, n_facts=rng.randint(1, 3), n_filler=rng.randint(0, 2))
            past = tokenizer.encode_history(dlg.past)
            win = tokenizer.encode_conversation(
                [dlg.question, {"role": "assistant", "content": dlg.reply}], max_len=max_seq_len
            )
            if win is not None and len(past) <= max_seq_len:
                pasts.append(past)
                samples.append(win)
        else:
            sample = synthetic_conversation(rng, tokenizer, max_seq_len)
            if sample is not None:
                samples.append(sample)
    if not samples:
        raise RuntimeError("Could not build a programmatic selection batch within max_seq_len.")
    x = pad_rows([s[0] for s in samples], tokenizer.PAD_ID, device)
    y = pad_rows([s[1] for s in samples], IGNORE_INDEX, device)
    ctx = pad_rows(pasts, tokenizer.PAD_ID, device) if with_context else None
    return Batch(x, y, ctx)


def _rollout_reasoning(
    model: SOMAOrganism,
    tokenizer: SingleDigitBPETokenizer,
    runtime: RuntimeDevice,
    task: VerifiableTask,
    group: int,
    loops: int,
    rollout_tokens: int,
    greedy: bool = False,
) -> Optional[Tuple[List[int], List[List[int]], List[float], int, Optional[torch.Tensor]]]:
    prompt = tokenizer.encode_prompt(task.messages, task.context)
    budget, think_budget = _task_rollout_budget(task.category, rollout_tokens)
    room = model.cfg.max_seq_len - len(prompt)
    if room < 4:
        return None
    budget = min(budget, room)
    think_budget = min(think_budget, max(1, budget - 16) if budget >= 24 else max(1, budget // 2))
    temps = [0.0] * group if greedy else [0.55 + 0.12 * (i % 3) for i in range(group)]
    with autocast_context(runtime):
        gens = generate_batch(
            model, prompt, temperatures=temps, max_new_tokens=budget, loops=loops,
            top_p=0.92, max_think_tokens=think_budget,
        )
    sequences, rewards, passed = [], [], 0
    for gen in gens:
        raw_text = tokenizer.decode(gen.gen_ids, skip_special=False)
        correct, score = verify_reasoning_answer(raw_text, task)
        passed += int(correct)
        bonus = (
            0.05 * max(0.0, 1.0 - gen.fp_residual / 0.10)
            + _expression_fitness(raw_text, gen.ended_naturally, tokenizer)
            if correct
            else 0.0
        )
        rep_pen = _repetition_penalty(raw_text, gen.ended_naturally, tokenizer)
        rewards.append(score + bonus - rep_pen)
        sequences.append([*prompt, *gen.gen_ids, *([tokenizer.END_ID] if gen.ended_naturally else [])])
    return prompt, sequences, rewards, passed, None


def _rollout_recall(
    model: SOMAOrganism,
    tokenizer: SingleDigitBPETokenizer,
    runtime: RuntimeDevice,
    rng: random.Random,
    group: int,
    loops: int,
    rollout_tokens: int,
    greedy: bool = False,
) -> Optional[Tuple[List[int], List[List[int]], List[float], int, Optional[torch.Tensor]]]:
    dlg = generate_recall_dialogue(rng, n_facts=rng.randint(2, 4), n_filler=rng.randint(1, 3), abstain_prob=0.15)
    past_list = tokenizer.encode_history(dlg.past)
    prompt = tokenizer.encode_prompt([dlg.question])
    budget, think_budget = _task_rollout_budget("recall", rollout_tokens)
    room = model.cfg.max_seq_len - len(prompt)
    if len(past_list) > model.cfg.max_seq_len or room < 4:
        return None
    budget = min(budget, room)
    think_budget = min(think_budget, max(1, budget - 12) if budget >= 20 else max(1, budget // 2))
    past_ids = torch.tensor([past_list], dtype=torch.long, device=runtime.device)
    temps = [0.0] * group if greedy else [0.55 + 0.12 * (i % 3) for i in range(group)]
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad(), autocast_context(runtime):
            mem_gen = model.encode_memory(past_ids, pad_id=tokenizer.PAD_ID, bos_id=tokenizer.BOS_ID)
            gens = generate_batch(
                model, prompt, temperatures=temps, max_new_tokens=budget, loops=loops,
                mem_state=mem_gen, top_p=0.92, max_think_tokens=think_budget,
            )
    finally:
        model.train(was_training)

    patterns = _recall_patterns(dlg)
    is_abstain = not bool(patterns)
    sequences, rewards, passed = [], [], 0
    for gen in gens:
        raw_text = tokenizer.decode(gen.gen_ids, skip_special=False)
        reply = tokenizer.strip_think_tags(raw_text).lower()
        correct, base_score = _score_recall_reply(reply, patterns, is_abstain=is_abstain)
        passed += int(correct)
        bonus = (
            0.05 * max(0.0, 1.0 - gen.fp_residual / 0.10)
            + _expression_fitness(raw_text, gen.ended_naturally, tokenizer)
            if correct
            else 0.0
        )
        rep_pen = _repetition_penalty(raw_text, gen.ended_naturally, tokenizer)
        rewards.append(base_score + bonus - rep_pen)
        sequences.append([*prompt, *gen.gen_ids, *([tokenizer.END_ID] if gen.ended_naturally else [])])
    return prompt, sequences, rewards, passed, past_ids


@torch.no_grad()
def _evaluate_selection(
    model: SOMAOrganism, val_batches: List[Batch], runtime: RuntimeDevice, loops: int
) -> Dict[str, float]:
    was_training = model.training
    model.eval()
    lm_vals, fp_vals, mi_vals = [], [], []
    for batch in val_batches:
        bsz = batch.inputs.shape[0]
        mb = min(bsz, 4) if batch.inputs.shape[1] >= 512 else bsz
        lm_acc = fp_acc = mi_acc = 0.0
        for s in range(0, bsz, mb):
            e = min(bsz, s + mb)
            w = (e - s) / float(bsz)
            sub = Batch(batch.inputs[s:e], batch.targets[s:e], None if batch.context is None else batch.context[s:e])
            with autocast_context(runtime):
                out = run_batch(model, sub, loops=loops)
            lm_acc += w * float(out.final_lm_loss)
            fp_acc += w * out.fp_residual
            mi_acc += w * out.mi_xc
        lm_vals.append(lm_acc)
        fp_vals.append(fp_acc)
        mi_vals.append(mi_acc)
    model.train(was_training)
    return {"val_lm": mean(lm_vals), "fp_residual": mean(fp_vals), "mi_xc": mean(mi_vals)}


# ---------------------------------------------------------------------- Mode 1: Forward-Only SGES RL (SOMA v8 Default)

@torch.no_grad()
def _precompute_sges_ref(
    reference: SOMAOrganism,
    chat_batch: Batch,
    dpo_batch: Optional[Any],
    pad_id: int,
    loops: int,
    runtime: RuntimeDevice,
) -> _SGESRefCache:
    """Compute frozen reference log-probs ONCE per step instead of 19x inside `sges.step()`."""
    reference.eval()
    valid = (chat_batch.targets != IGNORE_INDEX) & (chat_batch.targets != pad_id)
    has_valid = bool(valid.any())
    lp_ref: Optional[torch.Tensor] = None
    if has_valid:
        with autocast_context(runtime):
            out_ref = run_batch(reference, chat_batch, loops=loops)
        lp_ref = F.log_softmax(out_ref.logits.float(), dim=-1)

    dpo_c_mb = dpo_r_mb = dpo_pl = ref_c = ref_r = None
    if dpo_batch is not None:
        dpo_c_mb = _trim_pad(dpo_batch.chosen, pad_id)
        dpo_r_mb = _trim_pad(dpo_batch.rejected, pad_id)
        dpo_pl = dpo_batch.prompt_lens
        with autocast_context(runtime):
            ref_c = score_responses(reference, dpo_c_mb, dpo_pl, pad_id, loops, compute_entropy=False).mean_logprob
            ref_r = score_responses(reference, dpo_r_mb, dpo_pl, pad_id, loops, compute_entropy=False).mean_logprob

    return _SGESRefCache(lp_ref, valid.float(), has_valid, dpo_c_mb, dpo_r_mb, dpo_pl, ref_c, ref_r)


def _prepare_sges_step_items(
    tasks: ReasoningTaskPool,
    tokenizer: SingleDigitBPETokenizer,
    max_seq_len: int,
    n_math: int,
    n_recall: int,
    rng: random.Random,
) -> Tuple[List[_PreparedMathItem], List[_PreparedRecallItem]]:
    """Sample & pre-tokenize math and recall probes once per SGES step."""
    math_items: List[_PreparedMathItem] = []
    for _ in range(max(1, n_math)):
        dom, task = tasks.sample_with_domain(rng)
        prompt = tokenizer.encode_prompt(task.messages, task.context)
        if len(prompt) + 4 <= max_seq_len:
            math_items.append(_PreparedMathItem(dom, task, prompt))

    recall_items: List[_PreparedRecallItem] = []
    for _ in range(max(0, n_recall)):
        dlg = generate_recall_dialogue(rng, n_facts=rng.randint(2, 4), n_filler=rng.randint(1, 3), abstain_prob=0.15)
        past_list = tokenizer.encode_history(dlg.past)
        prompt = tokenizer.encode_prompt([dlg.question])
        if len(past_list) <= max_seq_len and len(prompt) + 4 <= max_seq_len:
            pats = _recall_patterns(dlg)
            recall_items.append(_PreparedRecallItem(past_list, prompt, pats, is_abstain=not bool(pats)))
    return math_items, recall_items


@torch.no_grad()
def _sges_evaluate_suite(
    model: SOMAOrganism,
    ref_cache: _SGESRefCache,
    tokenizer: SingleDigitBPETokenizer,
    runtime: RuntimeDevice,
    math_items: List[_PreparedMathItem],
    recall_items: List[_PreparedRecallItem],
    recall_past_tensor: Optional[torch.Tensor],
    chat_batch: Batch,
    loops: int,
    rollout_tokens: int,
    kl_beta: float,
    dpo_beta: float,
) -> Tuple[float, Dict[str, Any]]:
    """100% forward-only batched multi-objective scalar fitness: Math + Multi-Fact/Abstention Recall + Chat + DPO - KL."""
    model.eval()
    pad_id = tokenizer.PAD_ID
    bos_id = tokenizer.BOS_ID

    math_scores: List[float] = []
    math_pass = 0
    per_dom_hits: Dict[str, List[float]] = {}
    if math_items:
        prompts_m = [it.prompt for it in math_items]
        max_p = max(len(p) for p in prompts_m)
        room = model.cfg.max_seq_len - max_p
        max_cat_budget = max(_task_rollout_budget(it.task.category, rollout_tokens)[0] for it in math_items)
        budget = min(max_cat_budget, max(4, room))
        think_b = max(1, min(budget - 16, int(budget * 0.72))) if budget >= 24 else max(1, budget // 2)
        with autocast_context(runtime):
            gens_m = generate_multi_prompt(
                model, prompts_m, max_new_tokens=budget, loops=loops, temperature=0.0,
                top_p=0.92, max_think_tokens=think_b,
            )
        for it, gen in zip(math_items, gens_m):
            raw_text = tokenizer.decode(gen.gen_ids, skip_special=False)
            correct, score = verify_reasoning_answer(raw_text, it.task)
            math_pass += int(correct)
            per_dom_hits.setdefault(it.domain, []).append(float(correct))
            bonus = (
                0.05 * max(0.0, 1.0 - gen.fp_residual / 0.10)
                + _expression_fitness(raw_text, gen.ended_naturally, tokenizer)
                if correct
                else 0.0
            )
            rep_pen = _repetition_penalty(raw_text, gen.ended_naturally, tokenizer)
            math_scores.append(score + bonus - rep_pen)
    math_reward = mean(math_scores) if math_scores else 0.0
    math_acc = math_pass / max(len(math_scores), 1)
    per_dom_pass = {d: mean(v) for d, v in per_dom_hits.items()}

    rec_scores: List[float] = []
    if recall_items and recall_past_tensor is not None:
        prompts_r = [it.prompt for it in recall_items]
        max_pr = max(len(p) for p in prompts_r)
        budget_r, think_r = _task_rollout_budget("recall", rollout_tokens)
        budget_r = min(budget_r, max(4, model.cfg.max_seq_len - max_pr))
        think_r = min(think_r, max(1, budget_r - 12) if budget_r >= 20 else max(1, budget_r // 2))
        with autocast_context(runtime):
            mem_batch = model.encode_memory(recall_past_tensor, pad_id=pad_id, bos_id=bos_id)
            mem_list = [mem_batch._map(lambda t, i=i: t[i : i + 1]) for i in range(len(recall_items))]
            gens_r = generate_multi_prompt(
                model, prompts_r, max_new_tokens=budget_r, mem_states=mem_list, loops=loops,
                temperature=0.0, top_p=0.92, max_think_tokens=think_r,
            )
        for it, gen in zip(recall_items, gens_r):
            raw_text = tokenizer.decode(gen.gen_ids, skip_special=False)
            reply = tokenizer.strip_think_tags(raw_text).lower()
            correct, base_score = _score_recall_reply(reply, it.patterns, is_abstain=it.is_abstain)
            bonus = (
                0.05 * max(0.0, 1.0 - gen.fp_residual / 0.10)
                + _expression_fitness(raw_text, gen.ended_naturally, tokenizer)
                if correct
                else 0.0
            )
            rep_pen = _repetition_penalty(raw_text, gen.ended_naturally, tokenizer)
            rec_scores.append(base_score + bonus - rep_pen)
    rec_reward = mean(rec_scores) if rec_scores else 0.0

    with autocast_context(runtime):
        out_cur = run_batch(model, chat_batch, loops=loops, update_mem_state=False)
    chat_lm = float(out_cur.final_lm_loss)
    fp_res = out_cur.fp_residual
    mi_xc = out_cur.mi_xc
    diff_loss = float(out_cur.diff_loss) if out_cur.diff_loss is not None else 0.0

    if ref_cache.has_chat_valid and ref_cache.lp_ref is not None:
        lp_cur = F.log_softmax(out_cur.logits.float(), dim=-1)
        kl_bt = (ref_cache.lp_ref.exp() * (ref_cache.lp_ref - lp_cur)).sum(dim=-1).clamp(min=0.0, max=10.0)
        kl_val = float((kl_bt * ref_cache.chat_valid).sum() / ref_cache.chat_valid.sum().clamp(min=1.0))
    else:
        kl_val = 0.0

    dpo_score = 0.0
    dpo_acc = 0.0
    if (
        ref_cache.dpo_c_mb is not None
        and ref_cache.dpo_r_mb is not None
        and ref_cache.dpo_pl is not None
        and ref_cache.ref_c is not None
        and ref_cache.ref_r is not None
    ):
        with autocast_context(runtime):
            cur_c = score_responses(
                model, ref_cache.dpo_c_mb, ref_cache.dpo_pl, pad_id, loops, compute_entropy=False
            ).mean_logprob
            cur_r = score_responses(
                model, ref_cache.dpo_r_mb, ref_cache.dpo_pl, pad_id, loops, compute_entropy=False
            ).mean_logprob
        margin = dpo_beta * ((cur_c - ref_cache.ref_c) - (cur_r - ref_cache.ref_r))
        dpo_score = float(F.logsigmoid(margin).mean().item())
        dpo_acc = float((margin > 0).float().mean().item())

    fitness = (
        1.20 * math_reward
        + 0.60 * rec_reward
        - 0.75 * chat_lm
        + 0.35 * dpo_score
        - kl_beta * kl_val
        - 0.10 * fp_res
        + 0.08 * mi_xc
        - 0.10 * diff_loss
    )
    return fitness, {
        "math_acc": math_acc,
        "rec_reward": rec_reward,
        "chat_lm": chat_lm,
        "dpo_acc": dpo_acc,
        "kl": kl_val,
        "fp_res": fp_res,
        "per_dom_pass": per_dom_pass,
    }


def _has_plasmids(model: SOMAOrganism) -> bool:
    return model.plasmids_per_cell > 0 and model.plasmid_down is not None


def _plasmid_atp_view(model: SOMAOrganism) -> Optional[List[List[float]]]:
    if not _has_plasmids(model):
        return None
    return [[round(v, 2) for v in row] for row in model.plasmid_atp.tolist()]


def _run_sges_rl(
    model: SOMAOrganism,
    reference: SOMAOrganism,
    tokenizer: SingleDigitBPETokenizer,
    runtime: RuntimeDevice,
    tasks: ReasoningTaskPool,
    train_chat: Optional[ChatLoader],
    pairs: Optional[PreferenceLoader],
    val_batches: List[Batch],
    selection_batch_fn,
    engine: CorticalEvolutionEngine,
    recorder: RunRecorder,
    bar: LiveProgressBar,
    steps: int,
    n_loops: int,
    rollout_tokens: int,
    sges_pairs: int,
    sges_sigma: float,
    sges_lr: float,
    sges_math_tasks: int,
    sges_recall_tasks: int,
    kl_beta: float,
    dpo_beta: float,
    dpo_batch_size: int,
    sft_batch_size: int,
    target_cells: int,
    tournament_candidates: int,
    apoptosis_every: int,
    eval_every: int,
    save_every: int,
    use_compile: bool,
    rng: random.Random,
    hgt_every: int = 0,
    hgt_candidates: int = 2,
    hgt_mutation: float = 0.02,
    hgt_anti_clone: float = 0.80,
) -> Dict[str, Any]:
    pad_id = tokenizer.PAD_ID
    goal = min(max(target_cells, model.num_cells), model.cfg.max_cells)
    births = _rl_mitosis_steps(goal - model.num_cells, steps)
    use_plasmids = _has_plasmids(model)
    hgt_commits = 0

    compile_on = bool(use_compile and runtime.mode == "cuda")
    if compile_on:
        compile_cortex_blocks(model, dynamic=True)

    evo_params = select_evo_parameters(model)
    sges = SelfGuidedES(evo_params, sigma=sges_sigma, lr=sges_lr, weight_decay=1e-3, seed=rng.randrange(1 << 30))
    evo_count = sum(p.numel() for p in evo_params)

    print(
        f"\n[SOMA v8.2 | Stage 3 SGES Evolutionary RL (Batched Forward-Only)] {runtime.description} | "
        f"cells {model.num_cells} -> {goal} (GNG births@{births})\n"
        f"  {steps:,} steps | evo_subspace={evo_count:,}/{model.count_parameters():,} params | "
        f"pairs={sges_pairs} (2P={2 * sges_pairs}) | sigma={sges_sigma} lr={sges_lr} | loops={n_loops} | "
        f"compile={'ON' if compile_on else 'OFF'}",
        flush=True,
    )

    commits = 0
    recent_pass: List[float] = []
    recent_dpo: List[float] = []
    recent_kl: List[float] = []
    scores: Dict[str, float] = {}

    for step in range(1, steps + 1):
        math_items, recall_items = _prepare_sges_step_items(
            tasks, tokenizer, model.cfg.max_seq_len, sges_math_tasks, sges_recall_tasks, rng
        )
        recall_past_t = (
            pad_rows([it.past_ids for it in recall_items], pad_id, runtime.device) if recall_items else None
        )
        chat_b = (
            train_chat.next_batch(min(4, sft_batch_size), runtime.device, rng, with_context=False)
            if train_chat is not None
            else _synthetic_selection_batch(tokenizer, model.cfg.max_seq_len, min(4, sft_batch_size), runtime.device, rng)
        )
        dpo_b = (
            pairs.next_batch(min(4, dpo_batch_size), runtime.device, rng)
            if (pairs is not None and len(pairs) > 0)
            else None
        )

        ref_cache = _precompute_sges_ref(reference, chat_b, dpo_b, pad_id, n_loops, runtime)

        with torch.no_grad(), autocast_context(runtime):
            obs_out = run_batch(model.eval(), chat_b, loops=n_loops, update_mem_state=False)
        model.observe_gng(obs_out.alive_weights, obs_out.per_token_ce, chat_b.inputs, pad_id)
        if model.num_cells > 1 and obs_out.alive_weights is not None:
            engine.metabolize(model, model.alive_shares(obs_out.alive_weights, chat_b.inputs, pad_id))
        if use_plasmids:
            engine.metabolize_plasmids(model, engine.plasmid_shares(obs_out.plasmid_weights, chat_b.inputs != pad_id))

        def eval_fn() -> Tuple[float, Dict[str, Any]]:
            return _sges_evaluate_suite(
                model, ref_cache, tokenizer, runtime, math_items, recall_items, recall_past_t,
                chat_b, n_loops, rollout_tokens, kl_beta, dpo_beta,
            )

        res = sges.step(eval_fn, n_pairs=sges_pairs, verify_commit=True)
        commits += int(res.committed)
        final_info: Dict[str, Any] = res.info or {"math_acc": 0.0, "dpo_acc": 0.0, "kl": 0.0, "per_dom_pass": {}}
        for dom, rate in final_info.get("per_dom_pass", {}).items():
            tasks.observe(dom, rate)
        recent_pass.append(float(final_info["math_acc"]))
        recent_dpo.append(float(final_info["dpo_acc"]))
        recent_kl.append(float(final_info["kl"]))

        while births and step >= births[0]:
            births.pop(0)
            report, _ = engine.tournament_mitosis(model, selection_batch_fn(step), tournament_candidates)
            clear_decode_graphs(model)
            sges.reset_params(select_evo_parameters(model))
            recorder.save_last(step, num_cells=model.num_cells)
            recorder.say(
                f">>> [GNG MITOSIS {model.num_cells}/{goal}] {report.details} | "
                f"fitness {report.fitness_before:.4f} -> {report.fitness_after:.4f}"
            )

        if (
            apoptosis_every > 0
            and step % apoptosis_every == 0
            and step > int(0.55 * steps)
            and model.num_cells == goal
            and model.num_cells >= 3
        ):
            report = engine.apoptosis(model)
            if report is not None:
                clear_decode_graphs(model)
                sges.reset_params(select_evo_parameters(model))
                recorder.say(f">>> [APOPTOSIS] {report.details}")

        if use_plasmids and hgt_every > 0 and step % hgt_every == 0 and model.num_cells >= 2:
            hgt_batch = selection_batch_fn(step)
            # Forward-only Counterfactual ATP: exact knock-out fitness delta of every plasmid before selection
            engine.metabolize_plasmids_counterfactual(model, engine.score_plasmids_counterfactual(model, hgt_batch))
            report = engine.horizontal_gene_transfer(
                model, hgt_batch, candidates=hgt_candidates, mutation_std=hgt_mutation, anti_clone_cos=hgt_anti_clone,
            )
            if report is not None:
                if report.committed:
                    hgt_commits += 1
                    clear_decode_graphs(model)
                    sges.reset_params(select_evo_parameters(model))
                fit_msg = "" if "skipped" in report.details else (
                    f" | fitness {report.fitness_before:.4f} -> {report.fitness_after:.4f}"
                )
                recorder.say(f">>> [RL-HGT] {report.details}{fit_msg}")

        if step == 1 or step == steps or step % max(1, eval_every) == 0:
            scores = _evaluate_selection(model, val_batches, runtime, n_loops)
            p_rate = mean(recent_pass[-25:])
            d_acc = mean(recent_dpo[-25:])
            m_kl = mean(recent_kl[-25:])
            atp = [round(v, 2) for v in model.cell_atp.tolist()]
            recorder.log(
                {
                    "step": step, "method": "sges", "num_cells": model.num_cells,
                    "sges_commits": commits, "sges_alpha": res.alpha, "sges_subspace": res.subspace_dim,
                    "fitness_before": res.base_fitness, "fitness_after": res.after_fitness,
                    "pass_rate": p_rate, "dpo_acc": d_acc, "kl": m_kl, **scores, "atp": atp,
                    "plasmid_atp": _plasmid_atp_view(model), "hgt_commits": hgt_commits,
                }
            )
            recorder.say(
                f"step {step:5d}/{steps} | K={model.num_cells} | sges={commits}/{step} alpha={res.alpha:.2f} | "
                f"fit={res.after_fitness:+.3f} pass={p_rate:.1%} kl={m_kl:.3f} | "
                f"val={scores['val_lm']:.4f} I(X;C)={scores['mi_xc']:.3f} | atp={atp}"
            )
            sel_metric = scores["val_lm"] - 0.30 * p_rate
            if model.num_cells == goal:
                recorder.save_if_best(step, sel_metric, num_cells=goal, pass_rate=round(p_rate, 4), **scores)
        if step == steps or (save_every > 0 and step % save_every == 0):
            recorder.save_last(step, num_cells=model.num_cells)
        bar.update(
            step,
            info=f"K={model.num_cells} sges={commits} a={res.alpha:.2f} pass={mean(recent_pass[-15:]):.1%} fit={res.after_fitness:+.2f}",
        )

    bar.close(keep_final=True)
    if not (recorder.run_dir / "organism.pt").exists():
        save_checkpoint(model, recorder.run_dir, tokenizer, meta={"stage": "evolve_rl", "method": "sges", "step": steps})
    return {
        "method": "sges",
        "steps": steps,
        "num_cells": model.num_cells,
        "sges_commits": commits,
        "sges_alpha": round(sges.alpha, 3),
        "grpo_updates": commits,
        "dpo_updates": commits if (pairs is not None and len(pairs) > 0) else 0,
        "sft_updates": 0,
        "hgt_commits": hgt_commits,
        "pass_rate": mean(recent_pass[-50:]) if recent_pass else 0.0,
        **scores,
    }


# ---------------------------------------------------------------------- Mode 2: Compact H-LPT GRPO + Self-Verifier + Anti-Loop DPO + GNG

def _grpo_step(
    model: SOMAOrganism,
    reference: SOMAOrganism,
    optimizer: Any,
    scaler: torch.amp.GradScaler,
    engine: CorticalEvolutionEngine,
    ids: torch.Tensor,
    prompt_lens: torch.Tensor,
    advantage: torch.Tensor,
    raw_rewards: torch.Tensor,
    pass_rate: float,
    past_ids: Optional[torch.Tensor],
    tokenizer: SingleDigitBPETokenizer,
    n_loops: int,
    kl_beta: float,
    diff_weight: float,
    grpo_micro_batch: int,
    in_nursery: bool,
    runtime: RuntimeDevice,
) -> Optional[float]:
    pad_id, bos_id, think_id = tokenizer.PAD_ID, tokenizer.BOS_ID, tokenizer.THINK_ID
    group = ids.shape[0]
    seq_len = ids.shape[1]
    mb = max(1, min(group, grpo_micro_batch))
    if seq_len > 768:
        mb = min(mb, 2)

    targets_all = ids[:, 1:]
    pos_all = torch.arange(targets_all.shape[1], device=ids.device).unsqueeze(0)
    total_mask = float(((pos_all >= prompt_lens.unsqueeze(1) - 1) & (targets_all != pad_id)).float().sum().clamp(min=1.0).item())
    # Empirical ATP-aware compute tier target for `meta_head`: easy -> breadth=1, medium -> 2, hard -> 4
    emp_tier = 0 if pass_rate >= 0.85 else (1 if pass_rate >= 0.40 else 2)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    kl_sum = 0.0
    finite_ok = True
    alive_chunks: List[torch.Tensor] = []
    mask_chunks: List[torch.Tensor] = []
    plasmid_chunks: List[torch.Tensor] = []
    plasmid_mask_chunks: List[torch.Tensor] = []
    use_plasmids = _has_plasmids(model)

    for s in range(0, group, mb):
        e = min(group, s + mb)
        mb_ids = ids[s:e]
        mb_pl = prompt_lens[s:e]
        mb_adv = advantage[s:e]
        mb_rew = raw_rewards[s:e]
        mb_n = e - s
        with autocast_context(runtime):
            past_mb = None if past_ids is None else past_ids.expand(mb_n, -1)
            with torch.no_grad():
                ref_mem = None if past_mb is None else reference.encode_memory(past_mb, pad_id=pad_id, bos_id=bos_id)
                ref = score_responses(reference, mb_ids, mb_pl, pad_id, n_loops, mem_state=ref_mem, compute_entropy=False)
            cur_mem = None if past_mb is None else model.encode_memory(past_mb, pad_id=pad_id, bos_id=bos_id)
            cur = score_responses(model, mb_ids, mb_pl, pad_id, n_loops, mem_state=cur_mem, compute_entropy=True)
            log_ratio = (ref.token_logprob - cur.token_logprob).clamp(-4.0, 4.0)
            kl_tok_sum = ((log_ratio.exp() - log_ratio - 1.0) * cur.mask).sum()
            ent_tok_sum = cur.entropy * cur.mask.sum()
            mb_loss = (
                -(mb_adv * cur.mean_logprob).sum() / float(group)
                + kl_beta * (kl_tok_sum / total_mask)
                - 0.005 * (ent_tok_sum / total_mask)
            )
            if cur.diff_loss is not None and diff_weight > 0.0:
                mb_loss = mb_loss + diff_weight * (mb_n / float(group)) * cur.diff_loss
            if cur.dam_sparsity_loss is not None and model.cfg.dam_sparsity_weight > 0.0:
                mb_loss = mb_loss + model.cfg.dam_sparsity_weight * (mb_n / float(group)) * cur.dam_sparsity_loss

            # SOMA v8.2: Direct RL calibration of `value_head` (outcome verifier) & `meta_head` (empirical breadth/think)
            if model.cfg.use_self_calibration:
                if cur.value_pred is not None and model.cfg.value_loss_weight > 0.0:
                    v_seq = _terminal_value(cur.value_pred, cur.mask)
                    val_loss = F.binary_cross_entropy_with_logits(v_seq, mb_rew.clamp(0.0, 1.0))
                    mb_loss = mb_loss + model.cfg.value_loss_weight * (mb_n / float(group)) * val_loss
                if cur.meta_logits is not None and model.cfg.meta_loss_weight > 0.0:
                    row_idx = torch.arange(mb_n, device=mb_ids.device)
                    p_idx = (mb_pl - 1).clamp(min=0, max=cur.meta_logits.shape[1] - 1)
                    m_prompt = cur.meta_logits[row_idx, p_idx].float()
                    tier_tgt = torch.full((mb_n,), emp_tier, dtype=torch.long, device=mb_ids.device)
                    meta_rl = F.cross_entropy(m_prompt[:, 1:4], tier_tgt)
                    win_m = mb_rew > 0.5
                    if bool(win_m.any()):
                        first_tok = mb_ids[row_idx, mb_pl.clamp(max=mb_ids.shape[1] - 1)]
                        y_th = (first_tok[win_m] == think_id).float()
                        meta_rl = meta_rl + F.binary_cross_entropy_with_logits(m_prompt[win_m, 0], y_th)
                    mb_loss = mb_loss + model.cfg.meta_loss_weight * (mb_n / float(group)) * meta_rl

        mb_loss_val = float(mb_loss.detach().item())
        mb_kl_sum = float(kl_tok_sum.detach().item())
        if not (math.isfinite(mb_loss_val) and math.isfinite(mb_kl_sum)):
            finite_ok = False
            break
        kl_sum += mb_kl_sum
        scaler.scale(mb_loss).backward()
        model.observe_gng(cur.alive_weights, cur.per_token_ce, mb_ids[:, :-1], pad_id)
        if model.num_cells > 1 and cur.alive_weights is not None:
            alive_chunks.append(cur.alive_weights.detach())
            mask_chunks.append(cur.mask.detach())
        if use_plasmids and cur.plasmid_weights is not None:
            plasmid_chunks.append(cur.plasmid_weights.detach())
            plasmid_mask_chunks.append(cur.mask.detach())

    kl_val = kl_sum / total_mask
    if not (finite_ok and kl_val <= _MAX_KL):
        optimizer.zero_grad(set_to_none=True)
        return None

    scaler.unscale_(optimizer)
    p_credit = engine.plasmid_taylor_credit(model) if use_plasmids else None
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(optimizer)
    scaler.update()

    if model.num_cells > 1 and alive_chunks:
        alive_all = torch.cat(alive_chunks, dim=0)
        mask_all = torch.cat(mask_chunks, dim=0)
        engine.metabolize_rl(model, alive_all, advantage, mask_all)
        if in_nursery:
            model.update_alive_bias_balance(alive_all, ids[:, :-1], pad_id)
    if use_plasmids and plasmid_chunks:
        # Counterfactual RL ATP: plasmids that carried winning rollouts gain ATP, those pushing losers lose it
        engine.metabolize_plasmids_rl(
            model, torch.cat(plasmid_chunks, dim=0), advantage, torch.cat(plasmid_mask_chunks, dim=0), p_credit
        )
    return kl_val


def _dpo_step(
    model: SOMAOrganism,
    reference: SOMAOrganism,
    optimizer: Any,
    scaler: torch.amp.GradScaler,
    engine: CorticalEvolutionEngine,
    batch: PreferenceBatch,
    tokenizer: SingleDigitBPETokenizer,
    n_loops: int,
    dpo_beta: float,
    diff_weight: float,
    dpo_micro_batch: int,
    in_nursery: bool,
    step: int,
    runtime: RuntimeDevice,
    rng: random.Random,
) -> Optional[float]:
    pad_id = tokenizer.PAD_ID
    batch, orig_mask = _inject_antiloop_dpo(batch, tokenizer, model.cfg.max_seq_len, rng)
    n_total = batch.chosen.shape[0]
    mb = max(1, min(n_total, dpo_micro_batch))
    if max(batch.chosen.shape[1], batch.rejected.shape[1]) <= 384:
        mb = min(n_total, max(mb, 4))

    model.train()
    optimizer.zero_grad(set_to_none=True)
    orig_hits = 0.0
    orig_cnt = 0
    share_accum: Optional[torch.Tensor] = None
    p_share_accum: Optional[torch.Tensor] = None
    use_plasmids = _has_plasmids(model)

    for s in range(0, n_total, mb):
        e = min(n_total, s + mb)
        mb_n = e - s
        c_mb = _trim_pad(batch.chosen[s:e], pad_id)
        r_mb = _trim_pad(batch.rejected[s:e], pad_id)
        pl_mb = batch.prompt_lens[s:e]
        om_mb = orig_mask[s:e]
        with autocast_context(runtime):
            with torch.no_grad():
                ref_c = score_responses(reference, c_mb, pl_mb, pad_id, n_loops, compute_entropy=False).mean_logprob
                ref_r = score_responses(reference, r_mb, pl_mb, pad_id, n_loops, compute_entropy=False).mean_logprob
            chosen = score_responses(model, c_mb, pl_mb, pad_id, n_loops, compute_entropy=False)
            rejected = score_responses(model, r_mb, pl_mb, pad_id, n_loops, compute_entropy=False)
            margin = dpo_beta * ((chosen.mean_logprob - ref_c) - (rejected.mean_logprob - ref_r))
            dpo_pos = 0.50 * F.relu(ref_c - chosen.mean_logprob - 0.02).mean()
            mb_loss = -F.logsigmoid(margin).mean() + dpo_pos - 0.25 * chosen.mean_logprob.mean()
            if chosen.diff_loss is not None and diff_weight > 0.0:
                mb_loss = mb_loss + diff_weight * chosen.diff_loss
            if chosen.dam_sparsity_loss is not None and model.cfg.dam_sparsity_weight > 0.0:
                mb_loss = mb_loss + model.cfg.dam_sparsity_weight * chosen.dam_sparsity_loss

            # SOMA v8.2: Bradley-Terry preference + anti-loop calibration of `value_head` & `meta_head`
            if model.cfg.use_self_calibration:
                if chosen.value_pred is not None and rejected.value_pred is not None and model.cfg.value_loss_weight > 0.0:
                    v_c = _terminal_value(chosen.value_pred, chosen.mask)
                    v_r = _terminal_value(rejected.value_pred, rejected.mask)
                    mb_loss = mb_loss + model.cfg.value_loss_weight * (-F.logsigmoid(v_c - v_r).mean())
                if chosen.meta_logits is not None and model.cfg.meta_loss_weight > 0.0:
                    row_idx = torch.arange(mb_n, device=c_mb.device)
                    p_idx = (pl_mb - 1).clamp(min=0, max=chosen.meta_logits.shape[1] - 1)
                    m_p = chosen.meta_logits[row_idx, p_idx].float()
                    first_c = c_mb[row_idx, pl_mb.clamp(max=c_mb.shape[1] - 1)]
                    y_th = (first_c == tokenizer.THINK_ID).float()
                    meta_dpo = F.binary_cross_entropy_with_logits(m_p[:, 0], y_th)
                    direct_m = y_th < 0.5
                    if bool(direct_m.any()):
                        meta_dpo = meta_dpo + 0.5 * F.cross_entropy(
                            m_p[direct_m, 1:4], torch.zeros(int(direct_m.sum().item()), dtype=torch.long, device=c_mb.device)
                        )
                    mb_loss = mb_loss + 0.5 * model.cfg.meta_loss_weight * meta_dpo

            scaled_loss = mb_loss * (mb_n / float(n_total))

        require_finite(float(mb_loss.detach().item()), step)
        scaler.scale(scaled_loss).backward()
        model.observe_gng(chosen.alive_weights, chosen.per_token_ce, c_mb[:, :-1], pad_id)
        if bool(om_mb.any()):
            orig_hits += float(((margin.detach() > 0) & om_mb).float().sum().item())
            orig_cnt += int(om_mb.sum().item())
        if model.num_cells > 1 and chosen.alive_weights is not None:
            mb_shares = model.alive_shares(chosen.alive_weights, c_mb[:, :-1], pad_id) * (mb_n / float(n_total))
            share_accum = mb_shares if share_accum is None else (share_accum + mb_shares)
            if in_nursery:
                model.update_alive_bias_balance(
                    chosen.alive_weights, c_mb[:, :-1], pad_id, step_size=0.015 * (mb_n / float(n_total))
                )
        if use_plasmids:
            p_sh = engine.plasmid_shares(chosen.plasmid_weights, chosen.mask)
            if p_sh is not None:
                p_sh = p_sh * (mb_n / float(n_total))
                p_share_accum = p_sh if p_share_accum is None else (p_share_accum + p_sh)

    scaler.unscale_(optimizer)
    p_credit = engine.plasmid_taylor_credit(model) if use_plasmids else None
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(optimizer)
    scaler.update()

    if model.num_cells > 1 and share_accum is not None:
        engine.metabolize(model, share_accum)
    if use_plasmids:
        engine.metabolize_plasmids(model, p_share_accum, p_credit)
    return (orig_hits / orig_cnt) if orig_cnt > 0 else None


def _sft_step(
    model: SOMAOrganism,
    optimizer: Any,
    scaler: torch.amp.GradScaler,
    engine: CorticalEvolutionEngine,
    train_chat: ChatLoader,
    batch: Batch,
    pad_id: int,
    n_loops: int,
    diff_weight: float,
    sft_micro_batch: int,
    in_nursery: bool,
    step: int,
    runtime: RuntimeDevice,
) -> float:
    n_total = batch.inputs.shape[0]
    mb = max(1, min(n_total, sft_micro_batch))
    if batch.inputs.shape[1] <= 384:
        mb = min(n_total, max(mb, 4))

    model.train()
    optimizer.zero_grad(set_to_none=True)
    lm_acc = 0.0
    share_accum: Optional[torch.Tensor] = None
    p_share_accum: Optional[torch.Tensor] = None
    use_plasmids = _has_plasmids(model)

    for s in range(0, n_total, mb):
        e = min(n_total, s + mb)
        mb_n = e - s
        w = mb_n / float(n_total)
        inp_mb = batch.inputs[s:e]
        cut = _trim_pad_len(inp_mb, pad_id)
        ctx_mb = None if batch.context is None else _trim_pad(batch.context[s:e], pad_id)
        sub_dom = None if batch.domains is None else batch.domains[s:e]
        sub = Batch(inp_mb[:, :cut], batch.targets[s:e, :cut], ctx_mb, sub_dom)
        with autocast_context(runtime):
            out = run_batch(model, sub, loops=n_loops, run_dsm=False, run_eqprop=False)
            mb_loss = out.lm_loss + auxiliary_loss(model, out)
            if out.diff_loss is not None and diff_weight > 0.0:
                mb_loss = mb_loss + diff_weight * out.diff_loss
            scaled_loss = mb_loss * w

        require_finite(float(mb_loss.detach().item()), step)
        scaler.scale(scaled_loss).backward()
        model.observe_gng(out.alive_weights, out.per_token_ce, sub.inputs, pad_id)
        if s == 0 and (step <= 16 or step % 8 == 0):
            train_chat.observe_batch_output(sub, per_token_ce=out.per_token_ce)
        lm_acc += w * float(out.final_lm_loss.detach().item())
        if model.num_cells > 1 and out.alive_weights is not None:
            mb_shares = model.alive_shares(out.alive_weights, sub.inputs, pad_id) * w
            share_accum = mb_shares if share_accum is None else (share_accum + mb_shares)
            if in_nursery:
                model.update_alive_bias_balance(out.alive_weights, sub.inputs, pad_id, step_size=0.015 * w)
        if use_plasmids:
            p_sh = engine.plasmid_shares(out.plasmid_weights, sub.inputs != pad_id)
            if p_sh is not None:
                p_share_accum = p_sh * w if p_share_accum is None else (p_share_accum + p_sh * w)

    scaler.unscale_(optimizer)
    p_credit = engine.plasmid_taylor_credit(model) if use_plasmids else None
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(optimizer)
    scaler.update()

    if model.num_cells > 1 and share_accum is not None:
        engine.metabolize(model, share_accum)
    if use_plasmids:
        engine.metabolize_plasmids(model, p_share_accum, p_credit)
    return lm_acc


def run_evolve_rl(
    model: SOMAOrganism,
    tokenizer: SingleDigitBPETokenizer,
    data_dir: Path,
    run_dir: Path,
    runtime: RuntimeDevice,
    rl_method: str = "sges",
    steps: int = 1000,
    grpo_group: int = 6,
    lr: float = 1.2e-4,
    mother_lr_scale: float = 0.55,
    shell_lr_scale: float = 0.75,
    engram_lr_scale: float = 0.75,
    memory_lr_scale: float = 0.85,
    growth_lr_scale: float = 3.0,
    kl_beta: float = 0.08,
    dpo_beta: float = 2.0,
    dpo_batch_size: int = 8,
    dpo_micro_batch: int = 2,
    grpo_micro_batch: int = 4,
    sft_prob: float = 0.40,
    sft_batch_size: int = 8,
    sft_micro_batch: int = 2,
    sft_carry_prob: float = 0.30,
    verifiable_prob: float = 0.35,
    recall_prob: float = 0.20,
    diff_weight: float = 0.08,
    sges_pairs: int = 8,
    sges_sigma: float = 0.02,
    sges_lr: float = 0.04,
    sges_math_tasks: int = 4,
    sges_recall_tasks: int = 2,
    target_cells: int = 6,
    tournament_candidates: int = 4,
    apoptosis_every: int = 400,
    hgt_every: int = 200,
    hgt_candidates: int = 2,
    hgt_mutation: float = 0.02,
    hgt_anti_clone: float = 0.80,
    es_every: int = 300,
    es_pop: int = 6,
    es_sigma: float = 0.04,
    loops: Optional[int] = None,
    rollout_tokens: int = 192,
    eval_every: int = 100,
    save_every: int = 200,
    use_compile: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """SOMA v8.2 Evolutionary RL: `rl_method='sges'` (batched forward-only <3GB VRAM) or `'grpo'` (compact H-LPT)."""
    if rl_method not in ("sges", "grpo"):
        raise ValueError(f"rl_method must be 'sges' or 'grpo', got {rl_method!r}")

    rng = random.Random(seed)
    data_dir = Path(data_dir)
    model.to(runtime.device)
    pad_id = tokenizer.PAD_ID
    max_len = model.cfg.max_seq_len
    n_loops = int(loops or model.cfg.default_loops)

    tasks = ReasoningTaskPool(data_dir / GSM8K_TASKS)
    pairs = PreferenceLoader(data_dir / DPO_PAIRS, tokenizer, max_len) if (data_dir / DPO_PAIRS).exists() else None
    train_chat = (
        ChatLoader(
            read_jsonl(data_dir / SFT_TRAIN), tokenizer, max_len,
            task_mix=0.10, recall_mix=0.15, stitch_mix=0.05,
        )
        if (data_dir / SFT_TRAIN).exists()
        else None
    )
    val_chat = (
        ChatLoader(
            read_jsonl(data_dir / SFT_VAL), tokenizer, max_len,
            task_mix=0.0, recall_mix=0.15, stitch_mix=0.0, use_length_buckets=False,
        )
        if (data_dir / SFT_VAL).exists()
        else None
    )

    def selection_batch(step: int) -> Batch:
        b_rng = random.Random(EVAL_SEED + step)
        if val_chat is not None:
            return val_chat.next_batch(min(_SELECTION_BATCH, 8), runtime.device, b_rng, with_context=False)
        return _synthetic_selection_batch(tokenizer, max_len, min(_SELECTION_BATCH, 8), runtime.device, b_rng)

    val_batches = [selection_batch(i * 17) for i in range(2)]
    engine = CorticalEvolutionEngine(runtime, seed)
    bar = LiveProgressBar("EVOLVE-RL", total=steps)
    recorder = RunRecorder("evolve_rl", run_dir, model, tokenizer, bar)

    with deterministic_cortex(model):
        reference = copy.deepcopy(model).eval().requires_grad_(False)

        if rl_method == "sges":
            return _run_sges_rl(
                model, reference, tokenizer, runtime, tasks, train_chat, pairs, val_batches, selection_batch,
                engine, recorder, bar, steps, n_loops, rollout_tokens, sges_pairs, sges_sigma, sges_lr,
                sges_math_tasks, sges_recall_tasks, kl_beta, dpo_beta, dpo_batch_size, sft_batch_size,
                target_cells, tournament_candidates, apoptosis_every, eval_every, save_every, use_compile, rng,
                hgt_every=hgt_every, hgt_candidates=hgt_candidates, hgt_mutation=hgt_mutation,
                hgt_anti_clone=hgt_anti_clone,
            )

        goal = min(max(target_cells, model.num_cells), model.cfg.max_cells)
        births = _rl_mitosis_steps(goal - model.num_cells, steps)
        optim_args: Dict[str, Any] = dict(
            weight_decay=0.01,
            muon_scale=0.5,
            family_scales={
                "mother": mother_lr_scale,
                "shell": shell_lr_scale,
                "engram": engram_lr_scale,
                "memory": memory_lr_scale,
                "growth": growth_lr_scale,
            },
        )
        optimizer = build_optimizer(model, lr=lr, **optim_args)
        scaler = make_scaler(runtime)
        compile_on = bool(use_compile and runtime.mode == "cuda")
        if compile_on:
            compile_cortex_blocks(model, dynamic=True)

        print(
            f"\n[SOMA v8.2 | Stage 3 Compact H-LPT GRPO+SelfVerifier+AntiLoop-DPO+GNG] {runtime.description} | "
            f"cells {model.num_cells} -> {goal} (GNG births@{births}) | "
            f"cal={'ON' if model.cfg.use_self_calibration else 'OFF'}\n"
            f"  {steps:,} steps | GRPO group={grpo_group} (mb={grpo_micro_batch}, tok<={rollout_tokens}) | "
            f"DPO bs={dpo_batch_size}/mb={dpo_micro_batch} | lr={lr:.1e} | loops={n_loops} | "
            f"compile={'ON' if compile_on else 'OFF'} ckpt={'ON' if model.cfg.grad_checkpoint else 'OFF'}",
            flush=True,
        )

        grpo_updates = dpo_updates = sft_updates = commits = hgt_commits = 0
        use_plasmids = _has_plasmids(model)
        passed_tot = rolled_tot = 0
        kls: List[float] = []
        dpo_accs: List[float] = []
        scores: Dict[str, float] = {}

        for step in range(1, steps + 1):
            step_lr = lr * wsd_multiplier(step, steps, warmup=min(100, max(5, steps // 20)))
            optimizer.set_lr(step_lr)
            in_nursery = apoptosis_every <= 0 or step <= int(0.55 * steps) or model.num_cells < goal

            u = rng.random()
            has_dpo = pairs is not None and len(pairs) > 0
            has_sft = train_chat is not None
            p_sft = sft_prob if has_sft else 0.0
            p_ver = verifiable_prob

            if u < p_sft and train_chat is not None:
                batch = train_chat.next_batch(sft_batch_size, runtime.device, rng, with_context=rng.random() < sft_carry_prob)
                _sft_step(
                    model, optimizer, scaler, engine, train_chat, batch, pad_id, n_loops,
                    diff_weight, sft_micro_batch, in_nursery, step, runtime,
                )
                sft_updates += 1
            elif u < p_sft + p_ver or not has_dpo:
                dom: Optional[str] = None
                if rng.random() < recall_prob:
                    rollout = _rollout_recall(model, tokenizer, runtime, rng, grpo_group, n_loops, rollout_tokens)
                else:
                    dom, task = tasks.sample_with_domain(rng)
                    rollout = _rollout_reasoning(model, tokenizer, runtime, task, grpo_group, n_loops, rollout_tokens)
                if rollout is not None:
                    prompt, sequences, rewards, correct, past_ids = rollout
                    p_rate_step = correct / float(grpo_group)
                    if dom is not None:
                        tasks.observe(dom, p_rate_step)
                    passed_tot += correct
                    rolled_tot += grpo_group
                    spread = (max(rewards) - min(rewards)) if rewards else 0.0
                    if (0 < correct < grpo_group) or (spread >= 0.15):
                        r_t = torch.tensor(rewards, device=runtime.device, dtype=torch.float32)
                        adv = ((r_t - r_t.mean()) / (r_t.std(unbiased=False) + 1e-4)).clamp(-2.5, 2.5)
                        ids = pad_rows(sequences, pad_id, runtime.device)
                        pl = torch.full((grpo_group,), len(prompt), device=runtime.device)
                        kl_v = _grpo_step(
                            model, reference, optimizer, scaler, engine, ids, pl, adv, r_t, p_rate_step,
                            past_ids, tokenizer, n_loops, kl_beta, diff_weight, grpo_micro_batch,
                            in_nursery, runtime,
                        )
                        if kl_v is not None:
                            grpo_updates += 1
                            kls.append(kl_v)
            else:
                assert pairs is not None
                dpo_b = pairs.next_batch(dpo_batch_size, runtime.device, rng)
                acc = _dpo_step(
                    model, reference, optimizer, scaler, engine, dpo_b, tokenizer, n_loops,
                    dpo_beta, diff_weight, dpo_micro_batch, in_nursery, step, runtime, rng,
                )
                dpo_updates += 1
                if acc is not None:
                    dpo_accs.append(acc)

            while births and step >= births[0]:
                births.pop(0)
                report, remap = engine.tournament_mitosis(model, selection_batch(step), tournament_candidates)
                rebuild_after_mitosis(optimizer, model, remap, lr=step_lr, **optim_args)
                clear_decode_graphs(model)
                recorder.save_last(step, num_cells=model.num_cells)
                recorder.say(
                    f">>> [GNG MITOSIS {model.num_cells}/{goal}] {report.details} | "
                    f"fitness {report.fitness_before:.4f} -> {report.fitness_after:.4f}"
                )

            if apoptosis_every > 0 and step % apoptosis_every == 0 and not in_nursery and model.num_cells >= 3:
                report = engine.apoptosis(model)
                if report is not None and report.cell is not None:
                    forget_cell(optimizer, model, report.cell)
                    clear_decode_graphs(model)
                    recorder.say(f">>> [APOPTOSIS] {report.details}")

            if es_every > 0 and step % es_every == 0 and model.num_cells > 1:
                report = engine.evolve_genome(model, selection_batch(step), es_pop, es_sigma)
                commits += int(report.committed)
                recorder.say(
                    f">>> [SGES GENOME] {report.details} | fitness {report.fitness_before:.4f} -> {report.fitness_after:.4f}"
                )

            if use_plasmids and hgt_every > 0 and step % hgt_every == 0 and model.num_cells >= 2:
                report = engine.horizontal_gene_transfer(
                    model, selection_batch(step), candidates=hgt_candidates, mutation_std=hgt_mutation,
                    anti_clone_cos=hgt_anti_clone,
                )
                if report is not None:
                    if report.committed and report.cell is not None and report.plasmid is not None:
                        hgt_commits += 1
                        forget_plasmid(optimizer, model, report.cell, report.plasmid)
                        clear_decode_graphs(model)
                    fit_msg = "" if "skipped" in report.details else (
                        f" | fitness {report.fitness_before:.4f} -> {report.fitness_after:.4f}"
                    )
                    recorder.say(f">>> [RL-HGT] {report.details}{fit_msg}")

            if step == 1 or step == steps or step % max(1, eval_every) == 0:
                scores = _evaluate_selection(model, val_batches, runtime, n_loops)
                p_rate = passed_tot / max(rolled_tot, 1)
                d_acc = mean(dpo_accs[-50:]) if dpo_accs else 0.0
                m_kl = mean(kls[-50:]) if kls else 0.0
                atp = [round(v, 2) for v in model.cell_atp.tolist()]
                recorder.log(
                    {
                        "step": step, "method": "grpo", "num_cells": model.num_cells,
                        "grpo_updates": grpo_updates, "dpo_updates": dpo_updates, "sft_updates": sft_updates,
                        "pass_rate": p_rate, "dpo_acc": d_acc, "kl": m_kl, **scores, "atp": atp,
                        "plasmid_atp": _plasmid_atp_view(model), "hgt_commits": hgt_commits,
                    }
                )
                recorder.say(
                    f"step {step:5d}/{steps} | K={model.num_cells} | grpo={grpo_updates} pass={p_rate:.1%} "
                    f"kl={m_kl:.3f} | dpo={dpo_updates} acc={d_acc:.1%} | val={scores['val_lm']:.4f} "
                    f"I(X;C)={scores['mi_xc']:.3f} | atp={atp}"
                )
                if model.num_cells == goal:
                    recorder.save_if_best(step, scores["val_lm"] - 0.25 * p_rate, num_cells=goal, **scores)
            if step == steps or (save_every > 0 and step % save_every == 0):
                recorder.save_last(step, num_cells=model.num_cells)
            bar.update(
                step,
                info=f"K={model.num_cells} upd={grpo_updates}g+{dpo_updates}d+{sft_updates}s pass={passed_tot / max(rolled_tot, 1):.1%}",
            )

        bar.close(keep_final=True)
        if not (recorder.run_dir / "organism.pt").exists():
            save_checkpoint(model, recorder.run_dir, tokenizer, meta={"stage": "evolve_rl", "method": "grpo", "step": steps})
        return {
            "method": "grpo",
            "steps": steps,
            "num_cells": model.num_cells,
            "grpo_updates": grpo_updates,
            "dpo_updates": dpo_updates,
            "sft_updates": sft_updates,
            "genome_commits": commits,
            "hgt_commits": hgt_commits,
            "pass_rate": passed_tot / max(rolled_tot, 1),
            **scores,
        }