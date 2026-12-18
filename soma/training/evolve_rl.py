"""SOMA v7 Unified Stage 2: RL + Natural Selection Evolution (K=1 -> K=4).

Replaces separate SFT-evolve + RL-align with a single living evolutionary RL stage:
  - Starts from the Stage 1 K=1 stem cell (pretrained + optional cold-start imprinting).
  - Keeps the frozen K=1 stem cell as the permanent, fast KL reference anchor across K=1 -> K=4 mitosis.
  - Combines Online GRPO (verifiable math, logic, grounded context, and cross-window memory recall, with
    adaptive per-task rollout budgets, variance-based updates, and optional Guided-GRPO 0/G fallback)
    with exact micro-batched Length-Normalized DPO-Positive for fluent, drift-free conversational alignment.
  - Drives biological morphogenesis via GradMax Tournament Mitosis, high-LR daughter maturation
    (`growth_lr_scale`), Counterfactual RL-ATP Metabolism, Darwinian Apoptosis, and optional Genome NES.
"""

from __future__ import annotations

import copy
import math
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core import SOMAOrganism, save_checkpoint
from ..core.generation import clear_decode_graphs, generate_batch, score_responses
from ..core.losses import math_think_niche_mask
from ..corpus.loaders import (
    NICHE_SPECS,
    Batch,
    ChatLoader,
    PreferenceLoader,
    ReasoningTaskPool,
    domain_to_niche,
    pad_rows,
    read_jsonl,
)
from ..corpus.prepare import DPO_PAIRS, GSM8K_TASKS, SFT_TRAIN, SFT_VAL
from ..corpus.sources import synthetic_chat_sample, synthetic_conversation
from ..corpus.tasks import VerifiableTask, generate_recall_dialogue, verify_reasoning_answer
from ..corpus.tokenizer import IGNORE_INDEX, SingleDigitBPETokenizer
from ..utils import LiveProgressBar, RuntimeDevice, autocast_context
from .align import deterministic_cortex
from .common import (
    EVAL_SEED,
    RunRecorder,
    compile_cortex_blocks,
    make_scaler,
    mean,
    require_finite,
    run_batch,
    wsd_multiplier,
)
from .evolution import CorticalEvolutionEngine
from .optim import build_optimizer, forget_cell, rebuild_after_mitosis

_MAX_KL = 1.5
_SELECTION_BATCH = 10
_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?")
_CONTROL_TAG_RE = re.compile(r"<[A-Z_/]+>")


def _expression_fitness(raw_text: str, ended_naturally: bool, tokenizer: SingleDigitBPETokenizer) -> float:
    """Keyword-free evolutionary clarity bonus in [0.0, 0.08], applied ONLY to verified-correct rollouts.

    Selects for clear, concise, non-repetitive natural replies without checking any specific words or punctuation:
      - Anti-repetition / bigram diversity across full rollout & visible reply (up to +0.035)
      - Concise explanatory reply length: 5..45 words after `</THINK>` (up to +0.025)
      - Clean structural closure: natural `<END>` stop (+0.010) + balanced `<THINK>...</THINK>` (+0.010; direct +0.005)
    """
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


def _rl_mitosis_steps(births: int, total_steps: int) -> List[int]:
    """Spread births across ~12%..44% of training so each generation specializes and separates ATP before the next."""
    if births <= 0:
        return []
    if total_steps <= births + 1:
        return list(range(1, births + 1))
    lo = max(1, round(0.12 * total_steps))
    hi = min(total_steps - 1, max(lo + births - 1, round(0.44 * total_steps)))
    if births == 1:
        return [lo]
    return [max(1, round(lo + i * (hi - lo) / (births - 1))) for i in range(births)]


def _task_rollout_budget(category: str, max_rollout_tokens: int) -> Tuple[int, int]:
    """Return `(max_new_tokens, max_think_tokens)` scaled to task difficulty so short tasks decode 2-3x faster
    while multi-step math gets full room and always closes `</THINK>` before running out of tokens."""
    cap = max(2, int(max_rollout_tokens))
    if category == "recall":
        tokens = min(64, cap)
        think_frac = 0.65
    elif category in ("elementary", "logic", "grounded_ctx"):
        tokens = min(96, cap)
        think_frac = 0.70
    elif category in ("var_track", "arithmetic"):
        tokens = min(128, cap)
        think_frac = 0.75
    else:  # gsm8k, openmath2_gsm, svamp, word_math
        tokens = cap
        think_frac = 0.75
    think = max(1, min(tokens - 16, int(tokens * think_frac))) if tokens >= 24 else max(1, tokens // 2)
    return tokens, think


def _trim_pad_len(ids: torch.Tensor, pad_id: int) -> int:
    non_pad = (ids != pad_id).any(dim=0)
    if not bool(non_pad.any()):
        return 2
    return max(2, int(non_pad.nonzero(as_tuple=False)[-1].item()) + 1)


def _trim_pad(ids: torch.Tensor, pad_id: int) -> torch.Tensor:
    """Drop trailing columns that are all padding in a micro-batch so short pairs avoid O(T^2) padded attention."""
    return ids[:, : _trim_pad_len(ids, pad_id)]


def _niche_weight_at(step: int, total_steps: int, base_weight: float) -> float:
    """Keep full developmental niche guidance through cell maturation (0..60%), then cosine-anneal to 15%."""
    if base_weight <= 0.0:
        return 0.0
    progress = min(1.0, max(0.0, step / float(max(1, total_steps))))
    if progress <= 0.60:
        return base_weight
    frac = (progress - 0.60) / 0.40
    return base_weight * (0.15 + 0.425 * (1.0 + math.cos(math.pi * frac)))


def _niche_tensors(
    input_ids: torch.Tensor,
    niche_ids: List[int],
    end_think_id: int,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    if not niche_ids or all(n < 0 for n in niche_ids):
        return None, None
    target = torch.tensor(niche_ids, dtype=torch.long, device=input_ids.device)
    return target, math_think_niche_mask(input_ids, target, end_think_id)


def _synthetic_selection_batch(
    tokenizer: SingleDigitBPETokenizer,
    max_seq_len: int,
    batch_size: int,
    device: torch.device,
    rng: random.Random,
    with_context: bool = False,
    domain: Optional[str] = None,
) -> Batch:
    """Programmatic selection/eval batch requiring zero external SFT files."""
    samples: List[Tuple[List[int], List[int]]] = []
    pasts: List[List[int]] = []
    domains: List[str] = []
    use_ctx = with_context or domain in ("memory", "recall")
    attempts = 0
    while len(samples) < batch_size and attempts < batch_size * 12:
        attempts += 1
        if use_ctx:
            dlg = generate_recall_dialogue(rng, n_facts=rng.randint(1, 3), n_filler=rng.randint(0, 2))
            past = tokenizer.encode_history(dlg.past)
            win = tokenizer.encode_conversation(
                [dlg.question, {"role": "assistant", "content": dlg.reply}], max_len=max_seq_len
            )
            if win is not None and len(past) <= max_seq_len:
                pasts.append(past)
                samples.append(win)
                domains.append("memory")
        elif domain is not None:
            pair = synthetic_chat_sample(rng, tokenizer, max_seq_len, domain=domain)
            if pair is not None:
                domains.append(pair[0])
                samples.append(pair[1])
        else:
            sample = synthetic_conversation(rng, tokenizer, max_seq_len)
            if sample is not None:
                samples.append(sample)
                domains.append("math")
    if not samples:
        raise RuntimeError("Could not build a programmatic selection batch within max_seq_len.")
    x = pad_rows([s[0] for s in samples], tokenizer.PAD_ID, device)
    y = pad_rows([s[1] for s in samples], IGNORE_INDEX, device)
    ctx = pad_rows(pasts, tokenizer.PAD_ID, device) if use_ctx else None
    return Batch(x, y, ctx, tuple(domains))


def _rollout_reasoning(
    model: SOMAOrganism,
    tokenizer: SingleDigitBPETokenizer,
    runtime: RuntimeDevice,
    task: VerifiableTask,
    group: int,
    loops: int,
    rollout_tokens: int,
) -> Optional[Tuple[List[int], List[List[int]], List[float], int, Optional[torch.Tensor]]]:
    prompt = tokenizer.encode_prompt(task.messages, task.context)
    budget, think_budget = _task_rollout_budget(task.category, rollout_tokens)
    room = model.cfg.max_seq_len - len(prompt)
    if room < 4:
        return None
    budget = min(budget, room)
    think_budget = min(think_budget, max(1, budget - 16) if budget >= 24 else max(1, budget // 2))
    temps = [0.55 + 0.12 * (i % 3) for i in range(group)]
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
        rewards.append(score + bonus)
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
) -> Optional[Tuple[List[int], List[List[int]], List[float], int, Optional[torch.Tensor]]]:
    """Cross-window memory recall rollout: past goes through Tier-1 DeltaNet + Tier-2 KV Episodic LSR2."""
    dlg = generate_recall_dialogue(rng, n_facts=rng.randint(2, 4), n_filler=rng.randint(1, 3))
    past_list = tokenizer.encode_history(dlg.past)
    prompt = tokenizer.encode_prompt([dlg.question])
    budget, think_budget = _task_rollout_budget("recall", rollout_tokens)
    room = model.cfg.max_seq_len - len(prompt)
    if len(past_list) > model.cfg.max_seq_len or room < 4:
        return None
    budget = min(budget, room)
    think_budget = min(think_budget, max(1, budget - 12) if budget >= 20 else max(1, budget // 2))
    past_ids = torch.tensor([past_list], dtype=torch.long, device=runtime.device)
    temps = [0.55 + 0.12 * (i % 3) for i in range(group)]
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

    pattern = re.compile(rf"\b{re.escape(dlg.answer.lower())}\b")
    sequences, rewards, passed = [], [], 0
    for gen in gens:
        raw_text = tokenizer.decode(gen.gen_ids, skip_special=False)
        reply = tokenizer.strip_think_tags(raw_text).lower()
        correct = pattern.search(reply) is not None
        passed += int(correct)
        bonus = (
            0.05 * max(0.0, 1.0 - gen.fp_residual / 0.10)
            + _expression_fitness(raw_text, gen.ended_naturally, tokenizer)
            if correct
            else 0.0
        )
        rewards.append(float(correct) + bonus)
        sequences.append([*prompt, *gen.gen_ids, *([tokenizer.END_ID] if gen.ended_naturally else [])])
    return prompt, sequences, rewards, passed, past_ids


@torch.no_grad()
def _evaluate_selection(
    model: SOMAOrganism,
    val_batches: List[Batch],
    runtime: RuntimeDevice,
    loops: int,
) -> Dict[str, float]:
    was_training = model.training
    model.eval()
    lm_vals, fp_vals, mi_vals = [], [], []
    for batch in val_batches:
        bsz = batch.inputs.shape[0]
        mb = min(bsz, 2) if (model.num_cells > 1 or batch.inputs.shape[1] >= 512) else bsz
        lm_acc = fp_acc = mi_acc = 0.0
        for s in range(0, bsz, mb):
            e = min(bsz, s + mb)
            w = (e - s) / float(bsz)
            sub = Batch(
                batch.inputs[s:e],
                batch.targets[s:e],
                None if batch.context is None else batch.context[s:e],
            )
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


@torch.no_grad()
def _evaluate_niche_routing(
    model: SOMAOrganism,
    niche_batches: Dict[str, Batch],
    pad_id: int,
    runtime: RuntimeDevice,
    loops: int,
) -> Dict[str, List[float]]:
    """Measure live per-niche cell routing shares on held-out probes (dialogue, math, qa_logic, memory)."""
    if model.num_cells < 2:
        return {}
    was_training = model.training
    model.eval()
    routing: Dict[str, List[float]] = {}
    try:
        for name, batch in niche_batches.items():
            bsz = batch.inputs.shape[0]
            mb = min(bsz, 2)
            acc = torch.zeros(model.num_cells, device=runtime.device, dtype=torch.float32)
            for s in range(0, bsz, mb):
                e = min(bsz, s + mb)
                sub = Batch(
                    batch.inputs[s:e],
                    batch.targets[s:e],
                    None if batch.context is None else batch.context[s:e],
                )
                with autocast_context(runtime):
                    out = run_batch(model, sub, loops=loops)
                if out.alive_weights is not None:
                    acc = acc + model.alive_shares(out.alive_weights, sub.inputs, pad_id).float() * ((e - s) / float(bsz))
            routing[name] = [round(v, 3) for v in acc.tolist()]
    finally:
        model.train(was_training)
    return routing


def _grpo_step(
    model: SOMAOrganism,
    reference: SOMAOrganism,
    optimizer: Any,
    scaler: torch.amp.GradScaler,
    engine: CorticalEvolutionEngine,
    ids: torch.Tensor,
    prompt_lens: torch.Tensor,
    advantage: torch.Tensor,
    past_ids: Optional[torch.Tensor],
    pad_id: int,
    bos_id: int,
    n_loops: int,
    kl_beta: float,
    diff_weight: float,
    grpo_micro_batch: int,
    in_nursery: bool,
    runtime: RuntimeDevice,
    target_niche_id: int = -1,
    niche_weight: float = 0.0,
    niche_strength: float = 0.65,
    part_weight: float = 0.0,
    end_think_id: int = SingleDigitBPETokenizer.END_THINK_ID,
) -> Optional[float]:
    """Exact micro-batched GRPO update (identical gradient to full group while keeping K=4 VRAM <= ~4 GiB)."""
    group = ids.shape[0]
    seq_len = ids.shape[1]
    mb = max(1, min(group, grpo_micro_batch))
    if seq_len > 768:
        mb = min(mb, 2)

    targets_all = ids[:, 1:]
    pos_all = torch.arange(targets_all.shape[1], device=ids.device).unsqueeze(0)
    total_mask = float(((pos_all >= prompt_lens.unsqueeze(1) - 1) & (targets_all != pad_id)).float().sum().clamp(min=1.0).item())
    niche_active = niche_weight > 0.0 and 0 <= target_niche_id < model.num_cells
    eff_diff_w = (0.25 * diff_weight) if niche_active else diff_weight

    model.train()
    optimizer.zero_grad(set_to_none=True)
    kl_sum = 0.0
    finite_ok = True
    alive_chunks: List[torch.Tensor] = []
    mask_chunks: List[torch.Tensor] = []

    for s in range(0, group, mb):
        e = min(group, s + mb)
        mb_ids = ids[s:e]
        mb_pl = prompt_lens[s:e]
        mb_adv = advantage[s:e]
        mb_n = e - s
        niche_t, niche_m = (
            _niche_tensors(mb_ids[:, :-1], [target_niche_id] * mb_n, end_think_id)
            if niche_active
            else (None, None)
        )
        with autocast_context(runtime):
            past_mb = None if past_ids is None else past_ids.expand(mb_n, -1)
            with torch.no_grad():
                ref_mem = None if past_mb is None else reference.encode_memory(past_mb, pad_id=pad_id, bos_id=bos_id)
                ref = score_responses(reference, mb_ids, mb_pl, pad_id, n_loops, mem_state=ref_mem, compute_entropy=False)
            cur_mem = None if past_mb is None else model.encode_memory(past_mb, pad_id=pad_id, bos_id=bos_id)
            cur = score_responses(
                model, mb_ids, mb_pl, pad_id, n_loops, mem_state=cur_mem, compute_entropy=True,
                target_niche=niche_t, niche_token_mask=niche_m, niche_strength=niche_strength,
            )
            log_ratio = (ref.token_logprob - cur.token_logprob).clamp(-4.0, 4.0)
            kl_tok_sum = ((log_ratio.exp() - log_ratio - 1.0) * cur.mask).sum()
            ent_tok_sum = cur.entropy * cur.mask.sum()
            mb_loss = (
                -(mb_adv * cur.mean_logprob).sum() / float(group)
                + kl_beta * (kl_tok_sum / total_mask)
                - 0.005 * (ent_tok_sum / total_mask)
            )
            if cur.diff_loss is not None and eff_diff_w > 0.0:
                mb_loss = mb_loss + eff_diff_w * (mb_n / float(group)) * cur.diff_loss
            if niche_active and cur.niche_loss is not None:
                mb_loss = mb_loss + (mb_n / float(group)) * (
                    niche_weight * cur.niche_loss
                    + (part_weight * model.column_partition_loss() if part_weight > 0.0 else 0.0)
                )

        mb_loss_val = float(mb_loss.detach().item())
        mb_kl_sum = float(kl_tok_sum.detach().item())
        if not (math.isfinite(mb_loss_val) and math.isfinite(mb_kl_sum)):
            finite_ok = False
            break
        kl_sum += mb_kl_sum
        scaler.scale(mb_loss).backward()
        if model.num_cells > 1 and cur.alive_weights is not None:
            alive_chunks.append(cur.alive_weights.detach())
            mask_chunks.append(cur.mask.detach())

    kl_val = kl_sum / total_mask
    if not (finite_ok and kl_val <= _MAX_KL):
        optimizer.zero_grad(set_to_none=True)
        return None

    scaler.unscale_(optimizer)
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(optimizer)
    scaler.update()

    if model.num_cells > 1 and alive_chunks:
        alive_all = torch.cat(alive_chunks, dim=0)
        mask_all = torch.cat(mask_chunks, dim=0)
        engine.metabolize_rl(model, alive_all, advantage, mask_all)
        if in_nursery:
            if niche_weight > 0.0:
                model.balance_alive_bias_ema()
            else:
                model.update_alive_bias_balance(alive_all, ids[:, :-1], pad_id)
    return kl_val


def _guided_fail_step(
    model: SOMAOrganism,
    reference: SOMAOrganism,
    optimizer: Any,
    scaler: torch.amp.GradScaler,
    engine: CorticalEvolutionEngine,
    tokenizer: SingleDigitBPETokenizer,
    prompt: List[int],
    task: VerifiableTask,
    n_loops: int,
    kl_beta: float,
    diff_weight: float,
    guided_weight: float,
    in_nursery: bool,
    runtime: RuntimeDevice,
    target_niche_id: int = -1,
    niche_weight: float = 0.0,
    niche_strength: float = 0.65,
    part_weight: float = 0.0,
) -> bool:
    """Lightweight KL-safe imitation nudge on 0/G math failures so a 5M model escapes cold-start zero reward."""
    if not task.reference_trace or guided_weight <= 0.0:
        return False
    gold_ids = [*prompt, *tokenizer.encode_raw(task.reference_reply), tokenizer.END_ID, tokenizer.EOS_ID]
    if len(gold_ids) > model.cfg.max_seq_len:
        return False
    pad_id = tokenizer.PAD_ID
    ids = torch.tensor([gold_ids], dtype=torch.long, device=runtime.device)
    pl = torch.tensor([len(prompt)], dtype=torch.long, device=runtime.device)
    niche_active = niche_weight > 0.0 and 0 <= target_niche_id < model.num_cells
    eff_diff_w = (0.25 * diff_weight) if niche_active else diff_weight
    niche_t, niche_m = (
        _niche_tensors(ids[:, :-1], [target_niche_id], tokenizer.END_THINK_ID) if niche_active else (None, None)
    )

    model.train()
    with autocast_context(runtime):
        with torch.no_grad():
            ref = score_responses(reference, ids, pl, pad_id, n_loops, compute_entropy=False)
        cur = score_responses(
            model, ids, pl, pad_id, n_loops, compute_entropy=False,
            target_niche=niche_t, niche_token_mask=niche_m, niche_strength=niche_strength,
        )
        log_ratio = (ref.token_logprob - cur.token_logprob).clamp(-4.0, 4.0)
        kl = ((log_ratio.exp() - log_ratio - 1.0) * cur.mask).sum() / cur.mask.sum().clamp(min=1.0)
        loss = guided_weight * (-cur.mean_logprob.mean()) + kl_beta * kl
        if cur.diff_loss is not None and eff_diff_w > 0.0:
            loss = loss + eff_diff_w * cur.diff_loss
        if niche_active and cur.niche_loss is not None:
            loss = loss + niche_weight * cur.niche_loss
            if part_weight > 0.0:
                loss = loss + part_weight * model.column_partition_loss()

    kl_val = float(kl.detach().item())
    loss_val = float(loss.detach().item())
    if not (math.isfinite(loss_val) and math.isfinite(kl_val) and kl_val <= _MAX_KL):
        return False
    optimizer.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(optimizer)
    scaler.update()
    if model.num_cells > 1 and cur.alive_weights is not None:
        engine.metabolize(model, model.alive_shares(cur.alive_weights, ids[:, :-1], pad_id))
        if in_nursery:
            if niche_weight > 0.0:
                model.balance_alive_bias_ema()
            else:
                model.update_alive_bias_balance(cur.alive_weights, ids[:, :-1], pad_id)
    return True


def _dpo_step(
    model: SOMAOrganism,
    reference: SOMAOrganism,
    optimizer: Any,
    scaler: torch.amp.GradScaler,
    engine: CorticalEvolutionEngine,
    batch: Any,
    pad_id: int,
    n_loops: int,
    dpo_beta: float,
    diff_weight: float,
    dpo_micro_batch: int,
    in_nursery: bool,
    step: int,
    runtime: RuntimeDevice,
    niche_weight: float = 0.0,
    niche_strength: float = 0.65,
    part_weight: float = 0.0,
    end_think_id: int = SingleDigitBPETokenizer.END_THINK_ID,
) -> float:
    """Exact micro-batched Length-Normalized DPO-Positive update (zero OOM + prevents val_lm likelihood displacement)."""
    n_total = batch.chosen.shape[0]
    mb = max(1, min(n_total, dpo_micro_batch))
    max_seq = max(batch.chosen.shape[1], batch.rejected.shape[1])
    if max_seq <= 384:
        mb = min(n_total, max(mb, 4))
    niche_active = niche_weight > 0.0 and model.num_cells >= 2
    eff_diff_w = (0.25 * diff_weight) if niche_active else diff_weight

    model.train()
    optimizer.zero_grad(set_to_none=True)
    hits = 0.0
    share_accum: Optional[torch.Tensor] = None

    for s in range(0, n_total, mb):
        e = min(n_total, s + mb)
        mb_n = e - s
        c_mb = _trim_pad(batch.chosen[s:e], pad_id)
        r_mb = _trim_pad(batch.rejected[s:e], pad_id)
        pl_mb = batch.prompt_lens[s:e]
        # Conversational DPO guides C0 (dialogue) on `chosen` only — never reinforce routing on `rejected`
        niche_t, niche_m = _niche_tensors(c_mb[:, :-1], [0] * mb_n, end_think_id) if niche_active else (None, None)
        with autocast_context(runtime):
            with torch.no_grad():
                ref_c = score_responses(reference, c_mb, pl_mb, pad_id, n_loops, compute_entropy=False).mean_logprob
                ref_r = score_responses(reference, r_mb, pl_mb, pad_id, n_loops, compute_entropy=False).mean_logprob
            chosen = score_responses(
                model, c_mb, pl_mb, pad_id, n_loops, compute_entropy=False,
                target_niche=niche_t, niche_token_mask=niche_m, niche_strength=niche_strength,
            )
            rejected = score_responses(model, r_mb, pl_mb, pad_id, n_loops, compute_entropy=False)
            margin = dpo_beta * ((chosen.mean_logprob - ref_c) - (rejected.mean_logprob - ref_r))
            # DPO-Positive penalty + SFT anchor stops DPO from dragging down chosen likelihood (`val_lm` stability)
            dpo_pos = 0.50 * F.relu(ref_c - chosen.mean_logprob - 0.02).mean()
            mb_loss = -F.logsigmoid(margin).mean() + dpo_pos - 0.25 * chosen.mean_logprob.mean()
            if chosen.diff_loss is not None and eff_diff_w > 0.0:
                mb_loss = mb_loss + eff_diff_w * chosen.diff_loss
            if niche_active and chosen.niche_loss is not None:
                mb_loss = mb_loss + niche_weight * chosen.niche_loss
                if part_weight > 0.0:
                    mb_loss = mb_loss + part_weight * model.column_partition_loss()
            scaled_loss = mb_loss * (mb_n / float(n_total))

        require_finite(float(mb_loss.detach().item()), step)
        scaler.scale(scaled_loss).backward()
        hits += float((margin.detach() > 0).float().sum().item())
        if model.num_cells > 1 and chosen.alive_weights is not None:
            mb_shares = model.alive_shares(chosen.alive_weights, c_mb[:, :-1], pad_id) * (mb_n / float(n_total))
            share_accum = mb_shares if share_accum is None else (share_accum + mb_shares)
            if in_nursery and niche_weight <= 0.0:
                model.update_alive_bias_balance(
                    chosen.alive_weights, c_mb[:, :-1], pad_id, step_size=0.015 * (mb_n / float(n_total))
                )

    scaler.unscale_(optimizer)
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(optimizer)
    scaler.update()

    if model.num_cells > 1 and share_accum is not None:
        engine.metabolize(model, share_accum)
        if in_nursery and niche_weight > 0.0:
            model.balance_alive_bias_ema()
    return hits / max(n_total, 1)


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
    niche_weight: float = 0.0,
    niche_strength: float = 0.65,
    part_weight: float = 0.0,
    end_think_id: int = SingleDigitBPETokenizer.END_THINK_ID,
) -> float:
    """Exact micro-batched multi-turn chat/reasoning SFT anchor (balances dialogue, QA & math + memory carry)."""
    n_total = batch.inputs.shape[0]
    mb = max(1, min(n_total, sft_micro_batch))
    max_seq = batch.inputs.shape[1]
    if max_seq <= 384:
        mb = min(n_total, max(mb, 4))

    batch_niches: Optional[List[int]] = None
    if niche_weight > 0.0 and model.num_cells >= 2:
        if batch.context is not None:
            batch_niches = [3] * n_total  # cross-window memory carry -> C3 (memory_c3)
        elif batch.domains is not None:
            batch_niches = [domain_to_niche(d) for d in batch.domains]

    model.train()
    optimizer.zero_grad(set_to_none=True)
    lm_acc = 0.0
    share_accum: Optional[torch.Tensor] = None

    for s in range(0, n_total, mb):
        e = min(n_total, s + mb)
        mb_n = e - s
        w = mb_n / float(n_total)
        inp_mb = batch.inputs[s:e]
        cut = _trim_pad_len(inp_mb, pad_id)
        ctx_mb = None if batch.context is None else _trim_pad(batch.context[s:e], pad_id)
        dom_mb = None if batch.domains is None else batch.domains[s:e]
        sub = Batch(inp_mb[:, :cut], batch.targets[s:e, :cut], ctx_mb, dom_mb)
        if batch.token_niches is not None and niche_weight > 0.0 and model.num_cells >= 2:
            niche_t: Optional[torch.Tensor] = batch.token_niches[s:e, :cut].to(sub.inputs.device)
            niche_m: Optional[torch.Tensor] = math_think_niche_mask(sub.inputs, niche_t, end_think_id)
            active_set = set(niche_t[(niche_t >= 0) & (niche_t < model.num_cells)].tolist())
            single_active_niche = len(active_set) == 1
        else:
            sub_niches = None if batch_niches is None else batch_niches[s:e]
            niche_t, niche_m = (
                _niche_tensors(sub.inputs, sub_niches, end_think_id) if sub_niches is not None else (None, None)
            )
            single_active_niche = (
                sub_niches is not None
                and len(set(sub_niches)) == 1
                and 0 <= sub_niches[0] < model.num_cells
            )
        eff_diff_w = (0.25 * diff_weight) if single_active_niche else diff_weight
        with autocast_context(runtime):
            out = run_batch(
                model, sub, loops=n_loops,
                target_niche=niche_t, niche_token_mask=niche_m, niche_strength=niche_strength,
            )
            mb_loss = out.lm_loss
            if out.diff_loss is not None and eff_diff_w > 0.0:
                mb_loss = mb_loss + eff_diff_w * out.diff_loss
            if niche_weight > 0.0 and out.niche_loss is not None:
                mb_loss = mb_loss + niche_weight * out.niche_loss
                if part_weight > 0.0 and model.num_cells >= 2:
                    mb_loss = mb_loss + part_weight * model.column_partition_loss()
            scaled_loss = mb_loss * w

        require_finite(float(mb_loss.detach().item()), step)
        scaler.scale(scaled_loss).backward()
        train_chat.observe_batch_output(sub, out.logits)
        lm_acc += w * float(out.final_lm_loss.detach().item())
        if model.num_cells > 1 and out.alive_weights is not None:
            mb_shares = model.alive_shares(out.alive_weights, sub.inputs, pad_id) * w
            share_accum = mb_shares if share_accum is None else (share_accum + mb_shares)
            if in_nursery and niche_weight <= 0.0:
                model.update_alive_bias_balance(out.alive_weights, sub.inputs, pad_id, step_size=0.015 * w)

    scaler.unscale_(optimizer)
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(optimizer)
    scaler.update()

    if model.num_cells > 1 and share_accum is not None:
        engine.metabolize(model, share_accum)
        if in_nursery and niche_weight > 0.0:
            model.balance_alive_bias_ema()
    return lm_acc


def run_evolve_rl(
    model: SOMAOrganism,
    tokenizer: SingleDigitBPETokenizer,
    data_dir: Path,
    run_dir: Path,
    runtime: RuntimeDevice,
    steps: int = 3000,
    grpo_group: int = 6,
    lr: float = 1.2e-4,
    mother_lr_scale: float = 0.55,
    shell_lr_scale: float = 0.75,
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
    diff_weight: float = 0.10,
    niche_weight: float = 0.10,
    niche_strength: float = 0.65,
    guided_fail_weight: float = 0.05,
    target_cells: int = 4,
    tournament_candidates: int = 4,
    apoptosis_every: int = 400,
    es_every: int = 300,
    es_pop: int = 6,
    es_sigma: float = 0.04,
    loops: Optional[int] = None,
    rollout_tokens: int = 192,
    eval_every: int = 200,
    save_every: int = 200,
    use_compile: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """Unified Stage 2: grow K=1 -> K=target_cells via balanced Multi-turn SFT + Online GRPO + DPO-Positive + Evolution."""
    rng = random.Random(seed)
    data_dir = Path(data_dir)
    model.to(runtime.device)
    pad_id = tokenizer.PAD_ID
    max_len = model.cfg.max_seq_len
    n_loops = loops or model.cfg.default_loops
    group = max(2, grpo_group)

    tasks = ReasoningTaskPool(data_dir / GSM8K_TASKS)
    pairs = PreferenceLoader(data_dir / DPO_PAIRS, tokenizer, max_len)

    train_chat: Optional[ChatLoader] = None
    sft_train_path = data_dir / SFT_TRAIN
    if sft_prob > 0.0 and sft_train_path.exists():
        train_records = read_jsonl(sft_train_path)
        if train_records:
            try:
                train_chat = ChatLoader(train_records, tokenizer, max_len, task_mix=0.08, recall_mix=0.25, stitch_mix=0.28)
            except ValueError:
                train_chat = None

    has_dpo = len(pairs) > 0 and verifiable_prob < 1.0
    has_sft = train_chat is not None and sft_prob > 0.0
    eff_sft_prob = (
        min(sft_prob, max(0.0, 1.0 - verifiable_prob - (0.15 if has_dpo else 0.0)))
        if has_sft
        else 0.0
    )
    rl_budget = max(0.0, 1.0 - eff_sft_prob)
    eff_verifiable_prob = min(verifiable_prob, rl_budget) if has_dpo else rl_budget
    eff_dpo_prob = max(0.0, rl_budget - eff_verifiable_prob) if has_dpo else 0.0

    sft_val_path = data_dir / SFT_VAL
    val_chat: Optional[ChatLoader] = None
    if sft_val_path.exists():
        records = read_jsonl(sft_val_path)
        if records:
            try:
                val_chat = ChatLoader(records, tokenizer, max_len, task_mix=0.15, recall_mix=0.30, stitch_mix=0.0)
            except ValueError:
                val_chat = None

    def make_selection_batch(step: int, with_context: bool = False, domain: Optional[str] = None, batch_size: int = _SELECTION_BATCH) -> Batch:
        batch_rng = random.Random(EVAL_SEED + step)
        if domain is not None:
            if val_chat is not None:
                return val_chat.next_batch(
                    batch_size, runtime.device, batch_rng, with_context=with_context, domain=domain
                )
            return _synthetic_selection_batch(
                tokenizer, max_len, batch_size, runtime.device, batch_rng, with_context=with_context, domain=domain
            )
        if val_chat is not None and (step % 2 == 0):
            return val_chat.next_batch(batch_size, runtime.device, batch_rng, with_context=with_context)
        return _synthetic_selection_batch(
            tokenizer, max_len, batch_size, runtime.device, batch_rng, with_context=with_context
        )

    fixed_val_batches = [
        make_selection_batch(0, with_context=False),
        make_selection_batch(1, with_context=True),
    ]
    fixed_niche_batches: Dict[str, Batch] = {
        dom: make_selection_batch(10 + idx, with_context=(dom == "memory"), domain=dom, batch_size=4)
        for idx, dom, _ in NICHE_SPECS
    }

    goal = min(max(target_cells, model.num_cells), model.cfg.max_cells)
    births = _rl_mitosis_steps(goal - model.num_cells, steps)
    optim_args: Dict[str, Any] = dict(
        weight_decay=1e-4,
        muon_scale=1.0,
        use_muon=False,  # AdamW for variance-adaptive policy gradients while preserving mitosis/apoptosis hooks
        family_scales={
            "mother": mother_lr_scale,
            "shell": shell_lr_scale,
            "memory": memory_lr_scale,
            "growth": growth_lr_scale,
        },
    )
    optimizer = build_optimizer(model, lr=lr, **optim_args)
    scaler = make_scaler(runtime)
    engine = CorticalEvolutionEngine(runtime, seed)

    compiled = False
    print(
        f"\n[SOMA v7 | Unified Stage 2 RL+Evolution] {runtime.description} | "
        f"cells {model.num_cells} -> {goal} (births@{births}) | "
        f"params {model.count_parameters():,} -> {model.projected_parameters_at(goal):,}\n"
        f"  {steps:,} steps | mix: SFT={eff_sft_prob:.0%} ({len(train_chat) if train_chat else 0:,} chats, "
        f"bs={sft_batch_size}/mb={sft_micro_batch}, carry={sft_carry_prob:.0%}) | "
        f"GRPO={eff_verifiable_prob:.0%} (group={group}/mb={grpo_micro_batch}, tok<={rollout_tokens}, "
        f"recall={recall_prob:.0%}, gsm8k={len(tasks):,}) | "
        f"DPO={eff_dpo_prob:.0%} ({len(pairs):,} pairs, bs={dpo_batch_size}/mb={dpo_micro_batch}, beta={dpo_beta})\n"
        f"  lr={lr:.1e} (mother={mother_lr_scale:.2f}x, growth={growth_lr_scale:.1f}x) | "
        f"niche={niche_weight:.2f}@{niche_strength:.0%} | guided_fail={guided_fail_weight} | loops={n_loops}",
        flush=True,
    )
    bar = LiveProgressBar("EVOLVE-RL", total=steps)
    recorder = RunRecorder("evolve_rl", run_dir, model, tokenizer, bar)

    sft_updates = grpo_updates = guided_updates = grpo_passed = grpo_rolled = 0
    recall_passed = recall_rolled = 0
    dpo_updates = apoptosis_count = genome_commits = 0
    recall_pass_ema = 0.50
    dpo_acc_ema = 0.75
    kls: List[float] = []
    dpo_accs: List[float] = []
    sft_lms: List[float] = []
    recent_pass: List[float] = []
    recent_rec: List[float] = []
    scores: Dict[str, float] = {}
    last_mitosis_step = 0

    with deterministic_cortex(model):
        # Permanent frozen K=1 stem cell anchor: cloned BEFORE optional torch.compile so deepcopy stays clean
        reference = copy.deepcopy(model).eval().requires_grad_(False)
        if use_compile and runtime.device.type == "cuda":
            compile_cortex_blocks(model, dynamic=True)
            compiled = True
            recorder.say("[compile] compiled core_layers + motor + memory kernels (dynamic=True, cache_size_limit=64)")

        for step in range(1, steps + 1):
            step_lr = lr * wsd_multiplier(step, steps, warmup=min(100, max(2, steps // 15)))
            optimizer.set_lr(step_lr)
            in_nursery = step <= 0.50 * steps
            in_apoptosis_window = apoptosis_every > 0 and 0.50 * steps < step <= 0.85 * steps
            live_niche_w = _niche_weight_at(step, steps, niche_weight)
            # Smooth 120-step post-mitosis ramp prevents abrupt column gate shocks while the newborn cell settles
            part_ramp = min(1.0, max(0.0, (step - last_mitosis_step) / 120.0)) if model.num_cells >= 2 else 0.0
            live_part_w = 0.30 * live_niche_w * part_ramp

            # Three-pillar routing: anchored SFT prevents chat collapse, while RL budget shifts between GRPO & DPO
            u = rng.random()
            if u < eff_sft_prob and train_chat is not None:
                sft_batch = train_chat.next_batch(
                    sft_batch_size, runtime.device, rng, with_context=rng.random() < sft_carry_prob
                )
                sft_lm = _sft_step(
                    model, optimizer, scaler, engine, train_chat, sft_batch, pad_id, n_loops,
                    diff_weight, sft_micro_batch, in_nursery, step, runtime,
                    niche_weight=live_niche_w, niche_strength=niche_strength, part_weight=live_part_w,
                    end_think_id=tokenizer.END_THINK_ID,
                )
                sft_updates += 1
                sft_lms.append(sft_lm)
            else:
                if has_dpo and rl_budget > 1e-6:
                    dpo_shift = max(-0.08, min(0.08, 0.30 * (dpo_acc_ema - 0.78)))
                    live_verifiable = max(0.35 * rl_budget, min(0.85 * rl_budget, eff_verifiable_prob + dpo_shift))
                else:
                    live_verifiable = rl_budget
                use_grpo = (u - eff_sft_prob) < live_verifiable
                if use_grpo:
                    if recall_prob > 0.0:
                        zpd_rec = 3.0 * recall_pass_ema * (1.0 - recall_pass_ema) + 0.85 * (1.0 - recall_pass_ema) + 0.15
                        live_recall_prob = max(0.08, min(0.40, recall_prob * zpd_rec))
                    else:
                        live_recall_prob = 0.0
                    is_recall = rng.random() < live_recall_prob
                    task_domain = ""
                    task: Optional[VerifiableTask] = None
                    if is_recall:
                        grpo_niche = domain_to_niche("recall")
                        rollout = _rollout_recall(model, tokenizer, runtime, rng, group, n_loops, rollout_tokens)
                    else:
                        task = tasks.sample(rng)
                        task_domain = tasks.last_domain
                        grpo_niche = domain_to_niche(task.category)
                        rollout = _rollout_reasoning(model, tokenizer, runtime, task, group, n_loops, rollout_tokens)

                    if rollout is not None:
                        prompt, sequences, rewards, correct, past_ids = rollout
                        step_rate = correct / group
                        grpo_passed += correct
                        grpo_rolled += group
                        recent_pass.append(step_rate)
                        if is_recall:
                            recall_passed += correct
                            recall_rolled += group
                            recent_rec.append(step_rate)
                            recall_pass_ema = 0.90 * recall_pass_ema + 0.10 * step_rate
                        elif task_domain:
                            tasks.observe(task_domain, step_rate)

                        reward_t = torch.tensor(rewards, device=runtime.device, dtype=torch.float32)
                        reward_std = float(reward_t.std(unbiased=False).item())
                        if reward_std > 1e-4:
                            # Floor std at 0.15 so all-correct groups gently refine clarity without amplifying noise
                            advantage = ((reward_t - reward_t.mean()) / max(reward_std, 0.15)).clamp(-2.5, 2.5)
                            ids = pad_rows(sequences, pad_id, runtime.device)
                            prompt_lens = torch.full((group,), len(prompt), device=runtime.device, dtype=torch.long)
                            kl_val = _grpo_step(
                                model, reference, optimizer, scaler, engine, ids, prompt_lens, advantage, past_ids,
                                pad_id, tokenizer.BOS_ID, n_loops, kl_beta, diff_weight, grpo_micro_batch, in_nursery,
                                runtime,
                                target_niche_id=grpo_niche, niche_weight=live_niche_w, niche_strength=niche_strength,
                                part_weight=live_part_w, end_think_id=tokenizer.END_THINK_ID,
                            )
                            if kl_val is not None:
                                grpo_updates += 1
                                kls.append(kl_val)
                        elif not is_recall and correct == 0 and task is not None and guided_fail_weight > 0.0:
                            if _guided_fail_step(
                                model, reference, optimizer, scaler, engine, tokenizer, prompt, task, n_loops,
                                kl_beta, diff_weight, guided_fail_weight, in_nursery, runtime,
                                target_niche_id=grpo_niche, niche_weight=live_niche_w, niche_strength=niche_strength,
                                part_weight=live_part_w,
                            ):
                                guided_updates += 1
                else:
                    batch = pairs.next_batch(dpo_batch_size, runtime.device, rng)
                    batch_dpo_acc = _dpo_step(
                        model, reference, optimizer, scaler, engine, batch, pad_id, n_loops, dpo_beta,
                        diff_weight, dpo_micro_batch, in_nursery, step, runtime,
                        niche_weight=live_niche_w, niche_strength=niche_strength, part_weight=live_part_w,
                        end_think_id=tokenizer.END_THINK_ID,
                    )
                    dpo_updates += 1
                    dpo_accs.append(batch_dpo_acc)
                    dpo_acc_ema = 0.90 * dpo_acc_ema + 0.10 * batch_dpo_acc

            # Morphogenesis: Niche-Seeded GradMax Tournament Mitosis (K=1 -> target_cells)
            while births and step >= births[0]:
                births.pop(0)
                clear_decode_graphs(model)
                if runtime.device.type == "cuda":
                    torch.cuda.empty_cache()
                next_cell = model.num_cells
                if niche_weight > 0.0 and next_cell < len(NICHE_SPECS):
                    _, niche_domain, niche_label = NICHE_SPECS[next_cell]
                    sel_batch = make_selection_batch(
                        step, with_context=(niche_domain == "memory"), domain=niche_domain
                    )
                    mitosis_parent: Optional[int] = 0
                else:
                    niche_domain, niche_label, mitosis_parent = "general", None, None
                    sel_batch = make_selection_batch(step)
                report, remap = engine.tournament_mitosis(
                    model, sel_batch, tournament_candidates, parent=mitosis_parent, label=niche_label
                )
                last_mitosis_step = step
                rebuild_after_mitosis(optimizer, model, remap, lr=step_lr, **optim_args)
                if runtime.device.type == "cuda":
                    torch.cuda.empty_cache()
                recorder.save_last(step, num_cells=model.num_cells)
                recorder.say(
                    f">>> [MITOSIS {model.num_cells}/{goal} | niche={niche_domain}] {report.details} | "
                    f"fitness {report.fitness_before:.4f} -> {report.fitness_after:.4f}"
                )

            # Darwinian Apoptosis: replace daughters starved in usage OR RL-ATP
            if model.num_cells > 2 and in_apoptosis_window and step % apoptosis_every == 0:
                report = engine.apoptosis(model)
                if report is not None:
                    apoptosis_count += 1
                    forget_cell(optimizer, model, report.cell)
                    recorder.say(f">>> [APOPTOSIS] {report.details}")

            # Evolutionary strategy on regulatory genome
            if es_every > 0 and step % es_every == 0 and model.num_cells > 1:
                report = engine.evolve_genome(model, make_selection_batch(step), es_pop, es_sigma)
                genome_commits += int(report.committed)
                recorder.say(
                    f">>> [GENOME] {report.details} | fitness {report.fitness_before:.4f} -> {report.fitness_after:.4f}"
                )

            if step == 1 or step == steps or step % max(1, eval_every) == 0:
                scores = _evaluate_selection(model, fixed_val_batches, runtime, n_loops)
                niche_routing = _evaluate_niche_routing(model, fixed_niche_batches, pad_id, runtime, n_loops)
                shares = [round(v, 3) for v in model.cell_alive_ema.tolist()]
                atp = [round(v, 2) for v in model.cell_atp.tolist()]
                pass_cum = grpo_passed / max(grpo_rolled, 1)
                pass_roll = mean(recent_pass[-50:]) if recent_pass else 0.0
                rec_roll = mean(recent_rec[-30:]) if recent_rec else (recall_passed / max(recall_rolled, 1))
                dpo_acc = mean(dpo_accs[-50:])
                domain_pass = {d: round(v, 2) for d, v in tasks.curriculum.pass_ema.items() if d in tasks.curriculum._observed}
                recorder.log(
                    {
                        "step": step,
                        "num_cells": model.num_cells,
                        "sft_updates": sft_updates,
                        "sft_lm": mean(sft_lms[-50:]) if sft_lms else 0.0,
                        "sft_domain_weights": train_chat.domain_weights if train_chat is not None else {},
                        "grpo_updates": grpo_updates,
                        "guided_updates": guided_updates,
                        "grpo_pass_rate": pass_cum,
                        "grpo_pass_rolling": pass_roll,
                        "recall_pass_rate": recall_passed / max(recall_rolled, 1),
                        "recall_pass_rolling": rec_roll,
                        "grpo_mean_kl": mean(kls[-50:]),
                        "dpo_updates": dpo_updates,
                        "dpo_pref_acc": dpo_acc,
                        **scores,
                        "alive_shares": shares,
                        "atp": atp,
                        "niche_weight": live_niche_w,
                        "niche_routing": niche_routing,
                        "apoptosis_count": apoptosis_count,
                        "genome_commits": genome_commits,
                        "domain_pass_ema": domain_pass,
                        "domain_weights": tasks.domain_weights,
                        "compiled": compiled,
                    }
                )
                sft_str = f"sft={sft_updates}({mean(sft_lms[-50:]):.2f}) | " if sft_updates else ""
                niche_diag = ""
                if niche_routing:
                    diag = " ".join(
                        f"C{idx}:{niche_routing[dom][idx]:.0%}"
                        for idx, dom, _ in NICHE_SPECS
                        if idx < model.num_cells and dom in niche_routing
                    )
                    if diag:
                        niche_diag = f" | niche=[{diag}]"
                recorder.say(
                    f"step {step:5d}/{steps} | K={model.num_cells} | {sft_str}grpo={grpo_updates}(+{guided_updates}g) "
                    f"pass={pass_roll:.1%}[cum {pass_cum:.1%}] (rec={rec_roll:.1%}) kl={mean(kls[-50:]):.3f} | "
                    f"dpo={dpo_updates} acc={dpo_acc:.1%} | val={scores['val_lm']:.4f} "
                    f"I(X;C)={scores['mi_xc']:.3f} | atp={atp}{niche_diag}"
                )
                if model.num_cells == goal:
                    # Composite Stage-2 selection score (lower is better): rewards fluency + RL pass + DPO + niche MI
                    composite = (
                        scores["val_lm"]
                        - 0.35 * pass_roll
                        - 0.20 * dpo_acc
                        - 0.15 * min(scores["mi_xc"], 0.50)
                    )
                    recorder.save_if_best(step, composite, num_cells=goal, **scores)

            if step == steps or (save_every > 0 and step % save_every == 0):
                recorder.save_last(step, num_cells=model.num_cells)

            bar.update(
                step,
                info=(
                    f"K={model.num_cells} upd={sft_updates}s+{grpo_updates}r+{guided_updates}g+{dpo_updates}d "
                    f"pass={mean(recent_pass[-50:]):.1%} kl={mean(kls[-20:]):.3f}"
                ),
            )
        bar.close(keep_final=True)

    summary: Dict[str, Any] = {
        "steps": steps,
        "num_cells": model.num_cells,
        "sft_updates": sft_updates,
        "sft_lm": mean(sft_lms[-50:]) if sft_lms else 0.0,
        "grpo_updates": grpo_updates,
        "guided_updates": guided_updates,
        "grpo_pass_rate": grpo_passed / max(grpo_rolled, 1),
        "grpo_pass_rolling": mean(recent_pass[-50:]) if recent_pass else 0.0,
        "recall_pass_rate": recall_passed / max(recall_rolled, 1),
        "grpo_mean_kl": mean(kls),
        "dpo_updates": dpo_updates,
        "dpo_pref_acc": mean(dpo_accs[-50:]),
        "apoptosis_count": apoptosis_count,
        "genome_commits": genome_commits,
        "compiled": compiled,
        **scores,
    }
    if recorder.best == math.inf:
        save_checkpoint(model, run_dir, tokenizer, meta={"stage": "evolve_rl", **summary})
    return summary
