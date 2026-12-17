"""SOMA v6 Unified Stage 2: RL + Natural Selection Evolution (K=1 -> K=4).

Replaces separate SFT-evolve + RL-align with a single living evolutionary RL stage:
  - Starts from the Stage 1 K=1 stem cell (pretrained + optional cold-start imprinting).
  - Keeps the frozen K=1 stem cell as the permanent, fast KL reference anchor across K=1 -> K=4 mitosis.
  - Combines Online GRPO (verifiable math, logic, grounded context, and cross-window memory recall)
    with interleaved Offline Preference RL (DPO) for conversational fluency and nuance.
  - Drives biological morphogenesis via GradMax Tournament Mitosis, Counterfactual RL-ATP Metabolism,
    and Darwinian Apoptosis (starved daughters die and rebirth from the highest-ATP donor).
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
from ..core.generation import generate_batch, score_responses
from ..corpus.loaders import Batch, ChatLoader, PreferenceLoader, ReasoningTaskPool, pad_rows, read_jsonl
from ..corpus.prepare import DPO_PAIRS, GSM8K_TASKS, SFT_VAL
from ..corpus.sources import synthetic_conversation
from ..corpus.tasks import VerifiableTask, generate_recall_dialogue, verify_reasoning_answer
from ..corpus.tokenizer import IGNORE_INDEX, SingleDigitBPETokenizer
from ..utils import LiveProgressBar, RuntimeDevice, autocast_context
from .align import deterministic_cortex
from .common import EVAL_SEED, RunRecorder, make_scaler, mean, require_finite, run_batch, wsd_multiplier
from .evolve import _mitosis_steps
from .evolution import CorticalEvolutionEngine
from .optim import build_optimizer, forget_cell, rebuild_after_mitosis

_MAX_KL = 1.5
_SELECTION_BATCH = 10


def _synthetic_selection_batch(
    tokenizer: SingleDigitBPETokenizer,
    max_seq_len: int,
    batch_size: int,
    device: torch.device,
    rng: random.Random,
    with_context: bool = False,
) -> Batch:
    """Programmatic selection/eval batch requiring zero external SFT files."""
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
) -> Optional[Tuple[List[int], List[List[int]], List[float], int, Optional[torch.Tensor]]]:
    prompt = tokenizer.encode_prompt(task.messages, task.context)
    if len(prompt) + rollout_tokens > model.cfg.max_seq_len:
        return None
    temps = [0.55 + 0.12 * (i % 3) for i in range(group)]
    with autocast_context(runtime):
        gens = generate_batch(
            model, prompt, temperatures=temps, max_new_tokens=rollout_tokens, loops=loops,
            top_p=0.92, max_think_tokens=rollout_tokens,
        )
    sequences, rewards, passed = [], [], 0
    for gen in gens:
        correct, score = verify_reasoning_answer(tokenizer.decode(gen.gen_ids, skip_special=False), task)
        passed += int(correct)
        rewards.append(score + (0.05 * max(0.0, 1.0 - gen.fp_residual / 0.10) if correct else 0.0))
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
    if len(past_list) > model.cfg.max_seq_len or len(prompt) + rollout_tokens > model.cfg.max_seq_len:
        return None
    past_ids = torch.tensor([past_list], dtype=torch.long, device=runtime.device)
    temps = [0.55 + 0.12 * (i % 3) for i in range(group)]
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad(), autocast_context(runtime):
            mem_gen = model.encode_memory(past_ids, pad_id=tokenizer.PAD_ID, bos_id=tokenizer.BOS_ID)
            gens = generate_batch(
                model, prompt, temperatures=temps, max_new_tokens=rollout_tokens, loops=loops,
                mem_state=mem_gen, top_p=0.92, max_think_tokens=rollout_tokens,
            )
    finally:
        model.train(was_training)

    pattern = re.compile(rf"\b{re.escape(dlg.answer.lower())}\b")
    sequences, rewards, passed = [], [], 0
    for gen in gens:
        reply = tokenizer.strip_think_tags(tokenizer.decode(gen.gen_ids, skip_special=False)).lower()
        correct = pattern.search(reply) is not None
        passed += int(correct)
        rewards.append(float(correct) + (0.05 * max(0.0, 1.0 - gen.fp_residual / 0.10) if correct else 0.0))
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
        with autocast_context(runtime):
            out = run_batch(model, batch, loops=loops)
        lm_vals.append(float(out.final_lm_loss))
        fp_vals.append(out.fp_residual)
        mi_vals.append(out.mi_xc)
    model.train(was_training)
    return {"val_lm": mean(lm_vals), "fp_residual": mean(fp_vals), "mi_xc": mean(mi_vals)}


def run_evolve_rl(
    model: SOMAOrganism,
    tokenizer: SingleDigitBPETokenizer,
    data_dir: Path,
    run_dir: Path,
    runtime: RuntimeDevice,
    steps: int = 2000,
    grpo_group: int = 4,
    lr: float = 5.0e-5,
    mother_lr_scale: float = 0.65,
    shell_lr_scale: float = 0.75,
    memory_lr_scale: float = 0.85,
    kl_beta: float = 0.08,
    dpo_beta: float = 0.12,
    dpo_batch_size: int = 8,
    verifiable_prob: float = 0.75,
    recall_prob: float = 0.20,
    diff_weight: float = 0.08,
    target_cells: int = 4,
    tournament_candidates: int = 4,
    apoptosis_every: int = 400,
    es_every: int = 0,
    es_pop: int = 6,
    es_sigma: float = 0.04,
    loops: Optional[int] = None,
    rollout_tokens: int = 96,
    eval_every: int = 200,
    save_every: int = 400,
    seed: int = 42,
) -> Dict[str, Any]:
    """Unified Stage 2: grow K=1 -> K=target_cells via Online GRPO + Interleaved DPO + RL-ATP Natural Selection."""
    rng = random.Random(seed)
    data_dir = Path(data_dir)
    model.to(runtime.device)
    pad_id = tokenizer.PAD_ID
    max_len = model.cfg.max_seq_len
    n_loops = loops or model.cfg.default_loops
    group = max(2, grpo_group)

    tasks = ReasoningTaskPool(data_dir / GSM8K_TASKS)
    pairs = PreferenceLoader(data_dir / DPO_PAIRS, tokenizer, max_len)
    has_dpo = len(pairs) > 0 and verifiable_prob < 1.0
    eff_verifiable_prob = verifiable_prob if has_dpo else 1.0

    sft_val_path = data_dir / SFT_VAL
    val_chat: Optional[ChatLoader] = None
    if sft_val_path.exists():
        records = read_jsonl(sft_val_path)
        if records:
            try:
                val_chat = ChatLoader(records, tokenizer, max_len, task_mix=0.25, recall_mix=0.35)
            except ValueError:
                val_chat = None

    def make_selection_batch(step: int, with_context: bool = False) -> Batch:
        batch_rng = random.Random(EVAL_SEED + step)
        if val_chat is not None and (step % 2 == 0):
            return val_chat.next_batch(_SELECTION_BATCH, runtime.device, batch_rng, with_context=with_context)
        return _synthetic_selection_batch(
            tokenizer, max_len, _SELECTION_BATCH, runtime.device, batch_rng, with_context=with_context
        )

    fixed_val_batches = [
        make_selection_batch(0, with_context=False),
        make_selection_batch(1, with_context=True),
    ]

    goal = min(max(target_cells, model.num_cells), model.cfg.max_cells)
    births = _mitosis_steps(goal - model.num_cells, steps)
    optim_args: Dict[str, Any] = dict(
        weight_decay=1e-4,
        muon_scale=1.0,
        use_muon=False,  # AdamW for stable variance-adaptive policy gradients while preserving mitosis/apoptosis hooks
        family_scales={"mother": mother_lr_scale, "shell": shell_lr_scale, "memory": memory_lr_scale},
    )
    optimizer = build_optimizer(model, lr=lr, **optim_args)
    scaler = make_scaler(runtime)
    engine = CorticalEvolutionEngine(runtime, seed)

    print(
        f"\n[SOMA v6 | Unified Stage 2 RL+Evolution] {runtime.description} | "
        f"cells {model.num_cells} -> {goal} | "
        f"params {model.count_parameters():,} -> {model.projected_parameters_at(goal):,}\n"
        f"  {steps:,} steps | GRPO group={group} (verifiable={eff_verifiable_prob:.0%}, recall={recall_prob:.0%}, "
        f"gsm8k={len(tasks):,}) | DPO pairs={len(pairs):,} | loops={n_loops}",
        flush=True,
    )
    bar = LiveProgressBar("EVOLVE-RL", total=steps)
    recorder = RunRecorder("evolve_rl", run_dir, model, tokenizer, bar)

    grpo_updates = grpo_passed = grpo_rolled = 0
    recall_passed = recall_rolled = 0
    dpo_updates = apoptosis_count = genome_commits = 0
    recall_pass_ema = 0.50
    dpo_acc_ema = 0.75
    kls: List[float] = []
    dpo_accs: List[float] = []
    scores: Dict[str, float] = {}

    with deterministic_cortex(model):
        # Permanent frozen K=1 stem cell anchor: fast 1x compute and exact newborn-invariant across K=1->K=4
        reference = copy.deepcopy(model).eval().requires_grad_(False)

        for step in range(1, steps + 1):
            step_lr = lr * wsd_multiplier(step, steps, warmup=min(100, max(2, steps // 15)))
            optimizer.set_lr(step_lr)
            in_nursery = step <= 0.45 * steps
            in_apoptosis_window = apoptosis_every > 0 and 0.45 * steps < step <= 0.80 * steps

            # Homeostatic GRPO vs DPO balance: gently shift toward DPO if preference acc slips, else toward GRPO
            if has_dpo:
                dpo_shift = max(-0.12, min(0.12, 0.40 * (dpo_acc_ema - 0.78)))
                live_verifiable_prob = max(0.50, min(0.92, eff_verifiable_prob + dpo_shift))
            else:
                live_verifiable_prob = 1.0

            if rng.random() < live_verifiable_prob:
                if recall_prob > 0.0:
                    zpd_rec = 3.0 * recall_pass_ema * (1.0 - recall_pass_ema) + 0.85 * (1.0 - recall_pass_ema) + 0.15
                    live_recall_prob = max(0.08, min(0.40, recall_prob * zpd_rec))
                else:
                    live_recall_prob = 0.0
                is_recall = rng.random() < live_recall_prob
                task_domain = ""
                if is_recall:
                    rollout = _rollout_recall(model, tokenizer, runtime, rng, group, n_loops, rollout_tokens)
                else:
                    task = tasks.sample(rng)
                    task_domain = tasks.last_domain
                    rollout = _rollout_reasoning(model, tokenizer, runtime, task, group, n_loops, rollout_tokens)

                if rollout is not None:
                    prompt, sequences, rewards, correct, past_ids = rollout
                    grpo_passed += correct
                    grpo_rolled += group
                    if is_recall:
                        recall_passed += correct
                        recall_rolled += group
                        recall_pass_ema = 0.90 * recall_pass_ema + 0.10 * (correct / group)
                    elif task_domain:
                        tasks.observe(task_domain, correct / group)

                    if 0 < correct < group:
                        reward_t = torch.tensor(rewards, device=runtime.device, dtype=torch.float32)
                        advantage = ((reward_t - reward_t.mean()) / (reward_t.std(unbiased=False) + 1e-4)).clamp(-2.5, 2.5)
                        ids = pad_rows(sequences, pad_id, runtime.device)
                        prompt_lens = torch.full((group,), len(prompt), device=runtime.device, dtype=torch.long)
                        model.train()
                        with autocast_context(runtime):
                            past_batch = None if past_ids is None else past_ids.expand(group, -1)
                            with torch.no_grad():
                                ref_mem = (
                                    None if past_batch is None
                                    else reference.encode_memory(past_batch, pad_id=pad_id, bos_id=tokenizer.BOS_ID)
                                )
                                ref = score_responses(reference, ids, prompt_lens, pad_id, n_loops, mem_state=ref_mem)
                            cur_mem = (
                                None if past_batch is None
                                else model.encode_memory(past_batch, pad_id=pad_id, bos_id=tokenizer.BOS_ID)
                            )
                            cur = score_responses(model, ids, prompt_lens, pad_id, n_loops, mem_state=cur_mem)
                            log_ratio = (ref.token_logprob - cur.token_logprob).clamp(-4.0, 4.0)
                            kl = ((log_ratio.exp() - log_ratio - 1.0) * cur.mask).sum() / cur.mask.sum().clamp(min=1.0)
                            loss = -(advantage * cur.mean_logprob).mean() + kl_beta * kl - 0.005 * cur.entropy
                            if cur.diff_loss is not None and diff_weight > 0.0:
                                loss = loss + diff_weight * cur.diff_loss

                        kl_val = float(kl.item())
                        loss_val = float(loss.item())
                        if kl_val <= _MAX_KL and math.isfinite(loss_val):
                            optimizer.zero_grad(set_to_none=True)
                            scaler.scale(loss).backward()
                            scaler.unscale_(optimizer)
                            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                            scaler.step(optimizer)
                            scaler.update()
                            grpo_updates += 1
                            kls.append(kl_val)

                            if model.num_cells > 1:
                                if in_nursery and cur.alive_weights is not None:
                                    model.update_alive_bias_balance(cur.alive_weights, ids[:, :-1], pad_id)
                                engine.metabolize_rl(model, cur.alive_weights, advantage, cur.mask)
            else:
                batch = pairs.next_batch(dpo_batch_size, runtime.device, rng)
                model.train()
                with autocast_context(runtime):
                    with torch.no_grad():
                        ref_c = score_responses(reference, batch.chosen, batch.prompt_lens, pad_id, n_loops).sum_logprob
                        ref_r = score_responses(reference, batch.rejected, batch.prompt_lens, pad_id, n_loops).sum_logprob
                    chosen = score_responses(model, batch.chosen, batch.prompt_lens, pad_id, n_loops)
                    rejected = score_responses(model, batch.rejected, batch.prompt_lens, pad_id, n_loops)
                    margin = dpo_beta * ((chosen.sum_logprob - ref_c) - (rejected.sum_logprob - ref_r))
                    loss = -F.logsigmoid(margin).mean() - 0.10 * chosen.mean_logprob.mean()
                    if chosen.diff_loss is not None and diff_weight > 0.0:
                        loss = loss + diff_weight * chosen.diff_loss
                loss_val = float(loss.item())
                require_finite(loss_val, step)
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                scaler.step(optimizer)
                scaler.update()
                dpo_updates += 1
                batch_dpo_acc = float((margin > 0).float().mean().item())
                dpo_accs.append(batch_dpo_acc)
                dpo_acc_ema = 0.90 * dpo_acc_ema + 0.10 * batch_dpo_acc

                if model.num_cells > 1 and chosen.alive_weights is not None:
                    if in_nursery:
                        model.update_alive_bias_balance(chosen.alive_weights, batch.chosen[:, :-1], pad_id)
                    engine.metabolize(model, model.alive_shares(chosen.alive_weights, batch.chosen[:, :-1], pad_id))

            # Morphogenesis: GradMax Tournament Mitosis (K=1 -> target_cells)
            while births and step >= births[0]:
                births.pop(0)
                report, remap = engine.tournament_mitosis(model, make_selection_batch(step), tournament_candidates)
                rebuild_after_mitosis(optimizer, model, remap, lr=step_lr, **optim_args)
                recorder.save_last(step, num_cells=model.num_cells)
                recorder.say(
                    f">>> [MITOSIS {model.num_cells}/{goal}] {report.details} | "
                    f"fitness {report.fitness_before:.4f} -> {report.fitness_after:.4f}"
                )

            # Darwinian Apoptosis: replace daughters starved in usage OR RL-ATP
            if model.num_cells > 2 and in_apoptosis_window and step % apoptosis_every == 0:
                report = engine.apoptosis(model)
                if report is not None:
                    apoptosis_count += 1
                    forget_cell(optimizer, model, report.cell)
                    recorder.say(f">>> [APOPTOSIS] {report.details}")

            # Optional evolutionary strategy on regulatory genome
            if es_every > 0 and step % es_every == 0 and model.num_cells > 1:
                report = engine.evolve_genome(model, make_selection_batch(step), es_pop, es_sigma)
                genome_commits += int(report.committed)
                recorder.say(
                    f">>> [GENOME] {report.details} | fitness {report.fitness_before:.4f} -> {report.fitness_after:.4f}"
                )

            if step == 1 or step == steps or step % max(1, eval_every) == 0:
                scores = _evaluate_selection(model, fixed_val_batches, runtime, n_loops)
                shares = [round(v, 3) for v in model.cell_alive_ema.tolist()]
                atp = [round(v, 2) for v in model.cell_atp.tolist()]
                pass_rate = grpo_passed / max(grpo_rolled, 1)
                rec_rate = recall_passed / max(recall_rolled, 1)
                dpo_acc = mean(dpo_accs[-50:])
                recorder.log(
                    {
                        "step": step,
                        "num_cells": model.num_cells,
                        "grpo_updates": grpo_updates,
                        "grpo_pass_rate": pass_rate,
                        "recall_pass_rate": rec_rate,
                        "grpo_mean_kl": mean(kls[-50:]),
                        "dpo_updates": dpo_updates,
                        "dpo_pref_acc": dpo_acc,
                        **scores,
                        "alive_shares": shares,
                        "atp": atp,
                        "apoptosis_count": apoptosis_count,
                        "genome_commits": genome_commits,
                        "domain_weights": tasks.domain_weights,
                    }
                )
                recorder.say(
                    f"step {step:5d}/{steps} | K={model.num_cells} | grpo={grpo_updates} pass={pass_rate:.1%} "
                    f"(rec={rec_rate:.1%}) kl={mean(kls[-50:]):.3f} | dpo={dpo_updates} acc={dpo_acc:.1%} | "
                    f"val={scores['val_lm']:.4f} I(X;C)={scores['mi_xc']:.3f} | atp={atp}"
                )
                if model.num_cells == goal:
                    recorder.save_if_best(step, scores["val_lm"], num_cells=goal, **scores)

            if step == steps or (save_every > 0 and step % save_every == 0):
                recorder.save_last(step, num_cells=model.num_cells)

            bar.update(
                step,
                info=(
                    f"K={model.num_cells} upd={grpo_updates}+{dpo_updates} "
                    f"pass={grpo_passed / max(grpo_rolled, 1):.1%} kl={mean(kls[-20:]):.3f}"
                ),
            )
        bar.close(keep_final=True)

    summary: Dict[str, Any] = {
        "steps": steps,
        "num_cells": model.num_cells,
        "grpo_updates": grpo_updates,
        "grpo_pass_rate": grpo_passed / max(grpo_rolled, 1),
        "recall_pass_rate": recall_passed / max(recall_rolled, 1),
        "grpo_mean_kl": mean(kls),
        "dpo_updates": dpo_updates,
        "dpo_pref_acc": mean(dpo_accs[-50:]),
        "apoptosis_count": apoptosis_count,
        "genome_commits": genome_commits,
        **scores,
    }
    if recorder.best == math.inf:
        save_checkpoint(model, run_dir, tokenizer, meta={"stage": "evolve_rl", **summary})
    return summary
