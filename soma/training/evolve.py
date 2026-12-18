"""Stage 2: the stem cell divides into a small cortex while learning to chat, reason and remember."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn as nn

from ..core import SOMAOrganism
from ..corpus.loaders import ChatLoader, read_jsonl
from ..corpus.prepare import SFT_TRAIN, SFT_VAL
from ..corpus.tokenizer import SingleDigitBPETokenizer
from ..utils import LiveProgressBar, RuntimeDevice, autocast_context
from .common import (
    EVAL_SEED, RunRecorder, make_scaler, mean, require_finite, resolve_steps, run_batch, sample_train_loops,
    wsd_multiplier,
)
from .evolution import CorticalEvolutionEngine
from .optim import build_optimizer, forget_cell, rebuild_after_mitosis
from .replay import CorticalReplayPool

_EVAL_BATCHES = 6
_SELECTION_BATCH = 12


def _mitosis_steps(births: int, total_steps: int) -> List[int]:
    """Spread births over the first 35% of training, so every cell has time to mature."""
    stride = max(births, int(0.35 * total_steps)) / max(births, 1)
    return [max(1, round((i + 0.5) * stride)) for i in range(births)]


@torch.no_grad()
def evaluate_chat(
    model: SOMAOrganism, loader: ChatLoader, runtime: RuntimeDevice, batch_size: int
) -> Dict[str, float]:
    """Held-out loss on ordinary windows and on windows whose past is only available through memory."""
    was_training = model.training
    model.eval()
    scores: Dict[str, float] = {}
    for prefix, with_context in (("val_lm", False), ("val_lm_memory", True)):
        rng = random.Random(EVAL_SEED)
        outs = []
        for _ in range(_EVAL_BATCHES):
            batch = loader.next_batch(batch_size, runtime.device, rng, with_context)
            with autocast_context(runtime):
                outs.append(run_batch(model, batch))
        scores[prefix] = mean(float(o.final_lm_loss) for o in outs)
        if not with_context:
            scores["val_mid_lm"] = mean(float(o.mid_lm_loss) for o in outs if o.mid_lm_loss is not None)
            scores["fp_residual"] = mean(o.fp_residual for o in outs)
            scores["mi_xc"] = mean(o.mi_xc for o in outs)
    model.train(was_training)
    return scores


def run_evolution(
    model: SOMAOrganism,
    tokenizer: SingleDigitBPETokenizer,
    data_dir: Path,
    run_dir: Path,
    runtime: RuntimeDevice,
    steps: int = 0,
    epochs: float = 0.0,
    batch_size: int = 16,
    grad_accum: int = 2,
    lr: float = 6.0e-4,
    mother_lr_scale: float = 0.65,
    shell_lr_scale: float = 0.75,
    memory_lr_scale: float = 0.85,
    carry_prob: float = 0.30,
    task_mix: float = 0.15,
    recall_mix: float = 0.30,
    target_cells: int = 4,
    tournament_candidates: int = 4,
    es_every: int = 400,
    es_pop: int = 6,
    es_sigma: float = 0.04,
    apoptosis_every: int = 1000,
    replay_every: int = 6,
    eval_every: int = 500,
    save_every: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Chat fine-tuning with growth."""
    rng = random.Random(seed)
    model.to(runtime.device)
    pad_id = tokenizer.PAD_ID
    max_len = model.cfg.max_seq_len

    train = ChatLoader(read_jsonl(Path(data_dir) / SFT_TRAIN), tokenizer, max_len, task_mix, recall_mix)
    held_out = read_jsonl(Path(data_dir) / SFT_VAL)
    selection = ChatLoader(held_out[::2], tokenizer, max_len, task_mix, recall_mix)
    val = ChatLoader(held_out[1::2], tokenizer, max_len, task_mix, recall_mix)

    steps_per_epoch = max(1, len(train) // (batch_size * grad_accum))
    steps = resolve_steps(steps, epochs, steps_per_epoch)
    goal = min(max(target_cells, model.num_cells), model.cfg.max_cells)
    births = _mitosis_steps(goal - model.num_cells, steps)

    optim_args: Dict[str, Any] = dict(
        weight_decay=0.02,
        muon_scale=0.5,
        family_scales={"mother": mother_lr_scale, "shell": shell_lr_scale, "memory": memory_lr_scale},
    )
    optimizer = build_optimizer(model, lr=lr, **optim_args)
    scaler = make_scaler(runtime)
    engine = CorticalEvolutionEngine(runtime, seed)
    replay = CorticalReplayPool()
    print(
        f"\n[SOMA v7 | Stage 2 Evolve] {runtime.description} | cells {model.num_cells} -> {goal} | "
        f"params {model.count_parameters():,} -> {model.projected_parameters_at(goal):,}\n"
        f"  {steps:,} steps = {steps / steps_per_epoch:.2f} epochs of {len(train):,} chats "
        f"({len(train.multi):,} multi-turn) | bs={batch_size}x{grad_accum} carry={carry_prob:.0%}",
        flush=True,
    )
    bar = LiveProgressBar("EVOLVE", total=steps)
    recorder = RunRecorder("evolve", run_dir, model, tokenizer, bar)

    def selection_batch(step: int):
        return selection.next_batch(min(batch_size, _SELECTION_BATCH), runtime.device, random.Random(EVAL_SEED + step))

    scores: Dict[str, float] = {}
    train_lm = 0.0
    commits = 0
    model.train()
    for step in range(1, steps + 1):
        step_lr = lr * wsd_multiplier(step, steps, warmup=min(250, max(5, steps // 20)))
        optimizer.set_lr(step_lr)
        optimizer.zero_grad(set_to_none=True)

        lm_values = []
        for micro in range(grad_accum):
            replayed = None
            if micro == 0 and replay_every > 0 and step % replay_every == 0:
                replayed = replay.sample(batch_size, model.num_cells, runtime.device, rng, pad_id)
            if replayed is not None:
                batch = replayed.batch
            else:
                batch = train.next_batch(batch_size, runtime.device, rng, with_context=rng.random() < carry_prob)
            store = micro == 0 and replayed is None and batch.context is None
            with autocast_context(runtime):
                out = run_batch(
                    model, batch, loops=sample_train_loops(model, rng), return_streams=store,
                    init_streams=None if replayed is None else replayed.streams,
                )
                loss = out.lm_loss + 0.12 * out.diff_loss
                if model.cfg.eq_loss_weight > 0.0:
                    loss = loss + model.cfg.eq_loss_weight * out.eq_loss
                if model.cfg.exit_ent_weight > 0.0:
                    loss = loss + model.cfg.exit_ent_weight * out.exit_ent_loss
            scaler.scale(loss / grad_accum).backward()
            if replayed is None:
                train.observe_batch_output(batch, out.logits)
            lm_values.append(out.final_lm_loss.detach())
            if store:
                replay.push(batch, out.streams_out)
        train_lm = float(torch.stack(lm_values).mean().item())
        require_finite(train_lm, step)
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        if model.num_cells > 1:
            in_apoptosis_window = apoptosis_every > 0 and 0.45 * steps < step <= 0.80 * steps
            # Avoid artificially propping up starving daughters during the Darwinian selection window
            if not in_apoptosis_window:
                model.update_alive_bias_balance(out.alive_weights, batch.inputs, pad_id)
            engine.metabolize(model, model.alive_shares(out.alive_weights, batch.inputs, pad_id))
            if in_apoptosis_window and step % apoptosis_every == 0:
                report = engine.apoptosis(model)
                if report is not None:
                    forget_cell(optimizer, model, report.cell)
                    recorder.say(f">>> [APOPTOSIS] {report.details}")

        while births and step >= births[0]:
            births.pop(0)
            report, remap = engine.tournament_mitosis(model, selection_batch(step), tournament_candidates)
            rebuild_after_mitosis(optimizer, model, remap, lr=step_lr, **optim_args)
            recorder.save_last(step, num_cells=model.num_cells)
            recorder.say(
                f">>> [MITOSIS {model.num_cells}/{goal}] {report.details} | "
                f"fitness {report.fitness_before:.4f} -> {report.fitness_after:.4f}"
            )

        if es_every > 0 and step % es_every == 0 and model.num_cells > 1:
            report = engine.evolve_genome(model, selection_batch(step), es_pop, es_sigma)
            commits += report.committed
            recorder.say(
                f">>> [GENOME] {report.details} | fitness {report.fitness_before:.4f} -> {report.fitness_after:.4f}"
            )

        if step == 1 or step == steps or step % max(1, eval_every) == 0:
            scores = evaluate_chat(model, val, runtime, min(batch_size, 16))
            shares = [round(v, 3) for v in model.cell_alive_ema.tolist()]
            recorder.log(
                {
                    "step": step, "epoch": step / steps_per_epoch, "num_cells": model.num_cells,
                    "train_lm": train_lm, **scores, "alive_shares": shares,
                    "atp": [round(v, 2) for v in model.cell_atp.tolist()], "genome_commits": commits,
                    "domain_weights": train.domain_weights,
                }
            )
            recorder.say(
                f"step {step:5d}/{steps} | K={model.num_cells} | lm={train_lm:.4f} | val={scores['val_lm']:.4f} "
                f"(mid={scores['val_mid_lm']:.4f}) | memory val={scores['val_lm_memory']:.4f} | "
                f"fp={scores['fp_residual']:.4f} | I(X;C)={scores['mi_xc']:.3f} | alive={shares}"
            )
            if model.num_cells == goal:
                recorder.save_if_best(
                    step, mean((scores["val_lm"], scores["val_lm_memory"])), num_cells=goal, **scores
                )
        if step == steps or (save_every > 0 and step % save_every == 0):
            recorder.save_last(step, num_cells=model.num_cells)
        bar.update(step, info=f"K={model.num_cells} lm={train_lm:.3f} val={scores.get('val_lm', 0.0):.3f}")
    bar.close()
    return {
        "train_lm": train_lm, **scores, "best": recorder.best, "steps": steps,
        "num_cells": model.num_cells, "genome_commits": commits,
    }