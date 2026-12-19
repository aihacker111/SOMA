"""Stage 2 (SOMA v8.2 PA2): Attractor Shaping (FPF + Replay), Self-Calibration, Multi-Turn SFT, GNG Mitosis & Plasmid HGT.

PA2 Orbiting Plasmids in Stage 2:
  - Every optimizer step: plasmid ATP <- usage share + Taylor loss-reduction credit `-<dL/dU_cp, U_cp>` (free: read
    from the gradients after `unscale_`, before `step`).
  - Every `hgt_every` steps (K >= 2): Horizontal Gene Transfer along GNG edges (weakest plasmid <- mutated copy of
    the strongest neighbor plasmid), Anti-Clone Guard (cos > 0.80 skipped), Tournament Verify on the held-out
    selection batch (commit only if fitness does not drop), then the receiver's AdamW moments are cleared.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn as nn

from ..core import SOMAOrganism
from ..core.generation import clear_decode_graphs
from ..corpus.loaders import ChatLoader, read_jsonl
from ..corpus.prepare import SFT_TRAIN, SFT_VAL
from ..corpus.tokenizer import SingleDigitBPETokenizer
from ..utils import LiveProgressBar, RuntimeDevice, autocast_context
from .common import (
    EVAL_SEED,
    RunRecorder,
    auxiliary_loss,
    compile_cortex_blocks,
    make_scaler,
    mean,
    require_finite,
    resolve_steps,
    run_batch,
    sample_train_loops,
    wsd_multiplier,
)
from .evolution import CorticalEvolutionEngine
from .optim import build_optimizer, forget_cell, forget_plasmid, rebuild_after_mitosis
from .replay import CorticalReplayPool

_EVAL_BATCHES = 6
_SELECTION_BATCH = 12


def _mitosis_steps(births: int, total_steps: int) -> List[int]:
    """Spread endogenous GNG births across 15%..45% so every newborn completes nursery BEFORE apoptosis (>55%)."""
    if births <= 0:
        return []
    if total_steps <= births + 1:
        return list(range(1, births + 1))
    lo = max(1, round(0.15 * total_steps))
    hi = min(total_steps - 1, max(lo + births - 1, round(0.45 * total_steps)))
    if births == 1:
        return [lo]
    return [max(1, round(lo + i * (hi - lo) / (births - 1))) for i in range(births)]


@torch.no_grad()
def evaluate_chat(
    model: SOMAOrganism,
    loader: ChatLoader,
    runtime: RuntimeDevice,
    batch_size: int,
    tokenizer: SingleDigitBPETokenizer,
) -> Dict[str, float]:
    """Held-out loss on pure real conversations & cross-window memory splits (low-VRAM streaming eval + meta_acc)."""
    was_training = model.training
    model.eval()
    pad_id = tokenizer.PAD_ID
    asst_id = tokenizer.ASST_ID
    think_id = tokenizer.THINK_ID
    scores: Dict[str, float] = {}
    for prefix, with_context in (("val_lm", False), ("val_lm_memory", True)):
        rng = random.Random(EVAL_SEED)
        lm_vals, mid_vals, fp_vals, mi_vals, sig_vals = [], [], [], [], []
        no_mem_vals, ep_vals, think_acc_vals = [], [], []
        for _ in range(_EVAL_BATCHES):
            batch = loader.next_batch(batch_size, runtime.device, rng, with_context)
            with autocast_context(runtime):
                out = run_batch(model, batch)
                lm_vals.append(float(out.final_lm_loss))
                if with_context:
                    ep_vals.append(out.slot_write)
                    del out
                    no_mem_vals.append(float(model(batch.inputs, target_ids=batch.targets).final_lm_loss))
                else:
                    if out.mid_lm_loss is not None:
                        mid_vals.append(float(out.mid_lm_loss))
                    fp_vals.append(out.fp_residual)
                    mi_vals.append(out.mi_xc)
                    sig_vals.append(out.langevin_sigma)
                    if out.meta_logits is not None:
                        asst_m = (batch.inputs == asst_id) & (batch.targets != -100) & (batch.targets != pad_id)
                        if bool(asst_m.any()):
                            pred_th = out.meta_logits[..., 0][asst_m] > 0.0
                            gold_th = batch.targets[asst_m] == think_id
                            think_acc_vals.append(float((pred_th == gold_th).float().mean().item()))
                    del out
        scores[prefix] = mean(lm_vals)
        if with_context and no_mem_vals:
            scores["mem_gain"] = mean(no_mem_vals) - scores[prefix]
            scores["ep_act"] = mean(ep_vals)
        if not with_context:
            scores["val_mid_lm"] = mean(mid_vals) if mid_vals else scores[prefix]
            scores["fp_residual"] = mean(fp_vals)
            scores["mi_xc"] = mean(mi_vals)
            scores["langevin_sigma"] = mean(sig_vals)
            if think_acc_vals:
                scores["meta_think_acc"] = mean(think_acc_vals)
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
    lr: float = 5.0e-4,
    mother_lr_scale: float = 0.65,
    shell_lr_scale: float = 0.75,
    engram_lr_scale: float = 1.0,
    memory_lr_scale: float = 0.85,
    growth_lr_scale: float = 2.0,
    carry_prob: float = 0.30,
    task_mix: float = 0.10,
    recall_mix: float = 0.15,
    stitch_mix: float = 0.05,
    fpf_prob: float = 0.25,
    fpf_free_loops: int = 2,
    fpf_noise_std: float = 0.05,
    diff_weight: float = 0.08,
    dsm_eqprop_every: int = 4,
    target_cells: int = 4,
    tournament_candidates: int = 4,
    es_every: int = 400,
    es_pop: int = 6,
    es_sigma: float = 0.04,
    apoptosis_every: int = 800,
    hgt_every: int = 400,
    hgt_candidates: int = 2,
    hgt_mutation: float = 0.02,
    hgt_anti_clone: float = 0.80,
    replay_every: int = 5,
    eval_every: int = 400,
    save_every: int = 400,
    use_compile: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """Stage 2: Clean Multi-Turn Chat/Memory/Reasoning SFT + Self-Calibration + FPF + Replay + GNG Mitosis + HGT."""
    rng = random.Random(seed)
    model.to(runtime.device)
    pad_id = tokenizer.PAD_ID
    max_len = model.cfg.max_seq_len

    train = ChatLoader(
        read_jsonl(Path(data_dir) / SFT_TRAIN), tokenizer, max_len,
        task_mix=task_mix, recall_mix=recall_mix, stitch_mix=stitch_mix,
    )
    held_out = read_jsonl(Path(data_dir) / SFT_VAL)
    # Pure real held-out evaluation (stitch_mix=0, task_mix=0, fixed-order no length-bucket skew)
    selection = ChatLoader(
        held_out[::2], tokenizer, max_len, task_mix=0.0, recall_mix=0.15, stitch_mix=0.0, use_length_buckets=False
    )
    val = ChatLoader(
        held_out[1::2], tokenizer, max_len, task_mix=0.0, recall_mix=0.15, stitch_mix=0.0, use_length_buckets=False
    )

    steps_per_epoch = max(1, len(train) // (batch_size * grad_accum))
    steps = resolve_steps(steps, epochs, steps_per_epoch)
    goal = min(max(target_cells, model.num_cells), model.cfg.max_cells)
    births = _mitosis_steps(goal - model.num_cells, steps)
    use_plasmids = model.plasmids_per_cell > 0 and model.plasmid_down is not None

    optim_args: Dict[str, Any] = dict(
        weight_decay=0.02,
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
    engine = CorticalEvolutionEngine(runtime, seed)
    replay = CorticalReplayPool()
    compile_on = bool(use_compile and runtime.mode == "cuda")
    if compile_on:
        compile_cortex_blocks(model, dynamic=True)

    print(
        f"\n[SOMA v8.2 | Stage 2 Self-Calibrated Attractor + GNG Mitosis] {runtime.description} | "
        f"cells {model.num_cells} -> {goal} (GNG births@{births}) | "
        f"params {model.count_parameters():,} -> {model.projected_parameters_at(goal):,} | "
        f"cal={'ON' if model.cfg.use_self_calibration else 'OFF'} | "
        f"plasmids={f'{model.plasmids_per_cell}/cell r={model.plasmid_rank} HGT/{hgt_every}' if use_plasmids else 'OFF'}\n"
        f"  {steps:,} steps = {steps / steps_per_epoch:.2f} epochs of {len(train):,} clean chats | "
        f"bs={batch_size}x{grad_accum} carry={carry_prob:.0%} stitch={stitch_mix:.0%} task={task_mix:.0%} "
        f"fpf={fpf_prob:.0%}(free={fpf_free_loops}) dsm_eqp=1/{max(1, dsm_eqprop_every)} "
        f"compile={'ON' if compile_on else 'OFF'} ckpt={'ON' if model.cfg.grad_checkpoint else 'OFF'}\n"
        f"  domains={train.domain_weights}",
        flush=True,
    )
    bar = LiveProgressBar("EVOLVE", total=steps)
    recorder = RunRecorder("evolve", run_dir, model, tokenizer, bar)

    def selection_batch(step: int):
        return selection.next_batch(min(batch_size, _SELECTION_BATCH), runtime.device, random.Random(EVAL_SEED + step))

    scores: Dict[str, float] = {}
    train_lm = 0.0
    commits = 0
    hgt_commits = 0
    aux_stride = max(1, int(dsm_eqprop_every))
    model.train()
    for step in range(1, steps + 1):
        step_lr = lr * wsd_multiplier(step, steps, warmup=min(250, max(5, steps // 20)))
        optimizer.set_lr(step_lr)
        optimizer.zero_grad(set_to_none=True)

        lm_values = []
        last_out = None
        last_batch = None
        for micro in range(grad_accum):
            replayed = None
            if micro == 0 and replay_every > 0 and step % replay_every == 0:
                replayed = replay.sample(batch_size, model.num_cells, runtime.device, rng, pad_id)
            if replayed is not None:
                batch = replayed.batch
            else:
                batch = train.next_batch(batch_size, runtime.device, rng, with_context=rng.random() < carry_prob)
            store = micro == 0 and replayed is None and batch.context is None
            use_fpf = replayed is None and fpf_prob > 0.0 and fpf_free_loops > 0 and rng.random() < fpf_prob
            do_aux = (aux_stride <= 1) or (micro == 0 and step % aux_stride == 0)
            with autocast_context(runtime):
                out = run_batch(
                    model, batch,
                    loops=sample_train_loops(model, rng),
                    return_streams=store,
                    init_streams=None if replayed is None else replayed.streams,
                    fpf_free_loops=fpf_free_loops if use_fpf else 0,
                    fpf_noise_std=fpf_noise_std if use_fpf else 0.0,
                    run_dsm=do_aux,
                    run_eqprop=do_aux,
                )
                loss = out.lm_loss + diff_weight * out.diff_loss + auxiliary_loss(model, out)
            scaler.scale(loss / grad_accum).backward()
            model.observe_gng(out.alive_weights, out.per_token_ce, batch.inputs, pad_id)
            if replayed is None and micro == 0 and (step <= 16 or step % 8 == 0):
                train.observe_batch_output(batch, per_token_ce=out.per_token_ce)
            lm_values.append(out.final_lm_loss.detach())
            last_out, last_batch = out, batch
            if store and out.streams_out is not None:
                replay.push(batch, out.streams_out)

        train_lm = float(torch.stack(lm_values).mean().item())
        require_finite(train_lm, step)
        scaler.unscale_(optimizer)
        p_credit = engine.plasmid_taylor_credit(model) if use_plasmids else None
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        if use_plasmids and last_out is not None and last_batch is not None:
            engine.metabolize_plasmids(
                model, engine.plasmid_shares(last_out.plasmid_weights, last_batch.inputs != pad_id), p_credit
            )

        if model.num_cells > 1 and last_out is not None and last_batch is not None and last_out.alive_weights is not None:
            in_apoptosis_window = (
                apoptosis_every > 0 and model.num_cells == goal and 0.55 * steps < step <= 0.85 * steps
            )
            if not in_apoptosis_window:
                model.update_alive_bias_balance(last_out.alive_weights, last_batch.inputs, pad_id)
            engine.metabolize(model, model.alive_shares(last_out.alive_weights, last_batch.inputs, pad_id))
            if in_apoptosis_window and step % apoptosis_every == 0:
                report = engine.apoptosis(model)
                if report is not None and report.cell is not None:
                    forget_cell(optimizer, model, report.cell)
                    clear_decode_graphs(model)
                    recorder.say(f">>> [APOPTOSIS] {report.details}")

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
                recorder.say(f">>> [PLASMID HGT] {report.details}{fit_msg}")

        if step == 1 or step == steps or step % max(1, eval_every) == 0:
            scores = evaluate_chat(model, val, runtime, min(batch_size, 16), tokenizer)
            shares = [round(v, 3) for v in model.cell_alive_ema.tolist()]
            gng_err = [round(v, 3) for v in model.gng_error.tolist()]
            recorder.log(
                {
                    "step": step, "epoch": step / steps_per_epoch, "num_cells": model.num_cells,
                    "train_lm": train_lm, **scores, "alive_shares": shares,
                    "gng_error": gng_err,
                    "atp": [round(v, 2) for v in model.cell_atp.tolist()], "genome_commits": commits,
                    "plasmid_atp": (
                        [[round(v, 2) for v in row] for row in model.plasmid_atp.tolist()] if use_plasmids else None
                    ),
                    "hgt_commits": hgt_commits,
                    "domain_weights": train.domain_weights,
                }
            )
            cal_str = (
                f" | meta={scores['meta_think_acc']:.1%} sig={scores.get('langevin_sigma', 0.0):.3f}"
                if "meta_think_acc" in scores
                else f" | sig={scores.get('langevin_sigma', 0.0):.3f}"
            )
            recorder.say(
                f"step {step:5d}/{steps} | K={model.num_cells} | lm={train_lm:.4f} | val={scores['val_lm']:.4f} "
                f"(mid={scores['val_mid_lm']:.4f}) | mem_val={scores['val_lm_memory']:.4f} "
                f"(gain={scores.get('mem_gain', 0.0):+.4f}, ep={scores.get('ep_act', 0.0):.3f}) | "
                f"fp={scores['fp_residual']:.4f} | I(X;C)={scores['mi_xc']:.3f}{cal_str} | "
                f"alive={shares} | err={gng_err}"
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
        "num_cells": model.num_cells, "genome_commits": commits, "hgt_commits": hgt_commits,
    }