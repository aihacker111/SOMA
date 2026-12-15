"""3-Loop Baldwin Cortical Engram Trainer for SOMA v4.5 (Supports True Epochs & Steps).

  - Stage 1 (pretrain): K=1 Embryo + DeepSeek Engram (5x AdamW LR, wd=0.0, Tokenizer Compression)
                        + Intra-Doc Causal Mask + Shuffled Non-Overlapping Epochs.
  - Stage 2 (evolve)  : K=1 -> 4 Tournament Mitosis + Aux-Loss-Free Bias Balancing + Outer-Loop NES
                        on 4D Genome (incl. `engram_gain`) + Without-Replacement SFT Epochs.
  - Stage 3 (align-rl): Frozen Engram tables + Verifiable GRPO + Sum-Margin RPO-DPO Epochs.
"""

from __future__ import annotations

import copy
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import (
    DPOPreferenceLoader,
    GSM8KTaskPool,
    PretrainMemmapLoader,
    SFTConversationLoader,
    verify_reasoning_answer,
)
from .device import RuntimeDevice, autocast_context
from .dynamics import CorticalEvolutionEngine, CorticalReplayPool
from .model import SOMAOrganism, save_checkpoint
from .muon import (
    build_hybrid_muon_optimizer,
    reset_cell_optimizer_state,
    set_hybrid_muon_lr,
    sync_hybrid_muon_optimizer,
)
from .progress import LiveProgressBar
from .tokenizer import SingleDigitBPETokenizer


def _wsd_lr_multiplier(step: int, total_steps: int, warmup_steps: int) -> float:
    """Warmup -> Stable (80%) -> Cosine Decay (20%)."""
    tot = max(1, int(total_steps))
    w = min(max(0, int(warmup_steps)), max(1, tot // 5))
    stable_end = max(w, int(0.80 * tot))
    if w > 0 and step <= w:
        return 0.05 + 0.95 * (float(step) / float(w))
    if step <= stable_end:
        return 1.0
    decay = max(1, tot - stable_end)
    prog = min(1.0, max(0.0, float(step - stable_end) / float(decay)))
    return 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog))


def _make_scaler(runtime: RuntimeDevice) -> torch.amp.GradScaler:
    use_scaler = runtime.use_amp and runtime.mode == "cuda" and runtime.amp_dtype == torch.float16
    return torch.amp.GradScaler("cuda", enabled=use_scaler)


def _sample_train_loops(model: SOMAOrganism, rng: random.Random) -> int:
    lo = max(2, int(model.cfg.min_train_loops))
    hi = max(lo, int(model.cfg.max_train_loops))
    if rng.random() < 0.30:
        return rng.randint(lo, min(hi, max(lo, int(model.cfg.bptt_loops) + 2)))
    return rng.randint(lo, hi)


def _compute_differential_lr_scales(
    model: SOMAOrganism,
    mother_lr_scale: float,
    shell_lr_scale: float,
    engram_table_lr_scale: float = 0.15,
) -> Dict[int, float]:
    """Protect pretrained Engram tables (0.15x) while letting Mother, Shell & Daughters/Keys adapt."""
    scales: Dict[int, float] = {}
    shell_prefs = ("tok_emb.", "emb_proj.", "prelude.", "coda.", "final_norm.")
    mother_prefs = (
        "core_layers.",
        "loop_norm.",
        "input_inject.",
        "inject_norm.",
        "anchor_gate",
        "hyp_proj.",
        "hyp_norm.",
        "hyp_gate",
        "out_gate",
    )
    for name, p in model.named_parameters():
        if "engram.tables" in name:
            scales[id(p)] = float(engram_table_lr_scale)
        elif any(name.startswith(pr) for pr in shell_prefs):
            scales[id(p)] = float(shell_lr_scale)
        elif any(name.startswith(pr) for pr in mother_prefs):
            scales[id(p)] = float(mother_lr_scale)
        else:
            scales[id(p)] = 1.0
    return scales


# ---------------------------------------------------------------------------
# STAGE 1: Embryonic Stem Cell Pretraining (K=1 + DeepSeek Engram 5x LR)
# ---------------------------------------------------------------------------

def run_pretrain(
    model: SOMAOrganism,
    tokenizer: SingleDigitBPETokenizer,
    data_dir: Path,
    run_dir: Path,
    runtime: RuntimeDevice,
    steps: int = 14000,
    epochs: float = 0.0,
    batch_size: int = 32,
    grad_accum: int = 4,
    seq_len: int = 1024,
    lr: float = 2.0e-3,
    engram_lr_mult: float = 5.0,
    warmup_steps: int = 400,
    eval_every: int = 500,
    save_every: int = 2000,
    preload_gpu: bool = False,
    use_compile: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    model.to(runtime.device)
    n_canon = model.fit_engram_compression(tokenizer)

    tr_loader = PretrainMemmapLoader(Path(data_dir) / "pretrain_train.bin", runtime.device, preload_gpu=preload_gpu)
    va_loader = PretrainMemmapLoader(Path(data_dir) / "pretrain_val.bin", runtime.device, preload_gpu=preload_gpu)
    eff_seq = min(int(seq_len), int(model.cfg.max_seq_len), max(16, tr_loader.num_tokens - 2))
    eff_acc = max(1, int(grad_accum))
    steps_per_epoch = max(1, tr_loader.num_tokens // max(1, batch_size * eff_acc * eff_seq))
    if epochs > 0.0:
        steps = max(1, int(round(float(epochs) * steps_per_epoch)))
    elif steps <= 0:
        steps = steps_per_epoch

    opt = build_hybrid_muon_optimizer(
        model.named_parameters(),
        base_lr=lr,
        muon_lr_mult=1.0,
        weight_decay=0.04,
        engram_table_lr_mult=engram_lr_mult,
    )
    scaler = _make_scaler(runtime)
    if use_compile and runtime.mode == "cuda":
        model.prelude = torch.compile(model.prelude)  # type: ignore[assignment]
        model.coda = torch.compile(model.coda)  # type: ignore[assignment]
        for idx in range(len(model.core_layers)):
            model.core_layers[idx] = torch.compile(model.core_layers[idx])  # type: ignore[assignment]
        print("[SOMA v4.5] Enabled block-level torch.compile on CUDA.", flush=True)

    pb = model.parameter_breakdown()
    print(
        f"\n[SOMA v4.5 | Stage 1 Pretrain] Device={runtime.description} | K={model.num_cells} | "
        f"{pb['total_params']:,} params (K={model.cfg.max_cells} cap={pb['projected_max_cells_params']:,}) | "
        f"Engram={pb['deepseek_engram_memory']:,} (canon={n_canon:,}, lr={engram_lr_mult}x, wd=0)\n"
        f"  Schedule: {steps:,} steps ({steps / steps_per_epoch:.2f} epochs @ {steps_per_epoch:,} steps/epoch) | "
        f"train_toks={tr_loader.num_tokens:,} | seq={eff_seq} | bs={batch_size}x{eff_acc}",
        flush=True,
    )

    metrics_path = run_dir / "metrics_pretrain.jsonl"
    bar = LiveProgressBar("PRETRAIN C0", total=steps)
    best_val = float("inf")
    last_val = 0.0
    last_lm = 0.0

    for step in range(1, steps + 1):
        mult = _wsd_lr_multiplier(step, steps, warmup_steps)
        set_hybrid_muon_lr(opt, lr * mult)
        model.train()
        opt.zero_grad(set_to_none=True)

        step_lm_acc = 0.0
        step_fp_acc = 0.0
        step_eg_acc = 0.0
        step_loops_used = 0

        for _ in range(eff_acc):
            inp, tgt = tr_loader.sample_batch(batch_size, eff_seq, rng, without_replacement=True)
            step_loops_used = _sample_train_loops(model, rng)
            with autocast_context(runtime):
                out = model(
                    inp,
                    target_ids=tgt,
                    loops=step_loops_used,
                    use_doc_mask=True,
                    pad_id=tokenizer.PAD_ID,
                    bos_id=tokenizer.BOS_ID,
                )
                assert out.lm_loss is not None and out.eq_loss is not None and out.exit_ent_loss is not None
                loss = (out.lm_loss + 0.05 * out.eq_loss + 0.02 * out.exit_ent_loss) / float(eff_acc)
            scaler.scale(loss).backward()
            step_lm_acc += float(out.final_lm_loss.item()) / float(eff_acc)
            step_fp_acc += float(out.fp_residual) / float(eff_acc)
            step_eg_acc += float(out.engram_gate_mean) / float(eff_acc)

        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        last_lm = step_lm_acc
        cur_epoch = step / float(steps_per_epoch)

        is_eval = (step == 1) or (step % max(1, eval_every) == 0) or (step == steps)
        if is_eval:
            model.eval()
            val_rng = random.Random(12345)
            val_tot = 0.0
            n_val = 4
            with torch.no_grad():
                for _ in range(n_val):
                    vi, vt = va_loader.sample_batch(min(batch_size, 32), eff_seq, val_rng, without_replacement=False)
                    with autocast_context(runtime):
                        vo = model(
                            vi,
                            target_ids=vt,
                            loops=model.cfg.default_loops,
                            init_noise_std=0.0,
                            use_doc_mask=True,
                            pad_id=tokenizer.PAD_ID,
                            bos_id=tokenizer.BOS_ID,
                        )
                    val_tot += float(vo.final_lm_loss.item()) if vo.final_lm_loss is not None else 10.0
            last_val = val_tot / float(n_val)
            ppl = math.exp(min(last_val, 20.0))
            rec = {
                "step": step,
                "epoch": round(cur_epoch, 3),
                "lr": round(lr * mult, 6),
                "train_lm": round(last_lm, 4),
                "val_lm": round(last_val, 4),
                "val_ppl": round(ppl, 2),
                "fp_residual": round(step_fp_acc, 4),
                "engram_gate": round(step_eg_acc, 3),
                "tokens_seen": step * batch_size * eff_acc * eff_seq,
            }
            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec) + "\n")
            bar.clear()
            print(
                f"  step {step:5d}/{steps} (ep {cur_epoch:4.2f}) | lm={last_lm:.4f} | val_lm={last_val:.4f} "
                f"(ppl={ppl:.2f}) | fp={step_fp_acc:.4f} | engram_a={step_eg_acc:.3f} | lr={lr * mult:.5f}",
                flush=True,
            )
            if last_val < best_val:
                best_val = last_val
                meta_b = {"stage": "pretrain", "step": step, "epoch": round(cur_epoch, 3), "val_lm": round(last_val, 4)}
                save_checkpoint(model, run_dir / "best", tokenizer=tokenizer, meta=meta_b)
                save_checkpoint(model, run_dir, tokenizer=tokenizer, meta=meta_b)
        elif save_every > 0 and step % save_every == 0:
            save_checkpoint(
                model,
                run_dir,
                tokenizer=tokenizer,
                meta={"stage": "pretrain", "step": step, "epoch": round(cur_epoch, 3), "val_lm": round(last_val, 4)},
            )

        bar.update(step, info=f"ep={cur_epoch:.2f} lm={last_lm:.3f} val={last_val:.3f} eg={step_eg_acc:.2f} L={step_loops_used}")

    bar.close(keep_final=False)
    save_checkpoint(
        model,
        run_dir,
        tokenizer=tokenizer,
        meta={"stage": "pretrain", "step": steps, "epoch": round(steps / float(steps_per_epoch), 3), "val_lm": round(last_val, 4)},
    )
    return {"train_lm": last_lm, "val_lm": last_val, "best_val_lm": best_val, "steps": steps, "epochs": round(steps / float(steps_per_epoch), 3)}


# ---------------------------------------------------------------------------
# STAGE 2: Cortical Morphogenesis (1 -> 4 Cells + Engram Keys + NES + Hybrid SFT)
# ---------------------------------------------------------------------------

def run_evolution(
    model: SOMAOrganism,
    tokenizer: SingleDigitBPETokenizer,
    data_dir: Path,
    run_dir: Path,
    runtime: RuntimeDevice,
    steps: int = 8000,
    epochs: float = 0.0,
    batch_size: int = 16,
    grad_accum: int = 2,
    lr: float = 6.0e-4,
    mother_lr_scale: float = 0.65,
    shell_lr_scale: float = 0.75,
    engram_table_lr_scale: float = 0.15,
    target_cells: int = 4,
    tournament_candidates: int = 4,
    es_every: int = 400,
    es_pop: int = 6,
    es_sigma: float = 0.04,
    apoptosis_every: int = 1000,
    replay_every: int = 6,
    save_every: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    model.to(runtime.device)

    sft_tr = SFTConversationLoader(
        Path(data_dir) / "sft_train.jsonl",
        tokenizer,
        max_seq_len=model.cfg.max_seq_len,
        include_verifiable_mix=0.15,
    )
    sft_va = SFTConversationLoader(
        Path(data_dir) / "sft_val.jsonl",
        tokenizer,
        max_seq_len=model.cfg.max_seq_len,
        include_verifiable_mix=0.10,
    )

    eff_accum = max(1, int(grad_accum))
    steps_per_epoch = max(1, math.ceil(max(len(sft_tr), 1) / float(batch_size * eff_accum)))
    if epochs > 0.0:
        steps = max(1, int(round(float(epochs) * steps_per_epoch)))
    elif steps <= 0:
        steps = 2 * steps_per_epoch

    anchor_pairs: List[Tuple[nn.Parameter, torch.Tensor]] = [
        (p, p.detach().clone())
        for name, p in model.named_parameters()
        if name.startswith("core_layers.") and p.ndim >= 2
    ]

    lr_scales = _compute_differential_lr_scales(
        model,
        mother_lr_scale=mother_lr_scale,
        shell_lr_scale=shell_lr_scale,
        engram_table_lr_scale=engram_table_lr_scale,
    )
    opt = build_hybrid_muon_optimizer(
        model.named_parameters(),
        base_lr=lr,
        muon_lr_mult=0.5,
        weight_decay=0.02,
        group_lr_scales=lr_scales,
        engram_table_lr_mult=engram_table_lr_scale,
    )
    scaler = _make_scaler(runtime)
    replay_pool = CorticalReplayPool(capacity=64, max_age=4)
    evo_engine = CorticalEvolutionEngine(runtime=runtime, seed=seed)

    goal_k = min(max(int(target_cells), model.num_cells), int(model.cfg.max_cells))
    needed_buds = max(0, goal_k - model.num_cells)
    mitosis_steps: List[int] = []
    if needed_buds > 0:
        usable = max(needed_buds, int(steps * 0.35))
        stride = usable / float(needed_buds)
        mitosis_steps = [max(1, int(round((i + 0.5) * stride))) for i in range(needed_buds)]
    next_mit_i = 0

    pb = model.parameter_breakdown()
    print(
        f"\n[SOMA v4.5 | Stage 2 Cortical Morphogenesis] Device={runtime.description} | "
        f"Cells: {model.num_cells} -> {goal_k} | params={pb['total_params']:,} -> {pb['projected_max_cells_params']:,}\n"
        f"  Schedule: {steps:,} steps ({steps / steps_per_epoch:.2f} epochs @ {steps_per_epoch:,} steps/epoch) | "
        f"sft_train={len(sft_tr):,} | sft_val={len(sft_va):,} | bs={batch_size}x{eff_accum}",
        flush=True,
    )

    metrics_path = run_dir / "metrics_evolve.jsonl"
    bar = LiveProgressBar("CORTICAL EVO", total=steps)
    eval_every = max(1, min(500, steps // 8 if steps >= 8 else 1))
    last_lm = 0.0
    last_val = 0.0
    best_val = float("inf")
    es_commits = 0

    for step in range(1, steps + 1):
        mult = _wsd_lr_multiplier(step, steps, warmup_steps=min(250, max(5, steps // 20)))
        set_hybrid_muon_lr(opt, lr * mult)
        model.train()
        opt.zero_grad(set_to_none=True)

        step_lm_acc = 0.0
        last_alive_w: Optional[torch.Tensor] = None
        last_inp: Optional[torch.Tensor] = None
        last_mi_xc = 0.0

        for acc_i in range(eff_accum):
            replay_b = None
            if acc_i == 0 and replay_every > 0 and (step % replay_every == 0):
                replay_b = replay_pool.sample(
                    min(batch_size, 16), model.num_cells, runtime.device, rng, pad_id=tokenizer.PAD_ID
                )

            if replay_b is not None:
                inp = replay_b["input_ids"]
                tgt = replay_b["target_ids"]
                init_st = replay_b["init_streams"]
            else:
                inp, tgt = sft_tr.sample_batch(batch_size, runtime.device, rng, without_replacement=True)
                init_st = None

            step_loops = _sample_train_loops(model, rng)
            with autocast_context(runtime):
                out = model(
                    inp,
                    target_ids=tgt,
                    loops=step_loops,
                    init_streams=init_st,
                    return_streams=(replay_b is None and acc_i == 0),
                    pad_id=tokenizer.PAD_ID,
                )
                assert (
                    out.lm_loss is not None
                    and out.eq_loss is not None
                    and out.diff_loss is not None
                    and out.exit_ent_loss is not None
                )
                total_loss = out.lm_loss + 0.05 * out.eq_loss + 0.12 * out.diff_loss + 0.02 * out.exit_ent_loss
                if anchor_pairs and acc_i == 0:
                    anc_pen = torch.zeros((), device=runtime.device, dtype=total_loss.dtype)
                    for p_cur, p_ref in anchor_pairs:
                        anc_pen = anc_pen + (p_cur - p_ref).float().pow(2).mean().to(total_loss.dtype)
                    total_loss = total_loss + (0.008 / float(len(anchor_pairs))) * anc_pen
                total_loss = total_loss / float(eff_accum)

            scaler.scale(total_loss).backward()
            step_lm_acc += (
                float(out.final_lm_loss.item()) if out.final_lm_loss is not None else float(out.lm_loss.item())
            ) / float(eff_accum)
            last_alive_w = out.alive_weights
            last_inp = inp
            last_mi_xc = float(out.mi_xc)
            if replay_b is None and acc_i == 0 and out.streams_out is not None:
                replay_pool.push(inp, tgt, out.streams_out, max_store=4)

        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        last_lm = step_lm_acc
        cur_epoch = step / float(steps_per_epoch)

        if last_alive_w is not None and last_inp is not None:
            model.update_alive_bias_balance(last_alive_w, last_inp, pad_id=tokenizer.PAD_ID, step_size=0.015)

        allow_apop = apoptosis_every > 0 and (step % apoptosis_every == 0) and (step > steps * 0.45)
        if last_inp is not None:
            apop_rep = evo_engine.step_metabolism_and_apoptosis(
                model,
                last_alive_w,
                last_inp,
                last_lm,
                pad_id=tokenizer.PAD_ID,
                allow_apoptosis=allow_apop,
            )
            if apop_rep is not None:
                if apop_rep.reborn_cell_idx is not None:
                    reset_cell_optimizer_state(opt, model, apop_rep.reborn_cell_idx)
                bar.clear()
                print(f"  >>> [APOPTOSIS -> REBIRTH] {apop_rep.details}", flush=True)

        while next_mit_i < len(mitosis_steps) and step >= mitosis_steps[next_mit_i] and model.num_cells < goal_k:
            bar.clear()
            next_mit_i += 1
            vi, vt = sft_va.sample_batch(
                min(batch_size, 12), runtime.device, random.Random(54321 + step), without_replacement=False
            )
            _, mit_rep = evo_engine.tournament_mitosis(
                model,
                vi,
                vt,
                loops=model.cfg.default_loops,
                num_candidates=tournament_candidates,
            )
            lr_scales = _compute_differential_lr_scales(
                model,
                mother_lr_scale=mother_lr_scale,
                shell_lr_scale=shell_lr_scale,
                engram_table_lr_scale=engram_table_lr_scale,
            )
            sync_hybrid_muon_optimizer(
                opt,
                model.named_parameters(),
                base_lr=lr * mult,
                muon_lr_mult=0.5,
                weight_decay=0.02,
                group_lr_scales=lr_scales,
                engram_table_lr_mult=engram_table_lr_scale,
                param_remap=model._last_bud_remap,
            )
            model._last_bud_remap = []
            if runtime.mode == "cuda":
                torch.cuda.empty_cache()
            save_checkpoint(
                model,
                run_dir,
                tokenizer=tokenizer,
                meta={"stage": "evolve", "step": step, "epoch": round(cur_epoch, 3), "num_cells": model.num_cells},
            )
            print(
                f"  >>> [MITOSIS {model.num_cells}/{goal_k}] {mit_rep.details} | "
                f"fit: {mit_rep.fitness_before:.4f} -> {mit_rep.fitness_after:.4f} | "
                f"params={model.count_parameters():,}",
                flush=True,
            )

        if es_every > 0 and (step % es_every == 0) and model.num_cells >= 2:
            bar.clear()
            vi, vt = sft_va.sample_batch(
                min(batch_size, 12), runtime.device, random.Random(67890 + step), without_replacement=False
            )
            es_rep = evo_engine.evolve_cortical_genome_step(
                model, vi, vt, loops=model.cfg.default_loops, pop_size=es_pop, sigma=es_sigma
            )
            if es_rep.committed:
                es_commits += 1
            if runtime.mode == "cuda":
                torch.cuda.empty_cache()
            print(
                f"  >>> [OUTER-LOOP ES | step {step}] {es_rep.details} "
                f"(fit: {es_rep.fitness_before:.4f} -> {es_rep.fitness_after:.4f})",
                flush=True,
            )

        is_eval = (step == 1) or (step % eval_every == 0) or (step == steps)
        if is_eval:
            model.eval()
            val_rng = random.Random(12345)
            val_tot, mid_tot, fp_tot, mi_tot = 0.0, 0.0, 0.0, 0.0
            n_v = 3
            with torch.no_grad():
                for _ in range(n_v):
                    vi, vt = sft_va.sample_batch(min(batch_size, 16), runtime.device, val_rng, without_replacement=False)
                    with autocast_context(runtime):
                        vo = model(
                            vi,
                            target_ids=vt,
                            loops=model.cfg.default_loops,
                            init_noise_std=0.0,
                            pad_id=tokenizer.PAD_ID,
                        )
                    val_tot += float(vo.final_lm_loss.item()) if vo.final_lm_loss is not None else 10.0
                    mid_tot += float(vo.mid_lm_loss.item()) if vo.mid_lm_loss is not None else 10.0
                    fp_tot += float(vo.fp_residual)
                    mi_tot += float(vo.mi_xc)
            last_val = val_tot / float(n_v)
            shares = [round(float(v), 3) for v in model.cell_alive_ema.detach().cpu().tolist()]
            atps = [round(float(v), 2) for v in model.cell_atp.detach().cpu().tolist()]
            rec = {
                "step": step,
                "epoch": round(cur_epoch, 3),
                "num_cells": model.num_cells,
                "train_lm": round(last_lm, 4),
                "val_lm": round(last_val, 4),
                "val_mid_lm": round(mid_tot / float(n_v), 4),
                "fp_residual": round(fp_tot / float(n_v), 4),
                "mi_xc": round(mi_tot / float(n_v), 4),
                "alive_shares": shares,
                "atp": atps,
                "es_commits": es_commits,
            }
            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec) + "\n")
            bar.clear()
            print(
                f"  step {step:5d}/{steps} (ep {cur_epoch:4.2f}) | K={model.num_cells} | lm={last_lm:.4f} | "
                f"val_lm={last_val:.4f} (mid={mid_tot / n_v:.4f}) | fp={fp_tot / n_v:.4f} | "
                f"I(X;C)={mi_tot / n_v:.3f} | alive={shares}",
                flush=True,
            )
            if last_val < best_val and model.num_cells == goal_k:
                best_val = last_val
                meta_b = {"stage": "evolve", "step": step, "epoch": round(cur_epoch, 3), "val_lm": round(last_val, 4)}
                save_checkpoint(model, run_dir / "best", tokenizer=tokenizer, meta=meta_b)
                save_checkpoint(model, run_dir, tokenizer=tokenizer, meta=meta_b)
        elif save_every > 0 and step % save_every == 0:
            save_checkpoint(
                model,
                run_dir,
                tokenizer=tokenizer,
                meta={
                    "stage": "evolve",
                    "step": step,
                    "epoch": round(cur_epoch, 3),
                    "val_lm": round(last_val, 4),
                    "num_cells": model.num_cells,
                },
            )

        bar.update(step, info=f"ep={cur_epoch:.2f} K={model.num_cells} lm={last_lm:.3f} val={last_val:.3f} I={last_mi_xc:.2f}")

    bar.close(keep_final=False)
    save_checkpoint(
        model,
        run_dir,
        tokenizer=tokenizer,
        meta={
            "stage": "evolve",
            "step": steps,
            "epoch": round(steps / float(steps_per_epoch), 3),
            "val_lm": round(last_val, 4),
            "es_commits": es_commits,
        },
    )
    return {
        "train_lm": last_lm,
        "val_lm": last_val,
        "num_cells": model.num_cells,
        "es_commits": es_commits,
        "steps": steps,
        "epochs": round(steps / float(steps_per_epoch), 3),
    }


# ---------------------------------------------------------------------------
# STAGE 3: Frozen-Engram Verifiable GRPO + Sum-Margin RPO-DPO Alignment
# ---------------------------------------------------------------------------

def _set_deterministic_alignment(model: SOMAOrganism) -> Tuple[float, float, float, float]:
    saved = (
        float(model.cfg.eq_noise_std),
        float(model.cfg.async_fire_prob),
        float(model.cfg.knockout_prob),
        float(model.cfg.early_exit_tol),
    )
    model.cfg.eq_noise_std = 0.0
    model.cfg.async_fire_prob = 1.0
    model.cfg.knockout_prob = 0.0
    model.cfg.early_exit_tol = 0.0
    return saved


def _restore_stochasticity(model: SOMAOrganism, saved: Tuple[float, float, float, float]) -> None:
    model.cfg.eq_noise_std, model.cfg.async_fire_prob, model.cfg.knockout_prob, model.cfg.early_exit_tol = saved


def run_align_rl(
    model: SOMAOrganism,
    tokenizer: SingleDigitBPETokenizer,
    data_dir: Path,
    run_dir: Path,
    runtime: RuntimeDevice,
    grpo_steps: int = 150,
    grpo_group: int = 4,
    grpo_lr: float = 4.0e-5,
    grpo_kl_beta: float = 0.10,
    dpo_steps: int = 400,
    dpo_epochs: float = 0.0,
    dpo_batch_size: int = 16,
    dpo_lr: float = 3.0e-5,
    dpo_beta: float = 0.12,
    loops: Optional[int] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Freeze Engram knowledge tables during RL/DPO so reasoning & tone align with 0% knowledge forgetting."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    model.to(runtime.device)
    eff_loops = int(loops if loops is not None else model.cfg.default_loops)
    pad_id, eos_id, end_id = tokenizer.PAD_ID, tokenizer.EOS_ID, tokenizer.END_ID

    saved_stoch = _set_deterministic_alignment(model)
    engram_grad_flags: List[Tuple[nn.Parameter, bool]] = []
    if model.engram is not None:
        for p in model.engram.tables.parameters():
            engram_grad_flags.append((p, p.requires_grad))
            p.requires_grad_(False)

    ref_model = copy.deepcopy(model).to(runtime.device).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    scaler = _make_scaler(runtime)
    results: Dict[str, Any] = {
        "grpo_updates": 0,
        "grpo_pass_rate": 0.0,
        "grpo_mean_kl": 0.0,
        "dpo_steps": 0,
        "dpo_pref_acc": 0.0,
    }

    try:
        trainable_params = [p for p in model.parameters() if p.requires_grad]

        # 3A. Verifiable GRPO
        if grpo_steps > 0:
            task_pool = GSM8KTaskPool(Path(data_dir) / "gsm8k_train.jsonl")
            grpo_opt = torch.optim.AdamW(trainable_params, lr=grpo_lr, weight_decay=1e-4)
            bar = LiveProgressBar("VERIFIABLE GRPO", total=grpo_steps)
            updates, total_pass, total_roll, total_kl = 0, 0, 0, 0.0

            print(
                f"\n[SOMA v4.5 | Stage 3A Verifiable GRPO] steps={grpo_steps} | group={grpo_group} | "
                f"loops={eff_loops} | kl_beta={grpo_kl_beta:.2f} | engram_tables=FROZEN | gsm8k={len(task_pool):,}",
                flush=True,
            )
            for g_step in range(1, grpo_steps + 1):
                task = task_pool.sample(rng)
                p_ids = tokenizer.format_chat_prompt(
                    task.messages,
                    context=task.context,
                    max_prompt_tokens=model.cfg.max_seq_len - 112,
                )
                rewards: List[float] = []
                seqs: List[List[int]] = []
                g_pass = 0

                for r_i in range(max(2, int(grpo_group))):
                    temp_r = 0.55 + 0.12 * (r_i % 3)
                    gen = model.generate(
                        prompt_ids=p_ids,
                        max_new_tokens=96,
                        loops=eff_loops,
                        temperature=temp_r,
                        top_p=0.92,
                        think_mode="auto",
                        stop_ids=(eos_id, end_id),
                        pad_id=pad_id,
                    )
                    pred_txt = tokenizer.decode(gen["gen_ids"], skip_special=True)
                    ok, score = verify_reasoning_answer(pred_txt, task)
                    fp_r = float(gen.get("fp_residual", 0.05))
                    rew = float(score) + (0.05 * max(0.0, 1.0 - fp_r / 0.10) if ok else 0.0)
                    rewards.append(rew)
                    if ok:
                        g_pass += 1
                        total_pass += 1
                    total_roll += 1
                    tail = [end_id, eos_id] if gen.get("ended_naturally", False) else []
                    seqs.append((p_ids + list(gen["gen_ids"]) + tail)[: model.cfg.max_seq_len])

                rew_t = torch.tensor(rewards, dtype=torch.float32, device=runtime.device)
                std_r = float(rew_t.std(unbiased=False).item())
                if std_r >= 1e-4 and 0 < g_pass < len(rewards):
                    adv = ((rew_t - rew_t.mean()) / (std_r + 1e-4)).clamp(-2.5, 2.5)
                    max_l = max(len(s) for s in seqs)
                    if max_l > len(p_ids) + 1:
                        full_t = torch.tensor(
                            [s + [pad_id] * (max_l - len(s)) for s in seqs],
                            dtype=torch.long,
                            device=runtime.device,
                        )
                        pl_t = torch.full((len(seqs),), len(p_ids), dtype=torch.long, device=runtime.device)

                        with torch.no_grad():
                            with autocast_context(runtime):
                                _, _, _, ref_tok_lp, _ = ref_model.compute_response_log_probs(
                                    full_t, pl_t, pad_id=pad_id, loops=eff_loops
                                )

                        model.train()
                        grpo_opt.zero_grad(set_to_none=True)
                        with autocast_context(runtime):
                            seq_lp_mean, _, mean_ent, tok_lp, resp_mask = model.compute_response_log_probs(
                                full_t, pl_t, pad_id=pad_id, loops=eff_loops
                            )
                            log_ratio = (ref_tok_lp.detach() - tok_lp).clamp(-4.0, 4.0)
                            k3_kl = torch.exp(log_ratio) - log_ratio - 1.0
                            kl_loss = (k3_kl * resp_mask).sum() / resp_mask.sum().clamp(min=1.0)
                            loss = -(adv.detach() * seq_lp_mean).mean() + float(grpo_kl_beta) * kl_loss - 0.005 * mean_ent

                        kl_val = float(kl_loss.item())
                        if math.isfinite(kl_val) and kl_val <= 1.5:
                            scaler.scale(loss).backward()
                            scaler.unscale_(grpo_opt)
                            nn.utils.clip_grad_norm_(trainable_params, 0.5)
                            scaler.step(grpo_opt)
                            scaler.update()
                            updates += 1
                            total_kl += kl_val

                bar.update(
                    g_step,
                    info=f"upd={updates} pass={100.0 * total_pass / max(total_roll, 1):.1f}% kl={total_kl / max(updates, 1):.3f}",
                )
            bar.close(keep_final=True)
            results["grpo_updates"] = updates
            results["grpo_pass_rate"] = round(total_pass / max(total_roll, 1), 4)
            results["grpo_mean_kl"] = round(total_kl / max(updates, 1), 4)

            ref_model.load_state_dict(model.state_dict(), strict=True)
            ref_model.eval()

        # 3B. Exact Sum-Margin RPO-Stabilized DPO (Supports Epochs or Steps)
        if dpo_steps > 0 or dpo_epochs > 0.0:
            dpo_loader = DPOPreferenceLoader(
                Path(data_dir) / "dpo_pairs.jsonl", tokenizer, max_seq_len=model.cfg.max_seq_len
            )
            if len(dpo_loader) > 0:
                dpo_spe = max(1, math.ceil(len(dpo_loader) / float(max(1, dpo_batch_size))))
                eff_dpo_steps = max(1, int(round(float(dpo_epochs) * dpo_spe))) if dpo_epochs > 0.0 else int(dpo_steps)
                dpo_opt = torch.optim.AdamW(trainable_params, lr=dpo_lr, weight_decay=1e-4)
                bar = LiveProgressBar("DPO ALIGN", total=eff_dpo_steps)
                acc_tot, loss_tot = 0.0, 0.0
                print(
                    f"\n[SOMA v4.5 | Stage 3B DPO Alignment] {eff_dpo_steps:,} steps "
                    f"({eff_dpo_steps / dpo_spe:.2f} epochs @ {dpo_spe:,} steps/epoch) | "
                    f"pairs={len(dpo_loader):,} | beta={dpo_beta:.2f}",
                    flush=True,
                )
                for d_step in range(1, eff_dpo_steps + 1):
                    batch = dpo_loader.sample_batch(dpo_batch_size, runtime.device, rng, without_replacement=True)
                    assert batch is not None
                    pl, c_ids, r_ids = batch["prompt_lens"], batch["chosen_ids"], batch["rejected_ids"]

                    with torch.no_grad():
                        with autocast_context(runtime):
                            _, ref_c_sum, _, _, _ = ref_model.compute_response_log_probs(
                                c_ids, pl, pad_id=pad_id, loops=eff_loops
                            )
                            _, ref_r_sum, _, _, _ = ref_model.compute_response_log_probs(
                                r_ids, pl, pad_id=pad_id, loops=eff_loops
                            )

                    model.train()
                    dpo_opt.zero_grad(set_to_none=True)
                    with autocast_context(runtime):
                        pi_c_mean, pi_c_sum, _, _, _ = model.compute_response_log_probs(
                            c_ids, pl, pad_id=pad_id, loops=eff_loops
                        )
                        _, pi_r_sum, _, _, _ = model.compute_response_log_probs(
                            r_ids, pl, pad_id=pad_id, loops=eff_loops
                        )
                        margin = float(dpo_beta) * (
                            (pi_c_sum - ref_c_sum.detach()) - (pi_r_sum - ref_r_sum.detach())
                        )
                        dpo_loss = (-F.logsigmoid(margin)).mean() + 0.10 * (-pi_c_mean.mean())

                    scaler.scale(dpo_loss).backward()
                    scaler.unscale_(dpo_opt)
                    nn.utils.clip_grad_norm_(trainable_params, 0.5)
                    scaler.step(dpo_opt)
                    scaler.update()

                    acc_tot += float((margin > 0).float().mean().item())
                    loss_tot += float(dpo_loss.item())
                    bar.update(
                        d_step,
                        info=f"ep={d_step / dpo_spe:.2f} loss={loss_tot / d_step:.3f} pref_acc={100.0 * acc_tot / d_step:.1f}%",
                    )
                bar.close(keep_final=True)
                results["dpo_steps"] = eff_dpo_steps
                results["dpo_epochs"] = round(eff_dpo_steps / float(dpo_spe), 3)
                results["dpo_pref_acc"] = round(acc_tot / max(eff_dpo_steps, 1), 4)
            else:
                print("[SOMA v4.5 | Stage 3B DPO] Skipped (no dpo_pairs.jsonl found).", flush=True)
    finally:
        for p, flag in engram_grad_flags:
            p.requires_grad_(flag)
        _restore_stochasticity(model, saved_stoch)
        del ref_model
        if runtime.mode == "cuda":
            torch.cuda.empty_cache()

    save_checkpoint(model, run_dir, tokenizer=tokenizer, meta={"stage": "align_rl", **results})
    return results