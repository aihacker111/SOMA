"""3-Loop Baldwin Cortical Trainer for SOMA v4:
  - Loop 1 (`run_pretrain`): Embryonic Predictive Learning on 1 Stem Cell C_0 (`smollm-corpus`, Muon + WSD, 3 losses).
  - Loop 2 (`run_evolution`): Cortical Morphogenesis `1 -> 8` Differentiated Cells (`smol-smoltalk`, Tournament
    Mitosis + NCA Replay Pool + Outer-Loop Antithetic ES on low-dim Cortical Genome + ATP Apoptosis/Rebirth, 4 losses).
  - Loop 3 (`run_align_rl`): Verifiable Reasoning GRPO (100% objective ground truth, exact Step-0 kl==0.0!)
    + RPO-Stabilized DPO (`ultrafeedback_binarized`) for warm, concise, human-aligned dialogue!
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
from .muon import build_hybrid_muon_optimizer, set_hybrid_muon_lr, sync_hybrid_muon_optimizer
from .progress import LiveProgressBar
from .tokenizer import SingleDigitBPETokenizer


def _wsd_lr_multiplier(step: int, total_steps: int, warmup_steps: int) -> float:
    """Warmup -> Stable (to 80%) -> 20% Cosine Decay (MiniCPM / SmolLM2 standard)."""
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
    # BF16 needs no loss scaling; only enable GradScaler for CUDA FP16!
    use_scaler = runtime.use_amp and runtime.mode == "cuda" and runtime.amp_dtype == torch.float16
    return torch.amp.GradScaler("cuda", enabled=use_scaler)


def _sample_train_loops(model: SOMAOrganism, rng: random.Random) -> int:
    """30% short full-BPTT steps (zero truncation bias!) + 70% deep equilibrium steps."""
    lo = max(2, int(model.cfg.min_train_loops))
    hi = max(lo, int(model.cfg.max_train_loops))
    if rng.random() < 0.30:
        return rng.randint(lo, min(hi, max(lo, int(model.cfg.bptt_loops) + 2)))
    return rng.randint(lo, hi)


def _compute_differential_lr_scales(
    model: SOMAOrganism,
    mother_lr_scale: float,
    shell_lr_scale: float,
) -> Dict[int, float]:
    """Protect pretrained English shell & Mother DNA while letting daughters & cortical diffusion run at 1.0x LR."""
    scales: Dict[int, float] = {}
    shell_prefs = ("tok_emb.", "emb_proj.", "prelude.", "coda.", "final_norm.")
    mother_prefs = ("core_layers.", "loop_norm.", "input_inject.", "inject_norm.", "anchor_gate", "hyp_proj.", "hyp_norm.", "hyp_gate", "out_gate")
    for name, p in model.named_parameters():
        if any(name.startswith(pr) for pr in shell_prefs):
            scales[id(p)] = float(shell_lr_scale)
        elif any(name.startswith(pr) for pr in mother_prefs):
            scales[id(p)] = float(mother_lr_scale)
        else:
            scales[id(p)] = 1.0
    return scales


# ---------------------------------------------------------------------------
# LOOP 1: Embryonic Predictive Learning (1 Stem Cell C_0)
# ---------------------------------------------------------------------------

def run_pretrain(
    model: SOMAOrganism,
    tokenizer: SingleDigitBPETokenizer,
    data_dir: Path,
    run_dir: Path,
    runtime: RuntimeDevice,
    steps: int = 12000,
    batch_size: int = 64,
    grad_accum: int = 2,
    seq_len: int = 512,
    lr: float = 2.5e-3,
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

    tr_loader = PretrainMemmapLoader(Path(data_dir) / "pretrain_train.bin", runtime.device, preload_gpu=preload_gpu)
    va_loader = PretrainMemmapLoader(Path(data_dir) / "pretrain_val.bin", runtime.device, preload_gpu=preload_gpu)
    eff_seq = min(int(seq_len), int(model.cfg.max_seq_len), max(16, tr_loader.num_tokens - 2))

    opt = build_hybrid_muon_optimizer(model.named_parameters(), base_lr=lr, muon_lr_mult=1.0, weight_decay=0.04)
    scaler = _make_scaler(runtime)
    if use_compile and runtime.mode == "cuda":
        # Compile fixed-shape core blocks individually (avoids Dynamo recompilation across variable `step_loops`!)
        model.prelude = torch.compile(model.prelude)  # type: ignore[assignment]
        model.coda = torch.compile(model.coda)  # type: ignore[assignment]
        for idx in range(len(model.core_layers)):
            model.core_layers[idx] = torch.compile(model.core_layers[idx])  # type: ignore[assignment]
        print("[SOMA v4] Enabled block-level torch.compile on CUDA (zero loop-count recompiles).", flush=True)

    pb = model.parameter_breakdown()
    print(
        f"\n[SOMA v4 | Stage 1 Embryo Pretrain] Device={runtime.description} | "
        f"K={model.num_cells} cell | {pb['total_params']:,} params (8-cell cap={pb['projected_max_cells_params']:,}) | "
        f"train_toks={tr_loader.num_tokens:,} | seq={eff_seq} | bs={batch_size}x{grad_accum}",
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
        step_loops_used = 0
        for _ in range(max(1, int(grad_accum))):
            inp, tgt = tr_loader.sample_batch(batch_size, eff_seq, rng)
            step_loops = _sample_train_loops(model, rng)
            step_loops_used = step_loops
            with autocast_context(runtime):
                out = model(inp, target_ids=tgt, loops=step_loops, pad_id=tokenizer.PAD_ID)
                assert out.lm_loss is not None and out.eq_loss is not None and out.exit_ent_loss is not None
                loss = (out.lm_loss + 0.05 * out.eq_loss + 0.02 * out.exit_ent_loss) / float(max(1, grad_accum))
            scaler.scale(loss).backward()
            step_lm_acc += float(out.final_lm_loss.item()) / float(max(1, grad_accum))
            step_fp_acc += float(out.fp_residual) / float(max(1, grad_accum))

        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        last_lm = step_lm_acc

        is_eval = (step == 1) or (step % max(1, eval_every) == 0) or (step == steps)
        if is_eval:
            model.eval()
            val_tot = 0.0
            n_val = 4
            with torch.no_grad():
                for _ in range(n_val):
                    vi, vt = va_loader.sample_batch(min(batch_size, 32), eff_seq, rng)
                    with autocast_context(runtime):
                        vo = model(vi, target_ids=vt, loops=model.cfg.default_loops, init_noise_std=0.0, pad_id=tokenizer.PAD_ID)
                    val_tot += float(vo.final_lm_loss.item()) if vo.final_lm_loss is not None else 10.0
            last_val = val_tot / float(n_val)
            ppl = math.exp(min(last_val, 20.0))
            rec = {
                "step": step,
                "lr": round(lr * mult, 6),
                "train_lm": round(last_lm, 4),
                "val_lm": round(last_val, 4),
                "val_ppl": round(ppl, 2),
                "fp_residual": round(step_fp_acc, 4),
                "tokens_seen": step * batch_size * max(1, grad_accum) * eff_seq,
            }
            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec) + "\n")
            bar.clear()
            print(
                f"  step {step:5d}/{steps} | lm={last_lm:.4f} | val_lm={last_val:.4f} (ppl={ppl:.2f}) | "
                f"fp_res={step_fp_acc:.4f} | lr={lr * mult:.5f}",
                flush=True,
            )
            if last_val < best_val:
                best_val = last_val
                save_checkpoint(model, run_dir / "best", tokenizer=tokenizer, meta={"stage": "pretrain", "step": step, "val_lm": round(last_val, 4)})
                save_checkpoint(model, run_dir, tokenizer=tokenizer, meta={"stage": "pretrain", "step": step, "val_lm": round(last_val, 4)})
        elif save_every > 0 and step % save_every == 0:
            save_checkpoint(model, run_dir, tokenizer=tokenizer, meta={"stage": "pretrain", "step": step, "val_lm": round(last_val, 4)})

        bar.update(step, info=f"lm={last_lm:.3f} val={last_val:.3f} fp={step_fp_acc:.3f} L={step_loops_used}")

    bar.close(keep_final=False)
    save_checkpoint(model, run_dir, tokenizer=tokenizer, meta={"stage": "pretrain", "step": steps, "val_lm": round(last_val, 4)})
    return {"train_lm": last_lm, "val_lm": last_val, "best_val_lm": best_val}


# ---------------------------------------------------------------------------
# LOOP 2: Cortical Morphogenesis & Outer-Loop Evolution (1 -> 8 Differentiated Cells)
# ---------------------------------------------------------------------------

def run_evolution(
    model: SOMAOrganism,
    tokenizer: SingleDigitBPETokenizer,
    data_dir: Path,
    run_dir: Path,
    runtime: RuntimeDevice,
    steps: int = 8000,
    batch_size: int = 16,
    grad_accum: int = 2,
    lr: float = 6.0e-4,
    mother_lr_scale: float = 0.35,
    shell_lr_scale: float = 0.45,
    target_cells: int = 8,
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

    sft_tr = SFTConversationLoader(Path(data_dir) / "sft_train.jsonl", tokenizer, max_seq_len=model.cfg.max_seq_len, include_verifiable_mix=0.14)
    sft_va = SFTConversationLoader(Path(data_dir) / "sft_val.jsonl", tokenizer, max_seq_len=model.cfg.max_seq_len, include_verifiable_mix=0.10)

    # Elastic Homeostatic Anchor on pretrained Mother DNA (prevents catastrophic English forgetting!)
    anchor_pairs: List[Tuple[nn.Parameter, torch.Tensor]] = [
        (p, p.detach().clone())
        for name, p in model.named_parameters()
        if name.startswith("core_layers.") and p.ndim >= 2
    ]

    lr_scales = _compute_differential_lr_scales(model, mother_lr_scale=mother_lr_scale, shell_lr_scale=shell_lr_scale)
    opt = build_hybrid_muon_optimizer(model.named_parameters(), base_lr=lr, muon_lr_mult=0.5, weight_decay=0.02, group_lr_scales=lr_scales)
    scaler = _make_scaler(runtime)
    replay_pool = CorticalReplayPool(capacity=64, max_age=4)
    evo_engine = CorticalEvolutionEngine(runtime=runtime, seed=seed)

    # Schedule progressive Developmental Mitosis across first 40% so all K cells mature together!
    goal_k = min(max(int(target_cells), model.num_cells), int(model.cfg.max_cells))
    needed_buds = max(0, goal_k - model.num_cells)
    mitosis_steps: List[int] = []
    if needed_buds > 0:
        usable = max(needed_buds, int(steps * 0.40))
        stride = usable / float(needed_buds)
        mitosis_steps = [max(1, int(round((i + 0.5) * stride))) for i in range(needed_buds)]
    next_mit_i = 0

    eff_accum = max(1, int(grad_accum))
    pb = model.parameter_breakdown()
    print(
        f"\n[SOMA v4 | Stage 2 Cortical Morphogenesis + Evolution] Device={runtime.description} | "
        f"Cells: {model.num_cells} -> {goal_k} | params={pb['total_params']:,} -> {pb['projected_max_cells_params']:,} | "
        f"bs={batch_size}x{eff_accum} (grad_ckpt={bool(model.cfg.grad_checkpoint)}) | "
        f"sft_train={len(sft_tr):,} convs | sft_val={len(sft_va):,} convs",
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
        last_alive_w = None
        last_mi_xc = 0.0
        for acc_i in range(eff_accum):
            replay_b = None
            if acc_i == 0 and replay_every > 0 and (step % replay_every == 0):
                replay_b = replay_pool.sample(min(batch_size, 16), model.num_cells, runtime.device, rng, pad_id=tokenizer.PAD_ID)

            if replay_b is not None:
                inp = replay_b["input_ids"]
                tgt = replay_b["target_ids"]
                init_st = replay_b["init_streams"]
            else:
                inp, tgt = sft_tr.sample_batch(batch_size, runtime.device, rng)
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
                assert out.lm_loss is not None and out.eq_loss is not None and out.diff_loss is not None and out.exit_ent_loss is not None
                # ONLY 4 CLEAN MATHEMATICAL LOSSES (+ gentle elastic Mother protection)!
                total_loss = out.lm_loss + 0.05 * out.eq_loss + 0.12 * out.diff_loss + 0.02 * out.exit_ent_loss
                if anchor_pairs and acc_i == 0:
                    anc_pen = torch.zeros((), device=runtime.device, dtype=total_loss.dtype)
                    for p_cur, p_ref in anchor_pairs:
                        anc_pen = anc_pen + (p_cur - p_ref).float().pow(2).mean().to(total_loss.dtype)
                    total_loss = total_loss + (0.03 / float(len(anchor_pairs))) * anc_pen
                total_loss = total_loss / float(eff_accum)

            scaler.scale(total_loss).backward()
            step_lm_acc += (
                float(out.final_lm_loss.item()) if out.final_lm_loss is not None else float(out.lm_loss.item())
            ) / float(eff_accum)
            last_alive_w = out.alive_weights
            last_mi_xc = float(out.mi_xc)
            if replay_b is None and acc_i == 0 and out.streams_out is not None:
                replay_pool.push(inp, tgt, out.streams_out, max_store=4)

        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        last_lm = step_lm_acc

        # Biological ATP Metabolism & Periodic Apoptosis -> Rebirth
        allow_apop = apoptosis_every > 0 and (step % apoptosis_every == 0) and (step > steps * 0.45)
        apop_rep = evo_engine.step_metabolism_and_apoptosis(model, last_alive_w, last_lm, allow_apoptosis=allow_apop)
        if apop_rep is not None:
            bar.clear()
            print(f"  >>> [APOPTOSIS -> REBIRTH] {apop_rep.details}", flush=True)

        # Progressive Tournament Mitosis (1 -> 2 -> ... -> K differentiated cells!)
        while next_mit_i < len(mitosis_steps) and step >= mitosis_steps[next_mit_i] and model.num_cells < goal_k:
            bar.clear()
            next_mit_i += 1
            vi, vt = sft_va.sample_batch(min(batch_size, 12), runtime.device, rng)
            new_cid, mit_rep = evo_engine.tournament_mitosis(
                model,
                vi,
                vt,
                loops=model.cfg.default_loops,
                num_candidates=tournament_candidates,
            )
            lr_scales = _compute_differential_lr_scales(model, mother_lr_scale=mother_lr_scale, shell_lr_scale=shell_lr_scale)
            sync_hybrid_muon_optimizer(
                opt,
                model.named_parameters(),
                base_lr=lr * mult,
                muon_lr_mult=0.5,
                weight_decay=0.02,
                group_lr_scales=lr_scales,
                param_remap=model._last_bud_remap,
            )
            model._last_bud_remap = []
            if runtime.mode == "cuda":
                torch.cuda.empty_cache()
            save_checkpoint(model, run_dir, tokenizer=tokenizer, meta={"stage": "evolve", "step": step, "num_cells": model.num_cells})
            print(
                f"  >>> [MITOSIS {model.num_cells}/{goal_k}] {mit_rep.details} | "
                f"fit: {mit_rep.fitness_before:.4f} -> {mit_rep.fitness_after:.4f} | "
                f"params={model.count_parameters():,}",
                flush=True,
            )

        # Backprop-Free Outer-Loop Evolution (Antithetic NES on low-dim Cortical Genome!)
        if es_every > 0 and (step % es_every == 0) and model.num_cells >= 2:
            bar.clear()
            vi, vt = sft_va.sample_batch(min(batch_size, 12), runtime.device, rng)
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
            val_tot, mid_tot, fp_tot, mi_tot = 0.0, 0.0, 0.0, 0.0
            n_v = 3
            with torch.no_grad():
                for _ in range(n_v):
                    vi, vt = sft_va.sample_batch(min(batch_size, 16), runtime.device, rng)
                    with autocast_context(runtime):
                        vo = model(vi, target_ids=vt, loops=model.cfg.default_loops, init_noise_std=0.0, pad_id=tokenizer.PAD_ID)
                    val_tot += float(vo.final_lm_loss.item()) if vo.final_lm_loss is not None else 10.0
                    mid_tot += float(vo.mid_lm_loss.item()) if vo.mid_lm_loss is not None else 10.0
                    fp_tot += float(vo.fp_residual)
                    mi_tot += float(vo.mi_xc)
            last_val = val_tot / float(n_v)
            shares = [round(float(v), 3) for v in model.cell_alive_ema.detach().cpu().tolist()]
            atps = [round(float(v), 2) for v in model.cell_atp.detach().cpu().tolist()]
            rec = {
                "step": step,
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
                f"  step {step:5d}/{steps} | K={model.num_cells} | lm={last_lm:.4f} | "
                f"val_lm={last_val:.4f} (mid={mid_tot/n_v:.4f}) | fp={fp_tot/n_v:.4f} | "
                f"I(X;C)={mi_tot/n_v:.3f} | alive={shares}",
                flush=True,
            )
            if last_val < best_val and model.num_cells == goal_k:
                best_val = last_val
                save_checkpoint(model, run_dir / "best", tokenizer=tokenizer, meta={"stage": "evolve", "step": step, "val_lm": round(last_val, 4)})
                save_checkpoint(model, run_dir, tokenizer=tokenizer, meta={"stage": "evolve", "step": step, "val_lm": round(last_val, 4)})
        elif save_every > 0 and step % save_every == 0:
            save_checkpoint(model, run_dir, tokenizer=tokenizer, meta={"stage": "evolve", "step": step, "val_lm": round(last_val, 4), "num_cells": model.num_cells})

        bar.update(step, info=f"K={model.num_cells} lm={last_lm:.3f} val={last_val:.3f} I={last_mi_xc:.2f}")

    bar.close(keep_final=False)
    save_checkpoint(model, run_dir, tokenizer=tokenizer, meta={"stage": "evolve", "step": steps, "val_lm": round(last_val, 4), "es_commits": es_commits})
    return {"train_lm": last_lm, "val_lm": last_val, "num_cells": model.num_cells, "es_commits": es_commits}


# ---------------------------------------------------------------------------
# LOOP 3: Verifiable Reasoning GRPO + RPO-Stabilized DPO Alignment
# ---------------------------------------------------------------------------

def _set_deterministic_alignment(model: SOMAOrganism) -> Tuple[float, float, float, float]:
    """Save and zero all stochasticity so `model.train()` matches `ref_model.eval()` bit-for-bit (`kl == 0.0`!)."""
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
    dpo_batch_size: int = 16,
    dpo_lr: float = 3.0e-5,
    dpo_beta: float = 0.12,
    loops: Optional[int] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Phase 3 Biological RL Alignment:
      - 3A. Verifiable GRPO: 100% objective programmatic verifier (GSM8K + VarTrack + Arithmetic + Logic + Grounded <CTX>),
            exact deterministic Step-0 alignment (`kl == 0.0000`), Schulman k3 KL + safety skip (`kl <= 1.5`).
      - 3B. RPO-Stabilized DPO: `ultrafeedback_binarized` preference pairs for natural, warm, context-faithful dialogue!
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    model.to(runtime.device)
    eff_loops = int(loops if loops is not None else model.cfg.default_loops)
    pad_id = tokenizer.PAD_ID
    eos_id = tokenizer.EOS_ID
    end_id = tokenizer.END_ID

    saved_stoch = _set_deterministic_alignment(model)
    ref_model = copy.deepcopy(model).to(runtime.device).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    scaler = _make_scaler(runtime)
    results: Dict[str, Any] = {"grpo_updates": 0, "grpo_pass_rate": 0.0, "grpo_mean_kl": 0.0, "dpo_steps": 0, "dpo_pref_acc": 0.0}

    try:
        # --- 3A. Verifiable GRPO on Exact Reasoning Tasks ---
        if grpo_steps > 0:
            task_pool = GSM8KTaskPool(Path(data_dir) / "gsm8k_train.jsonl")
            grpo_opt = torch.optim.AdamW(model.parameters(), lr=grpo_lr, weight_decay=1e-4)
            bar = LiveProgressBar("VERIFIABLE GRPO", total=grpo_steps)
            updates, total_pass, total_roll, total_kl = 0, 0, 0, 0.0

            print(
                f"\n[SOMA v4 | Stage 3A Verifiable GRPO] steps={grpo_steps} | group={grpo_group} | "
                f"loops={eff_loops} | kl_beta={grpo_kl_beta:.2f} | gsm8k_pool={len(task_pool):,}",
                flush=True,
            )
            for g_step in range(1, grpo_steps + 1):
                task = task_pool.sample(rng)
                p_ids = tokenizer.format_chat_prompt(task.messages, context=task.context, max_prompt_tokens=model.cfg.max_seq_len - 96)
                rewards: List[float] = []
                seqs: List[List[int]] = []
                g_pass = 0

                for r_i in range(max(2, int(grpo_group))):
                    temp_r = 0.55 + 0.12 * (r_i % 3)
                    gen = model.generate(
                        prompt_ids=p_ids,
                        max_new_tokens=88,
                        loops=eff_loops,
                        temperature=temp_r,
                        top_p=0.92,
                        stop_ids=(eos_id, end_id),
                        pad_id=pad_id,
                    )
                    pred_txt = tokenizer.decode(gen["gen_ids"], skip_special=True)
                    ok, score = verify_reasoning_answer(pred_txt, task)
                    fp_r = float(gen.get("fp_residual", 0.05))
                    # Exact objective reward + tiny EqR tightness bonus ONLY when answer is verified!
                    rew = float(score) + (0.08 * max(0.0, 1.0 - fp_r / 0.10) if ok else 0.0)
                    rewards.append(rew)
                    if ok:
                        g_pass += 1
                        total_pass += 1
                    total_roll += 1
                    seqs.append((p_ids + list(gen["gen_ids"]) + [end_id, eos_id])[: model.cfg.max_seq_len])

                rew_t = torch.tensor(rewards, dtype=torch.float32, device=runtime.device)
                std_r = float(rew_t.std(unbiased=False).item())
                if std_r >= 1e-4 and g_pass > 0:
                    adv = ((rew_t - rew_t.mean()) / (std_r + 1e-4)).clamp(-2.5, 2.5)
                    max_l = max(len(s) for s in seqs)
                    if max_l > len(p_ids) + 1:
                        full_t = torch.tensor([s + [pad_id] * (max_l - len(s)) for s in seqs], dtype=torch.long, device=runtime.device)
                        pl_t = torch.full((len(seqs),), len(p_ids), dtype=torch.long, device=runtime.device)

                        with torch.no_grad():
                            with autocast_context(runtime):
                                _, _, ref_tok_lp, _ = ref_model.compute_response_log_probs(full_t, pl_t, pad_id=pad_id, loops=eff_loops)

                        model.train()
                        grpo_opt.zero_grad(set_to_none=True)
                        with autocast_context(runtime):
                            seq_lp, mean_ent, tok_lp, resp_mask = model.compute_response_log_probs(full_t, pl_t, pad_id=pad_id, loops=eff_loops)
                            log_ratio = (ref_tok_lp.detach() - tok_lp).clamp(-4.0, 4.0)
                            k3_kl = (torch.exp(log_ratio) - log_ratio - 1.0)
                            kl_loss = (k3_kl * resp_mask).sum() / resp_mask.sum().clamp(min=1.0)
                            loss = -(adv.detach() * seq_lp).mean() + float(grpo_kl_beta) * kl_loss - 0.005 * mean_ent

                        kl_val = float(kl_loss.item())
                        if math.isfinite(kl_val) and kl_val <= 1.5:
                            scaler.scale(loss).backward()
                            scaler.unscale_(grpo_opt)
                            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                            scaler.step(grpo_opt)
                            scaler.update()
                            updates += 1
                            total_kl += kl_val

                bar.update(
                    g_step,
                    info=f"upd={updates} pass={100.0*total_pass/max(total_roll,1):.1f}% kl={total_kl/max(updates,1):.3f}",
                )
            bar.close(keep_final=True)
            results["grpo_updates"] = updates
            results["grpo_pass_rate"] = round(total_pass / max(total_roll, 1), 4)
            results["grpo_mean_kl"] = round(total_kl / max(updates, 1), 4)

            # Refresh reference snapshot cleanly before DPO so DPO anchors against post-GRPO policy!
            ref_model.load_state_dict(model.state_dict(), strict=True)
            ref_model.eval()

        # --- 3B. RPO-Stabilized DPO on `ultrafeedback_binarized` ---
        if dpo_steps > 0:
            dpo_loader = DPOPreferenceLoader(Path(data_dir) / "dpo_pairs.jsonl", tokenizer, max_seq_len=model.cfg.max_seq_len)
            if len(dpo_loader) > 0:
                dpo_opt = torch.optim.AdamW(model.parameters(), lr=dpo_lr, weight_decay=1e-4)
                bar = LiveProgressBar("DPO ALIGN", total=dpo_steps)
                acc_tot, loss_tot = 0.0, 0.0
                print(
                    f"\n[SOMA v4 | Stage 3B DPO Alignment] steps={dpo_steps} | pairs={len(dpo_loader):,} | beta={dpo_beta:.2f}",
                    flush=True,
                )
                for d_step in range(1, dpo_steps + 1):
                    batch = dpo_loader.sample_batch(dpo_batch_size, runtime.device, rng)
                    assert batch is not None
                    pl = batch["prompt_lens"]
                    c_ids = batch["chosen_ids"]
                    r_ids = batch["rejected_ids"]

                    with torch.no_grad():
                        with autocast_context(runtime):
                            ref_c, _, _, _ = ref_model.compute_response_log_probs(c_ids, pl, pad_id=pad_id, loops=eff_loops)
                            ref_r, _, _, _ = ref_model.compute_response_log_probs(r_ids, pl, pad_id=pad_id, loops=eff_loops)

                    model.train()
                    dpo_opt.zero_grad(set_to_none=True)
                    with autocast_context(runtime):
                        pi_c, _, _, _ = model.compute_response_log_probs(c_ids, pl, pad_id=pad_id, loops=eff_loops)
                        pi_r, _, _, _ = model.compute_response_log_probs(r_ids, pl, pad_id=pad_id, loops=eff_loops)
                        margin = float(dpo_beta) * ((pi_c - ref_c.detach()) - (pi_r - ref_r.detach()))
                        # RPO-stabilized DPO: preserves chosen English fluency while sharpening preference margin!
                        dpo_loss = (-F.logsigmoid(margin)).mean() + 0.10 * (-pi_c.mean())

                    scaler.scale(dpo_loss).backward()
                    scaler.unscale_(dpo_opt)
                    nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    scaler.step(dpo_opt)
                    scaler.update()

                    pref_acc = float((margin > 0).float().mean().item())
                    acc_tot += pref_acc
                    loss_tot += float(dpo_loss.item())
                    bar.update(d_step, info=f"loss={loss_tot/d_step:.3f} pref_acc={100.0*acc_tot/d_step:.1f}%")
                bar.close(keep_final=True)
                results["dpo_steps"] = dpo_steps
                results["dpo_pref_acc"] = round(acc_tot / max(dpo_steps, 1), 4)
            else:
                print("[SOMA v4 | Stage 3B DPO] Skipped (no dpo_pairs.jsonl found in data_dir).", flush=True)
    finally:
        _restore_stochasticity(model, saved_stoch)
        del ref_model
        if runtime.mode == "cuda":
            torch.cuda.empty_cache()

    save_checkpoint(model, run_dir, tokenizer=tokenizer, meta={"stage": "align_rl", **results})
    return results
