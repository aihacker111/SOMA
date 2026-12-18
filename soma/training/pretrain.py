"""Stage 1: the stem cell learns language, and learns to use its memory across window boundaries."""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any, Dict

import torch
import torch.nn as nn

from ..core import SOMAOrganism
from ..corpus.loaders import ChatLoader, PretrainLoader, read_jsonl
from ..corpus.prepare import PRETRAIN_TRAIN, PRETRAIN_VAL, SFT_TRAIN, SFT_VAL
from ..corpus.tokenizer import SingleDigitBPETokenizer
from ..utils import LiveProgressBar, RuntimeDevice, autocast_context
from .common import (
    EVAL_SEED, RunRecorder, compile_cortex_blocks, make_scaler, mean, require_finite, resolve_steps, run_batch,
    sample_train_loops, unwrap_compiled_blocks, wsd_multiplier,
)
from .optim import build_optimizer

_EVAL_BATCHES = 4


def _compile_blocks(model: SOMAOrganism) -> None:
    """Compile cortical blocks + memory kernels with static-shape specialization (Stage 1 fixed seq + 8 imprint buckets)."""
    compile_cortex_blocks(model, dynamic=False)


@torch.no_grad()
def evaluate_lm(
    model: SOMAOrganism, loader: PretrainLoader, runtime: RuntimeDevice, batch_size: int
) -> Dict[str, float]:
    """Held-out loss on the same windows, without and with the preceding window in memory."""
    was_training = model.training
    model.eval()
    losses = {}
    for name, with_context in (("val_lm", False), ("val_lm_memory", True)):
        rng = random.Random(EVAL_SEED)
        values = []
        for _ in range(_EVAL_BATCHES):
            batch = loader.random_batch(batch_size, rng, with_context)
            with autocast_context(runtime):
                values.append(float(run_batch(model, batch, packed=True).final_lm_loss))
        losses[name] = mean(values)
    model.train(was_training)
    return losses


def run_pretrain(
    model: SOMAOrganism,
    tokenizer: SingleDigitBPETokenizer,
    data_dir: Path,
    run_dir: Path,
    runtime: RuntimeDevice,
    steps: int = 0,
    epochs: float = 0.0,
    batch_size: int = 32,
    grad_accum: int = 4,
    seq_len: int = 512,
    lr: float = 2.0e-3,
    warmup_steps: int = 400,
    carry_prob: float = 0.5,
    eval_every: int = 500,
    save_every: int = 2000,
    imprint_steps: int = 0,
    imprint_lr: float = 4.0e-4,
    imprint_only: bool = False,
    preload_gpu: bool = False,
    use_compile: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """`carry_prob` is the share of micro-batches that read the preceding window through memory.

    When `imprint_steps > 0`, runs a brief Cold-Start Imprinting phase on the K=1 stem cell at the end of Stage 1
    so the embryo learns `<USER>/<ASST>/<THINK>/<END>` syntax and breaks `pass@4 = 0` before Stage 2 `evolve-rl`.
    Set `imprint_only=True` (with `--init-from`) to run only Stage 1B on top of a saved Stage 1A checkpoint.
    """
    rng = random.Random(seed)
    model.to(runtime.device)
    scaler = make_scaler(runtime)
    scores: Dict[str, float] = {}
    train_lm = 0.0
    ran_steps = 0

    if not imprint_only:
        seq_len = min(seq_len, model.cfg.max_seq_len)
        train = PretrainLoader(Path(data_dir) / PRETRAIN_TRAIN, seq_len, runtime.device, preload_gpu)
        val = PretrainLoader(Path(data_dir) / PRETRAIN_VAL, seq_len, runtime.device, preload_gpu)
        steps_per_epoch = max(1, train.windows_per_epoch // (batch_size * grad_accum))
        ran_steps = resolve_steps(steps, epochs, steps_per_epoch)

        optimizer = build_optimizer(model, lr=lr, weight_decay=0.04)
        print(
            f"\n[SOMA v7 | Stage 1 Embryo] {runtime.description} | K={model.num_cells} | "
            f"{model.count_parameters():,} params\n"
            f"  {ran_steps:,} steps = {ran_steps / steps_per_epoch:.2f} epochs of {train.num_tokens:,} tokens | "
            f"seq={train.seq_len} bs={batch_size}x{grad_accum} carry={carry_prob:.0%}"
            + (f" + {imprint_steps:,} imprint steps" if imprint_steps > 0 else ""),
            flush=True,
        )
        bar = LiveProgressBar("PRETRAIN", total=ran_steps)
        recorder = RunRecorder("pretrain", run_dir, model, tokenizer, bar)
        if use_compile and runtime.mode == "cuda":
            _compile_blocks(model)

        model.train()
        for step in range(1, ran_steps + 1):
            do_eval = step == 1 or step == ran_steps or step % max(1, eval_every) == 0
            step_lr = lr * wsd_multiplier(step, ran_steps, warmup_steps)
            optimizer.set_lr(step_lr)
            optimizer.zero_grad(set_to_none=True)
            lm_values, residuals, surprise = [], [], []
            for _ in range(grad_accum):
                batch = train.next_batch(batch_size, rng, with_context=rng.random() < carry_prob)
                with autocast_context(runtime):
                    out = run_batch(model, batch, packed=True, loops=sample_train_loops(model, rng))
                    loss = out.lm_loss
                    if model.cfg.eq_loss_weight > 0.0:
                        loss = loss + model.cfg.eq_loss_weight * out.eq_loss
                    if model.cfg.exit_ent_weight > 0.0:
                        loss = loss + model.cfg.exit_ent_weight * out.exit_ent_loss
                scaler.scale(loss / grad_accum).backward()
                lm_values.append(out.final_lm_loss.detach())
                if do_eval:
                    residuals.append(out.fp_residual)
                    surprise.append(out.surprise_lr)
            train_lm = float(torch.stack(lm_values).mean().item())
            require_finite(train_lm, step)
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            if do_eval:
                scores = evaluate_lm(model, val, runtime, min(batch_size, 32))
                gain = scores["val_lm"] - scores["val_lm_memory"]
                recorder.log(
                    {
                        "step": step, "epoch": step / steps_per_epoch, "lr": step_lr, "train_lm": train_lm, **scores,
                        "memory_gain": gain, "fp_residual": mean(residuals), "surprise_lr": mean(surprise),
                        "tokens_seen": step * batch_size * grad_accum * train.seq_len,
                    }
                )
                recorder.say(
                    f"step {step:5d}/{ran_steps} | lm={train_lm:.4f} | val={scores['val_lm']:.4f} "
                    f"(ppl={math.exp(min(scores['val_lm'], 20)):.1f}) | memory gain={gain:+.4f} | "
                    f"fp={mean(residuals):.4f} | write={mean(surprise):.3f}"
                )
                recorder.save_if_best(step, mean(scores.values()), **scores)
            if step == ran_steps or (save_every > 0 and step % save_every == 0):
                recorder.save_last(step)
            bar.update(step, info=f"lm={train_lm:.3f} val={scores.get('val_lm', 0.0):.3f}")
        bar.close()
    else:
        imp_dummy_bar = LiveProgressBar("IMPRINT", total=max(1, imprint_steps))
        recorder = RunRecorder("imprint", run_dir, model, tokenizer, imp_dummy_bar)

    imprint_lm = None
    if imprint_steps > 0 and (Path(data_dir) / SFT_TRAIN).exists():
        # Stage 1B uses 8 variable ChatLoader buckets for only ~1,500 short steps: eager BF16 + fused bmm + FlexAttention
        # finishes in ~5 min on H200 without paying 10+ min of Inductor recompilation stalls across buckets.
        unwrap_compiled_blocks(model)
        chat = ChatLoader(read_jsonl(Path(data_dir) / SFT_TRAIN), tokenizer, model.cfg.max_seq_len, task_mix=0.15, recall_mix=0.30)
        imp_opt = build_optimizer(model, lr=imprint_lr, weight_decay=0.02, muon_scale=0.5)
        imp_bs = min(batch_size, 12)
        imp_bar = LiveProgressBar("IMPRINT", total=imprint_steps)
        print(f"\n[SOMA v7 | Stage 1B Cold-Start Imprinting] {imprint_steps:,} steps | K={model.num_cells} | bs={imp_bs}", flush=True)
        model.train()
        for istep in range(1, imprint_steps + 1):
            imp_opt.set_lr(imprint_lr * wsd_multiplier(istep, imprint_steps, warmup=min(50, max(1, imprint_steps // 10))))
            imp_opt.zero_grad(set_to_none=True)
            batch = chat.next_batch(imp_bs, runtime.device, rng, with_context=rng.random() < 0.30)
            with autocast_context(runtime):
                out = run_batch(model, batch, loops=sample_train_loops(model, rng))
                loss = out.lm_loss
            scaler.scale(loss).backward()
            chat.observe_batch_output(batch, out.logits)
            imprint_lm = float(out.final_lm_loss.detach().item())
            require_finite(imprint_lm, ran_steps + istep)
            scaler.unscale_(imp_opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(imp_opt)
            scaler.update()
            imp_bar.update(istep, info=f"imprint_lm={imprint_lm:.3f}")
        imp_bar.close(keep_final=True)
        # Save imprinted embryo as the Stage 1 checkpoint ready for Stage 2 evolve-rl
        recorder._save(recorder.run_dir, ran_steps + imprint_steps, {"imprinted": True, "imprint_lm": round(imprint_lm, 4), **scores})
        recorder.save_last(ran_steps + imprint_steps, imprinted=True)

    return {"train_lm": train_lm, **scores, "best": recorder.best, "steps": ran_steps, "imprint_lm": imprint_lm}