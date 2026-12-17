"""Ablation suite for SOMA v6: LM, cross-window, beyond-window, reasoning (ID/OOD), and Proactive Interference."""

from __future__ import annotations

import json
import random
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from ..core import SOMAConfig, SOMAOrganism
from ..corpus.loaders import PretrainLoader, pad_rows
from ..corpus.prepare import PRETRAIN_TRAIN, PRETRAIN_VAL, load_tokenizer
from ..corpus.tasks import REASONING_CATEGORIES, generate_verifiable_task
from ..corpus.tokenizer import IGNORE_INDEX, SingleDigitBPETokenizer
from ..training.common import EVAL_SEED, mean, require_finite, run_batch, sample_train_loops, wsd_multiplier
from ..training.optim import build_optimizer
from ..utils import LiveProgressBar, RuntimeDevice, autocast_context, set_seed
from .baseline import TransformerBaseline

Model = Union[SOMAOrganism, TransformerBaseline]

VARIANTS: Dict[str, Dict[str, Any]] = {
    "full": {},                                                      # SOMA v6: d=512 4L 8-Col Monarch All-FoX + Parallel SwiGLU/MH-GDAM + Thalamus 256
    "dense_256": {                                                   # Matched ~4.61M dense d=256 baseline (ablate Cortical Columns)
        "d_model": 256, "thalamus_dim": 0, "n_columns": 1, "tract_rank": 0, "ffn_tract_rank": 0,
        "use_column_mix": False, "n_kv_heads": 2, "core_layers": 3, "core_arch": "hybrid", "ffn_type": "sandwich_mh",
        "motor_mlp": 384, "core_mlp": 1024, "core_memories": 2816, "niche_memories": 384, "lens_rank": 24,
    },
    "no_monarch": {"use_column_mix": False},                         # Ablate 0-param 50/50 Monarch association-fiber column mixing
    "no_tracts": {"tract_rank": 0, "ffn_tract_rank": 0},             # Ablate white-matter inter-column tracts
    "hybrid_delta": {"core_arch": "hybrid"},                         # Replace L0/L2 FoX with cortical DeltaNet layers
    "all_selective": {"core_arch": "all_selective"},                 # v5.2 Selective Attention across all 3 core layers
    "all_standard": {"core_arch": "all_standard"},                   # Plain RoPE attention across all 3 core layers
    "swiglu_core": {"ffn_type": "swiglu"},                           # Ablate Parallel MH-GDAM (pure Monarch ColSwiGLU FFNs)
    "sandwich_mh": {"ffn_type": "sandwich_mh", "core_memories": 7168},  # Standalone MH-GDAM in L1 (without parallel SwiGLU)
    "sandwich_lse": {"ffn_type": "sandwich", "dam_mode": "lse"},     # Single-head Hetero-DAM LSE in middle layer
    "lse_only": {"dam_mode": "lse"},                                 # Ablate Epanechnikov LSR2 inside MH-GDAM (pure LSE)
    "lsr_only": {"dam_mode": "lsr"},                                 # Pure Epanechnikov LSR2 inside MH-GDAM
    "no_episodic": {"use_episodic": False},                          # Ablate Key-Value Episodic LSR2 bank
    "no_memory": {"use_fast_weights": False, "use_episodic": False, "use_slots": False},
    "no_branch": {"branch_loops": 0},                                # Disable late-loop morphogenetic branching
    "single_loop": {"default_loops": 1, "min_train_loops": 1, "max_train_loops": 1},
}
BASELINE = "transformer"


def build_variant(name: str, cfg: SOMAConfig) -> Model:
    if name == BASELINE:
        return TransformerBaseline.matching(cfg, SOMAOrganism(cfg).count_parameters())
    overrides = dict(VARIANTS[name])
    if name != "full":
        overrides["param_cap"] = 0
    return SOMAOrganism(replace(cfg, **overrides))


def _compile_model(model: Model) -> None:
    if isinstance(model, TransformerBaseline):
        for i, layer in enumerate(model.layers):
            model.layers[i] = torch.compile(layer)
    else:
        model.memory = torch.compile(model.memory)
        model.motor = torch.compile(model.motor)
        for i, layer in enumerate(model.core_layers):
            model.core_layers[i] = torch.compile(layer)


def _loss(model: Model, batch, loops: Optional[int] = None):
    if isinstance(model, TransformerBaseline):
        inputs, targets = batch.inputs, batch.targets
        if batch.context is not None:
            inputs = torch.cat([batch.context, inputs], dim=1)
            targets = torch.cat([torch.full_like(batch.context, -100), targets], dim=1)
        loss = model(inputs, targets, use_doc_mask=True).final_lm_loss
        return loss, loss
    out = run_batch(model, batch, packed=True, loops=loops)
    objective = out.lm_loss
    if model.cfg.eq_loss_weight > 0.0:
        objective = objective + model.cfg.eq_loss_weight * out.eq_loss
    if model.cfg.exit_ent_weight > 0.0:
        objective = objective + model.cfg.exit_ent_weight * out.exit_ent_loss
    return objective, out.final_lm_loss


@torch.no_grad()
def _evaluate(model: Model, loader: PretrainLoader, runtime: RuntimeDevice, with_context: bool, batches: int) -> float:
    model.eval()
    rng = random.Random(EVAL_SEED)
    values = []
    for _ in range(batches):
        with autocast_context(runtime):
            values.append(float(_loss(model, loader.random_batch(16, rng, with_context))[1]))
    model.train()
    return mean(values)


@torch.no_grad()
def _evaluate_beyond_window(
    model: Model, loader: PretrainLoader, runtime: RuntimeDevice, batches: int, n_ctx_windows: int = 3
) -> Optional[float]:
    seq_len = loader.seq_len
    total_len = (n_ctx_windows + 1) * seq_len
    if loader.num_tokens <= total_len + 2:
        return None
    model.eval()
    rng = random.Random(EVAL_SEED + 77)
    values = []
    for _ in range(batches):
        starts = [rng.randrange(0, loader.num_tokens - total_len - 1) for _ in range(16)]
        span = loader._slice(torch.tensor(starts).numpy(), total_len + 1)
        x_all, y_all = span[:, :-1], span[:, 1:]
        with autocast_context(runtime):
            if isinstance(model, TransformerBaseline):
                loss = model(x_all[:, -seq_len:], y_all[:, -seq_len:], use_doc_mask=True).final_lm_loss
            else:
                state = None
                for w in range(n_ctx_windows):
                    chunk = x_all[:, w * seq_len : (w + 1) * seq_len]
                    state = model.encode_memory(chunk, state, use_doc_mask=True)
                loss = model(
                    x_all[:, -seq_len:], target_ids=y_all[:, -seq_len:], mem_state=state, use_doc_mask=True
                ).final_lm_loss
        values.append(float(loss))
    model.train()
    return mean(values)


@torch.no_grad()
def _evaluate_reasoning(
    model: Model,
    tokenizer: SingleDigitBPETokenizer,
    runtime: RuntimeDevice,
    depth: Tuple[int, int],
    max_len: int,
    loops: Optional[int] = None,
    num_tasks: int = 96,
    seed: int = 999,
    proactive_interference: bool = False,
) -> Optional[float]:
    """Full-trace CE on multi-step tasks; with `proactive_interference=True`, prepends a stale overwriting turn."""
    rng = random.Random(seed)
    rows_x: List[List[int]] = []
    rows_y: List[List[int]] = []
    attempts = 0
    while len(rows_x) < num_tasks and attempts < num_tasks * 4:
        attempts += 1
        cats = ("var_track", "arithmetic") if proactive_interference else REASONING_CATEGORIES
        task = generate_verifiable_task(rng, min_depth=depth[0], max_depth=depth[1], categories=cats)
        prefix_lines = []
        if proactive_interference:
            stale = generate_verifiable_task(rng, category=task.category, min_depth=depth[0], max_depth=depth[1])
            prefix_lines.append(f"Question: {stale.question}\n{stale.reference_trace}\nAnswer: {stale.answer}")
        if task.context:
            prefix_lines.append(task.context)
        prefix_lines.append(f"Question: {task.question}")
        prefix = "\n".join(prefix_lines) + "\n"
        solution = f"{task.reference_trace}\nAnswer: {task.answer}"
        p_ids = [tokenizer.BOS_ID, *tokenizer.encode_raw(prefix)]
        a_ids = [*tokenizer.encode_raw(solution), tokenizer.EOS_ID]
        full = p_ids + a_ids
        if len(full) - 1 > max_len:
            continue
        rows_x.append(full[:-1])
        rows_y.append([IGNORE_INDEX] * (len(p_ids) - 1) + a_ids)
    if not rows_x:
        return None

    model.eval()
    losses = []
    for start in range(0, len(rows_x), 16):
        x = pad_rows(rows_x[start : start + 16], tokenizer.PAD_ID, runtime.device, width=max_len)
        y = pad_rows(rows_y[start : start + 16], IGNORE_INDEX, runtime.device, width=max_len)
        with autocast_context(runtime):
            if isinstance(model, TransformerBaseline):
                out = model(x, y, use_doc_mask=False)
            else:
                out = model(x, target_ids=y, loops=loops, use_doc_mask=False, pad_id=tokenizer.PAD_ID)
        losses.append(float(out.final_lm_loss))
    model.train()
    return mean(losses)


def train_variant(
    name: str, cfg: SOMAConfig, data_dir: Path, runtime: RuntimeDevice, steps: int, batch_size: int, seq_len: int,
    lr: float, carry_prob: float, seed: int, eval_batches: int = 16, use_compile: bool = False,
) -> Dict[str, Any]:
    if use_compile and runtime.mode == "cuda":
        torch._dynamo.reset()
    set_seed(seed)
    model = build_variant(name, cfg).to(runtime.device)
    params = model.count_parameters()
    if use_compile and runtime.mode == "cuda":
        _compile_model(model)

    train = PretrainLoader(Path(data_dir) / PRETRAIN_TRAIN, seq_len, runtime.device)
    val = PretrainLoader(Path(data_dir) / PRETRAIN_VAL, seq_len, runtime.device)
    tokenizer = load_tokenizer(Path(data_dir))
    optimizer = build_optimizer(model, lr=lr)
    data_rng, loop_rng = random.Random(seed), random.Random(seed + 1)
    bar = LiveProgressBar(name, total=steps)

    start = time.perf_counter()
    measured_steps = 0
    model.train()
    for step in range(1, steps + 1):
        if use_compile and step == 3:
            if runtime.mode == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            measured_steps = 0
        optimizer.set_lr(lr * wsd_multiplier(step, steps, warmup=steps // 20))
        batch = train.next_batch(batch_size, data_rng, with_context=data_rng.random() < carry_prob)
        loops = None if isinstance(model, TransformerBaseline) else sample_train_loops(model, loop_rng)
        with autocast_context(runtime):
            objective, lm = _loss(model, batch, loops)
        lm_val = lm.item()
        require_finite(lm_val, step)
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        measured_steps += 1
        bar.update(step, info=f"lm={lm_val:.3f}")
    if runtime.mode == "cuda":
        torch.cuda.synchronize()
    seconds = (time.perf_counter() - start) / max(measured_steps, 1)
    bar.close()

    val_lm = _evaluate(model, val, runtime, False, eval_batches)
    reads_context = (
        isinstance(model, TransformerBaseline)
        or model.cfg.use_fast_weights
        or model.cfg.use_episodic
        or model.cfg.use_slots
    )
    val_ctx = _evaluate(model, val, runtime, True, eval_batches) if reads_context else None
    val_beyond = _evaluate_beyond_window(model, val, runtime, eval_batches) if reads_context else None
    eval_len = min(seq_len, cfg.max_seq_len)
    id_loops = None if isinstance(model, TransformerBaseline) else model.cfg.default_loops
    ood_loops = None if isinstance(model, TransformerBaseline) else max(model.cfg.default_loops, model.cfg.default_loops * 2)
    reason_id = _evaluate_reasoning(model, tokenizer, runtime, (2, 4), eval_len, loops=id_loops, seed=999)
    reason_ood = _evaluate_reasoning(model, tokenizer, runtime, (5, 7), eval_len, loops=ood_loops, seed=1001)
    val_pi = _evaluate_reasoning(
        model, tokenizer, runtime, (2, 4), eval_len, loops=id_loops, seed=1003, proactive_interference=True
    )

    return {
        "variant": name,
        "seed": seed,
        "params": params,
        "val_lm": round(val_lm, 4),
        "val_lm_context": None if val_ctx is None else round(val_ctx, 4),
        "val_lm_beyond": None if val_beyond is None else round(val_beyond, 4),
        "val_reason_id": None if reason_id is None else round(reason_id, 4),
        "val_reason_ood": None if reason_ood is None else round(reason_ood, 4),
        "val_pi": None if val_pi is None else round(val_pi, 4),
        "seconds_per_step": round(seconds, 3),
    }


def run_ablation(
    cfg: SOMAConfig, data_dir: Path, runtime: RuntimeDevice, variants: Sequence[str], steps: int = 2000,
    batch_size: int = 32, seq_len: int = 256, lr: float = 2.0e-3, carry_prob: float = 0.5,
    seeds: Sequence[int] = (0,), out_path: Optional[Path] = None, use_compile: bool = False,
) -> List[Dict[str, Any]]:
    unknown = set(variants) - set(VARIANTS) - {BASELINE}
    if unknown:
        raise ValueError(f"Unknown variants: {sorted(unknown)}. Choose from {[*VARIANTS, BASELINE]}.")
    rows = []
    for seed in seeds:
        for name in variants:
            row = train_variant(
                name, cfg, data_dir, runtime, steps, batch_size, seq_len, lr, carry_prob, seed,
                use_compile=use_compile,
            )
            rows.append(row)
            fmt = lambda v: "-" if v is None else f"{v:.4f}"
            print(
                f"  {name:14s} seed={seed} | {row['params']:>9,} params | "
                f"val={row['val_lm']:.4f} | ctx={fmt(row['val_lm_context']):>6s} | "
                f"beyond={fmt(row['val_lm_beyond']):>6s} | "
                f"reason(ID/OOD)={fmt(row['val_reason_id']):>6s}/{fmt(row['val_reason_ood']):>6s} | "
                f"PI={fmt(row['val_pi']):>6s} | {row['seconds_per_step']:.3f} s/st",
                flush=True,
            )
            if out_path is not None:
                Path(out_path).parent.mkdir(parents=True, exist_ok=True)
                Path(out_path).write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows