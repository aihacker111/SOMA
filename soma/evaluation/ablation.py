"""Does each component earn its parameters? Train short, identical runs with one part removed at a time."""

from __future__ import annotations

import json
import random
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import torch
import torch.nn as nn

from ..core import SOMAConfig, SOMAOrganism
from ..corpus.loaders import PretrainLoader
from ..corpus.prepare import PRETRAIN_TRAIN, PRETRAIN_VAL
from ..training.common import EVAL_SEED, mean, require_finite, run_batch, sample_train_loops, wsd_multiplier
from ..training.optim import build_optimizer
from ..utils import LiveProgressBar, RuntimeDevice, autocast_context, set_seed
from .baseline import TransformerBaseline

Model = Union[SOMAOrganism, TransformerBaseline]

VARIANTS: Dict[str, Dict[str, Any]] = {
    "full": {},
    "no_fast_weights": {"use_fast_weights": False},
    "no_slots": {"use_slots": False},
    "no_memory": {"use_fast_weights": False, "use_slots": False},
    "no_relational": {"use_relational": False},
    "no_ctm": {"use_ctm": False},
    "single_loop": {"default_loops": 1, "min_train_loops": 1, "max_train_loops": 1},
}
BASELINE = "transformer"


def build_variant(name: str, cfg: SOMAConfig) -> Model:
    if name == BASELINE:
        return TransformerBaseline.matching(cfg, SOMAOrganism(cfg).count_parameters())
    return SOMAOrganism(replace(cfg, **VARIANTS[name]))


def _loss(model: Model, batch, loops: Optional[int] = None):
    """Return `(training objective, next-token loss)`."""
    if isinstance(model, TransformerBaseline):
        inputs, targets = batch.inputs, batch.targets
        if batch.context is not None:  # SOMA reads this window through memory; the transformer simply attends to it
            inputs = torch.cat([batch.context, inputs], dim=1)
            targets = torch.cat([torch.full_like(batch.context, -100), targets], dim=1)
        loss = model(inputs, targets, use_doc_mask=True).final_lm_loss
        return loss, loss
    out = run_batch(model, batch, packed=True, loops=loops)
    return out.lm_loss + 0.05 * out.eq_loss + 0.02 * out.exit_ent_loss, out.final_lm_loss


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


def train_variant(
    name: str, cfg: SOMAConfig, data_dir: Path, runtime: RuntimeDevice, steps: int, batch_size: int, seq_len: int,
    lr: float, carry_prob: float, seed: int, eval_batches: int = 16,
) -> Dict[str, Any]:
    """Train one variant. The batch sequence depends only on `seed`, so every variant sees the same text."""
    set_seed(seed)
    model = build_variant(name, cfg).to(runtime.device)
    train = PretrainLoader(Path(data_dir) / PRETRAIN_TRAIN, seq_len, runtime.device)
    val = PretrainLoader(Path(data_dir) / PRETRAIN_VAL, seq_len, runtime.device)
    optimizer = build_optimizer(model, lr=lr)
    data_rng, loop_rng = random.Random(seed), random.Random(seed + 1)
    bar = LiveProgressBar(name, total=steps)
    start = time.perf_counter()
    model.train()
    for step in range(1, steps + 1):
        optimizer.set_lr(lr * wsd_multiplier(step, steps, warmup=steps // 20))
        batch = train.next_batch(batch_size, data_rng, with_context=data_rng.random() < carry_prob)
        loops = None if isinstance(model, TransformerBaseline) else sample_train_loops(model, loop_rng)
        with autocast_context(runtime):
            objective, lm = _loss(model, batch, loops)
        lm = lm.item()
        require_finite(lm, step)
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        bar.update(step, info=f"lm={lm:.3f}")
    seconds = (time.perf_counter() - start) / steps
    bar.close()
    val_lm = _evaluate(model, val, runtime, False, eval_batches)
    reads_context = isinstance(model, TransformerBaseline) or model.cfg.use_fast_weights or model.cfg.use_slots
    return {
        "variant": name,
        "seed": seed,
        "params": model.count_parameters(),
        "val_lm": round(val_lm, 4),
        "val_lm_context": round(_evaluate(model, val, runtime, True, eval_batches), 4) if reads_context else None,
        "seconds_per_step": round(seconds, 3),
    }


def run_ablation(
    cfg: SOMAConfig, data_dir: Path, runtime: RuntimeDevice, variants: Sequence[str], steps: int = 2000,
    batch_size: int = 32, seq_len: int = 256, lr: float = 2.0e-3, carry_prob: float = 0.5,
    seeds: Sequence[int] = (0,), out_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    unknown = set(variants) - set(VARIANTS) - {BASELINE}
    if unknown:
        raise ValueError(f"Unknown variants: {sorted(unknown)}. Choose from {[*VARIANTS, BASELINE]}.")
    rows = []
    for seed in seeds:
        for name in variants:
            row = train_variant(name, cfg, data_dir, runtime, steps, batch_size, seq_len, lr, carry_prob, seed)
            rows.append(row)
            context = "-" if row["val_lm_context"] is None else f"{row['val_lm_context']:.4f}"
            print(
                f"  {name:16s} seed={seed} | {row['params']:>9,} params | val={row['val_lm']:.4f} | "
                f"val with context={context:>7s} | {row['seconds_per_step']:.3f} s/step",
                flush=True,
            )
            if out_path is not None:  # written after every run, so an interrupted study keeps its results
                Path(out_path).parent.mkdir(parents=True, exist_ok=True)
                Path(out_path).write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows
