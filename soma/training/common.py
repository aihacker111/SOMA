"""Pieces shared by the three training stages: schedules, batch execution, metrics and checkpoints."""

from __future__ import annotations

import json
import math
import random
import warnings
from pathlib import Path
from typing import Any, Dict

import torch

from ..core import SOMAOrganism, SOMAOutput, save_checkpoint
from ..corpus.loaders import Batch
from ..corpus.tokenizer import SingleDigitBPETokenizer
from ..utils import LiveProgressBar, RuntimeDevice

EVAL_SEED = 12345


def wsd_multiplier(step: int, total: int, warmup: int) -> float:
    """Warmup, stable until 80% of training, then cosine decay to 10%."""
    warmup = min(max(0, warmup), max(1, total // 5))
    if step <= warmup:
        return 0.05 + 0.95 * step / max(warmup, 1)
    stable_end = max(warmup, int(0.8 * total))
    if step <= stable_end:
        return 1.0
    progress = min(1.0, (step - stable_end) / max(1, total - stable_end))
    return 0.10 + 0.45 * (1.0 + math.cos(math.pi * progress))


def resolve_steps(steps: int, epochs: float, steps_per_epoch: int) -> int:
    """Training length from exactly one of `steps` and `epochs`."""
    if (steps > 0) == (epochs > 0.0):
        raise ValueError(f"Set exactly one of steps and epochs (got steps={steps}, epochs={epochs}).")
    return steps if steps > 0 else max(1, round(epochs * steps_per_epoch))


def sample_train_loops(model: SOMAOrganism, rng: random.Random) -> int:
    """30% shallow passes, mostly covered by back-propagation, and 70% over the full depth range."""
    lo, hi = model.cfg.min_train_loops, max(model.cfg.min_train_loops, model.cfg.max_train_loops)
    if rng.random() < 0.30:
        hi = min(hi, max(lo, model.cfg.bptt_loops + 2))
    return rng.randint(lo, hi)


def make_scaler(runtime: RuntimeDevice) -> torch.amp.GradScaler:
    """Loss scaling is only needed for float16; bfloat16 does without."""
    return torch.amp.GradScaler("cuda", enabled=runtime.use_amp and runtime.amp_dtype == torch.float16)


def run_batch(model: SOMAOrganism, batch: Batch, packed: bool = False, **kwargs: Any) -> SOMAOutput:
    """Forward pass on a batch. Its context, if any, is first written to memory, with gradients.

    `packed=True` is for pretraining windows, where one row holds several documents.
    """
    state = None if batch.context is None else model.encode_memory(batch.context, use_doc_mask=packed)
    return model(batch.inputs, target_ids=batch.targets, mem_state=state, use_doc_mask=packed, **kwargs)


def auxiliary_loss(model: SOMAOrganism, out: SOMAOutput) -> torch.Tensor:
    """Sum of enabled SOMA v8.2 auxiliary losses: DAM sparsity, DSM, EqProp, Langevin, Meta, Value, Plasmid-div, Eq, Ouro."""
    c = model.cfg
    loss = out.lm_loss.new_zeros(()) if out.lm_loss is not None else out.logits.new_zeros(())
    if c.dam_sparsity_weight > 0.0 and out.dam_sparsity_loss is not None:
        loss = loss + c.dam_sparsity_weight * out.dam_sparsity_loss
    if c.dsm_weight > 0.0 and out.dsm_loss is not None:
        loss = loss + c.dsm_weight * out.dsm_loss
    if c.eqprop_weight > 0.0 and out.eqprop_loss is not None:
        loss = loss + c.eqprop_weight * out.eqprop_loss
    if c.stochastic_kl_weight > 0.0 and out.stochastic_kl_loss is not None:
        loss = loss + c.stochastic_kl_weight * out.stochastic_kl_loss
    if c.use_self_calibration:
        if c.meta_loss_weight > 0.0 and out.meta_loss is not None:
            loss = loss + c.meta_loss_weight * out.meta_loss
        if c.value_loss_weight > 0.0 and out.value_loss is not None:
            loss = loss + c.value_loss_weight * out.value_loss
    if c.plasmid_div_weight > 0.0 and out.plasmid_div_loss is not None:
        loss = loss + c.plasmid_div_weight * out.plasmid_div_loss
    if c.eq_loss_weight > 0.0 and out.eq_loss is not None:
        loss = loss + c.eq_loss_weight * out.eq_loss
    if c.exit_ent_weight > 0.0 and out.exit_ent_loss is not None:
        loss = loss + c.exit_ent_weight * out.exit_ent_loss
    return loss


def require_finite(loss: float, step: int) -> None:
    if not math.isfinite(loss):
        raise FloatingPointError(f"The loss became {loss} at step {step}. The best checkpoint so far is intact.")


class RunRecorder:
    """Metrics file, console output and checkpoints of one stage.

    `run_dir` always holds the best checkpoint, which is what later stages and chat load.
    `run_dir/last` holds the most recent one.
    """

    def __init__(
        self, stage: str, run_dir: Path, model: SOMAOrganism, tokenizer: SingleDigitBPETokenizer, bar: LiveProgressBar
    ) -> None:
        self.stage = stage
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.model = model
        self.tokenizer = tokenizer
        self.bar = bar
        self.best = math.inf
        self._metrics = self.run_dir / f"metrics_{stage}.jsonl"
        self._metrics.write_text("", encoding="utf-8")

    def say(self, text: str) -> None:
        self.bar.clear()
        print(f"  {text}", flush=True)

    def log(self, record: Dict[str, Any]) -> None:
        rounded = {k: round(v, 5) if isinstance(v, float) else v for k, v in record.items()}
        with self._metrics.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rounded) + "\n")

    def save_last(self, step: int, **meta: Any) -> None:
        self._save(self.run_dir / "last", step, meta)

    def save_if_best(self, step: int, value: float, **meta: Any) -> bool:
        if not value < self.best:
            return False
        self.best = value
        self._save(self.run_dir, step, {"selection_loss": round(value, 4), **meta})
        return True

    def _save(self, path: Path, step: int, meta: Dict[str, Any]) -> None:
        save_checkpoint(self.model, path, self.tokenizer, meta={"stage": self.stage, "step": step, **meta})


def unwrap_compiled_blocks(model: SOMAOrganism) -> None:
    """Restore eager modules and memory kernels from torch.compile wrappers."""
    from ..core.memory import disable_compiled_memory_kernels

    disable_compiled_memory_kernels()
    model.motor = getattr(model.motor, "_orig_mod", model.motor)
    for i, layer in enumerate(model.core_layers):
        model.core_layers[i] = getattr(layer, "_orig_mod", layer)


def compile_cortex_blocks(model: SOMAOrganism, dynamic: bool = True) -> None:
    """Compile fixed-module cortical blocks and pure-tensor memory kernels with headroom for bucketed shapes."""
    from ..core.memory import enable_compiled_memory_kernels

    unwrap_compiled_blocks(model)
    warnings.filterwarnings("ignore", message=r".*torch\._prims_common\.check.*", category=FutureWarning)
    try:
        import torch._dynamo as dynamo

        dynamo.config.cache_size_limit = max(int(dynamo.config.cache_size_limit), 128)
        if hasattr(dynamo.config, "accumulated_cache_size_limit"):
            dynamo.config.accumulated_cache_size_limit = max(int(dynamo.config.accumulated_cache_size_limit), 512)
    except Exception:
        pass
    enable_compiled_memory_kernels(dynamic=dynamic)
    model.motor = torch.compile(model.motor, dynamic=dynamic)
    for i, layer in enumerate(model.core_layers):
        model.core_layers[i] = torch.compile(layer, dynamic=dynamic)


def mean(values) -> float:
    values = list(values)
    return sum(values) / max(len(values), 1)