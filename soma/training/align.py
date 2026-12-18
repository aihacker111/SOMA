"""Stage 3: verifiable reinforcement learning (GRPO) followed by preference tuning (DPO)."""

from __future__ import annotations

import copy
import contextlib
import math
import random
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core import SOMAOrganism, save_checkpoint
from ..core.generation import generate_batch, score_responses
from ..corpus.loaders import PreferenceLoader, ReasoningTaskPool, pad_rows
from ..corpus.prepare import DPO_PAIRS, GSM8K_TASKS
from ..corpus.tasks import VerifiableTask, verify_reasoning_answer
from ..corpus.tokenizer import SingleDigitBPETokenizer
from ..utils import LiveProgressBar, RuntimeDevice, autocast_context
from .common import make_scaler, mean, resolve_steps

_MAX_KL = 1.5
_ROLLOUT_TOKENS = 96


@contextlib.contextmanager
def deterministic_cortex(model: SOMAOrganism) -> Iterator[None]:
    """Switch off all stochastic regularization and dynamic exits, so that policy == reference at step 0."""
    saved = model.cfg
    model.cfg = replace(
        saved, eq_noise_std=0.0, async_fire_prob=1.0, knockout_prob=0.0, early_exit_tol=0.0, entropy_exit_tol=0.0
    )
    try:
        yield
    finally:
        model.cfg = saved


class _Aligner:
    """State shared by GRPO and DPO: the policy, its frozen reference and the update step."""

    def __init__(
        self, model: SOMAOrganism, tokenizer: SingleDigitBPETokenizer, runtime: RuntimeDevice, loops: int
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.runtime = runtime
        self.loops = loops
        self.scaler = make_scaler(runtime)
        self.reference = copy.deepcopy(model).eval().requires_grad_(False)

    def refresh_reference(self) -> None:
        self.reference.load_state_dict(self.model.state_dict())

    def score(self, model: SOMAOrganism, ids: torch.Tensor, prompt_lens: torch.Tensor):
        return score_responses(model, ids, prompt_lens, self.tokenizer.PAD_ID, self.loops)

    def update(self, optimizer: torch.optim.Optimizer, loss: torch.Tensor) -> None:
        optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
        self.scaler.step(optimizer)
        self.scaler.update()


def _rollout(aligner: _Aligner, task: VerifiableTask, group: int) -> Optional[Tuple[List[int], List[List[int]], List[float], int]]:
    """Sample a group of replies in one batched pass. Returns `(prompt, sequences, rewards, passed)`, or None."""
    tok, model = aligner.tokenizer, aligner.model
    prompt = tok.encode_prompt(task.messages, task.context)
    if len(prompt) + _ROLLOUT_TOKENS > model.cfg.max_seq_len:
        return None
    temps = [0.55 + 0.12 * (i % 3) for i in range(group)]
    with autocast_context(aligner.runtime):
        gens = generate_batch(
            model, prompt, temperatures=temps, max_new_tokens=_ROLLOUT_TOKENS, loops=aligner.loops,
            top_p=0.92, max_think_tokens=_ROLLOUT_TOKENS,  # only tokens the policy chose itself may be scored
        )
    sequences, rewards, passed = [], [], 0
    for gen in gens:
        correct, score = verify_reasoning_answer(tok.decode(gen.gen_ids, skip_special=False), task)
        passed += correct
        rewards.append(score + (0.05 * max(0.0, 1.0 - gen.fp_residual / 0.10) if correct else 0.0))
        # A reply cut by the length limit did not choose to stop, so it earns no credit for an <END>
        sequences.append([*prompt, *gen.gen_ids, *([tok.END_ID] if gen.ended_naturally else [])])
    return prompt, sequences, rewards, passed


def _run_grpo(
    aligner: _Aligner, tasks: ReasoningTaskPool, steps: int, group: int, lr: float, kl_beta: float, rng: random.Random
) -> Dict[str, float]:
    model, device = aligner.model, aligner.runtime.device
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    bar = LiveProgressBar("GRPO", total=steps)
    print(f"\n[SOMA v7 | Stage 3A GRPO] {steps} steps | group={group} | gsm8k={len(tasks):,}", flush=True)
    passed = rolled = 0
    kls: List[float] = []
    for step in range(1, steps + 1):
        task = tasks.sample(rng)
        domain = tasks.last_domain
        rollout = _rollout(aligner, task, group)
        if rollout is not None:
            prompt, sequences, rewards, correct = rollout
            if domain:
                tasks.observe(domain, correct / group)
            passed += correct
            rolled += group
            if 0 < correct < group:  # a group that all pass or all fail teaches nothing
                reward = torch.tensor(rewards, device=device)
                advantage = ((reward - reward.mean()) / (reward.std(unbiased=False) + 1e-4)).clamp(-2.5, 2.5)
                ids = pad_rows(sequences, aligner.tokenizer.PAD_ID, device)
                prompt_lens = torch.full((group,), len(prompt), device=device)
                model.train()
                with autocast_context(aligner.runtime):
                    with torch.no_grad():
                        ref = aligner.score(aligner.reference, ids, prompt_lens)
                    cur = aligner.score(model, ids, prompt_lens)
                    log_ratio = (ref.token_logprob - cur.token_logprob).clamp(-4.0, 4.0)
                    kl = ((log_ratio.exp() - log_ratio - 1.0) * cur.mask).sum() / cur.mask.sum().clamp(min=1.0)
                    loss = -(advantage * cur.mean_logprob).mean() + kl_beta * kl - 0.005 * cur.entropy
                if kl.item() <= _MAX_KL and math.isfinite(loss.item()):
                    aligner.update(optimizer, loss)
                    kls.append(kl.item())
        bar.update(step, info=f"updates={len(kls)} pass={passed / max(rolled, 1):.1%} kl={mean(kls):.3f}")
    bar.close(keep_final=True)
    return {"grpo_updates": len(kls), "grpo_pass_rate": passed / max(rolled, 1), "grpo_mean_kl": mean(kls)}


def _run_dpo(
    aligner: _Aligner, pairs: PreferenceLoader, steps: int, batch_size: int, lr: float, beta: float, rng: random.Random
) -> Dict[str, float]:
    model = aligner.model
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    bar = LiveProgressBar("DPO", total=steps)
    print(f"\n[SOMA v7 | Stage 3B DPO] {steps} steps | {len(pairs):,} pairs | beta={beta}", flush=True)
    losses, accuracies = [], []
    for step in range(1, steps + 1):
        batch = pairs.next_batch(batch_size, aligner.runtime.device, rng)
        model.train()
        with autocast_context(aligner.runtime):
            with torch.no_grad():
                ref_c = aligner.score(aligner.reference, batch.chosen, batch.prompt_lens).sum_logprob
                ref_r = aligner.score(aligner.reference, batch.rejected, batch.prompt_lens).sum_logprob
            chosen = aligner.score(model, batch.chosen, batch.prompt_lens)
            rejected = aligner.score(model, batch.rejected, batch.prompt_lens)
            margin = beta * ((chosen.sum_logprob - ref_c) - (rejected.sum_logprob - ref_r))
            # The likelihood term keeps the preferred replies fluent while the margin grows
            loss = -F.logsigmoid(margin).mean() - 0.10 * chosen.mean_logprob.mean()
        aligner.update(optimizer, loss)
        losses.append(loss.item())
        accuracies.append(float((margin > 0).float().mean()))
        bar.update(step, info=f"loss={mean(losses[-50:]):.3f} pref_acc={mean(accuracies[-50:]):.1%}")
    bar.close(keep_final=True)
    return {"dpo_steps": steps, "dpo_loss": mean(losses[-50:]), "dpo_pref_acc": mean(accuracies[-50:])}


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
    dpo_steps: int = 0,
    dpo_epochs: float = 0.0,
    dpo_batch_size: int = 16,
    dpo_lr: float = 3.0e-5,
    dpo_beta: float = 0.12,
    loops: Optional[int] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    data_dir = Path(data_dir)
    model.to(runtime.device)
    results: Dict[str, Any] = {}
    with deterministic_cortex(model):
        aligner = _Aligner(model, tokenizer, runtime, loops or model.cfg.default_loops)
        if grpo_steps > 0:
            tasks = ReasoningTaskPool(data_dir / GSM8K_TASKS)
            results.update(_run_grpo(aligner, tasks, grpo_steps, max(2, grpo_group), grpo_lr, grpo_kl_beta, rng))
            aligner.refresh_reference()  # DPO starts from, and is anchored to, the policy GRPO produced
        if dpo_steps > 0 or dpo_epochs > 0.0:
            pairs = PreferenceLoader(data_dir / DPO_PAIRS, tokenizer, model.cfg.max_seq_len)
            if not len(pairs):
                raise FileNotFoundError(f"No usable preference pairs in {data_dir / DPO_PAIRS}; use --dpo-steps 0 to skip DPO.")
            steps = resolve_steps(dpo_steps, dpo_epochs, max(1, len(pairs) // dpo_batch_size))
            results.update(_run_dpo(aligner, pairs, steps, dpo_batch_size, dpo_lr, dpo_beta, rng))
    save_checkpoint(model, run_dir, tokenizer, meta={"stage": "align_rl", **results})
    return results
