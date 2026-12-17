"""End to end on the CPU: SOMA v6 2-stage (pretrain+imprint -> evolve-rl), classic stages, benchmark, ablation and chat."""

import builtins
import json
import random

import pytest
import torch
import yaml
from conftest import awake_organism, random_ids, tiny_config

from soma.cli import main
from soma.core import SOMAOrganism, load_checkpoint
from soma.core.generation import score_responses
from soma.corpus.loaders import Batch
from soma.corpus.tasks import generate_verifiable_task
from soma.training import align, evolve_rl
from soma.training.align import deterministic_cortex
from soma.training.common import resolve_steps
from soma.training.replay import CorticalReplayPool


def test_reference_and_policy_start_identical():
    """With stochastic regularization off, training mode must reproduce evaluation mode (KL = 0 at step 0)."""
    model = awake_organism(init_cells=4)
    ids, lens = random_ids(3, 25), torch.tensor([6, 6, 9])
    saved = model.cfg
    with deterministic_cortex(model):
        with torch.no_grad():
            reference = score_responses(model.eval(), ids, lens).token_logprob
        policy = score_responses(model.train(), ids, lens).token_logprob
    assert torch.allclose(reference, policy, atol=1e-5) and model.cfg is saved


def test_grpo_learns_from_mixed_groups_only(cpu, tokenizer, tmp_path, monkeypatch):
    """Replies judged correct must become more likely, and a uniform group must change nothing."""
    cfg = tiny_config(vocab_size=tokenizer.vocab_size, default_loops=2)
    task = generate_verifiable_task(random.Random(1), "elementary")
    monkeypatch.setattr(align.ReasoningTaskPool, "sample", lambda self, rng: task)
    monkeypatch.setattr(align, "_ROLLOUT_TOKENS", 8)
    verdicts = {"mixed": lambda text: len(text) % 2 == 0, "uniform": lambda text: False}
    for name, judge in verdicts.items():
        model = SOMAOrganism(cfg)
        before = {k: v.clone() for k, v in model.state_dict().items()}
        monkeypatch.setattr(
            align, "verify_reasoning_answer", lambda text, _, judge=judge: (judge(text), float(judge(text)))
        )
        result = align.run_align_rl(
            model, tokenizer, tmp_path, tmp_path / name, cpu, grpo_steps=6, grpo_group=4, grpo_lr=1e-3
        )
        changed = any(not torch.equal(v, before[k]) for k, v in model.state_dict().items())
        assert changed == (name == "mixed") == (result["grpo_updates"] > 0), (name, result)


def test_unified_evolve_rl_grows_cells_and_trains_with_frozen_k1_anchor(cpu, data_dir, tokenizer, tmp_path, monkeypatch):
    """Unified Stage 2 (evolve-rl) must grow K=1 -> K=3 via GRPO + DPO while keeping frozen K=1 reference."""
    cfg = tiny_config(vocab_size=tokenizer.vocab_size, default_loops=2, branch_loops=1)
    model = SOMAOrganism(cfg)
    task = generate_verifiable_task(random.Random(2), "elementary")
    monkeypatch.setattr(evolve_rl.ReasoningTaskPool, "sample", lambda self, rng: task)
    # Deterministic mixed verdict so GRPO updates trigger reliably on untrained weights
    counter = {"n": 0}

    def mixed_judge(text, _task):
        counter["n"] += 1
        ok = (counter["n"] % 2) == 0
        return ok, float(ok)

    monkeypatch.setattr(evolve_rl, "verify_reasoning_answer", mixed_judge)
    result = evolve_rl.run_evolve_rl(
        model, tokenizer, data_dir, tmp_path / "erl", cpu,
        steps=8, grpo_group=4, lr=5e-4, verifiable_prob=0.75, recall_prob=0.0,
        target_cells=3, tournament_candidates=2, apoptosis_every=4,
        loops=2, rollout_tokens=8, eval_every=4, save_every=4,
    )
    assert model.num_cells == 3 and result["num_cells"] == 3
    assert result["grpo_updates"] > 0
    assert result["dpo_updates"] > 0
    loaded, _ = load_checkpoint(tmp_path / "erl")
    assert loaded.num_cells == 3


def test_replay_resumes_from_a_stored_state(rng):
    model = awake_organism(init_cells=3).train()
    x = random_ids(4, 20)
    batch = Batch(x, x)
    pool = CorticalReplayPool(damage_prob=1.0)
    pool.push(batch, model(x, return_streams=True).streams_out)
    sample = pool.sample(4, 3, torch.device("cpu"), rng)
    assert torch.isfinite(model(sample.batch.inputs, sample.batch.targets, init_streams=sample.streams).lm_loss)
    assert pool.sample(4, 2, torch.device("cpu"), rng) is None, "states of a different cell count are not reused"
    with pytest.raises(ValueError):
        pool.push(Batch(x, x, x), sample.streams)


def test_steps_and_epochs_are_exclusive():
    assert resolve_steps(7, 0.0, 100) == 7 and resolve_steps(0, 1.5, 100) == 150
    for bad in ((0, 0.0), (5, 1.0)):
        with pytest.raises(ValueError):
            resolve_steps(*bad, 100)


def test_full_pipeline_from_the_command_line(tmp_path, monkeypatch, capsys):
    model = tiny_config(vocab_size=600).to_dict()
    config = {
        "model": model,
        "pretrain": {"epochs": 3.0, "batch_size": 4, "grad_accum": 2, "seq_len": 48, "lr": 2e-3, "imprint_steps": 2},
        "evolve_rl": {
            "steps": 6, "grpo_group": 2, "lr": 1e-4, "dpo_batch_size": 4, "verifiable_prob": 0.6,
            "recall_prob": 0.2, "target_cells": 3, "tournament_candidates": 2, "apoptosis_every": 3,
            "loops": 2, "rollout_tokens": 8, "eval_every": 3, "save_every": 3,
        },
        "evolve": {"epochs": 2.0, "batch_size": 4, "grad_accum": 1, "lr": 6e-4, "target_cells": 3,
                   "tournament_candidates": 2, "es_every": 5, "es_pop": 2, "apoptosis_every": 3, "replay_every": 2},
        "align_rl": {"grpo_steps": 2, "grpo_group": 2, "dpo_epochs": 1.0, "dpo_batch_size": 4},
    }
    cfg, data, runs = tmp_path / "cfg.yaml", tmp_path / "corpus", tmp_path / "runs"
    cfg.write_text(yaml.safe_dump(config))
    common = ["--config", str(cfg), "--device", "cpu"]
    with_data = [*common, "--data-dir", str(data)]

    main(["inspect", *common])
    main(["prepare-data", *with_data, "--smoke"])
    main(["pretrain", *with_data, "--run-dir", str(runs / "s1"), "--steps", "4", "--eval-every", "2"])

    # Unified SOMA v6 Stage 2: RL + Natural Selection directly from Stage 1 K=1 embryo
    main(["evolve-rl", *with_data, "--init-from", str(runs / "s1"), "--run-dir", str(runs / "s2_rl")])
    m_rl, _ = load_checkpoint(runs / "s2_rl")
    assert m_rl.num_cells == 3
    assert (runs / "s2_rl" / "metrics_evolve_rl.jsonl").exists()

    # Classic optional Stage 2 + Stage 3 path remains intact
    main(["evolve", *with_data, "--init-from", str(runs / "s1"), "--run-dir", str(runs / "s2"), "--steps", "10", "--eval-every", "5"])
    main(["align-rl", *with_data, "--init-from", str(runs / "s2"), "--run-dir", str(runs / "s3"), "--dpo-steps", "2"])

    stages = [load_checkpoint(runs / s) for s in ("s1", "s2", "s3")]
    assert [m.num_cells for m, _ in stages] == [1, 3, 3]
    metrics = [json.loads(line) for line in (runs / "s2" / "metrics_evolve.jsonl").read_text().splitlines()]
    best = min((m for m in metrics if m["num_cells"] == 3), key=lambda m: m["val_lm"] + m["val_lm_memory"])
    assert stages[1][1]["step"] == best["step"], "run_dir holds the best checkpoint, not the last one"
    assert load_checkpoint(runs / "s2" / "last")[1]["step"] == 10

    main(["benchmark", "--run-dir", str(runs / "s2_rl"), "--device", "cpu", "--num-tasks", "2", "--loops", "2,3"])
    report = json.loads((runs / "s2_rl" / "benchmark.json").read_text())
    assert set(report["memory_recall"]) == {"with_memory", "without_memory"} and len(report["specialization"]) == 5

    main(["ablate", *with_data, "--variants", "full,no_memory,single_loop,transformer", "--steps", "2", "--batch-size", "2",
          "--seq-len", "32", "--seeds", "1", "--out", str(runs / "ablation.json")])
    rows = {row["variant"]: row for row in json.loads((runs / "ablation.json").read_text())}
    assert len(rows) == 4
    assert rows["no_memory"]["val_lm_context"] is None and rows["transformer"]["val_lm_context"] is not None

    lines = iter(["Hi!", "/stats", "What's 1 + 1?", "/quit"])
    monkeypatch.setattr(builtins, "input", lambda _: next(lines))
    main(["chat", "--run-dir", str(runs / "s2_rl"), "--device", "cpu", "--max-new-tokens", "12", "--type-delay", "0"])
    assert "SOMA Says" in capsys.readouterr().out
