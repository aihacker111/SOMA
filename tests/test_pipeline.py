"""End to end on CPU: SOMA v8 3-stage pipeline (pretrain -> evolve [FPF/Replay/GNG] -> evolve-rl [SGES/GRPO]), benchmark, ablation & chat."""

import builtins
import copy
import json
import random

import pytest
import torch
import yaml
from conftest import awake_organism, random_ids, tiny_config

from soma.cli import main
from soma.core import SOMAOrganism, load_checkpoint
from soma.core.generation import score_responses
from soma.core.morphogenesis import bud_cell
from soma.corpus.loaders import Batch, PreferenceBatch
from soma.corpus.tasks import generate_verifiable_task
from soma.training import align, evolve, evolve_rl
from soma.training.align import deterministic_cortex
from soma.training.common import make_scaler, resolve_steps
from soma.training.evolution import CorticalEvolutionEngine
from soma.training.optim import build_optimizer
from soma.training.replay import CorticalReplayPool


def test_reference_and_policy_start_identical():
    """With stochastic regularization (incl. Engram dropout) off, training mode must match eval mode (KL = 0)."""
    model = awake_organism(init_cells=4, engram_dropout=0.25)
    ids, lens = random_ids(3, 25), torch.tensor([6, 6, 9])
    saved = model.cfg
    with deterministic_cortex(model):
        with torch.no_grad():
            reference = score_responses(model.eval(), ids, lens).token_logprob
        policy = score_responses(model.train(), ids, lens).token_logprob
    assert torch.allclose(reference, policy, atol=1e-5) and model.cfg is saved
    assert model.engram is not None and model.engram.dropout == 0.25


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


def test_stage2_evolve_fpf_replay_and_gng_mitosis(cpu, data_dir, tokenizer, tmp_path):
    """Stage 2 (evolve) must run FPF + NCA Replay + GNG error-driven mitosis (K=1 -> K=3) cleanly."""
    cfg = tiny_config(vocab_size=tokenizer.vocab_size, default_loops=2)
    model = SOMAOrganism(cfg)
    result = evolve.run_evolution(
        model, tokenizer, data_dir, tmp_path / "s2", cpu,
        steps=10, batch_size=4, grad_accum=1, lr=6e-4,
        fpf_prob=0.50, fpf_free_loops=2, fpf_noise_std=0.05,
        target_cells=3, tournament_candidates=2,
        es_every=5, es_pop=2, apoptosis_every=0, replay_every=2,
        eval_every=5, save_every=5,
    )
    assert model.num_cells == 3 and result["num_cells"] == 3
    assert bool(model.gng_edges.any()), "GNG CHL edges must be wired during Stage 2"
    loaded, _ = load_checkpoint(tmp_path / "s2")
    assert loaded.num_cells == 3


def test_stage3_sges_forward_only_evolve_rl_grows_cells_with_zero_backward(cpu, data_dir, tokenizer, tmp_path):
    """Default Stage 3 (`rl_method='sges'`) must optimize evo subspace purely forward-only and grow K=2 -> K=4."""
    model = awake_organism(vocab_size=tokenizer.vocab_size, init_cells=2, default_loops=2)
    result = evolve_rl.run_evolve_rl(
        model, tokenizer, data_dir, tmp_path / "s3_sges", cpu,
        rl_method="sges", steps=4, sges_pairs=2, sges_sigma=0.02, sges_lr=0.04,
        sges_math_tasks=1, sges_recall_tasks=1, dpo_batch_size=2, sft_batch_size=2,
        target_cells=4, tournament_candidates=2, apoptosis_every=0,
        loops=2, rollout_tokens=8, eval_every=2, save_every=2,
    )
    assert result["method"] == "sges"
    assert result["steps"] == 4
    assert model.num_cells == 4 and result["num_cells"] == 4
    assert all(p.grad is None for p in model.parameters()), "SGES must never run autograd backward!"
    loaded, _ = load_checkpoint(tmp_path / "s3_sges")
    assert loaded.num_cells == 4


def test_stage3_grpo_evolve_rl_grows_cells_and_trains_with_frozen_anchor(cpu, data_dir, tokenizer, tmp_path, monkeypatch):
    """Optional Stage 3 (`rl_method='grpo'`) must grow K=1 -> K=3 via SFT + GRPO + DPO while keeping frozen anchor."""
    cfg = tiny_config(vocab_size=tokenizer.vocab_size, default_loops=2)
    model = SOMAOrganism(cfg)
    task = generate_verifiable_task(random.Random(2), "elementary")
    monkeypatch.setattr(evolve_rl.ReasoningTaskPool, "sample", lambda self, rng: task)
    counter = {"n": 0}

    def mixed_judge(text, _task):
        counter["n"] += 1
        ok = (counter["n"] % 2) == 0
        return ok, float(ok)

    monkeypatch.setattr(evolve_rl, "verify_reasoning_answer", mixed_judge)
    result = evolve_rl.run_evolve_rl(
        model, tokenizer, data_dir, tmp_path / "s3_grpo", cpu,
        rl_method="grpo", steps=10, grpo_group=4, lr=5e-4, sft_prob=0.35, sft_batch_size=4, dpo_batch_size=4,
        verifiable_prob=0.40, recall_prob=0.0, target_cells=3, tournament_candidates=2,
        apoptosis_every=5, loops=2, rollout_tokens=8, eval_every=5, save_every=5,
    )
    assert result["method"] == "grpo"
    assert model.num_cells == 3 and result["num_cells"] == 3
    assert result["sft_updates"] > 0
    assert result["grpo_updates"] > 0
    assert result["dpo_updates"] > 0
    loaded, _ = load_checkpoint(tmp_path / "s3_grpo")
    assert loaded.num_cells == 3


def test_evolve_rl_dpo_micro_batch_exact_and_daughters_differentiate(cpu, tokenizer):
    """DPO micro-batching must match full-batch updates, and RIM + workspace growth must differentiate cells."""
    torch.manual_seed(0)
    cfg = tiny_config(vocab_size=tokenizer.vocab_size, default_loops=2)
    base = SOMAOrganism(cfg)
    bud_cell(base, parent=0, mutation_std=0.025, seed=7)
    ref = copy.deepcopy(base).eval().requires_grad_(False)

    prompt = torch.randint(12, 80, (4, 8))
    chosen = torch.cat([prompt, torch.randint(12, 30, (4, 20))], dim=1)
    rejected = torch.cat([prompt, torch.randint(80, 200, (4, 24))], dim=1)
    chosen[:2, -4:] = tokenizer.PAD_ID
    rejected[:2, -6:] = tokenizer.PAD_ID
    batch = PreferenceBatch(torch.full((4,), 8, dtype=torch.long), chosen, rejected)

    # 1. Exact micro-batch equivalence on awake K=2 organism (micro_batch=2 vs full batch=4 when diff_weight=0)
    awake = awake_organism(vocab_size=tokenizer.vocab_size, init_cells=2, default_loops=2)
    with deterministic_cortex(awake):
        ref_awake = copy.deepcopy(awake).eval().requires_grad_(False)
        m_full, m_mb = copy.deepcopy(awake), copy.deepcopy(awake)
        for m, mb in ((m_full, 4), (m_mb, 2)):
            opt = torch.optim.SGD(m.parameters(), lr=1e-2)
            evolve_rl._dpo_step(
                m, ref_awake, opt, make_scaler(cpu), CorticalEvolutionEngine(cpu, 0), batch,
                tokenizer.PAD_ID, 2, 2.0, 0.0, mb, False, 1, cpu,
            )
    for (n, pa), (_, pb) in zip(m_full.named_parameters(), m_mb.named_parameters()):
        assert torch.allclose(pa, pb, atol=1e-5), f"Micro-batch mismatch on {n}: max={(pa - pb).abs().max().item():.2e}"

    # 2. Post-mitosis specialization: I(X;C) > 0, RIM adapters grow, ATP separates, and DPO acc rises
    m = copy.deepcopy(base)
    opt = build_optimizer(
        m, lr=2e-4, weight_decay=1e-4, use_muon=False,
        family_scales={"mother": 0.65, "shell": 0.75, "engram": 1.0, "memory": 0.85, "growth": 6.0},
    )
    eng = CorticalEvolutionEngine(cpu, 0)
    scaler = make_scaler(cpu)
    accs = []
    for step in range(1, 16):
        acc = evolve_rl._dpo_step(
            m, ref, opt, scaler, eng, batch, tokenizer.PAD_ID, 2, 2.0, 0.10, 2, False, step, cpu
        )
        accs.append(acc)
    with torch.no_grad():
        out = m.eval()(chosen[:, :-1], loops=2, enable_knockout=False)
    eng.metabolize_rl(m, out.alive_weights, torch.tensor([1.5, 1.5, -1.5, -1.5]), (chosen[:, 1:] != tokenizer.PAD_ID).float())
    assert out.mi_xc > 0.005, f"Expected I(X;C) > 0.005 after differentiation, got {out.mi_xc}"
    assert float(m.cell_down.norm() + m.cell_up.norm()) > 0.02
    assert float(m.cell_atp.max() - m.cell_atp.min()) > 1e-3, f"Expected ATP separation, got {m.cell_atp.tolist()}"
    assert accs[-1] >= 0.75, f"Expected DPO acc >= 75%, got {accs}"


def test_expression_fitness_prefers_clear_natural_replies(tokenizer):
    """Keyword-free clarity bonus must favor concise non-repetitive explanations within [0, 0.08]."""
    clear = evolve_rl._expression_fitness(
        "<THINK>Plan: compute 9 + 1. 9 + 1 = 10.</THINK>Working through it step by step, we get 10!",
        True,
        tokenizer,
    )
    bare = evolve_rl._expression_fitness("<THINK>9 + 1 = 10.</THINK>10", True, tokenizer)
    looped = evolve_rl._expression_fitness(
        "<THINK>The answer is 10. The answer is 10. The answer is 10.</THINK>The answer is 10. The answer is 10.",
        False,
        tokenizer,
    )
    unclosed = evolve_rl._expression_fitness(
        "<THINK>Plan: compute 9 + 1 = 10. So working through it gives 10.",
        False,
        tokenizer,
    )
    rambling = evolve_rl._expression_fitness(
        "<THINK>9 + 1 = 10.</THINK>" + " ".join(f"token{i}" for i in range(90)),
        False,
        tokenizer,
    )
    for val in (clear, bare, looped, unclosed, rambling):
        assert 0.0 <= val <= 0.08 + 1e-9
    assert clear > bare + 0.03
    assert clear > looped + 0.03
    assert clear > unclosed + 0.015
    assert clear > rambling + 0.02


def test_replay_resumes_and_survives_mitosis(rng):
    """SOMA v8 single-stream (1, T, D) NCA Replay Pool survives K -> K+1 mitosis seamlessly."""
    model = awake_organism(init_cells=2).train()
    x = random_ids(4, 20)
    batch = Batch(x, x)
    pool = CorticalReplayPool(damage_prob=1.0)
    pool.push(batch, model(x, return_streams=True).streams_out)
    # Grow model via mitosis K=2 -> K=3: stored single-stream attractors remain valid!
    bud_cell(model, parent=0)
    sample = pool.sample(4, model.num_cells, torch.device("cpu"), rng)
    assert sample is not None
    assert torch.isfinite(model(sample.batch.inputs, sample.batch.targets, init_streams=sample.streams).lm_loss)
    with pytest.raises(ValueError):
        pool.push(Batch(x, x, x), sample.streams)


def test_steps_and_epochs_are_exclusive():
    assert resolve_steps(7, 0.0, 100) == 7 and resolve_steps(0, 1.5, 100) == 150
    for bad in ((0, 0.0), (5, 1.0)):
        with pytest.raises(ValueError):
            resolve_steps(*bad, 100)


def test_full_v8_three_stage_pipeline_from_cli(tmp_path, monkeypatch, capsys):
    model = tiny_config(
        vocab_size=600, core_layers=2, default_loops=2, min_train_loops=2, max_train_loops=2, bptt_loops=2
    ).to_dict()
    config = {
        "model": model,
        "pretrain": {"epochs": 3.0, "batch_size": 4, "grad_accum": 2, "seq_len": 48, "lr": 2e-3, "imprint_steps": 0},
        "evolve": {
            "epochs": 2.0, "batch_size": 4, "grad_accum": 1, "lr": 6e-4, "target_cells": 3,
            "fpf_prob": 0.35, "fpf_free_loops": 2, "fpf_noise_std": 0.04,
            "tournament_candidates": 2, "es_every": 4, "es_pop": 2, "apoptosis_every": 4, "replay_every": 2,
        },
        "evolve_rl": {
            "rl_method": "sges", "steps": 2, "sges_pairs": 1, "sges_sigma": 0.02, "sges_lr": 0.04,
            "sges_math_tasks": 1, "sges_recall_tasks": 1, "dpo_batch_size": 2, "sft_batch_size": 2,
            "grpo_group": 2, "lr": 1e-4, "verifiable_prob": 0.5, "recall_prob": 0.2,
            "target_cells": 4, "tournament_candidates": 2, "apoptosis_every": 0,
            "loops": 2, "rollout_tokens": 8, "eval_every": 2, "save_every": 2,
        },
        "align_rl": {"grpo_steps": 2, "grpo_group": 2, "dpo_epochs": 1.0, "dpo_batch_size": 4},
    }
    cfg, data, runs = tmp_path / "cfg.yaml", tmp_path / "corpus", tmp_path / "runs"
    cfg.write_text(yaml.safe_dump(config))
    common = ["--config", str(cfg), "--device", "cpu"]
    with_data = [*common, "--data-dir", str(data)]

    main(["inspect", *common])
    main(["prepare-data", *with_data, "--smoke"])
    # Stage 1: K=1 Stem Embryo Pretraining
    main(["pretrain", *with_data, "--run-dir", str(runs / "s1"), "--steps", "4", "--eval-every", "2"])
    # Stage 2: Attractor Shaping (FPF + Replay) + Multi-Turn SFT + Endogenous GNG Mitosis (K=1 -> K=3)
    main(["evolve", *with_data, "--init-from", str(runs / "s1"), "--run-dir", str(runs / "s2"), "--steps", "6", "--eval-every", "3"])
    # Stage 3 (Default): Forward-Only SGES RL + GNG Growth (K=3 -> K=4)
    main(["evolve-rl", *with_data, "--init-from", str(runs / "s2"), "--run-dir", str(runs / "s3_sges")])
    # Stage 3 (Optional): Compact H-LPT GRPO mode (K=3 -> K=4)
    main(["evolve-rl", *with_data, "--init-from", str(runs / "s2"), "--run-dir", str(runs / "s3_grpo"), "--rl-method", "grpo", "--steps", "3"])
    # Optional Classic standalone GRPO + DPO
    main(["align-rl", *with_data, "--init-from", str(runs / "s2"), "--run-dir", str(runs / "s3_align"), "--dpo-steps", "2"])

    stages = [load_checkpoint(runs / s) for s in ("s1", "s2", "s3_sges", "s3_grpo", "s3_align")]
    assert [m.num_cells for m, _ in stages] == [1, 3, 4, 4, 3]
    assert (runs / "s3_sges" / "metrics_evolve_rl.jsonl").exists()
    metrics = [json.loads(line) for line in (runs / "s2" / "metrics_evolve.jsonl").read_text().splitlines()]
    best = min((m for m in metrics if m["num_cells"] == 3), key=lambda m: m["val_lm"] + m["val_lm_memory"])
    assert stages[1][1]["step"] == best["step"], "run_dir holds the best checkpoint, not the last one"
    assert load_checkpoint(runs / "s2" / "last")[1]["step"] == 6

    main(["benchmark", "--run-dir", str(runs / "s3_sges"), "--device", "cpu", "--num-tasks", "2", "--loops", "2,3"])
    report = json.loads((runs / "s3_sges" / "benchmark.json").read_text())
    assert set(report["memory_recall"]) == {"with_memory", "without_memory"} and len(report["specialization"]) == 5
    assert set(report["temporal_memory"]) == {"state_overwrite", "temporal_order"}

    main(["ablate", *with_data, "--variants", "full,deterministic_point,permutation_dam,transformer", "--steps", "2", "--batch-size", "2",
          "--seq-len", "32", "--seeds", "1", "--out", str(runs / "ablation.json")])
    rows = {row["variant"]: row for row in json.loads((runs / "ablation.json").read_text())}
    assert len(rows) == 4
    assert rows["full"]["val_lm_context"] is not None and rows["transformer"]["val_lm_context"] is not None

    lines = iter(["Hi!", "/stats", "What's 1 + 1?", "/quit"])
    monkeypatch.setattr(builtins, "input", lambda _: next(lines))
    main(["chat", "--run-dir", str(runs / "s3_sges"), "--device", "cpu", "--max-new-tokens", "12", "--type-delay", "0"])
    assert "SOMA Says" in capsys.readouterr().out
