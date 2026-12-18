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
        steps=10, grpo_group=4, lr=5e-4, sft_prob=0.35, sft_batch_size=4, dpo_batch_size=4,
        verifiable_prob=0.40, recall_prob=0.0, target_cells=3, tournament_candidates=2,
        apoptosis_every=5, loops=2, rollout_tokens=8, eval_every=5, save_every=5,
    )
    assert model.num_cells == 3 and result["num_cells"] == 3
    assert result["sft_updates"] > 0
    assert result["grpo_updates"] > 0
    assert result["dpo_updates"] > 0
    loaded, _ = load_checkpoint(tmp_path / "erl")
    assert loaded.num_cells == 3


def test_evolve_rl_dpo_micro_batch_exact_and_daughters_differentiate(cpu, tokenizer):
    """DPO micro-batching must match full-batch updates, and bilinear routing + growth LR must yield I(X;C) > 0."""
    import copy
    from soma.core.morphogenesis import bud_cell
    from soma.corpus.loaders import PreferenceBatch
    from soma.training.common import make_scaler
    from soma.training.evolution import CorticalEvolutionEngine
    from soma.training.optim import build_optimizer

    torch.manual_seed(0)
    cfg = tiny_config(vocab_size=tokenizer.vocab_size, default_loops=2, branch_loops=1)
    base = SOMAOrganism(cfg)
    bud_cell(base, parent=0, mutation_std=0.025, seed=7)
    ref = copy.deepcopy(base).eval().requires_grad_(False)

    prompt = torch.randint(12, 80, (4, 8))
    chosen = torch.cat([prompt, torch.randint(12, 30, (4, 20))], dim=1)
    rejected = torch.cat([prompt, torch.randint(80, 200, (4, 24))], dim=1)
    # Pad first two rows to test `_trim_pad` invariance
    chosen[:2, -4:] = tokenizer.PAD_ID
    rejected[:2, -6:] = tokenizer.PAD_ID
    batch = PreferenceBatch(torch.full((4,), 8, dtype=torch.long), chosen, rejected)

    # 1. Exact micro-batch equivalence on an awake K=2 organism (micro_batch=2 vs full batch=4 when diff_weight=0)
    awake = awake_organism(vocab_size=tokenizer.vocab_size, init_cells=2, default_loops=2, branch_loops=1)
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

    # 2. Post-mitosis specialization: I(X;C) > 0, ATP separates, and DPO acc rises with growth_lr_scale=6.0
    m = copy.deepcopy(base)
    opt = build_optimizer(
        m, lr=2e-4, weight_decay=1e-4, use_muon=False,
        family_scales={"mother": 0.65, "shell": 0.75, "memory": 0.85, "growth": 6.0},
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
    # Verify RL-ATP actually separates when advantage contrasts winning vs losing rollouts
    eng.metabolize_rl(m, out.alive_weights, torch.tensor([1.5, 1.5, -1.5, -1.5]), (chosen[:, 1:] != tokenizer.PAD_ID).float())
    assert out.mi_xc > 0.01, f"Expected I(X;C) > 0.01 after differentiation, got {out.mi_xc}"
    assert float(m.cell_col_delta.norm() + m.cell_persona.norm()) > 0.02
    assert float(m.cell_atp.max() - m.cell_atp.min()) > 1e-3, f"Expected ATP separation, got {m.cell_atp.tolist()}"
    assert accs[-1] >= 0.75, f"Expected DPO acc >= 75%, got {accs}"


def test_expression_fitness_prefers_clear_natural_replies(tokenizer):
    """Keyword-free GRPO clarity bonus must favor concise non-repetitive explanations within [0, 0.08]."""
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


def test_developmental_niche_morphogenesis_labels_and_routes_four_specialists(cpu, data_dir, tokenizer, tmp_path, monkeypatch):
    """Stage 2 evolve-rl must grow 4 labeled niche specialists (C0..C3) and soft morphogen loss must route each domain to its cell."""
    # 1. End-to-end K=1 -> K=4 mitosis labeling & niche telemetry in run_evolve_rl
    cfg = tiny_config(vocab_size=tokenizer.vocab_size, default_loops=2, branch_loops=1)
    model = SOMAOrganism(cfg)
    task = generate_verifiable_task(random.Random(3), "elementary")
    monkeypatch.setattr(evolve_rl.ReasoningTaskPool, "sample", lambda self, rng: task)
    counter = {"n": 0}

    def mixed_judge(text, _task):
        counter["n"] += 1
        ok = (counter["n"] % 2) == 0
        return ok, float(ok)

    monkeypatch.setattr(evolve_rl, "verify_reasoning_answer", mixed_judge)
    result = evolve_rl.run_evolve_rl(
        model, tokenizer, data_dir, tmp_path / "niche_erl", cpu,
        steps=12, grpo_group=4, lr=5e-4, sft_prob=0.45, sft_batch_size=4, dpo_batch_size=4,
        verifiable_prob=0.35, recall_prob=0.20, target_cells=4, tournament_candidates=2,
        niche_weight=0.15, niche_strength=0.65, apoptosis_every=0, es_every=0,
        loops=2, rollout_tokens=8, eval_every=6, save_every=6,
    )
    assert model.num_cells == 4 and result["num_cells"] == 4
    assert model.cell_labels == ["stem_mother", "math_c1", "logic_c2", "memory_c3"]
    metrics = [json.loads(line) for line in (tmp_path / "niche_erl" / "metrics_evolve_rl.jsonl").read_text().splitlines()]
    assert set(metrics[-1]["niche_routing"]) == {"dialogue", "math", "qa_logic", "memory"}

    # 2. Soft morphogen niche loss actively routes 4 distinct domain patterns to C0..C3 while keeping >=5% cooperation
    torch.manual_seed(0)
    m = awake_organism(vocab_size=128, init_cells=4, default_loops=2, branch_loops=1).train()
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    # 4 disjoint token ranges representing the 4 niches
    xs = torch.stack([
        torch.randint(12, 32, (16,)),
        torch.randint(36, 56, (16,)),
        torch.randint(60, 80, (16,)),
        torch.randint(84, 104, (16,)),
    ])
    niches = torch.tensor([0, 1, 2, 3])
    for _ in range(35):
        opt.zero_grad()
        out = m(xs, loops=2, enable_knockout=False, target_niche=niches, niche_strength=0.65)
        (out.niche_loss + 0.05 * out.diff_loss).backward()
        opt.step()
    with torch.no_grad():
        eval_out = m.eval()(xs, loops=2, enable_knockout=False)
    shares = eval_out.alive_weights.float().mean(dim=-1)  # (4, 4)
    for niche_idx in range(4):
        assert int(shares[niche_idx].argmax()) == niche_idx, f"Niche {niche_idx} failed to dominate: {shares.tolist()}"
        assert float(shares[niche_idx].min()) > 0.04, f"Soft cooperation collapsed on niche {niche_idx}: {shares.tolist()}"

    # 3. Per-turn 2D `(B, T)` morphogen_niche_loss trains mid-conversation cell switching (C0 -> C1 in ONE window!)
    torch.manual_seed(1)
    m2 = awake_organism(vocab_size=128, init_cells=4, default_loops=2, branch_loops=0).train()
    opt2 = torch.optim.AdamW(m2.parameters(), lr=4e-3)
    # One sequence whose first 12 tokens are dialogue-range (C0) and last 12 tokens are math-range (C1)
    mixed_x = torch.cat([torch.randint(12, 32, (2, 12)), torch.randint(60, 80, (2, 12))], dim=1)
    tok_niches = torch.cat([torch.zeros(2, 12, dtype=torch.long), torch.ones(2, 12, dtype=torch.long)], dim=1)
    for _ in range(35):
        opt2.zero_grad()
        out2 = m2(mixed_x, loops=2, enable_knockout=False, target_niche=tok_niches, niche_strength=0.70)
        out2.niche_loss.backward()
        opt2.step()
    with torch.no_grad():
        ev2 = m2.eval()(mixed_x, loops=2, enable_knockout=False)
    first_half = ev2.alive_weights[:, :, :12].float().mean(dim=(0, 2))
    second_half = ev2.alive_weights[:, :, 12:].float().mean(dim=(0, 2))
    assert int(first_half.argmax()) == 0, f"First half should route to C0, got {first_half.tolist()}"
    assert int(second_half.argmax()) == 1, f"Second half should route to C1, got {second_half.tolist()}"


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
