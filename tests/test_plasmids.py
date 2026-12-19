"""SOMA v8.2 PA2 Orbiting Cortical Plasmids: mitosis cloning, rebirth, HGT, ATP economy, decode graphs & stages."""

import copy
import random

import pytest
import torch
from conftest import awake_organism, random_ids, tiny_config

from soma.core import SOMAOrganism
from soma.core.generation import generate, generate_batch
from soma.core.morphogenesis import bud_cell, read_plasmid, rebirth_cell, transfer_plasmid
from soma.corpus.loaders import Batch
from soma.corpus.tasks import generate_verifiable_task
from soma.training import evolve, evolve_rl
from soma.training.common import auxiliary_loss
from soma.training.evolution import CorticalEvolutionEngine
from soma.training.optim import build_optimizer, forget_cell, forget_plasmid, rebuild_after_mitosis
from soma.training.sges import select_evo_parameters

PLASMIDS = dict(plasmids_per_cell=2, plasmid_rank=4, plasmid_div_weight=0.02)


def awake_plasmid_organism(**overrides) -> SOMAOrganism:
    model = awake_organism(**{**PLASMIDS, **overrides})
    with torch.no_grad():
        model.plasmid_up.normal_(0.0, 0.05)
        model.plasmid_bias.normal_(0.0, 0.10)
        model.plasmid_layer_gate.fill_(0.6)
    return model


def _batch(n=4, t=20, vocab=256):
    x = random_ids(n, t, vocab)
    return Batch(x, x.clone(), None, None)


@torch.no_grad()
def test_plasmids_change_the_output_and_are_counted():
    model = awake_plasmid_organism(init_cells=3)
    x = random_ids(2, 20)
    with_p = model(x).logits
    saved = model.plasmid_up.detach().clone()
    model.plasmid_up.zero_()
    assert not torch.allclose(with_p, model(x).logits, atol=1e-4), "plasmids must act on the cortex"
    model.plasmid_up.copy_(saved)
    out = model(x)
    assert out.plasmid_weights is not None and out.plasmid_weights.shape == (2, 3, 2, 20)
    # Strict dormancy reaches plasmids: sum_p w[b, c, p, t] == alive[b, c, t]
    assert torch.allclose(out.plasmid_weights.sum(dim=2), out.alive_weights, atol=1e-5)
    projected = model.projected_parameters_at(6)
    while model.num_cells < 6:
        bud_cell(model)
    assert model.count_parameters() == projected


@torch.no_grad()
def test_first_birth_with_fresh_plasmids_changes_nothing():
    model = SOMAOrganism(tiny_config(**PLASMIDS)).eval()
    x = random_ids(2, 20)
    before = model(x).logits
    bud_cell(model, mutation_std=0.02)
    assert model.plasmid_key.shape[0] == 2 and model.plasmid_atp.shape == (2, 2)
    assert torch.allclose(before, model(x).logits, atol=1e-5)


@torch.no_grad()
def test_exact_clone_with_awake_plasmids_is_invariant():
    model = awake_plasmid_organism(init_cells=3, rim_top_k=4)
    model.cell_bias.copy_(torch.tensor([0.3, -0.2, 0.5]))
    x = random_ids(2, 20)
    before = model(x)
    bud_cell(model, parent=1, mutation_std=0.0)
    after = model(x)
    assert torch.allclose(before.logits, after.logits, atol=1e-4)
    assert torch.equal(model.plasmid_up[3], model.plasmid_up[1])
    assert torch.equal(model.plasmid_atp[3], model.plasmid_atp[1])


def test_optimizer_keeps_plasmid_moments_through_mitosis_and_forgets_one_slot():
    model = awake_plasmid_organism(init_cells=2).train()
    optimizer = build_optimizer(model, lr=1e-3)
    muon_ids = {id(p) for g in optimizer.param_groups if g["is_muon"] for p in g["params"]}
    for name in ("plasmid_key", "plasmid_bias", "plasmid_down", "plasmid_up", "plasmid_layer_gate"):
        assert id(getattr(model, name)) not in muon_ids
    x = random_ids(2, 20)
    model(x, target_ids=x).lm_loss.backward()
    optimizer.step()
    moment = optimizer.state[model.plasmid_up]["exp_avg"].clone()
    _, remap = bud_cell(model, parent=1)
    assert any(old.shape[0] == 2 and new.shape[0] == 3 and new.ndim == 4 for old, new in remap)
    rebuild_after_mitosis(optimizer, model, remap, lr=1e-3, weight_decay=0.04)
    grown = optimizer.state[model.plasmid_up]["exp_avg"]
    assert torch.equal(grown[:2], moment) and not grown[2:].any()
    forget_plasmid(optimizer, model, 1, 0)
    assert not grown[1, 0].any() and grown[1, 1].any() and grown[0].any()
    forget_cell(optimizer, model, 0)
    assert not grown[0].any()
    tracked = {id(p) for g in optimizer.param_groups for p in g["params"]}
    assert tracked == {id(p) for p in model.parameters()}


@torch.no_grad()
def test_rebirth_silences_the_reborn_cells_plasmids():
    model = awake_plasmid_organism(init_cells=4)
    keep = model.plasmid_up[1].clone()
    rebirth_cell(model, victim=2, donor=0)
    assert model.plasmid_up[2].abs().max().item() == 0.0
    assert torch.equal(model.plasmid_up[1], keep)
    assert torch.allclose(model.plasmid_atp[2], torch.ones(2))


@torch.no_grad()
def test_transfer_plasmid_copies_with_light_mutation_and_restores():
    model = awake_plasmid_organism(init_cells=3)
    before = read_plasmid(model, 2, 1)
    backup = transfer_plasmid(model, 0, 0, 2, 1, mutation_std=0.02, seed=5)
    assert torch.equal(backup.up, before.up)
    src_up = model.plasmid_up[0, 0]
    rel = (model.plasmid_up[2, 1] - src_up).norm() / src_up.norm()
    assert 0.0 < float(rel) < 0.06, "copy must carry a light (~2%) mutation"
    assert float(model.plasmid_bias[2, 1]) == pytest.approx(float(model.plasmid_bias[2, 0]))


def test_taylor_credit_predicts_knockout_effect():
    model = awake_plasmid_organism(init_cells=3).train()
    with torch.no_grad():
        model.plasmid_up.mul_(0.2)  # small plasmids: first-order regime
    engine = CorticalEvolutionEngine(None)  # runtime is unused by the gradient-only helper
    x = random_ids(4, 24)
    model.zero_grad()
    model(x, target_ids=x, enable_knockout=False, init_noise_std=0.0, langevin_temp=0.0).final_lm_loss.backward()
    credit = engine.plasmid_taylor_credit(model)
    assert credit is not None and credit.shape == (3, 2)
    exact = torch.zeros(3, 2)
    model.eval()
    with torch.no_grad():
        base = float(model(x, target_ids=x).final_lm_loss)
        for c in range(3):
            for p in range(2):
                saved = model.plasmid_up[c, p].clone()
                model.plasmid_up[c, p] = 0.0
                exact[c, p] = float(model(x, target_ids=x).final_lm_loss) - base
                model.plasmid_up[c, p] = saved
    corr = torch.corrcoef(torch.stack([credit.flatten(), exact.flatten()]))[0, 1]
    assert float(corr) > 0.9, (credit, exact)


@torch.no_grad()
def test_rl_atp_rewards_plasmids_that_carry_winners():
    model = awake_plasmid_organism(init_cells=2)
    engine = CorticalEvolutionEngine(None)
    w = torch.zeros(4, 2, 2, 10)
    w[:2, 0, 0] = 0.9   # plasmid P0.0 carries rollouts 0-1 (winners)
    w[2:, 1, 1] = 0.9   # plasmid P1.1 carries rollouts 2-3 (losers)
    adv = torch.tensor([1.0, 1.0, -1.0, -1.0])
    mask = torch.ones(4, 10)
    for _ in range(40):
        engine.metabolize_plasmids_rl(model, w, adv, mask)
    assert float(model.plasmid_atp[0, 0]) > 1.0 > float(model.plasmid_atp[1, 1])
    idle = float(model.plasmid_atp[0, 1])
    assert float(model.plasmid_atp[0, 0]) > idle > float(model.plasmid_atp[1, 1]), model.plasmid_atp
    assert int(model.plasmid_atp.argmin()) == 3


def test_hgt_anti_clone_guard_and_tournament_never_regress(cpu):
    model = awake_plasmid_organism(init_cells=3)
    engine = CorticalEvolutionEngine(cpu, seed=3)
    batch = _batch()
    with torch.no_grad():
        model.gng_edges.fill_(True)
        model.gng_edges.fill_diagonal_(False)
        model.plasmid_atp.copy_(torch.tensor([[1.6, 1.2], [1.1, 0.2], [1.0, 1.0]]))
        # Every donor key is a clone of the resident P1.0 key -> anti-clone guard must refuse all of them
        clone_key = model.plasmid_key[1, 0].clone()
        model.plasmid_key[0, 0] = clone_key
        model.plasmid_key[0, 1] = clone_key
        model.plasmid_key[2, 0] = clone_key
        model.plasmid_key[2, 1] = clone_key
    snapshot = copy.deepcopy(model.state_dict())
    report = engine.horizontal_gene_transfer(model, batch, candidates=2)
    assert report is not None and not report.committed and "anti-clone" in report.details
    assert all(torch.equal(v, snapshot[k]) for k, v in model.state_dict().items())

    with torch.no_grad():
        model.plasmid_key[0, 0] = torch.randn_like(clone_key)
    report = engine.horizontal_gene_transfer(model, batch, candidates=2)
    assert report is not None and (report.cell, report.plasmid) == (1, 1) and "P0.0" in report.details
    if report.committed:
        assert report.fitness_after >= report.fitness_before
        assert engine.fitness(model, batch) == pytest.approx(report.fitness_after, abs=1e-6)
    else:
        assert all(torch.equal(v, snapshot[k]) for k, v in model.state_dict().items() if k != "plasmid_key")


def test_static_decode_runner_runs_plasmids(tokenizer):
    model = awake_plasmid_organism(vocab_size=tokenizer.vocab_size, init_cells=4, default_loops=4)
    prompt = tokenizer.encode_prompt([{"role": "user", "content": "Compute 19 + 27 - 8 step by step."}])
    kwargs = dict(temperatures=[0.0, 0.0, 0.0, 0.0], max_new_tokens=16, loops=4, think_mode="off")
    fast = generate_batch(model, prompt, fast_rollout=True, **kwargs)
    ref = generate_batch(model, prompt, fast_rollout=False, **kwargs)
    for f, r in zip(fast, ref):
        assert f.gen_ids == r.gen_ids
        assert f.fp_residual == pytest.approx(r.fp_residual, abs=1e-5)
    cached = generate(model, prompt, 16, loops=4, breadth=1, temperature=0.0, use_cache=True)
    uncached = generate(model, prompt, 16, loops=4, breadth=1, temperature=0.0, use_cache=False)
    assert cached.gen_ids == uncached.gen_ids
    assert cached.telemetry.plasmid_shares is not None and len(cached.telemetry.plasmid_shares) == 4


def test_plasmid_diversity_loss_reaches_the_objective_and_evo_subspace():
    model = awake_plasmid_organism(init_cells=2).train()
    with torch.no_grad():
        model.plasmid_key[0, 1] = model.plasmid_key[0, 0]
    x = random_ids(2, 16)
    out = model(x, target_ids=x)
    assert float(out.plasmid_div_loss) > 0.0
    aux = auxiliary_loss(model, out)
    model.cfg.plasmid_div_weight = 0.0
    assert float(aux) > float(auxiliary_loss(model, out))
    evo_ids = {id(p) for p in select_evo_parameters(model)}
    assert id(model.plasmid_up) in evo_ids and id(model.plasmid_key) in evo_ids


def test_stage2_evolve_grows_plasmids_and_runs_hgt(cpu, data_dir, tokenizer, tmp_path):
    model = SOMAOrganism(tiny_config(vocab_size=tokenizer.vocab_size, default_loops=2, **PLASMIDS))
    result = evolve.run_evolution(
        model, tokenizer, data_dir, tmp_path / "s2p", cpu,
        steps=10, batch_size=4, grad_accum=1, lr=6e-4, target_cells=3, tournament_candidates=2,
        es_every=0, apoptosis_every=0, replay_every=0, eval_every=5, save_every=5,
        hgt_every=3, hgt_candidates=2,
    )
    assert model.num_cells == 3 and model.plasmid_up.shape[0] == 3 and model.plasmid_atp.shape == (3, 2)
    assert "hgt_commits" in result
    assert not torch.allclose(model.plasmid_atp, torch.ones_like(model.plasmid_atp)), "ATP must be metabolized"


def test_stage3_sges_and_grpo_run_rl_hgt(cpu, data_dir, tokenizer, tmp_path, monkeypatch):
    model = awake_plasmid_organism(vocab_size=tokenizer.vocab_size, init_cells=2, default_loops=2)
    result = evolve_rl.run_evolve_rl(
        model, tokenizer, data_dir, tmp_path / "s3p_sges", cpu,
        rl_method="sges", steps=4, sges_pairs=2, sges_math_tasks=1, sges_recall_tasks=1,
        dpo_batch_size=2, sft_batch_size=2, target_cells=3, tournament_candidates=2, apoptosis_every=0,
        loops=2, rollout_tokens=8, eval_every=2, save_every=2, hgt_every=2,
    )
    assert result["method"] == "sges" and model.num_cells == 3 and "hgt_commits" in result
    assert all(p.grad is None for p in model.parameters())

    model = awake_plasmid_organism(vocab_size=tokenizer.vocab_size, init_cells=2, default_loops=2)
    task = generate_verifiable_task(random.Random(2), "elementary")
    monkeypatch.setattr(evolve_rl.ReasoningTaskPool, "sample_with_domain", lambda self, rng: ("arith", task))
    monkeypatch.setattr(evolve_rl.ReasoningTaskPool, "observe", lambda self, dom, rate: None)
    flip = {"n": 0}

    def judge(text, _task):
        flip["n"] += 1
        return flip["n"] % 2 == 0, float(flip["n"] % 2 == 0)

    monkeypatch.setattr(evolve_rl, "verify_reasoning_answer", judge)
    atp0 = model.plasmid_atp.clone()
    result = evolve_rl.run_evolve_rl(
        model, tokenizer, data_dir, tmp_path / "s3p_grpo", cpu,
        rl_method="grpo", steps=8, grpo_group=4, lr=5e-4, sft_prob=0.3, sft_batch_size=4, dpo_batch_size=4,
        verifiable_prob=0.5, recall_prob=0.0, target_cells=3, tournament_candidates=2, apoptosis_every=0,
        es_every=0, loops=2, rollout_tokens=8, eval_every=4, save_every=4, hgt_every=4,
    )
    assert result["method"] == "grpo" and model.num_cells == 3 and "hgt_commits" in result
    assert model.plasmid_atp.shape == (3, 2) and not torch.allclose(model.plasmid_atp[:2], atp0)
