"""Growth: births that change nothing, optimizer state that survives, and selection that is fair."""

import copy

import pytest
import torch
from conftest import awake_organism, random_ids, tiny_config

from soma.core import SOMAOrganism
from soma.core.morphogenesis import bud_cell, read_cell, rebirth_cell
from soma.corpus.loaders import Batch
from soma.training.evolution import CorticalEvolutionEngine
from soma.training.optim import build_optimizer, forget_cell, parameter_family, rebuild_after_mitosis


@torch.no_grad()
def test_first_birth_changes_nothing():
    model = SOMAOrganism(tiny_config()).eval()
    x = random_ids(2, 20)
    before = model(x).logits
    bud_cell(model, mutation_std=0.0)
    assert model.num_cells == 2 and torch.allclose(before, model(x).logits, atol=1e-4)


@torch.no_grad()
def test_exact_clone_splits_its_parents_vote():
    model = awake_organism(init_cells=3)
    model.engine.perc_proj.weight.zero_()  # without coupling, only the vote can change the output
    model.alive_bias.copy_(torch.tensor([0.3, -0.2, 0.5]))
    x = random_ids(2, 20)
    before = model(x)
    bud_cell(model, parent=1, mutation_std=0.0)
    after = model(x)
    assert torch.allclose(before.logits, after.logits, atol=1e-4)
    assert torch.allclose(after.alive_weights[:, 1] * 2, before.alive_weights[:, 1], atol=1e-4)


def test_optimizer_state_survives_mitosis():
    model = awake_organism(init_cells=2).train()
    optimizer = build_optimizer(model, lr=1e-3)
    x = random_ids(2, 20)
    model(x, target_ids=x).lm_loss.backward()
    optimizer.step()
    old = model.d_niche_w2
    moment = optimizer.state[old]["exp_avg"].clone()
    _, remap = bud_cell(model, parent=1)
    rebuild_after_mitosis(optimizer, model, remap, lr=1e-3, weight_decay=0.04)
    grown = optimizer.state[model.d_niche_w2]["exp_avg"]
    assert torch.equal(grown[:1], moment) and not grown[1:].any() and old not in optimizer.state
    tracked = {id(p) for g in optimizer.param_groups for p in g["params"]}
    assert tracked == {id(p) for p in model.parameters()}
    optimizer.zero_grad()
    model(x, target_ids=x).lm_loss.backward()
    optimizer.step()


def test_rebirth_clears_only_the_dead_cell():
    model = awake_organism(init_cells=4).train()
    optimizer = build_optimizer(model, lr=1e-3)
    x = random_ids(2, 20)
    model(x, target_ids=x).lm_loss.backward()
    optimizer.step()
    others = [read_cell(model, c) for c in (1, 3)]
    rebirth_cell(model, victim=2, donor=0)
    forget_cell(optimizer, model, 2)
    for kept, cell in zip(others, (1, 3)):
        assert torch.equal(kept.d_niche_w1, read_cell(model, cell).d_niche_w1)
    moment = optimizer.state[model.d_niche_w2]["exp_avg"]
    assert not moment[1].any() and moment[0].any() and moment[2].any()
    with pytest.raises(ValueError):
        rebirth_cell(model, victim=0)


def test_every_parameter_has_a_learning_rate_family():
    """Regression: families are matched by name, so a rename could silently change a learning rate."""
    model = SOMAOrganism(tiny_config(init_cells=2))
    families = {}
    for name, _ in model.named_parameters():
        families.setdefault(parameter_family(name), set()).add(name.split(".")[0])
    assert families["shell"] == {"adapter", "prelude", "coda"}
    assert families["memory"] == {"memory"}
    assert families["growth"] == {
        "engine", "exit_head", "mother_persona", "morphogen_dna", "alive_bias", "epigenetic_genes", "d_q_down",
        "d_q_up", "d_v_down", "d_v_up", "d_niche_w1", "d_niche_w3", "d_niche_w2", "d_persona",
    }
    optimizer = build_optimizer(model, lr=1.0, family_scales={"shell": 0.75, "memory": 0.85})
    rate = {id(p): g["lr"] for g in optimizer.param_groups for p in g["params"]}
    assert rate[id(model.adapter.tok_emb.weight)] == 0.75 and rate[id(model.memory.fast.q_proj.weight)] == 0.85


def _usage(engine, model, shares, steps=1000):
    for _ in range(steps):
        engine.metabolize(model, torch.tensor(shares))


def test_apoptosis_spares_healthy_cells_and_picks_the_weakest(cpu):
    """Regression: at high loss every cell starved, and the lowest index died instead of the weakest."""
    engine = CorticalEvolutionEngine(cpu)
    model = SOMAOrganism(tiny_config(init_cells=4))
    for healthy in ([0.25] * 4, [0.40, 0.30, 0.20, 0.10]):
        _usage(engine, model, healthy)
        assert engine.apoptosis(model) is None
    _usage(engine, model, [0.60, 0.035, 0.345, 0.02])
    assert engine.apoptosis(model).cell == 3


def test_selection_never_makes_fitness_worse(cpu):
    engine = CorticalEvolutionEngine(cpu)
    model = awake_organism(init_cells=1)
    x = random_ids(4, 20)
    batch = Batch(x, x)
    for expected in (2, 3):
        report, _ = engine.tournament_mitosis(model, batch, candidates=3)
        assert model.num_cells == expected
        assert engine.fitness(model, batch) == pytest.approx(report.fitness_after, abs=1e-5)
    snapshot = copy.deepcopy(model.state_dict())
    report = engine.evolve_genome(model, batch, population=4)
    assert report.fitness_after >= report.fitness_before
    assert engine.fitness(model, batch) == pytest.approx(report.fitness_after, abs=1e-5)
    if not report.committed:
        assert all(torch.equal(v, snapshot[k]) for k, v in model.state_dict().items())
