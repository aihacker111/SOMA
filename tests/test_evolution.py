"""SOMA v8 Growth & Evolution: zero-lobotomy mitosis, GNG error/CHL topology, RSOM rebirth, RL-ATP, SGES & GuidedES."""

import copy

import pytest
import torch
from conftest import awake_organism, random_ids, tiny_config

from soma.core import SOMAOrganism
from soma.core.morphogenesis import bud_cell, read_cell, rebirth_cell
from soma.core.organism import NUM_GENES
from soma.core.workspace import select_gng_parent_and_neighbor, update_gng_topology
from soma.corpus.loaders import Batch
from soma.training.evolution import CorticalEvolutionEngine
from soma.training.optim import build_optimizer, forget_cell, parameter_family, rebuild_after_mitosis
from soma.training.sges import GuidedES, SelfGuidedES, select_evo_parameters


@torch.no_grad()
def test_first_birth_changes_nothing():
    model = SOMAOrganism(tiny_config()).eval()
    assert model.epigenetic_genes.shape == (1, NUM_GENES) and NUM_GENES == 3
    x = random_ids(2, 20)
    before = model(x).logits
    bud_cell(model, mutation_std=0.02)
    assert model.num_cells == 2 and torch.allclose(before, model(x).logits, atol=1e-5)
    # Newborn routing key budding from fresh K=1 stem embryo must be orthogonal to C0's key
    dot = float((model.cell_key[0] * model.cell_key[1]).sum())
    assert abs(dot) < 1e-5
    # CHL edge wired between parent C0 and child C1
    assert bool(model.gng_edges[0, 1]) and bool(model.gng_edges[1, 0])


@torch.no_grad()
def test_exact_clone_splits_its_parents_vote():
    # Use rim_top_k=4 so K=3 -> 4 keeps all cells active and tests pure log(2) vote splitting
    model = awake_organism(init_cells=3, rim_top_k=4)
    model.cell_bias.copy_(torch.tensor([0.3, -0.2, 0.5]))
    x = random_ids(2, 20)
    before = model(x)
    bud_cell(model, parent=1, mutation_std=0.0)
    after = model(x)
    assert torch.allclose(before.logits, after.logits, atol=1e-4)
    assert torch.allclose(after.alive_weights[:, 1] * 2, before.alive_weights[:, 1], atol=1e-4)
    assert torch.allclose(after.alive_weights[:, 3], after.alive_weights[:, 1], atol=1e-5)


def test_optimizer_state_survives_mitosis():
    model = awake_organism(init_cells=2).train()
    optimizer = build_optimizer(model, lr=1e-3)
    x = random_ids(2, 20)
    model(x, target_ids=x).lm_loss.backward()
    optimizer.step()
    old = model.cell_up
    moment = optimizer.state[old]["exp_avg"].clone()
    _, remap = bud_cell(model, parent=1)
    rebuild_after_mitosis(optimizer, model, remap, lr=1e-3, weight_decay=0.04)
    grown = optimizer.state[model.cell_up]["exp_avg"]
    assert torch.equal(grown[:2], moment) and not grown[2:].any() and old not in optimizer.state
    tracked = {id(p) for g in optimizer.param_groups for p in g["params"]}
    assert tracked == {id(p) for p in model.parameters()}
    optimizer.zero_grad()
    model(x, target_ids=x).lm_loss.backward()
    optimizer.step()


def test_rebirth_clears_only_the_dead_cell_and_rewires_gng():
    model = awake_organism(init_cells=4).train()
    optimizer = build_optimizer(model, lr=1e-3)
    x = random_ids(2, 20)
    model(x, target_ids=x).lm_loss.backward()
    optimizer.step()
    others = [read_cell(model, c) for c in (1, 3)]
    rebirth_cell(model, victim=2, donor=0)
    forget_cell(optimizer, model, 2)
    for kept, cell in zip(others, (1, 3)):
        assert torch.equal(kept.cell_up, read_cell(model, cell).cell_up)
    # Victim starts with zero output projection (zero disruption) and clean CHL wire to donor
    assert model.cell_up[2].abs().max().item() == 0.0
    assert model.cell_ws_proj[2].abs().max().item() == 0.0
    assert bool(model.gng_edges[0, 2]) and not bool(model.gng_edges[1, 2])
    moment = optimizer.state[model.cell_up]["exp_avg"]
    assert not moment[2].any() and moment[0].any()
    with pytest.raises(ValueError):
        rebirth_cell(model, victim=0)


def test_every_parameter_has_a_learning_rate_family():
    """Regression: families are matched by name, so a rename could silently change a learning rate."""
    model = SOMAOrganism(tiny_config(init_cells=2))
    families = {}
    for name, _ in model.named_parameters():
        families.setdefault(parameter_family(name), set()).add(name.split(".")[0])
    assert families["shell"] == {"adapter", "motor"}
    assert families["engram"] == {"engram"}
    assert families["memory"] == {"memory"}
    assert families["growth"] == {
        "workspace", "cell_key", "cell_bias", "epigenetic_genes", "cell_down", "cell_up", "cell_ws_proj",
    }
    optimizer = build_optimizer(model, lr=1.0, family_scales={"shell": 0.75, "engram": 1.5, "memory": 0.85})
    rate = {id(p): g["lr"] for g in optimizer.param_groups for p in g["params"]}
    muon_ids = {id(p) for g in optimizer.param_groups if g["is_muon"] for p in g["params"]}
    q_param = next(model.memory.fast.q_proj.parameters())
    assert rate[id(model.adapter.tok_emb.weight)] == 0.75
    assert rate[id(model.engram.table.weight)] == 1.5
    assert rate[id(q_param)] == 0.85
    # 3D cortical column matrices receive Muon; Engram table & RIM tensors use AdamW
    assert id(model.memory.fast.q_proj.col_w) in muon_ids
    assert id(model.engram.table.weight) not in muon_ids
    assert id(model.cell_down) not in muon_ids and id(model.cell_up) not in muon_ids


def test_gng_error_driven_mitosis_and_chl_edge_aging_apoptosis(cpu):
    """Fritzke (1994) GNG: error concentrates on overloaded cell q, CHL wires & ages edges, isolated cell dies."""
    model = awake_organism(init_cells=3, gng_max_age=3)
    # Feed synthetic routing & per-token loss where C1 has high error and co-wins with C2; C0 is co-active with C1
    w = torch.zeros(2, 3, 10)
    w[:, 1, :6] = 0.7
    w[:, 2, :6] = 0.3
    w[:, 0, 6:] = 0.8
    w[:, 1, 6:] = 0.2
    loss_bt = torch.cat([torch.full((2, 6), 4.0), torch.full((2, 4), 0.2)], dim=1)
    for _ in range(20):
        update_gng_topology(model.gng_error, model.gng_edges, model.gng_edge_age, w, loss_bt, max_age=3)

    # C1 and C2 carry high error; C1 and C2 share a fresh CHL edge
    q, f_nb = select_gng_parent_and_neighbor(model.gng_error, model.gng_edges)
    assert q in (1, 2) and f_nb in (0, 1, 2) and f_nb != q
    assert bool(model.gng_edges[1, 2])

    # Midpoint mitosis between q and f_nb replaces edge (q, f) with (q, new) and (new, f)
    new_idx, _ = bud_cell(model, parent=q, mutation_std=0.01, seed=42)
    assert new_idx == 3
    assert bool(model.gng_edges[q, 3]) and bool(model.gng_edges[3, f_nb])
    assert not bool(model.gng_edges[q, f_nb])

    # Age out all edges on C2 by letting only C0 & C1 co-win while C2 never co-wins -> C2 becomes topologically isolated
    w_no_c2 = torch.zeros(2, 4, 8)
    w_no_c2[:, 0, :] = 0.6
    w_no_c2[:, 1, :] = 0.4
    w_no_c2[:, 3, :2] = 0.5  # keep C3 connected to C0/C1
    # Manually wire C2 only to C0 with age=max_age so one more step ages it out
    model.gng_edges.zero_()
    model.gng_edge_age.zero_()
    model.gng_edges[0, 1] = model.gng_edges[1, 0] = True
    model.gng_edges[0, 3] = model.gng_edges[3, 0] = True
    model.gng_edges[0, 2] = model.gng_edges[2, 0] = True
    model.gng_edge_age[0, 2] = model.gng_edge_age[2, 0] = 3
    update_gng_topology(model.gng_error, model.gng_edges, model.gng_edge_age, w_no_c2, max_age=3)
    assert not bool(model.gng_edges[2].any()), "Stale CHL edge on C2 should have been pruned"

    # Apoptosis detects topologically isolated C2 (when EMA is also low)
    engine = CorticalEvolutionEngine(cpu)
    model.cell_alive_ema.copy_(torch.tensor([0.45, 0.30, 0.05, 0.20]))
    report = engine.apoptosis(model)
    assert report is not None and report.cell == 2 and "isolated" in report.details


def _usage(engine, model, shares, steps=1000):
    for _ in range(steps):
        engine.metabolize(model, torch.tensor(shares))


def test_apoptosis_spares_healthy_cells_and_picks_the_weakest(cpu):
    """Healthy connected cells are spared; the weakest starved daughter dies."""
    engine = CorticalEvolutionEngine(cpu)
    model = SOMAOrganism(tiny_config(init_cells=4))
    # Keep graph connected so only starvation/ATP triggers apoptosis
    model.gng_edges.fill_(True)
    model.gng_edges.fill_diagonal_(False)
    for healthy in ([0.25] * 4, [0.40, 0.30, 0.20, 0.10]):
        _usage(engine, model, healthy)
        assert engine.apoptosis(model) is None
    _usage(engine, model, [0.60, 0.035, 0.345, 0.02])
    assert engine.apoptosis(model).cell == 3


def test_rl_atp_rewards_winners_and_triggers_apoptosis(cpu):
    """Counterfactual RL-ATP must reward cells active on winning rollouts and starve cells harming RL."""
    engine = CorticalEvolutionEngine(cpu)
    model = SOMAOrganism(tiny_config(init_cells=4))
    model.gng_edges.fill_(True)
    model.gng_edges.fill_diagonal_(False)
    adv = torch.tensor([1.5, 1.5, -1.5, -1.5])
    mask = torch.ones(4, 8)
    w = torch.zeros(4, 4, 8)
    w[0:2, :, :] = torch.tensor([0.20, 0.65, 0.02, 0.13]).view(1, 4, 1)
    w[2:4, :, :] = torch.tensor([0.20, 0.05, 0.62, 0.13]).view(1, 4, 1)
    for _ in range(120):
        engine.metabolize_rl(model, w, adv, mask)
    assert model.cell_atp[1] > model.cell_atp[0] > model.cell_atp[2]
    assert float(model.cell_atp[2]) < 0.25
    report = engine.apoptosis(model)
    assert report is not None and report.cell == 2 and "from C1" in report.details


def test_selection_and_sges_genome_evolution_never_regress(cpu):
    engine = CorticalEvolutionEngine(cpu)
    model = awake_organism(init_cells=1)
    x = random_ids(4, 20)
    batch = Batch(x, x)
    for expected in (2, 3):
        report, _ = engine.tournament_mitosis(model, batch, candidates=3)
        assert model.num_cells == expected
        assert engine.fitness(model, batch) == pytest.approx(report.fitness_after, abs=1e-5)
        assert all(p.grad is None for p in model.parameters())
    snapshot = copy.deepcopy(model.state_dict())
    report = engine.evolve_genome(model, batch, population=4)
    assert report.fitness_after >= report.fitness_before
    assert engine.fitness(model, batch) == pytest.approx(report.fitness_after, abs=1e-5)
    if not report.committed:
        assert all(torch.equal(v, snapshot[k]) for k, v in model.state_dict().items())


def test_sges_and_guided_es_optimize_quadratic_and_compact_evo_subspace():
    """Exact SGES (Liu et al. 2020) and GuidedES (Maheswaranathan et al. 2019) must descend smoothly in forward-only mode."""
    # 1. SelfGuidedES on a 64D anisotropic quadratic (forward-only, zero backward!)
    torch.manual_seed(0)
    target = torch.linspace(-1.0, 1.0, 64)
    w_sges = torch.nn.Parameter(torch.zeros(64))
    sges = SelfGuidedES([w_sges], sigma=0.05, lr=0.25, archive_k=8, seed=11)

    def quad_fitness() -> float:
        return -float((w_sges - target).pow(2).mean().item())

    f0 = quad_fitness()
    for _ in range(35):
        sges.step(quad_fitness, n_pairs=6)
    f1 = quad_fitness()
    assert f1 > f0 + 0.15, f"SGES failed to optimize quadratic: {f0:.4f} -> {f1:.4f}"
    assert 0.1 <= sges.alpha <= 0.9

    # 2. GuidedES with noisy surrogate subspace minimizes quadratic loss smoothly
    w_ges = torch.nn.Parameter(torch.zeros(64))
    ges = GuidedES([w_ges], sigma=0.05, lr=0.5, alpha=0.5, subspace_k=6, seed=17)
    l0_g = float(0.5 * (w_ges - target).pow(2).sum().item())
    for _ in range(25):
        w_ges.grad = (w_ges.detach() - target) + 0.05 * torch.randn(64)
        ges.record_surrogate_grads()
        ges.step(lambda: float(0.5 * (w_ges - target).pow(2).sum().item()), n_pairs=6)
    l1_g = float(0.5 * (w_ges - target).pow(2).sum().item())
    assert l1_g < l0_g * 0.4, f"GuidedES failed to minimize quadratic: {l0_g:.4f} -> {l1_g:.4f}"

    # 3. select_evo_parameters selects compact SOMA v8 evolutionary subspace (RIM + Workspace + InfiLoop + gates)
    model = awake_organism(init_cells=4)
    evo_params = select_evo_parameters(model)
    evo_count = sum(p.numel() for p in evo_params)
    assert 0 < evo_count < model.count_parameters() * 0.35
    names = {n for n, p in model.named_parameters() if any(p is ep for ep in evo_params)}
    assert {"cell_key", "cell_down", "cell_up", "cell_ws_proj", "epigenetic_genes", "infiloop_q"} <= names
