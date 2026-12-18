"""Growth: newborn invariance (NUM_GENES=5), optimizer continuity, GradMax tournament, RL-ATP & Darwinian apoptosis."""

import copy

import pytest
import torch
from conftest import awake_organism, random_ids, tiny_config

from soma.core import SOMAOrganism
from soma.core.morphogenesis import bud_cell, read_cell, rebirth_cell
from soma.core.organism import NUM_GENES
from soma.corpus.loaders import Batch
from soma.training.evolution import CorticalEvolutionEngine
from soma.training.optim import build_optimizer, forget_cell, parameter_family, rebuild_after_mitosis


@torch.no_grad()
def test_first_birth_changes_nothing():
    model = SOMAOrganism(tiny_config()).eval()
    assert model.epigenetic_genes.shape == (1, NUM_GENES)
    x = random_ids(2, 20)
    before = model(x).logits
    bud_cell(model, mutation_std=0.02)
    assert model.num_cells == 2 and torch.allclose(before, model(x).logits, atol=1e-5)
    # Newborn DNA budding from Mother must be orthogonal to Mother's DNA
    dot = float((model.morphogen_dna[0] * model.morphogen_dna[1]).sum())
    assert abs(dot) < 1e-5


@torch.no_grad()
def test_exact_clone_splits_its_parents_vote():
    model = awake_organism(init_cells=3)
    model.engine.perc_up.weight.zero_()  # without coupling, only the vote can change the output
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
    old = model.cell_col_delta
    moment = optimizer.state[old]["exp_avg"].clone()
    _, remap = bud_cell(model, parent=1)
    rebuild_after_mitosis(optimizer, model, remap, lr=1e-3, weight_decay=0.04)
    grown = optimizer.state[model.cell_col_delta]["exp_avg"]
    assert torch.equal(grown[:2], moment) and not grown[2:].any() and old not in optimizer.state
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
        assert torch.equal(kept.cell_col_delta, read_cell(model, cell).cell_col_delta)
    moment = optimizer.state[model.cell_col_delta]["exp_avg"]
    assert not moment[2].any() and moment[0].any() and moment[1].any() and moment[3].any()
    with pytest.raises(ValueError):
        rebirth_cell(model, victim=0)


def test_every_parameter_has_a_learning_rate_family():
    """Regression: families are matched by name, so a rename could silently change a learning rate."""
    model = SOMAOrganism(tiny_config(init_cells=2))
    families = {}
    for name, _ in model.named_parameters():
        families.setdefault(parameter_family(name), set()).add(name.split(".")[0])
    assert families["shell"] == {"adapter", "motor"}
    assert families["memory"] == {"memory"}
    assert families["growth"] == {
        "engine", "morphogen_dna", "alive_bias", "epigenetic_genes", "cell_col_delta", "cell_persona",
    }
    optimizer = build_optimizer(model, lr=1.0, family_scales={"shell": 0.75, "memory": 0.85})
    rate = {id(p): g["lr"] for g in optimizer.param_groups for p in g["params"]}
    muon_ids = {id(p) for g in optimizer.param_groups if g["is_muon"] for p in g["params"]}
    q_param = next(model.memory.fast.q_proj.parameters())
    assert rate[id(model.adapter.tok_emb.weight)] == 0.75 and rate[id(q_param)] == 0.85
    # 3D cortical column matrices (4, 16, 16) receive independent Muon orthogonalization; epigenetic tensors use AdamW
    assert id(model.memory.fast.q_proj.col_w) in muon_ids
    assert id(model.cell_col_delta) not in muon_ids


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


def test_rl_atp_rewards_winners_and_triggers_apoptosis(cpu):
    """Counterfactual RL-ATP must reward cells active on winning rollouts and starve cells harming RL."""
    engine = CorticalEvolutionEngine(cpu)
    model = SOMAOrganism(tiny_config(init_cells=4))
    # 4 rollouts, T=8 tokens: rollouts 0,1 win (+1.5), rollouts 2,3 lose (-1.5)
    # C1 leads winning rollouts; C2 leads losing rollouts; C0 & C3 stay neutral
    adv = torch.tensor([1.5, 1.5, -1.5, -1.5])
    mask = torch.ones(4, 8)
    w = torch.zeros(4, 4, 8)
    w[0:2, :, :] = torch.tensor([0.20, 0.65, 0.02, 0.13]).view(1, 4, 1)
    w[2:4, :, :] = torch.tensor([0.20, 0.05, 0.62, 0.13]).view(1, 4, 1)
    for _ in range(120):
        engine.metabolize_rl(model, w, adv, mask)
    assert model.cell_atp[1] > model.cell_atp[0] > model.cell_atp[2]
    assert float(model.cell_atp[2]) < 0.25
    # Even though C2's average usage (32%) is well above 4%, RL-ATP starvation must trigger apoptosis on C2
    report = engine.apoptosis(model)
    assert report is not None and report.cell == 2 and "from C1" in report.details


def test_selection_never_makes_fitness_worse(cpu):
    engine = CorticalEvolutionEngine(cpu)
    model = awake_organism(init_cells=1)
    x = random_ids(4, 20)
    batch = Batch(x, x)
    for expected in (2, 3):
        report, _ = engine.tournament_mitosis(model, batch, candidates=3, parent=0)
        assert model.num_cells == expected
        assert engine.fitness(model, batch) == pytest.approx(report.fitness_after, abs=1e-5)
        # GradMax probe must leave parameter .grad untouched and produce DNA orthogonal to earlier cells
        assert all(p.grad is None for p in model.parameters())
        new_dna = model.morphogen_dna[expected - 1]
        for prev in range(expected - 1):
            assert abs(float((model.morphogen_dna[prev] * new_dna).sum())) < 1e-5
    snapshot = copy.deepcopy(model.state_dict())
    report = engine.evolve_genome(model, batch, population=4)
    assert report.fitness_after >= report.fitness_before
    assert engine.fitness(model, batch) == pytest.approx(report.fitness_after, abs=1e-5)
    if not report.committed:
        assert all(torch.equal(v, snapshot[k]) for k, v in model.state_dict().items())


def test_mitosis_gradmax_uses_checkpointing_and_matches_chunked_fitness(cpu):
    """Regression: _score_mother_newborn runs in eval()+enable_grad(); must keep grad_checkpoint active and match fitness."""
    from dataclasses import replace

    engine = CorticalEvolutionEngine(cpu)
    model = awake_organism(init_cells=3)
    model.cfg = replace(model.cfg, grad_checkpoint=True)
    x = random_ids(6, 20)
    batch = Batch(x, x)
    report, _ = engine.tournament_mitosis(model, batch, candidates=2, parent=0)
    assert model.num_cells == 4
    assert engine.fitness(model, batch) == pytest.approx(report.fitness_after, abs=1e-5)
    assert all(p.grad is None for p in model.parameters())


def test_morphogen_niche_loss_phase_mask_and_context_mitosis(cpu):
    """Verify soft KL niche loss (zero at 65/35, micro-batch exact with unborn niches), math `<THINK>` mask, and C3 context mitosis."""
    from soma.core.losses import math_think_niche_mask, morphogen_niche_loss

    k = 4
    tok_valid = torch.ones(4, 10)
    niches = torch.tensor([0, 1, 2, 3])
    # Exact 65/35 soft target -> KL must be ~0.0
    s, off = 0.65, 0.35 / 3.0
    w_exact = torch.full((4, k, 10), off)
    for i in range(4):
        w_exact[i, i, :] = s
    assert float(morphogen_niche_loss(w_exact, niches, tok_valid, niche_strength=s)) < 1e-6

    # Wrong cell dominant -> strictly positive KL
    w_wrong = w_exact.roll(shifts=1, dims=1)
    assert float(morphogen_niche_loss(w_wrong, niches, tok_valid, niche_strength=s)) > 0.3

    # Exact micro-batch equivalence even when some niches are unborn (K=2, niches=[0, 1, 2, 3])
    w_k2 = torch.tensor([
        [[0.8, 0.2]] * 10,
        [[0.3, 0.7]] * 10,
        [[0.5, 0.5]] * 10,
        [[0.4, 0.6]] * 10,
    ]).transpose(1, 2)  # (4, 2, 10)
    full = morphogen_niche_loss(w_k2, niches, tok_valid, niche_strength=0.65)
    mb_a = morphogen_niche_loss(w_k2[:2], niches[:2], tok_valid[:2], niche_strength=0.65) * 0.5
    mb_b = morphogen_niche_loss(w_k2[2:], niches[2:], tok_valid[2:], niche_strength=0.65) * 0.5
    assert float(mb_b) == 0.0
    assert torch.allclose(full, mb_a + mb_b, atol=1e-6)

    # Math `<THINK>` phase mask releases strictly post-`</THINK>` tokens only on math rows (`target_niche == 1`)
    end_think = 9
    ids = torch.tensor([
        [1, 2, 8, 3, 9, 4, 5],  # C0 dialogue: stays all 1.0 even with </THINK>
        [1, 2, 8, 3, 9, 4, 5],  # C1 math: 1.0 up through pos 4 (</THINK>), 0.0 at pos 5..6
        [1, 2, 3, 4, 5, 6, 7],  # C1 math without </THINK>: stays all 1.0
    ])
    mask = math_think_niche_mask(ids, torch.tensor([0, 1, 1]), end_think)
    assert mask[0].tolist() == [1.0] * 7
    assert mask[1].tolist() == [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0]
    assert mask[2].tolist() == [1.0] * 7

    # Memory-niche mitosis (`batch.context is not None`) uses context in GradMax & fitness and tags `memory_c3`
    engine = CorticalEvolutionEngine(cpu)
    model = awake_organism(init_cells=3)
    x = random_ids(4, 18)
    ctx = random_ids(4, 14)
    batch = Batch(x, x, ctx, ("memory",) * 4)
    report, _ = engine.tournament_mitosis(model, batch, candidates=2, parent=0, label="memory_c3")
    assert model.num_cells == 4 and model.cell_labels[3] == "memory_c3"
    assert engine.fitness(model, batch) == pytest.approx(report.fitness_after, abs=1e-5)
    assert all(p.grad is None for p in model.parameters())


def test_v7_column_self_partitioning_gradient_isolation_and_causal_lesion():
    """SOMA v7 core proofs: exact newborn invariance across K=1..4, gradient concentration in owned column, and causal lesion."""
    torch.manual_seed(0)
    # 8 cortical columns -> 4 shared trunk (0..3) + 4 specialist columns (4..7: C0..C3)
    cfg = tiny_config(d_model=64, n_columns=8, n_heads=8, n_kv_heads=2, core_mlp=128, core_memories=192, init_cells=1)
    model = SOMAOrganism(cfg).eval()
    x = random_ids(2, 16)
    base_logits = model(x).logits

    # 1. Sequential K=1 -> K=4 mitosis from Mother preserves exact newborn invariance (<1e-5) with minimal growth params
    for expected in (2, 3, 4):
        bud_cell(model, parent=0, mutation_std=0.02, seed=100 + expected)
        assert model.num_cells == expected
        assert torch.allclose(model(x).logits, base_logits, atol=1e-5), f"Newborn invariance broken at K={expected}"

    # 2. Apply column_partition_loss to separate the 4 specialist columns (C0->col4, C1->col5, C2->col6, C3->col7)
    model.train()
    opt = torch.optim.AdamW([model.cell_col_delta], lr=0.2)
    for _ in range(40):
        opt.zero_grad()
        model.column_partition_loss().backward()
        opt.step()
    prof = torch.tanh(model.cell_col_delta.detach())  # (4, L, 8)
    assert prof[:, :, :4].abs().max() < 0.05, "Shared trunk columns 0..3 must remain neutral"
    for c_idx in range(4):
        assert prof[c_idx, :, 4 + c_idx].min() > 0.70, f"Cell C{c_idx} failed to claim specialist column {4 + c_idx}"

    # 3. Gradient isolation via chain rule: when C1 (Math, col 5) leads, SwiGLU col 5 receives >2.5x stronger grad than C0's col 4
    model.zero_grad()
    out = model(x, target_ids=x, forced_cell=1, enable_knockout=False)
    out.lm_loss.backward()
    sw_grad = model.core_layers[0].ffn.w1_col.grad  # (8, col_h, col_d)
    g_col5 = float(sw_grad[5].norm())
    g_col4 = float(sw_grad[4].norm())
    assert g_col5 > 2.5 * g_col4, f"Expected Math col 5 grad ({g_col5:.4f}) > 2.5x Dialogue col 4 grad ({g_col4:.4f})"

    # 4. True causal lesion: ablating C1 physically silences specialist column 5 across all late loops
    model.eval()
    with torch.no_grad():
        lesioned_a = model(x, ablate_cells=[1], ablate_at_step=0, loops=2).logits
        # Perturb column 5 of SwiGLU at every layer: if column 5 is truly silenced on late loops, output matches
        saved_w1 = [layer.ffn.swiglu.w1_col[5].clone() if hasattr(layer.ffn, "swiglu") else layer.ffn.w1_col[5].clone() for layer in model.core_layers]
        for layer in model.core_layers:
            target_w = layer.ffn.swiglu.w1_col if hasattr(layer.ffn, "swiglu") else layer.ffn.w1_col
            target_w[5].add_(5.0)
        lesioned_b = model(x, ablate_cells=[1], ablate_at_step=0, loops=2).logits
        intact_diff = (model(x, loops=2).logits - base_logits).abs().max().item()
        for layer, orig in zip(model.core_layers, saved_w1):
            target_w = layer.ffn.swiglu.w1_col if hasattr(layer.ffn, "swiglu") else layer.ffn.w1_col
            target_w[5].copy_(orig)
    assert torch.allclose(lesioned_a, lesioned_b, atol=1e-5), "Ablating C1 must physically silence specialist column 5"
    assert intact_diff > 1e-2

    # 5. Rebirth from a specialized donor (C1) must reset victim's (C2) column profile to neutral (not hijack donor's col 5)
    rebirth_cell(model, victim=2, donor=1)
    assert model.cell_col_delta[2].abs().max().item() == 0.0
    assert model.cell_persona[2].abs().max().item() == 0.0
