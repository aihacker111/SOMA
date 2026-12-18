"""SOMA v7 recurrent associative cortex: budget, causality, isolation, exact KV-cache, epigenetics and checkpointing."""

import copy
from collections import deque
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
import yaml
from conftest import ROOT, awake_organism, random_ids, tiny_config

from soma.core import SOMAConfig, SOMAOrganism, load_checkpoint, save_checkpoint
from soma.core.cortex import HybridDAMFFN, MHGatedDAMFFN, RelationalAttention
from soma.core.graph import build_cortical_graph
from soma.core.losses import differentiation_loss
from soma.core.morphogenesis import bud_cell
from soma.core.primitives import CorticalColumnLinear, build_rope_cache, column_shuffle
from soma.evaluation import TransformerBaseline
from soma.evaluation.ablation import build_variant
from soma.training.optim import build_optimizer


def shipped_config() -> dict:
    return yaml.safe_load((ROOT / "configs/soma_v7_5m.yaml").read_text())["model"]


def test_shipped_config_has_the_documented_size():
    model = SOMAOrganism(SOMAConfig.from_dict(shipped_config()))
    assert model.count_parameters() == 4_987_385
    assert model.projected_parameters_at(4) == 4_989_131
    while model.num_cells < 4:
        bud_cell(model)
    parts = model.parameter_breakdown()
    part_keys = (
        "language_adapter", "motor_readout", "sensory_memory", "associative_cortex",
        "cortical_engine", "differentiated_cells",
    )
    assert model.count_parameters() == 4_989_131 == sum(parts[k] for k in part_keys)
    assert model.count_parameters() <= model.cfg.param_cap
    reference = TransformerBaseline.matching(model.cfg, model.count_parameters())
    assert abs(reference.count_parameters() / model.count_parameters() - 1) < 0.01
    dense_256 = build_variant("dense_256", SOMAConfig.from_dict(shipped_config()))
    assert 4_000_000 < dense_256.count_parameters() <= 5_000_000


def test_config_mistakes_are_errors():
    with pytest.raises(ValueError, match="v4/v5"):
        SOMAConfig.from_dict({"emb_dim": 128})
    with pytest.raises(ValueError, match="param_cap"):
        SOMAOrganism(SOMAConfig.from_dict({**shipped_config(), "vocab_size": 8192}))


def test_cortical_graph_is_symmetric_and_compact():
    for k in range(2, 9):
        for degree in (3, 4):
            idx, mask = build_cortical_graph(k, degree)
            edges = {i: {int(j) for j, real in zip(idx[i], mask[i]) if real} for i in range(k)}
            assert all(i not in nbs for i, nbs in edges.items())
            if k <= degree + 1 or degree == 4:
                assert all(i in edges[j] for i in edges for j in edges[i]), f"K={k} degree={degree}"
            dist, queue = {0: 0}, deque([0])
            while queue:
                u = queue.popleft()
                for v in edges[u] - dist.keys():
                    dist[v] = dist[u] + 1
                    queue.append(v)
            assert len(dist) == k
            if k <= degree + 1:
                assert max(dist.values()) == 1


@torch.no_grad()
@pytest.mark.parametrize("cells", [1, 4])
@pytest.mark.parametrize("tol", [0.0, 0.05])
def test_no_token_sees_the_future(cells, tol):
    model = awake_organism(init_cells=cells, early_exit_tol=tol)
    x = random_ids(2, 40)
    changed = x.clone()
    changed[:, 23:] = random_ids(2, 17)
    state = model.encode_memory(random_ids(2, 20))
    a, b = (model(ids, mem_state=state).logits[:, :23] for ids in (x, changed))
    assert torch.allclose(a, b, atol=1e-4)


@torch.no_grad()
def test_packed_documents_do_not_influence_each_other():
    model = awake_organism(init_cells=3)
    second = torch.cat([torch.ones(1, 1, dtype=torch.long), random_ids(1, 20)], dim=1)
    logits = []
    for _ in range(2):
        first = torch.cat([torch.ones(1, 1, dtype=torch.long), random_ids(1, 12)], dim=1)
        logits.append(model(torch.cat([first, second], dim=1), use_doc_mask=True).logits[:, 13:])
    assert torch.allclose(*logits, atol=1e-4)


@torch.no_grad()
def test_padding_changes_nothing():
    model = awake_organism(init_cells=3)
    x = random_ids(2, 20)
    a, b = model(x, target_ids=x), model(F.pad(x, (0, 11)), target_ids=F.pad(x, (0, 11)))
    assert torch.allclose(a.logits, b.logits[:, :20], atol=1e-4)
    for name in ("lm_loss", "final_lm_loss", "eq_loss", "diff_loss", "exit_ent_loss"):
        assert torch.allclose(getattr(a, name), getattr(b, name), atol=1e-4), name
    assert a.fp_residual == pytest.approx(b.fp_residual, abs=1e-4)


@torch.no_grad()
@pytest.mark.parametrize("cells", [1, 4])
@pytest.mark.parametrize("with_mem", [False, True])
def test_exact_incremental_cache_matches_full_forward(cells, with_mem):
    """Per-loop SOMACache (DeltaNet + FoX + KV Episodic LSR2) must match full forward across chunk boundaries."""
    model = awake_organism(init_cells=cells, default_loops=4, branch_loops=2)
    x = random_ids(2, 32)  # 4 full episodic chunks of size 8 (prefill=13 cuts across chunk boundary)
    mem_state = model.encode_memory(random_ids(2, 20)) if with_mem else None

    full = model(x, loops=4, mem_state=mem_state)

    # Prefill first 13 tokens (1.625 episodic chunks), then decode 19 tokens one-by-one using SOMACache
    prefill = model(x[:, :13], loops=4, mem_state=mem_state, use_cache=True)
    assert prefill.cache is not None and prefill.cache.seq_pos == 13
    chunks = [prefill.logits]
    cache = prefill.cache
    last_out = prefill
    for t in range(13, x.shape[1]):
        last_out = model(x[:, t : t + 1], loops=4, cache=cache, use_cache=True)
        cache = last_out.cache
        chunks.append(last_out.logits)
    cached_logits = torch.cat(chunks, dim=1)
    assert torch.allclose(cached_logits, full.logits, atol=1e-4), (
        f"max diff={(cached_logits - full.logits).abs().max().item():.2e}"
    )
    assert torch.allclose(last_out.mem_state.fast_weights, full.mem_state.fast_weights, atol=1e-4)
    assert torch.equal(last_out.mem_state.ep_valid, full.mem_state.ep_valid)
    v = full.mem_state.ep_valid
    assert torch.allclose(last_out.mem_state.ep_keys[v], full.mem_state.ep_keys[v], atol=1e-4)
    assert torch.allclose(last_out.mem_state.ep_vals[v], full.mem_state.ep_vals[v], atol=1e-4)


@torch.no_grad()
def test_epigenetic_temperature_and_episodic_genes_differentiate_cells():
    """Epigenetic genes [3]=dam_temp_shift and [4]=ep_gain must modulate only the mutated cell."""
    model = awake_organism(init_cells=3, default_loops=4, branch_loops=2)
    model.engine.perc_up.weight.zero_()  # isolate cell streams from reaction-diffusion
    x = random_ids(2, 24)
    mem_state = model.encode_memory(random_ids(2, 20))

    mother_before = model(x, mem_state=mem_state, forced_cell=0).logits
    d1_before = model(x, mem_state=mem_state, forced_cell=1).logits

    # Mutate Daughter 1's DAM temperature shift (memorization vs generalization)
    model.epigenetic_genes[1, 3].add_(1.5)
    mother_after_temp = model(x, mem_state=mem_state, forced_cell=0).logits
    d1_after_temp = model(x, mem_state=mem_state, forced_cell=1).logits
    assert torch.allclose(mother_before, mother_after_temp, atol=1e-5)
    assert not torch.allclose(d1_before, d1_after_temp, atol=1e-3)

    # Mutate Daughter 1's episodic recall gain
    d1_mid = d1_after_temp
    model.epigenetic_genes[1, 4].add_(1.5)
    mother_after_ep = model(x, mem_state=mem_state, forced_cell=0).logits
    d1_after_ep = model(x, mem_state=mem_state, forced_cell=1).logits
    assert torch.allclose(mother_before, mother_after_ep, atol=1e-5)
    assert not torch.allclose(d1_mid, d1_after_ep, atol=1e-3)


def test_relational_branch_can_focus_on_one_match():
    """Regression: unit-length queries and keys kept this attention within 1.4x of uniform."""
    branch = RelationalAttention(d_model=32, rel_heads=1, head_dim=32)
    with torch.no_grad():
        branch.q_proj.weight.copy_(torch.eye(32))
        branch.k_proj.weight.copy_(torch.eye(32))
        branch.o_proj.weight.copy_(torch.eye(32))
        branch.role_proj.weight.copy_(torch.eye(32))
        branch.gate.fill_(100.0)
        h = F.one_hot(torch.arange(24) % 24, 32).float()[None] * 5.0
        h[:, -1] = h[:, 6]
        cos, sin = build_rope_cache(24, 32, h.device, h.dtype, base=1e9)
        cos, sin = torch.ones_like(cos), torch.zeros_like(sin)
        position = torch.eye(24, 32)
        branch.role_proj.forward = lambda _: position[None]
        out = branch(h, cos, sin, None)[0, -1]
    assert out[6] + out[23] > 0.9, out


@torch.no_grad()
def test_all_components_can_be_switched_off():
    x = random_ids(2, 20)
    full = SOMAOrganism(tiny_config()).count_parameters()
    for overrides in (
        {"n_columns": 1, "thalamus_dim": 0, "tract_rank": 0, "ffn_tract_rank": 0},
        {"tract_rank": 0, "ffn_tract_rank": 0},
        {"use_fast_weights": False},
        {"use_mem_conv": False},
        {"use_episodic": False},
        {"use_slots": True},
        {"branch_loops": 0},
        {"core_arch": "all_fox"},
        {"core_arch": "all_selective"},
        {"core_arch": "all_standard"},
        {"ffn_type": "swiglu", "dam_mode": "lse"},
        {"ffn_type": "sandwich", "dam_mode": "lse"},
        {"ffn_type": "hetero_dam", "dam_mode": "lsr"},
        {"ffn_type": "mh_gdam", "dam_mode": "hybrid"},
    ):
        model = awake_organism(init_cells=2, **overrides)
        assert model.count_parameters() < full * 3
        assert torch.isfinite(model(x, target_ids=x).lm_loss), overrides


def test_hybrid_dam_matches_exact_energy_gradient():
    dam = HybridDAMFFN(64, n_memories=128, mode="hybrid")
    u = torch.randn(2, 8, 64, requires_grad=True)
    out_ana, energy = dam(u, return_energy=True)
    (auto_g,) = torch.autograd.grad(energy.sum(), u)
    expected = -F.softplus(dam.raw_eta) * auto_g
    assert torch.allclose(out_ana, expected, atol=1e-5)


@torch.no_grad()
def test_column_gated_dam_is_scale_invariant_and_clone_energy_symmetric():
    dam = MHGatedDAMFFN(64, n_memories_per_head=32, n_mem_heads=4, mode="hybrid").eval()
    h = torch.randn(2, 12, 64)
    gate = torch.tensor([1.0, 1.0, 1.5, 0.0]).view(1, 1, 4)
    out_a, head_e_a = dam(h, col_gate=gate, return_energy=True, return_head_energy=True)
    # Scaling column keys xi_key must leave normalized cosine-energy MH-GDAM output invariant
    xi_orig = [p.detach().clone() for p in dam.xi_key]
    for p in dam.xi_key:
        p.mul_(16.0)
    out_b, head_e_b = dam(h, col_gate=gate, return_energy=True, return_head_energy=True)
    for p, orig in zip(dam.xi_key, xi_orig):
        p.copy_(orig)
    assert torch.allclose(out_a, out_b, atol=1e-4, rtol=1e-4)
    assert torch.allclose(head_e_a, head_e_b, atol=1e-3, rtol=1e-3)
    assert head_e_a.shape == (2, 12, 4)

    # Exact mother clone must receive identical projected cell DAM energy as Mother (no structural offset)
    model = SOMAOrganism(tiny_config(ffn_type="parallel_mh", core_layers=4, dam_mode="hybrid")).eval()
    bud_cell(model, parent=0, mutation_std=0.0)
    x = random_ids(2, 16)
    percept = model.perceive(x)
    h_in = model.loop_norm(percept.stream[:, None])
    _, e_heads, _ = model.core_layers[model._dam_layer_idx](
        h_in, percept.cos, percept.sin, None, None, return_energy=True, return_head_energy=True
    )
    cell_e = model._project_cell_energy(e_heads, 2, 16)
    assert cell_e is not None and cell_e.shape == (2, 2, 16)
    assert torch.allclose(cell_e[:, 0], cell_e[:, 1], atol=1e-6)


def test_gradient_checkpointing_is_exact():
    plain = awake_organism(
        init_cells=3, grad_checkpoint=False, eq_noise_std=0.0, async_fire_prob=1.0, knockout_prob=0.0
    ).train()
    ckpt = copy.deepcopy(plain)
    ckpt.cfg.grad_checkpoint = True
    x = random_ids(2, 20)
    for model in (plain, ckpt):
        out = model(x, target_ids=x)
        (out.lm_loss + out.eq_loss + out.diff_loss + out.exit_ent_loss).backward()
    for (name, a), b in zip(plain.named_parameters(), ckpt.parameters()):
        assert (a.grad is None) == (b.grad is None), name
        if a.grad is not None:
            assert torch.allclose(a.grad, b.grad, atol=1e-5), name


@pytest.mark.parametrize("cache", [True, False])
def test_checkpointing_works_under_autocast(cache):
    model = awake_organism(init_cells=3).train()
    x = random_ids(2, 20)
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=cache):
        out = model(x, target_ids=x)
    out.lm_loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


@pytest.mark.parametrize(
    "overrides,check_all_5_genes",
    [
        ({"core_arch": "all_fox", "ffn_type": "parallel_mh", "dam_mode": "hybrid"}, True),
        ({"core_arch": "hybrid", "ffn_type": "sandwich_mh", "dam_mode": "hybrid"}, True),
        ({"n_columns": 1, "thalamus_dim": 0, "tract_rank": 0, "ffn_tract_rank": 0}, True),
        ({"core_arch": "all_fox", "ffn_type": "swiglu", "dam_mode": "lse"}, False),
        (
            {
                "core_arch": "all_fox", "ffn_type": "hybrid_dam", "dam_mode": "hybrid",
                "ouro_weight": 0.25, "eq_loss_weight": 0.1, "exit_ent_weight": 0.02,
                "use_slots": True, "use_step_emb": True,
            },
            True,
        ),
    ],
)
def test_every_parameter_is_trained(overrides, check_all_5_genes):
    model = awake_organism(init_cells=3, **overrides).train()
    x = random_ids(4, 40)
    out = model(x, target_ids=x, mem_state=model.encode_memory(random_ids(4, 20)))
    (out.lm_loss + out.eq_loss + out.diff_loss + out.exit_ent_loss).backward()
    silent = [n for n, p in model.named_parameters() if p.grad is None or not p.grad.abs().sum() > 0]
    assert silent == []
    if check_all_5_genes:
        for col in range(5):
            assert model.epigenetic_genes.grad[:, col].abs().sum() > 0, f"gene column {col} dead"


def test_differentiation_loss_punishes_collapse():
    y, valid = torch.randn(2, 4, 10, 8), torch.ones(2, 10)
    dead = torch.tensor([0.5, 1e-5, 0.5, 1e-5]).view(1, 4, 1).expand(2, 4, 10)
    specialized = F.one_hot(torch.arange(20).view(2, 10) % 4, 4).float().transpose(1, 2) * 0.96 + 0.01
    bad, _ = differentiation_loss(dead, y, valid)
    good, information = differentiation_loss(specialized, y, valid)
    assert bad > good + 1.0 and information > 1.0


@torch.no_grad()
def test_lesioned_cell_gets_no_vote():
    model = awake_organism(init_cells=4)
    out = model(random_ids(2, 15), ablate_cells=[2], ablate_at_step=1)
    assert out.alive_weights[:, 2].max() < 1e-6
    assert model(random_ids(2, 15), forced_cell=1).alive_weights[:, 1].min() == 1.0


@torch.no_grad()
def test_checkpoint_round_trip(tmp_path: Path):
    model = awake_organism(init_cells=3)
    model.cell_labels[2] = "renamed"
    save_checkpoint(model, tmp_path, meta={"step": 3})
    loaded, meta = load_checkpoint(tmp_path)
    x = random_ids(1, 12)
    assert meta == {"step": 3} and loaded.cell_labels == model.cell_labels
    assert torch.equal(model(x).logits, loaded.eval()(x).logits)
    torch.save({"format": "soma_v4.5"}, tmp_path / "organism.pt")
    with pytest.raises(ValueError, match="train Stage 1 again"):
        load_checkpoint(tmp_path)


def test_monarch_column_shuffle_gives_full_cross_column_coupling_with_zero_params():
    x = torch.randn(2, 5, 512)
    shuffled = column_shuffle(x, 8)
    # Exact symmetric involution (P^2 = I), exact norm preservation, and 50% self-column anchor
    assert torch.equal(column_shuffle(shuffled, 8), x)
    assert torch.allclose(shuffled.norm(dim=-1), x.norm(dim=-1))
    assert torch.equal(shuffled.unflatten(-1, (8, 64))[..., :32], x.unflatten(-1, (8, 64))[..., :32])

    # Even with tract_rank=0, a paired local + partial-Monarch projection couples column 0 into ALL 8 output columns
    # while keeping self-column (column 0) strongest for fixed-point stability across deep loops.
    in_proj = CorticalColumnLinear(512, 512, n_columns=8, tract_rank=0, mix_input=False)
    out_proj = CorticalColumnLinear(512, 512, n_columns=8, tract_rank=0, mix_input=True)
    x_alt = x.clone()
    x_alt[..., :64] += 1.0  # perturb only column 0
    diff = (out_proj(in_proj(x_alt)) - out_proj(in_proj(x))).unflatten(-1, (8, 64)).abs().amax(dim=(0, 1, 3))
    assert (diff > 1e-3).all(), f"Expected all 8 output columns to receive signal, got {diff}"
    assert diff[0] > diff[1:].mean(), f"Expected diagonal-dominant self-column anchor, got {diff}"


def test_column_muon_balances_3d_blocks_and_2d_tracts():
    layer = CorticalColumnLinear(512, 512, n_columns=8, tract_rank=16, mix_input=True)
    opt = build_optimizer(layer, lr=1e-3, weight_decay=0.0)
    x = torch.randn(4, 16, 512)
    layer(x).pow(2).mean().backward()
    before = {n: p.detach().clone() for n, p in layer.named_parameters()}
    opt.step()

    # Check elementwise RMS update: 2D tracts stay at Moonlight ~0.2*lr while 3D col_w gets sqrt(2)*0.2*lr
    rms = {n: (p.detach() - before[n]).float().pow(2).mean().sqrt().item() for n, p in layer.named_parameters()}
    assert 0.14e-3 < rms["tract_down"] < 0.26e-3 and 0.14e-3 < rms["tract_up"] < 0.26e-3
    assert 0.20e-3 < rms["col_w"] < 0.36e-3
    assert rms["col_w"] > rms["tract_down"] * 1.15


def test_static_kv_cache_and_per_layer_checkpointing_preserve_exact_values_and_grads():
    """Static pre-allocated KV-cache matches full forward; per-layer multi-cell checkpointing preserves all grads."""
    model = awake_organism(init_cells=4, default_loops=4, branch_loops=2)
    x = random_ids(2, 32)
    mem_state = model.encode_memory(random_ids(2, 16))

    with torch.no_grad():
        full = model(x, loops=4, mem_state=mem_state)
        prefill = model(x[:, :13], loops=4, mem_state=mem_state, use_cache=True, max_cache_len=40)
        assert prefill.cache is not None and prefill.cache.loop_caches[0][0].length == 13
        chunks = [prefill.logits]
        cache = prefill.cache
        for t in range(13, x.shape[1]):
            step_out = model(x[:, t : t + 1], loops=4, cache=cache, use_cache=True)
            cache = step_out.cache
            chunks.append(step_out.logits)
        static_logits = torch.cat(chunks, dim=1)
    assert torch.allclose(static_logits, full.logits, atol=1e-4)

    # Per-layer checkpointing at K=4 must match uncheckpointed gradients on mother AND daughter organs
    from dataclasses import replace as dc_replace
    m_no_ckpt = copy.deepcopy(model).train()
    m_no_ckpt.cfg = dc_replace(m_no_ckpt.cfg, grad_checkpoint=False, knockout_prob=0.0, eq_noise_std=0.0, async_fire_prob=1.0)
    m_ckpt = copy.deepcopy(m_no_ckpt).train()
    m_ckpt.cfg = dc_replace(m_ckpt.cfg, grad_checkpoint=True)

    y = random_ids(2, 32)
    out_a = m_no_ckpt(x, target_ids=y, loops=4, enable_knockout=False)
    (out_a.lm_loss + 0.1 * out_a.diff_loss).backward()
    out_b = m_ckpt(x, target_ids=y, loops=4, enable_knockout=False)
    (out_b.lm_loss + 0.1 * out_b.diff_loss).backward()

    for name in ("cell_col_delta", "cell_persona", "engine.morph_proj.weight", "engine.alive_head.weight"):
        ga = dict(m_no_ckpt.named_parameters())[name].grad
        gb = dict(m_ckpt.named_parameters())[name].grad
        assert ga is not None and gb is not None and ga.norm().item() > 0.0
        assert torch.allclose(ga, gb, atol=1e-4, rtol=1e-3), name


def test_fast_bmm_kernels_match_reference_einsum():
    """Batched GEMM CorticalColumnLinear, fused SwiGLU, and LSR2 retrieval must match reference einsum."""
    from soma.core.cortex import SwiGLU
    from soma.core.memory import EpisodicLSRMemory
    from soma.core.primitives import build_fox_block_mask, fox_flex_available

    torch.manual_seed(0)
    # 1. CorticalColumnLinear (3D and 4D inputs)
    lin = CorticalColumnLinear(64, 64, n_columns=4, tract_rank=8, mix_input=True)
    for shape in ((2, 11, 64), (2, 3, 7, 64)):
        x = torch.randn(*shape)
        x_loc = column_shuffle(x, 4)
        ref = torch.einsum("...gi,goi->...go", x_loc.unflatten(-1, (4, 16)), lin.col_w).flatten(-2)
        ref = ref + F.linear(F.linear(x, lin.tract_down), lin.tract_up)
        assert torch.allclose(lin(x), ref, atol=1e-5)

    # 2. Fused SwiGLU w13 bmm
    ffn = SwiGLU(64, 128, n_columns=4, tract_rank=8, use_column_mix=True)
    x = torch.randn(2, 3, 9, 64)
    xc = x.unflatten(-1, (4, 16))
    h_ref = F.silu(torch.einsum("...gi,goi->...go", xc, ffn.w1_col)) * torch.einsum("...gi,goi->...go", xc, ffn.w3_col)
    h_ref = column_shuffle(h_ref.flatten(-2), 4).unflatten(-1, (4, 32))
    out_ref = torch.einsum("...go,gio->...gi", h_ref, ffn.w2_col).flatten(-2)
    out_ref = out_ref + F.linear(F.silu(F.linear(x, ffn.tract_in)), ffn.tract_out)
    assert torch.allclose(ffn(x), out_ref, atol=1e-5)

    # 3. 4D EpisodicLSRMemory.read_lsr2 bmm vs einsum
    ep = EpisodicLSRMemory(d_model=64, chunk_size=8, capacity=16, n_columns=4, tract_rank=8)
    h4 = torch.randn(2, 3, 10, 64)
    kb = torch.randn(2, 12, 64)
    vb = torch.randn(2, 12, 64)
    rm = torch.ones(2, 10, 12, dtype=torch.bool)
    gain = torch.tensor([1.0, 1.2, 0.8]).view(1, 3, 1, 1)
    delta, _ = ep.read_lsr2(h4, kb, vb, rm, ep_gain=gain)
    u = F.normalize(ep.ep_q_proj(h4), dim=-1) * (64 ** 0.5)
    dot = torch.einsum("bktd,bmd->bktm", u, kb)
    d_bar = ((u.pow(2).sum(-1, keepdim=True) + kb.pow(2).sum(-1)[:, None, None, :]) * 0.5 - dot).clamp(min=0.0) / 64.0
    beta = F.softplus(ep.raw_beta_ep).clamp(min=0.25, max=16.0)
    r = F.relu(1.0 - beta * d_bar).masked_fill(~rm[:, None, :, :], 0.0)
    w = r / (1.0 + r.pow(2).sum(-1, keepdim=True))
    delta_ref = torch.einsum("bktm,bmd->bktd", w, vb) * gain
    assert torch.allclose(delta, delta_ref, atol=1e-4)

    # 4. CPU cleanly skips CUDA FlexAttention probe without error
    assert not fox_flex_available(torch.device("cpu"), torch.float32)
    assert build_fox_block_mask(None, 128, torch.device("cpu"), torch.float32) is None
