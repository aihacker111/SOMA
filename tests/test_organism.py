"""SOMA v8 4-Organ Adaptive Recursive Reasoner: budget, Engram, H-LPT KV, Dist-DAM, InfiLoop, RIM dormancy & checkpointing."""

import copy
from dataclasses import replace as dc_replace
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
import yaml
from conftest import ROOT, awake_organism, random_ids, tiny_config

from soma.core import SOMAConfig, SOMAOrganism, load_checkpoint, save_checkpoint
from soma.core.cortex import DistributedExponentialDAM, HybridDAMFFN, SwiGLU
from soma.core.engram import EngramConditionalMemory
from soma.core.losses import dam_sparsity_loss, differentiation_loss
from soma.core.memory import EpisodicLSRMemory
from soma.core.morphogenesis import bud_cell
from soma.core.primitives import (
    CorticalColumnLinear,
    build_fox_block_mask,
    column_shuffle,
    fox_flex_available,
    masked_sparsemax,
)
from soma.evaluation import TransformerBaseline
from soma.evaluation.ablation import build_variant
from soma.training.optim import build_optimizer


def shipped_config(name: str = "soma_v8_5m.yaml") -> dict:
    return yaml.safe_load((ROOT / "configs" / name).read_text())["model"]


def test_shipped_v8_configs_fit_strict_5m_cap():
    # 1. Default strict <= 5M total config (SOMA v8.2 PA2: K=6 RIM + 12 Orbiting Plasmids + Self-Calibration)
    cfg = SOMAConfig.from_dict(shipped_config("soma_v8_5m.yaml"))
    model = SOMAOrganism(cfg)
    assert cfg.plasmids_per_cell == 2 and cfg.plasmid_rank == 4 and cfg.use_self_calibration
    assert model.count_parameters() == 4_911_465
    assert model.projected_parameters_at(4) == 4_962_747
    assert model.projected_parameters_at(6) == 4_996_935
    assert model.projected_capped_parameters_at(6) == 4_996_935 <= 5_000_000
    while model.num_cells < 6:
        bud_cell(model)
    parts = model.parameter_breakdown()
    part_keys = (
        "language_adapter", "engram_memory", "sensory_memory", "recurrent_cortex",
        "global_workspace", "rim_cells", "motor_readout", "self_calibration",
    )
    assert parts["orbiting_plasmids"] == 12 * 4_161 + 4
    assert model.count_parameters() == 4_996_935 == sum(parts[k] for k in part_keys)
    assert model.count_parameters() <= model.cfg.param_cap
    reference = TransformerBaseline.matching(model.cfg, model.count_parameters())
    assert abs(reference.count_parameters() / model.count_parameters() - 1) < 0.01

    # 2. Host-offloaded Engram preset: active reasoning core <= 5M even at K=6 + full 2048 SwiGLU
    host_cfg = SOMAConfig.from_dict(shipped_config("soma_v8_5m_engram_host.yaml"))
    host_model = SOMAOrganism(host_cfg)
    assert not host_cfg.engram_counts_toward_cap
    assert host_model.projected_capped_parameters_at(6) <= 5_000_000
    assert host_model.count_parameters() > 6_000_000

    # 3. Ablation variants construct cleanly under cap
    for vname in ("swiglu_core", "deterministic_point", "sensory_raw_dam", "permutation_dam", "no_dsm_eqprop", "phantom_1step"):
        var = build_variant(vname, cfg)
        assert 4_000_000 < var.count_parameters() <= 5_000_000, vname


def test_config_mistakes_are_errors():
    with pytest.raises(ValueError, match="v4-v7"):
        SOMAConfig.from_dict({"emb_dim": 128})
    with pytest.raises(ValueError, match="v4-v7"):
        SOMAConfig.from_dict({"niche_memories": 64})
    with pytest.raises(ValueError, match="param_cap"):
        SOMAOrganism(SOMAConfig.from_dict({**shipped_config(), "vocab_size": 8192}))


@torch.no_grad()
def test_engram_causality_doc_isolation_padding_and_exact_cache():
    """Organ 1A Engram must be strictly causal, <BOS>-isolated, padding-invariant, and O(1) cache-exact."""
    engram = EngramConditionalMemory(d_model=64, table_size=127, n_heads=4, head_dim=16, dropout=0.0).eval()
    ids = random_ids(2, 30)
    h = torch.randn(2, 30, 64)

    # 1. Strict causality
    ids_alt = ids.clone()
    h_alt = h.clone()
    ids_alt[:, 15:] = random_ids(2, 15)
    h_alt[:, 15:] = torch.randn(2, 15, 64)
    y_a, _, _ = engram(h, ids)
    y_b, _, _ = engram(h_alt, ids_alt)
    assert torch.allclose(y_a[:, :15], y_b[:, :15], atol=1e-5)

    # 2. <BOS> packed document isolation
    second_ids = torch.cat([torch.ones(1, 1, dtype=torch.long), random_ids(1, 14)], dim=1)
    second_h = torch.randn(1, 15, 64)
    outs = []
    for _ in range(2):
        first_ids = torch.cat([torch.ones(1, 1, dtype=torch.long), random_ids(1, 10)], dim=1)
        cat_ids = torch.cat([first_ids, second_ids], dim=1)
        cat_h = torch.cat([torch.randn(1, 11, 64), second_h], dim=1)
        ds = cat_ids == 1
        y_doc, _, _ = engram(cat_h, cat_ids, doc_starts=ds)
        outs.append(y_doc[:, 11:])
    assert torch.allclose(outs[0], outs[1], atol=1e-5)

    # 3. Padding invariance
    pad_ids = F.pad(ids, (0, 7), value=0)
    pad_h = torch.cat([h, torch.randn(2, 7, 64)], dim=1)
    tok_valid = torch.cat([torch.ones(2, 30), torch.zeros(2, 7)], dim=1)
    y_pad, _, _ = engram(pad_h, pad_ids, tok_valid=tok_valid)
    assert torch.allclose(y_a, y_pad[:, :30], atol=1e-5)

    # 4. Exact O(1) incremental cache parity (prefill=11, decode 19 steps)
    pre_y, cache, _ = engram(h[:, :11], ids[:, :11], use_cache=True)
    parts = [pre_y]
    for t in range(11, 30):
        step_y, cache, _ = engram(h[:, t : t + 1], ids[:, t : t + 1], cache=cache, use_cache=True)
        parts.append(step_y)
    assert torch.allclose(torch.cat(parts, dim=1), y_a, atol=1e-5)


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
    for name in ("lm_loss", "final_lm_loss", "eq_loss", "diff_loss", "exit_ent_loss", "dam_sparsity_loss", "stochastic_kl_loss"):
        assert torch.allclose(getattr(a, name), getattr(b, name), atol=1e-4), name
    assert a.fp_residual == pytest.approx(b.fp_residual, abs=1e-4)

    # Also verify Local Symmetric EqProp loss is strictly padding-invariant in train mode!
    model.train()
    with torch.enable_grad():
        torch.manual_seed(99)
        ta = model(x, target_ids=x, langevin_temp=0.0)
        torch.manual_seed(99)
        tb = model(F.pad(x, (0, 11)), target_ids=F.pad(x, (0, 11)), langevin_temp=0.0)
    assert torch.allclose(ta.eqprop_loss, tb.eqprop_loss, atol=1e-4)
    assert torch.allclose(ta.stochastic_kl_loss, tb.stochastic_kl_loss, atol=1e-4)


@torch.no_grad()
@pytest.mark.parametrize("cells", [1, 4])
@pytest.mark.parametrize("with_mem", [False, True])
@pytest.mark.parametrize("shared_kv", [True, False])
def test_exact_incremental_cache_matches_full_forward(cells, with_mem, shared_kv):
    """H-LPT Shared-KV (1 KV set, -75% VRAM) and per-loop KV caches must match full forward bit-for-bit."""
    model = awake_organism(init_cells=cells, default_loops=4, use_shared_kv=shared_kv)
    x = random_ids(2, 32)  # 4 full episodic chunks of size 8 (prefill=13 cuts across chunk boundary)
    mem_state = model.encode_memory(random_ids(2, 20)) if with_mem else None

    full = model(x, loops=4, mem_state=mem_state)

    prefill = model(x[:, :13], loops=4, mem_state=mem_state, use_cache=True)
    assert prefill.cache is not None and prefill.cache.seq_pos == 13
    expected_kv_sets = 1 if shared_kv else 4
    assert len(prefill.cache.loop_caches) == expected_kv_sets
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


def test_hlpt_shared_kv_provides_direct_gradient_highway_even_when_truncated():
    """H-LPT Loop 0 K/V projections must receive non-zero gradients both normally and under truncated BPTT."""
    for bptt_loops in (4, 2):
        model = awake_organism(init_cells=2, default_loops=4, bptt_loops=bptt_loops, use_shared_kv=True).train()
        x = random_ids(2, 20)
        out = model(x, target_ids=x, loops=4)
        out.lm_loss.backward()
        for layer in model.core_layers:
            kv_mod = layer.kv_proj if layer.kv_proj is not None else layer.qkv_proj
            assert kv_mod is not None
            assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in kv_mod.parameters())


@torch.no_grad()
def test_infiloop_is_numerically_stable_across_deep_loops():
    """InfiLoop online log-sum-exp must stay finite with valid alpha in (0, 1) even across 32 loops."""
    model = awake_organism(init_cells=2, use_infiloop=True, default_loops=4).eval()
    x = random_ids(1, 16)
    out = model(x, loops=32, record_trace=True)
    assert torch.isfinite(out.logits).all()
    assert len(out.loop_trace) == 32
    assert all(0.0 < step.infiloop_alpha <= 1.0 for step in out.loop_trace)


def test_distributed_exponential_dam_energy_and_sparsity_regularizer():
    """Kafraj 2026 Distributed Exponential DAM (N_h < D) must be scale-invariant and drive sparsity to target."""
    dam = DistributedExponentialDAM(d_model=64, n_hidden=32).eval()
    h = torch.randn(2, 10, 64)
    out_a, e_a, fire_a = dam(h, return_energy=True)
    assert out_a.shape == h.shape and e_a is not None and 0.0 <= float(fire_a) <= 1.0

    # Scaling xi_in must leave cosine-normalized output & energy invariant
    xi_orig = dam.xi_in.detach().clone()
    with torch.no_grad():
        dam.xi_in.mul_(12.0)
        out_b, e_b, _ = dam(h, return_energy=True)
        dam.xi_in.copy_(xi_orig)
    assert torch.allclose(out_a, out_b, atol=1e-4, rtol=1e-4)
    assert torch.allclose(e_a, e_b, atol=1e-3, rtol=1e-3)

    # Sparsity loss is zero at target and strictly positive away from target
    assert float(dam_sparsity_loss(torch.tensor(0.20), target_rate=0.20)) == pytest.approx(0.0, abs=1e-7)
    assert float(dam_sparsity_loss(torch.tensor(0.80), target_rate=0.20)) > 0.30


def test_strict_dormancy_rim_zeroes_non_topk_cells_and_their_gradients():
    """Strict-Dormancy RIM (K=4, top_k=2): dormant cells get EXACT 0.0 weight and EXACT 0.0 LM gradient."""
    model = awake_organism(init_cells=4, rim_top_k=2, knockout_prob=0.0).train()
    # Force cell 3 far below cells 0, 1, 2 so cell 3 never enters Top-2 on any token
    with torch.no_grad():
        model.cell_bias.copy_(torch.tensor([2.0, 2.0, 2.0, -50.0]))
    x = random_ids(2, 24)
    out = model(x, target_ids=x, loops=3, enable_knockout=False)

    # Every token has <= 2 active cells, and cell 3 is strictly dormant (EXACT 0.0)
    active_per_token = (out.alive_weights > 0).sum(dim=1)
    assert int(active_per_token.max()) <= 2
    assert float(out.alive_weights[:, 3, :].abs().max()) == 0.0

    # Backward purely through LM loss: dormant cell 3 must receive EXACT 0.0 gradient on all specialist params!
    out.lm_loss.backward()
    for pname in ("cell_key", "cell_bias", "cell_down", "cell_up", "cell_ws_proj", "epigenetic_genes"):
        g = getattr(model, pname).grad
        assert g is not None
        assert float(g[3].abs().max()) == 0.0, f"Dormant cell 3 leaked gradient on {pname}: {g[3].abs().max()}"
        assert float(g[:3].abs().sum()) > 0.0, f"Active cells received zero grad on {pname}"


@torch.no_grad()
def test_epigenetic_genes_modulate_dam_episodic_and_workspace_per_cell():
    """SOMA v8 epigenetic genes [0]=dam_temp_shift, [1]=ep_gain, [2]=ws_write_gain must modulate only the mutated cell."""
    model = awake_organism(init_cells=2, default_loops=4)
    x = random_ids(2, 24)
    mem_state = model.encode_memory(random_ids(2, 20))

    c0_base = model(x, mem_state=mem_state, forced_cell=0).logits
    c1_prev = model(x, mem_state=mem_state, forced_cell=1).logits

    for gene_idx in range(3):
        model.epigenetic_genes[1, gene_idx].add_(1.5)
        c0_now = model(x, mem_state=mem_state, forced_cell=0).logits
        c1_now = model(x, mem_state=mem_state, forced_cell=1).logits
        assert torch.allclose(c0_base, c0_now, atol=1e-5), f"Gene {gene_idx} leaked into cell 0"
        assert not torch.allclose(c1_prev, c1_now, atol=1e-4), f"Gene {gene_idx} had no effect on cell 1"
        c1_prev = c1_now


def test_stochastic_langevin_dsm_eqprop_and_phantom_1step():
    """SOMA v8.1 core proofs: stationary distribution sampling, DSM + Local Symmetric EqProp energy sculpting, and BPTT-free 1-step Equilibrium."""
    # 1. Stationary distribution pi_theta(z|x): stochastic samples diverge while MAP (temp=0) is deterministic
    model = awake_organism(init_cells=2, use_stochastic_loops=True, langevin_max_sigma=0.08).eval()
    x = random_ids(2, 20)
    with torch.no_grad():
        map_a = model(x, langevin_temp=0.0).logits
        map_b = model(x, langevin_temp=0.0).logits
        samp_a = model(x, langevin_temp=1.0).logits
        samp_b = model(x, langevin_temp=1.0).logits
    assert torch.equal(map_a, map_b)
    assert not torch.allclose(samp_a, samp_b, atol=1e-4), "Stochastic Langevin transition must sample distinct modes"

    # 2. Local Symmetric Centered EqProp lowers E_DAM(u^{+beta}) relative to E_DAM(u^{-beta})
    dam = DistributedExponentialDAM(d_model=64, n_hidden=32)
    u = torch.randn(2, 12, 64)
    grad_hint = torch.randn(2, 12, 64)
    valid = torch.ones(2, 12)
    opt = torch.optim.AdamW(dam.parameters(), lr=2e-2)
    l0 = float(dam.symmetric_eqprop_loss(u, grad_hint, valid, beta=0.15, n_steps=2).item())
    for _ in range(15):
        opt.zero_grad()
        dam.symmetric_eqprop_loss(u, grad_hint, valid, beta=0.15, n_steps=2).backward()
        opt.step()
    l1 = float(dam.symmetric_eqprop_loss(u, grad_hint, valid, beta=0.15, n_steps=2).item())
    assert l1 < l0 - 0.05, f"Local Symmetric EqProp failed to sculpt DAM energy contrast: {l0:.4f} -> {l1:.4f}"

    # 3. BPTT-free 1-step Equilibrium (`phantom_1step`) trains ALL parameters with zero silent grads!
    m_1s = awake_organism(init_cells=3, eq_bptt_mode="phantom_1step", default_loops=4).train()
    x4 = random_ids(4, 32)
    out = m_1s(x4, target_ids=x4, loops=4, mem_state=m_1s.encode_memory(random_ids(4, 16)))
    assert float(out.dsm_loss.item()) > 0.0 and torch.isfinite(out.dsm_loss)
    assert torch.isfinite(out.eqprop_loss) and float(out.stochastic_kl_loss.item()) > 0.0
    (
        out.lm_loss + out.diff_loss + 0.05 * out.dsm_loss + 0.05 * out.eqprop_loss
        + 0.01 * out.stochastic_kl_loss + 0.01 * out.dam_sparsity_loss
    ).backward()
    silent = [n for n, p in m_1s.named_parameters() if p.grad is None or not p.grad.abs().sum() > 0]
    assert silent == [], f"Silent parameters under phantom_1step: {silent}"


@torch.no_grad()
def test_all_components_can_be_switched_off():
    x = random_ids(2, 20)
    full = SOMAOrganism(tiny_config()).count_parameters()
    for overrides in (
        {"n_columns": 1, "thalamus_dim": 0, "tract_rank": 0, "ffn_tract_rank": 0},
        {"tract_rank": 0, "ffn_tract_rank": 0},
        {"use_engram": False},
        {"use_fast_weights": False},
        {"use_mem_conv": False},
        {"use_episodic": False},
        {"ep_mode": "lsr2"},
        {"ep_temporal": False},
        {"ep_write_source": "sensory"},
        {"use_stochastic_loops": False},
        {"eq_bptt_mode": "phantom_1step"},
        {"dsm_weight": 0.0, "eqprop_weight": 0.0},
        {"use_slots": True},
        {"use_shared_kv": False},
        {"use_infiloop": False},
        {"use_workspace": False},
        {"core_arch": "all_fox"},
        {"core_arch": "all_selective"},
        {"core_arch": "all_standard"},
        {"core_arch": "hybrid"},
        {"ffn_type": "swiglu"},
        {"ffn_type": "dist_dam"},
        {"ffn_type": "parallel_dist_dam"},
        {"ffn_type": "hybrid_dam"},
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


def test_gradient_checkpointing_is_exact_with_hlpt_shared_kv():
    """Exercise `_ckpt_shared_step` (seq_len=512 on CPU triggers `needs_ckpt=True`) and verify exact grad parity."""
    cfg_kw = dict(
        d_model=32, thalamus_dim=16, n_columns=2, tract_rank=4, ffn_tract_rank=4,
        n_heads=4, n_kv_heads=2, motor_mlp=64, core_layers=2, core_mlp=64, core_memories=16,
        mem_heads=2, mem_chunk_size=16, ep_capacity=16, ep_chunk_size=16,
        ws_dim=16, cell_rank=4, init_cells=3, max_seq_len=512, default_loops=4,
        grad_checkpoint=False, eq_noise_std=0.0, async_fire_prob=1.0, knockout_prob=0.0,
    )
    plain = awake_organism(**cfg_kw).train()
    ckpt = copy.deepcopy(plain)
    ckpt.cfg = dc_replace(ckpt.cfg, grad_checkpoint=True)
    x = random_ids(1, 512)
    for model in (plain, ckpt):
        torch.manual_seed(123)
        out = model(x, target_ids=x, loops=4, enable_knockout=False)
        (
            out.lm_loss + out.eq_loss + out.diff_loss + out.dam_sparsity_loss
            + 0.05 * out.dsm_loss + 0.05 * out.eqprop_loss + 0.01 * out.stochastic_kl_loss
        ).backward()
    for (name, a), b in zip(plain.named_parameters(), ckpt.parameters()):
        assert (a.grad is None) == (b.grad is None), name
        if a.grad is not None:
            assert torch.allclose(a.grad, b.grad, atol=1e-4, rtol=1e-3), name


@pytest.mark.parametrize("cache", [True, False])
def test_checkpointing_works_under_autocast(cache):
    model = awake_organism(init_cells=3).train()
    x = random_ids(2, 20)
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=cache):
        out = model(x, target_ids=x)
    out.lm_loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


@pytest.mark.parametrize(
    "overrides,check_all_3_genes",
    [
        ({"core_arch": "all_fox", "ffn_type": "parallel_dist_dam", "use_shared_kv": True, "use_infiloop": True}, True),
        ({"core_arch": "hybrid", "ffn_type": "dist_dam", "use_shared_kv": False}, True),
        ({"n_columns": 1, "thalamus_dim": 0, "tract_rank": 0, "ffn_tract_rank": 0}, True),
        ({"core_arch": "all_fox", "ffn_type": "swiglu", "use_engram": False}, False),
        (
            {
                "core_arch": "all_fox", "ffn_type": "parallel_dist_dam",
                "ouro_weight": 0.25, "eq_loss_weight": 0.1, "exit_ent_weight": 0.02,
                "use_slots": True, "use_step_emb": True, "ep_mode": "lsr2",
            },
            True,
        ),
    ],
)
def test_every_parameter_is_trained(overrides, check_all_3_genes):
    model = awake_organism(init_cells=3, **overrides).train()
    x = random_ids(4, 40)
    out = model(x, target_ids=x, mem_state=model.encode_memory(random_ids(4, 20)))
    (
        out.lm_loss + out.eq_loss + out.diff_loss + out.exit_ent_loss + out.dam_sparsity_loss
        + 0.05 * out.dsm_loss + 0.05 * out.eqprop_loss + 0.01 * out.stochastic_kl_loss
    ).backward()
    silent = [n for n, p in model.named_parameters() if p.grad is None or not p.grad.abs().sum() > 0]
    assert silent == []
    if check_all_3_genes:
        for col in range(3):
            assert model.epigenetic_genes.grad[:, col].abs().sum() > 0, f"gene column {col} dead"


def test_differentiation_loss_punishes_collapse_and_repels_keys():
    valid = torch.ones(2, 10)
    dead = torch.tensor([0.5, 1e-5, 0.5, 1e-5]).view(1, 4, 1).expand(2, 4, 10)
    specialized = F.one_hot(torch.arange(20).view(2, 10) % 4, 4).float().transpose(1, 2) * 0.96 + 0.01
    same_keys = torch.ones(4, 16)
    orth_keys = torch.eye(4, 16)
    bad, _ = differentiation_loss(dead, same_keys, valid)
    good, information = differentiation_loss(specialized, orth_keys, valid)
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
    model.gng_error.copy_(torch.tensor([0.5, 1.2, 0.3]))
    model.gng_edges[0, 1] = model.gng_edges[1, 0] = True
    save_checkpoint(model, tmp_path, meta={"step": 3})
    loaded, meta = load_checkpoint(tmp_path)
    x = random_ids(1, 12)
    assert meta == {"step": 3} and loaded.cell_labels == model.cell_labels
    assert torch.allclose(loaded.gng_error, model.gng_error)
    assert torch.equal(loaded.gng_edges, model.gng_edges)
    assert torch.equal(model(x).logits, loaded.eval()(x).logits)
    torch.save({"format": "soma_v7"}, tmp_path / "organism.pt")
    with pytest.raises(ValueError, match="train Stage 1 again"):
        load_checkpoint(tmp_path)


def test_monarch_column_shuffle_gives_full_cross_column_coupling_with_zero_params():
    x = torch.randn(2, 5, 512)
    shuffled = column_shuffle(x, 8)
    assert torch.equal(column_shuffle(shuffled, 8), x)
    assert torch.allclose(shuffled.norm(dim=-1), x.norm(dim=-1))
    assert torch.equal(shuffled.unflatten(-1, (8, 64))[..., :32], x.unflatten(-1, (8, 64))[..., :32])

    in_proj = CorticalColumnLinear(512, 512, n_columns=8, tract_rank=0, mix_input=False)
    out_proj = CorticalColumnLinear(512, 512, n_columns=8, tract_rank=0, mix_input=True)
    x_alt = x.clone()
    x_alt[..., :64] += 1.0
    diff = (out_proj(in_proj(x_alt)) - out_proj(in_proj(x))).unflatten(-1, (8, 64)).abs().amax(dim=(0, 1, 3))
    assert (diff > 1e-3).all()
    assert diff[0] > diff[1:].mean()


def test_column_muon_balances_3d_blocks_and_2d_tracts():
    layer = CorticalColumnLinear(512, 512, n_columns=8, tract_rank=16, mix_input=True)
    opt = build_optimizer(layer, lr=1e-3, weight_decay=0.0)
    x = torch.randn(4, 16, 512)
    layer(x).pow(2).mean().backward()
    before = {n: p.detach().clone() for n, p in layer.named_parameters()}
    opt.step()

    rms = {n: (p.detach() - before[n]).float().pow(2).mean().sqrt().item() for n, p in layer.named_parameters()}
    assert 0.14e-3 < rms["tract_down"] < 0.26e-3 and 0.14e-3 < rms["tract_up"] < 0.26e-3
    assert 0.20e-3 < rms["col_w"] < 0.36e-3
    assert rms["col_w"] > rms["tract_down"] * 1.15


def test_static_kv_cache_and_masked_sparsemax_primitives():
    """Static pre-allocated H-LPT KV-cache matches full forward; masked_sparsemax handles masks & all-false rows."""
    model = awake_organism(init_cells=4, default_loops=4, use_shared_kv=True)
    x = random_ids(2, 32)
    mem_state = model.encode_memory(random_ids(2, 16))
    with torch.no_grad():
        full = model(x, loops=4, mem_state=mem_state)
        prefill = model(x[:, :13], loops=4, mem_state=mem_state, use_cache=True, max_cache_len=40)
        assert prefill.cache is not None and len(prefill.cache.loop_caches) == 1
        assert prefill.cache.loop_caches[0][0].length == 13
        chunks = [prefill.logits]
        cache = prefill.cache
        for t in range(13, x.shape[1]):
            step_out = model(x[:, t : t + 1], loops=4, cache=cache, use_cache=True)
            cache = step_out.cache
            chunks.append(step_out.logits)
        static_logits = torch.cat(chunks, dim=1)
    assert torch.allclose(static_logits, full.logits, atol=1e-4)

    # Exact Sparsemax properties: simplex sum=1, exact 0 on low entries, finite 0 on all-false rows, exact Jacobian
    logits = torch.tensor([[3.0, 0.0, -5.0, 2.5], [1.0, 2.0, 3.0, 4.0]])
    mask = torch.tensor([[True, True, True, False], [False, False, False, False]])
    probs = masked_sparsemax(logits, mask, dim=-1)
    assert probs[0, 3].item() == 0.0 and probs[0, 2].item() == 0.0
    assert probs[0].sum().item() == pytest.approx(1.0, abs=1e-6)
    assert torch.isfinite(probs).all() and probs[1].abs().max().item() == 0.0

    # Verify custom analytic Martins & Astudillo (2016) Jacobian matches numerical finite differences
    z_gc = torch.tensor([[0.8, 0.6, -1.2, 0.7, 0.2]], dtype=torch.float64, requires_grad=True)
    m_gc = torch.tensor([[True, True, True, True, False]])
    assert torch.autograd.gradcheck(lambda inp: masked_sparsemax(inp, m_gc, dim=-1), (z_gc,), eps=1e-4, atol=1e-3)


def test_fast_bmm_kernels_match_reference_einsum():
    """Batched GEMM CorticalColumnLinear, fused SwiGLU, and LSR2 retrieval must match reference einsum."""
    torch.manual_seed(0)
    lin = CorticalColumnLinear(64, 64, n_columns=4, tract_rank=8, mix_input=True)
    for shape in ((2, 11, 64), (2, 3, 7, 64)):
        x = torch.randn(*shape)
        x_loc = column_shuffle(x, 4)
        ref = torch.einsum("...gi,goi->...go", x_loc.unflatten(-1, (4, 16)), lin.col_w).flatten(-2)
        ref = ref + F.linear(F.linear(x, lin.tract_down), lin.tract_up)
        assert torch.allclose(lin(x), ref, atol=1e-5)

    ffn = SwiGLU(64, 128, n_columns=4, tract_rank=8, use_column_mix=True)
    x = torch.randn(2, 3, 9, 64)
    xc = x.unflatten(-1, (4, 16))
    h_ref = F.silu(torch.einsum("...gi,goi->...go", xc, ffn.w1_col)) * torch.einsum("...gi,goi->...go", xc, ffn.w3_col)
    h_ref = column_shuffle(h_ref.flatten(-2), 4).unflatten(-1, (4, 32))
    out_ref = torch.einsum("...go,gio->...gi", h_ref, ffn.w2_col).flatten(-2)
    out_ref = out_ref + F.linear(F.silu(F.linear(x, ffn.tract_in)), ffn.tract_out)
    assert torch.allclose(ffn(x), out_ref, atol=1e-5)

    ep = EpisodicLSRMemory(d_model=64, chunk_size=8, capacity=16, n_columns=4, tract_rank=8, mode="lsr2")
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

    assert not fox_flex_available(torch.device("cpu"), torch.float32)
    assert build_fox_block_mask(None, 128, torch.device("cpu"), torch.float32) is None
