"""Comprehensive Automated Verification Suite for SOMA v3.1.

Verifies:
  1. First-Principles Formal Proof Guide (`SymPy` symbolic equivalence, stepwise equality conservation,
     back-substitution, boundary invariants, counterexample diagnostics, isomorphic perturbation & sandbox hook)
  2. First-Principles Optimal Architecture Search (analytical law filtering, matched-batch evaluation,
     Pareto frontier marking, and YAML export -> live EvoOrganism instantiation)
  3. 8-Planet x 10-Slot Proof-Guided Ecosystem (continuous Birth / TIES Crossover / Proof-Verified DPO /
     Inter-Planet Migration / Counterexample Crucible on Neptune / Death turnover / Colony Harvest & strict reload)
  4. Real-Time 3D Solar-System Web Observatory HTTP API (`GET /`, `GET /api/state`, `POST /api/god_action`)
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import urllib.request

import pytest
import torch

from soma.core import (
    BYTE_VOCAB_SIZE,
    EvoOrganism,
    RawByteCodec,
    load_organism_checkpoint,
    resolve_device,
    set_seed,
)
from soma.env import (
    RealDatasetHub,
    ScientificSample,
    ScientificUniverse,
    are_mathematically_equivalent,
    generate_isomorphic_perturbation,
    verify_first_principles,
    verify_in_sandbox,
)
from soma.interface import SolarObservatoryServer
from soma.training import (
    SOLAR_PLANETS,
    ArchCandidate,
    ProofGuidedEcosystem,
    build_first_principles_candidates,
    crossover_cell_states,
    run_optimal_architecture_search,
)


torch.set_num_threads(2)


# ---------------------------------------------------------------------------
# 1. First-Principles Formal Proof Guide (SymPy + Back-Sub + Isomorphic)
# ---------------------------------------------------------------------------


def test_first_principles_proof_guide_symbolic_steps_back_sub_and_isomorphic(tmp_path: Path) -> None:
    # Exact symbolic equivalence (fractions, radicals, expanded polynomials)
    assert are_mathematically_equivalent(r"\frac{2}{4}", "0.5")[0] is True
    assert are_mathematically_equivalent("(x+1)^2", "x^2 + 2x + 1")[0] is True
    assert are_mathematically_equivalent(r"\sqrt{9}", "3")[0] is True
    assert are_mathematically_equivalent("7", "8")[0] is False

    # Valid First-Principles derivation + back-substitution passes cleanly!
    diag_ok = verify_first_principles(
        prompt="<MATH>Solve for x: 3x + 5 = 20.|",
        thinking="3x + 5 = 20 => 3x = 15 => x = 5",
        answer="5",
        gold_answer="5",
        epoch="math",
    )
    assert diag_ok.answer_equivalent is True
    assert diag_ok.back_substitution_ok is True
    assert diag_ok.axiom_violations == []
    assert diag_ok.first_principles_score >= 0.95

    # Broken step (sign error 2x + 4 = 10 => 2x = 14) MUST be caught with exact diagnosis & counterexample!
    diag_bad = verify_first_principles(
        prompt="<MATH>Solve for x: 2x + 4 = 10.|",
        thinking="2x + 4 = 10 => 2x = 14 => x = 7",
        answer="7",
        gold_answer="3",
        epoch="math",
    )
    assert diag_bad.answer_equivalent is False
    assert diag_bad.back_substitution_ok is False
    assert any("equality_broken" in v for v in diag_bad.axiom_violations)
    assert any("back_substitution_failed" in v for v in diag_bad.axiom_violations)
    assert len(diag_bad.counterexample_hint) > 5

    # Physical/combinatorial boundary invariant (area cannot be negative!)
    diag_neg = verify_first_principles(
        prompt="<MATH>What is the area of the rectangle?|",
        thinking="area = -12",
        answer="-12",
        gold_answer="12",
        epoch="math",
    )
    assert any("boundary_violation" in v for v in diag_neg.axiom_violations)

    # Isomorphic perturbation produces distinct axiom-identical math sibling
    rng = random.Random(17)
    hub = RealDatasetHub(tmp_path, image_size=16)
    base_s = hub._sample_procedural_pot_math(rng, forced_template="linear_eq")
    sib_s = generate_isomorphic_perturbation(base_s, hub, rng)
    assert sib_s is not None
    assert sib_s.prompt != base_s.prompt
    assert sib_s.epoch == "math" and sib_s.target_expr

    # Sandbox hook honors exact SymPy equivalence on math targets (e.g. \frac{3}{4} == 0.75)
    sample_frac = ScientificSample(
        epoch="math",
        prompt="<MATH>Compute 3/4|",
        thinking_trace="3/4 = 0.75",
        target_expr="0.75",
        image=torch.zeros(3, 16, 16),
        next_image=torch.zeros(3, 16, 16),
        ood_x=[],
        ood_y=[],
        exact_label_target="0.75",
        source_dataset="Test-Frac",
    )
    vr = verify_in_sandbox(r"\frac{3}{4}", sample_frac)
    assert vr.passed is True


# ---------------------------------------------------------------------------
# 2. First-Principles Optimal Architecture Search & YAML Export
# ---------------------------------------------------------------------------


def test_first_principles_arch_search_pareto_and_yaml_export(tmp_path: Path) -> None:
    set_seed(11)
    # Verify default full-scale frontier strictly obeys <= 5M cap
    full_frontier = build_first_principles_candidates(max_colony_params=5_000_000, max_cells=5)
    assert len(full_frontier) >= 5
    for cand, stats in full_frontier:
        assert stats["max_cells_projected_total"] <= 5_000_000
        assert cand.n_blocks_per_cell * cand.default_loops >= 16

    # Fast tiny CPU search with 1 illegal candidate (filtered out) + 2 valid candidates
    tiny_grid = [
        ArchCandidate(
            name="illegal_narrow_d32",
            d_model=32, n_heads=2, n_kv_heads=1, mlp_hidden=48,
            n_blocks_per_cell=1, prelude_layers=1, coda_layers=1,
            engram_buckets=64, engram_dim=8, jepa_hidden=24, default_loops=4,
        ),
        ArchCandidate(
            name="tiny_d64_L1_loop4",
            d_model=64, n_heads=4, n_kv_heads=2, mlp_hidden=96,
            n_blocks_per_cell=1, prelude_layers=1, coda_layers=1,
            engram_buckets=64, engram_dim=16, jepa_hidden=32, default_loops=4,
        ),
        ArchCandidate(
            name="tiny_d64_L2_loop2",
            d_model=64, n_heads=4, n_kv_heads=2, mlp_hidden=80,
            n_blocks_per_cell=2, prelude_layers=1, coda_layers=1,
            engram_buckets=64, engram_dim=16, jepa_hidden=32, default_loops=2,
        ),
    ]
    universe = ScientificUniverse(image_size=16, data_mode="synthetic")
    out_yaml = tmp_path / "optimal_tiny.yaml"
    res = run_optimal_architecture_search(
        universe=universe,
        runtime=resolve_device("cpu", use_amp=False),
        run_dir=tmp_path / "arch_run",
        out_config_path=out_yaml,
        steps_per_candidate=2,
        batch_size=2,
        max_seq_len=96,
        max_colony_params=2_000_000,
        custom_candidates=tiny_grid,
        min_d_model=64,
        min_effective_depth=4,
        seed=11,
    )
    assert len(res["results"]) == 2  # illegal_narrow_d32 was analytically pruned!
    assert any(r.pareto_optimal for r in res["results"])
    assert (tmp_path / "arch_run" / "arch_search_report.json").exists()
    assert out_yaml.exists()

    import yaml  # type: ignore

    cfg = yaml.safe_load(out_yaml.read_text(encoding="utf-8"))
    assert cfg["model"]["d_model"] == 64
    assert cfg["model"]["vocab_size"] == BYTE_VOCAB_SIZE


# ---------------------------------------------------------------------------
# 3. 8-Planet x 10-Slot Proof-Guided Ecosystem + Crossover + DPO + Harvest
# ---------------------------------------------------------------------------


def test_ecosystem_8_planets_10_slots_birth_crossover_migration_death_and_dpo(tmp_path: Path) -> None:
    set_seed(29)
    assert len(SOLAR_PLANETS) == 8
    assert SOLAR_PLANETS[7].planet_name == "Neptune" and SOLAR_PLANETS[7].is_adversarial

    org = EvoOrganism(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        mlp_hidden=96,
        n_blocks_per_cell=1,
        prelude_layers=1,
        coda_layers=1,
        engram_buckets=128,
        engram_dim=16,
        jepa_hidden=48,
        vocab_size=BYTE_VOCAB_SIZE,
        max_seq_len=144,
        image_size=16,
        default_loops=2,
        max_loops=12,
        max_cells=5,
        top_k_cells=2,
        msg_len=4,
        use_hnet=True,
        use_deltanet=True,
        bus_max_radicals=8,
        train_latent_steps=2,
    )
    codec = RawByteCodec()
    universe = ScientificUniverse(image_size=16, data_mode="synthetic")
    run_dir = tmp_path / "eco_solar"

    eco = ProofGuidedEcosystem(
        organism=org,
        tokenizer=codec,
        universe=universe,
        runtime=resolve_device("cpu", use_amp=False),
        run_dir=run_dir,
        num_slots=10,
        loops=2,
        migrate_every=2,
        max_slot_age=2,
        seed=29,
    )
    assert len(eco.slots) == 10

    # Verify TIES/SLERP crossover produces valid distinct weights
    c_state = crossover_cell_states(
        eco.base_mother_state, eco.slots[1].cell_state_cpu, eco.slots[2].cell_state_cpu, alpha=0.6, mutation_std=0.01, rng_seed=5
    )
    assert set(c_state.keys()) == set(eco.base_mother_state.keys())

    # Run 4 full generations across the 8 planets & 10 fixed monster slots!
    summary = eco.evolve(generations=4, eval_trials=1, dpo_steps=1, max_new_tokens=12, eval_slots_per_gen=2)
    assert len(eco.slots) == 10, "Slot carrying capacity must remain fixed at 10!"
    assert summary["total_born"] > 10 and summary["total_died"] > 0, "Monsters must continuously reproduce & die inside the 10 slots!"
    assert summary["total_crossovers"] == 4
    assert summary["total_migrations"] >= 2
    assert (run_dir / "ecosystem_state.json").exists()
    assert (run_dir / "ecosystem_events.jsonl").exists()
    assert (run_dir / "organism.pt").exists()

    # Verify live telemetry JSON has 8 planets + 10 monster slots
    st_json = json.loads((run_dir / "ecosystem_state.json").read_text(encoding="utf-8"))
    assert len(st_json["planets"]) == 8
    assert len(st_json["slots"]) == 10
    assert st_json["generation"] == 4

    # Verify harvested colony strictly reloads (`weights_only=True`, `strict=True`, `allow_migrate=False`)
    reloaded, _, _ = load_organism_checkpoint(run_dir, device=torch.device("cpu"), allow_migrate=False)
    assert reloaded.num_cells == 5
    assert reloaded.parameter_breakdown()["organism_total"] <= 5_000_000

    # Verify post-harvest router calibration routes casual `<LANG>hi|` cleanly to Mother Language Cell 0!
    reloaded.eval()
    hi_raw = [t for t in codec.encode("<LANG>hi|", max_len=32, add_bos=True, add_eos=False) if t != codec.PAD_ID]
    m_raw = [t for t in codec.encode("<MATH><EQ>3*x+5|", max_len=32, add_bos=True, add_eos=False) if t != codec.PAD_ID]
    hi_ids = torch.tensor([hi_raw], dtype=torch.long)
    m_ids = torch.tensor([m_raw], dtype=torch.long)
    zero_img = torch.zeros(1, 3, 16, 16)
    with torch.no_grad():
        hi_out = reloaded(zero_img, hi_ids, loops=2)
        m_out = reloaded(zero_img, m_ids, loops=2)
    assert 0 in hi_out.active_cell_indices, f"Casual `<LANG>hi|` must route to Mother Cell 0, got {hi_out.active_cell_indices}"
    assert float(hi_out.router_weights[0, 0].item()) > float(m_out.router_weights[0, 0].item()), (
        "Router must give higher Mother Language weight to `<LANG>hi|` than to `<MATH>`!"
    )


# ---------------------------------------------------------------------------
# 4. Real-Time 3D Solar-System Web Observatory HTTP API & GOD Actions
# ---------------------------------------------------------------------------


def test_solar_observatory_http_api_god_action_and_html_integrity(tmp_path: Path) -> None:
    obs = SolarObservatoryServer(run_dir=tmp_path, host="127.0.0.1", port=0, demo_mode=True)
    url = obs.start(background=True)
    try:
        # 1. Verify 3D Solar-System HTML page
        with urllib.request.urlopen(f"{url}/", timeout=5) as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
        assert "SOMA v3.1" in html
        assert "three.min.js" in html
        assert "/api/stream" in html
        assert "/api/god_action" in html

        # 2. Verify live JSON state contains 8 planets + 10 monster slots + Sun
        with urllib.request.urlopen(f"{url}/api/state", timeout=5) as resp:
            assert resp.status == 200
            st = json.loads(resp.read().decode("utf-8"))
        assert len(st["planets"]) == 8
        assert len(st["slots"]) == 10
        assert "sun" in st and "recent_events" in st

        atp_before = float(st["slots"][1]["atp_energy"])

        # 3. Verify interactive GOD Reward action updates ATP immediately
        req = urllib.request.Request(
            f"{url}/api/god_action",
            data=json.dumps({"action": "reward", "slot_id": 1}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            act_res = json.loads(resp.read().decode("utf-8"))
        assert act_res["ok"] is True
        assert float(act_res["atp_energy"]) > atp_before

        # 4. Verify interactive GOD Migration action moves Monster Slot 2 to Saturn (planet 5)
        req_m = urllib.request.Request(
            f"{url}/api/god_action",
            data=json.dumps({"action": "migrate", "slot_id": 2, "planet_idx": 5}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_m, timeout=5) as resp:
            mig_res = json.loads(resp.read().decode("utf-8"))
        assert mig_res["ok"] is True and mig_res["planet_idx"] == 5
    finally:
        obs.stop()


# ---------------------------------------------------------------------------
# 5. Ecosystem Batched Rollouts, Atomic Checkpoint Resume & Live Stage Telemetry
# ---------------------------------------------------------------------------


def test_ecosystem_batched_rollouts_resume_and_live_stage_telemetry(tmp_path: Path) -> None:
    from soma.interface import SolarStageTelemetry

    set_seed(61)
    org = EvoOrganism(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        mlp_hidden=96,
        n_blocks_per_cell=1,
        prelude_layers=1,
        coda_layers=1,
        engram_buckets=128,
        engram_dim=16,
        jepa_hidden=48,
        vocab_size=BYTE_VOCAB_SIZE,
        max_seq_len=144,
        image_size=16,
        default_loops=2,
        max_loops=12,
        max_cells=5,
        top_k_cells=2,
        msg_len=4,
        use_hnet=True,
        use_deltanet=True,
        bus_max_radicals=8,
        train_latent_steps=2,
    )
    codec = RawByteCodec()
    universe = ScientificUniverse(image_size=16, data_mode="synthetic")
    eco_dir = tmp_path / "eco_resume"

    # Run 2 generations with batched `rollouts_per_trial=2`, custom `batch_size=6`, `save_every=1`
    eco1 = ProofGuidedEcosystem(
        organism=org,
        tokenizer=codec,
        universe=universe,
        runtime=resolve_device("cpu", use_amp=False),
        run_dir=eco_dir,
        num_slots=6,
        loops=2,
        batch_size=6,
        rollouts_per_trial=2,
        migrate_every=2,
        seed=61,
    )
    eco1.evolve(generations=2, eval_trials=1, dpo_steps=1, max_new_tokens=10, eval_slots_per_gen=2, save_every=1)
    assert (eco_dir / "ecosystem_ckpt.pt").exists()
    gen_mid = eco1.generation
    born_mid = eco1.total_born

    # Resume cleanly into a fresh ProofGuidedEcosystem instance via `resume_ecosystem_dir`!
    eco2 = ProofGuidedEcosystem(
        organism=org,
        tokenizer=codec,
        universe=universe,
        runtime=resolve_device("cpu", use_amp=False),
        run_dir=eco_dir,
        num_slots=6,
        loops=2,
        batch_size=6,
        rollouts_per_trial=2,
        resume_ecosystem_dir=eco_dir,
        seed=62,
    )
    assert eco2.generation == gen_mid
    assert eco2.total_born == born_mid
    eco2.evolve(generations=1, eval_trials=1, dpo_steps=1, max_new_tokens=10, eval_slots_per_gen=2, save_every=1)
    assert eco2.generation == gen_mid + 1

    # Verify live SolarStageTelemetry writes valid LIVE state readable by SolarObservatoryServer
    stage_dir = tmp_path / "live_pretrain"
    tel = SolarStageTelemetry(stage_dir, stage="pretrain", min_interval_s=0.0)
    tel.publish(organism=org, step=10, lm_loss=1.25, epoch="language", val_loss=1.18, force=True)

    obs = SolarObservatoryServer(run_dir=stage_dir, host="127.0.0.1", port=0, demo_mode=False)
    url = obs.start(background=True)
    try:
        with urllib.request.urlopen(f"{url}/api/state", timeout=5) as resp:
            st = json.loads(resp.read().decode("utf-8"))
        assert st["mode"] == "live"
        assert st["stage"] == "pretrain"
        assert st["generation"] == 10
        assert len(st["planets"]) == 8
        assert len(st["slots"]) == org.num_cells
    finally:
        obs.stop()


# ---------------------------------------------------------------------------
# 6. B-E3: 100% Backprop-Free Baldwinian Three-Factor + Low-Rank ES + Sleep
# ---------------------------------------------------------------------------


def test_be3_backprop_free_three_factor_lowrank_es_baldwin_and_sleep(tmp_path: Path) -> None:
    from soma.training.baldwin_e3 import (
        PlasticityGenome,
        apply_sleep_homeostasis,
        baldwin_assimilate_crossover,
        crossover_plasticity_genome,
        mutate_plasticity_genome,
        run_be3_lifetime_adaptation,
        run_lowrank_antithetic_es_step,
        run_three_factor_eligibility_step,
    )
    from soma.training.evolution import CellularEvolutionEngine

    set_seed(77)
    # 1. Exact algebraic check: low-rank perturbation Wx + (sigma/sqrt(r)) (x V) U^T == (W + (sigma/sqrt(r)) U V^T) x
    lin = torch.nn.Linear(24, 16, bias=False)
    x = torch.randn(3, 5, 24)
    u = torch.randn(3, 16, 2)
    v = torch.randn(3, 24, 2)
    sigma = 0.03
    inv_sr = 1.0 / (2.0 ** 0.5)
    y_fast = lin(x) + torch.bmm(torch.bmm(x, v), u.transpose(1, 2)) * (sigma * inv_sr)
    w_exp = lin.weight.unsqueeze(0) + torch.bmm(u, v.transpose(1, 2)) * (sigma * inv_sr)
    y_explicit = torch.bmm(x, w_exp.transpose(1, 2))
    assert float((y_fast - y_explicit).abs().max().item()) < 1e-5

    # 2. Verify 100% Backprop-Free (ZERO .grad!) across ALL 4 loops (ZERO BPTT truncation!)
    org = EvoOrganism(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        mlp_hidden=96,
        n_blocks_per_cell=1,
        prelude_layers=1,
        coda_layers=1,
        engram_buckets=128,
        engram_dim=16,
        jepa_hidden=48,
        vocab_size=BYTE_VOCAB_SIZE,
        max_seq_len=128,
        image_size=16,
        default_loops=4,
        max_loops=12,
        max_cells=5,
        top_k_cells=2,
        msg_len=4,
        use_hnet=True,
        use_deltanet=True,
        bus_max_radicals=8,
        train_latent_steps=2,
    )
    org.set_bptt_loops(2)  # Even if bptt_loops=2 is set, B-E3 MUST credit ALL 4 loops with ZERO BPTT!
    codec = RawByteCodec()
    universe = ScientificUniverse(image_size=16, data_mode="synthetic")
    runtime = resolve_device("cpu", use_amp=False)

    for p in org.parameters():
        p.grad = None
    innate_before = {k: v.detach().cpu().clone() for k, v in org.cells[0].state_dict().items()}
    pg = PlasticityGenome(gamma_trace=0.96, noise_sigma=0.025, lr_attn=2e-3, lr_mlp=2.5e-3, lr_ctrl=1.5e-3, baldwin_beta=0.6)

    # Check single Three-Factor Eligibility step & Low-Rank Antithetic ES step
    rng = random.Random(77)
    tb = universe.sample_batch("math", batch_size=2, tokenizer=codec, max_seq_len=96, rng=rng, latent_steps=2)
    r3 = run_three_factor_eligibility_step(
        organism=org,
        cell_idx=0,
        images=tb["images"],
        input_ids=tb["input_ids"],
        target_ids=tb["target_ids"],
        prompt_lens=tb["prompt_lens"],
        runtime=runtime,
        pg=pg,
        loops=4,
        num_pairs=3,
        rng_seed=77,
    )
    assert r3["loops_credited"] >= 4.0, f"All 4 loops must receive forward-only eligibility credit, got {r3['loops_credited']}"
    assert r3["update_rms"] > 0.0
    assert all(p.grad is None for p in org.parameters()), "B-E3 Three-Factor MUST be 100% backprop-free (zero .grad)!"

    res_es = run_lowrank_antithetic_es_step(
        organism=org,
        cell_idx=0,
        images=tb["images"],
        input_ids=tb["input_ids"],
        target_ids=tb["target_ids"],
        prompt_lens=tb["prompt_lens"],
        runtime=runtime,
        pg=pg,
        loops=4,
        num_pairs=3,
        rank=2,
        rng_seed=78,
    )
    assert res_es["update_rms"] > 0.0
    assert all(p.grad is None for p in org.parameters()), "B-E3 Low-Rank ES MUST be 100% backprop-free (zero .grad)!"

    # 3. Full B-E3 lifetime adaptation (Pillars 1 + 2 + 4) + Baldwinian assimilation + Sleep Homeostasis clamping
    learned_cpu, stats = run_be3_lifetime_adaptation(
        organism=org,
        cell_idx=0,
        cell_state_cpu=innate_before,
        innate_ref_state=innate_before,
        pg=pg,
        universe=universe,
        tokenizer=codec,
        runtime=runtime,
        planet_epoch="math",
        loops=4,
        steps=3,
        num_pairs=3,
        mini_batch_size=2,
        rng=rng,
        seed=79,
    )
    assert all(p.grad is None for p in org.parameters()), "Full B-E3 lifetime adaptation MUST allocate zero .grad!"
    assert stats["loops_credited"] >= 4.0
    total_delta = sum(float((learned_cpu[k].float() - innate_before[k].float()).abs().mean().item()) for k in innate_before if torch.is_floating_point(innate_before[k]))
    assert total_delta > 0.0, "B-E3 lifetime adaptation must meaningfully update cell weights!"

    # Baldwinian assimilation + Meta-Plasticity DNA crossover/mutation
    pg_mut = mutate_plasticity_genome(pg, rng, scale=0.15)
    pg_child = crossover_plasticity_genome(pg, pg_mut, alpha=0.6, rng=rng)
    assert 0.85 <= pg_child.gamma_trace <= 0.995
    assert 0.15 <= pg_child.baldwin_beta <= 0.85
    child_st = baldwin_assimilate_crossover(
        base_state=innate_before,
        innate_a=innate_before,
        learned_a=learned_cpu,
        beta_a=pg.baldwin_beta,
        innate_b=innate_before,
        learned_b=learned_cpu,
        beta_b=pg_mut.baldwin_beta,
        alpha=0.55,
        mutation_std=0.0,
        rng_seed=80,
    )
    assert set(child_st.keys()) == set(innate_before.keys())

    # Pillar 4 Sleep Homeostasis: artificially drift weights 2.5x and verify forward-only renormalization clamps <= 1.26x!
    with torch.no_grad():
        for name, p in org.cells[0].named_parameters():
            if p.ndim >= 2:
                p.data.mul_(2.5)
    sleep_res = apply_sleep_homeostasis(org.cells[0], innate_before, max_rms_ratio=1.25)
    assert sleep_res["clamped_layers"] >= 1.0
    for name, p in org.cells[0].named_parameters():
        if p.ndim >= 2 and name in innate_before:
            ref_r = float(innate_before[name].float().pow(2).mean().sqrt().item())
            cur_r = float(p.data.float().pow(2).mean().sqrt().item())
            if ref_r > 1e-6:
                assert (cur_r / ref_r) <= 1.26

    # 4. Verify Stage 5 audit fix: `_encode_prompt_with_latent` appends exact `train_latent_steps` `<LATENT>` IDs!
    eng = CellularEvolutionEngine(
        organism=org,
        tokenizer=codec,
        universe=universe,
        runtime=runtime,
        run_dir=tmp_path / "evo_lat_check",
        enable_self_surgery=False,
    )
    p_with_lat = eng._encode_prompt_with_latent("<MATH>2+2|", max_len=64)
    assert p_with_lat[-2:] == [codec.latent_id, codec.latent_id], "GRPO/Self-Play prompt encoding MUST include exact COCONUT <LATENT> slots!"


