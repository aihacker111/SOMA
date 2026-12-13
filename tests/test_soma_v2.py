"""Comprehensive Automated Verification Suite for SOMA v2.0.

Covers all scientific integrity, security, evolutionary dynamics, optimizer math,
pad-masked H-Net causality, sweet-spot bus/spore calibration, and inference cache invariants.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import pytest
import torch

from soma.core import (
    BYTE_VOCAB_SIZE,
    EmergentLanguageBus,
    EvoOrganism,
    HNetByteRouter,
    RawByteCodec,
    load_organism_checkpoint,
    resolve_device,
    save_organism_checkpoint,
    set_seed,
)
from soma.env.datasets import RealDatasetHub, SciqRecord
from soma.env.prover import MINI_MATHLIB_THEOREMS, LeanTheoremTask, check_tactic_class_match, verify_lean_tactic
from soma.env.sandbox import (
    eval_pot_python,
    safe_eval_chat_math,
    safe_eval_expression,
    try_eval_user_math,
    verify_python_mbpp_detailed,
)
from soma.env.universe import ScientificUniverse
from soma.memory.mini_rag import MiniRAGTruthStore
from soma.memory.spores import EpisodicSporeBank
from soma.training.evolution import CellularEvolutionEngine
from soma.training.muon import HybridMuonAdamW, build_hybrid_muon_optimizer, sync_hybrid_muon_optimizer


torch.set_num_threads(2)


def _tiny_organism(**kwargs) -> EvoOrganism:
    defaults = dict(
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
        max_loops=16,
        max_cells=3,
        top_k_cells=2,
        use_hnet=True,
        use_deltanet=True,
        hnet_target_ratio=4.0,
        bus_max_radicals=8,
        deltanet_loop_mode="ends",
    )
    defaults.update(kwargs)
    return EvoOrganism(**defaults)


# ---------------------------------------------------------------------------
# 1. Architecture Budget & Tokenizer-Free Sweet Spot
# ---------------------------------------------------------------------------

def test_param_cap_under_5m():
    org = EvoOrganism()
    stats = org.parameter_breakdown()
    assert org.vocab_size == BYTE_VOCAB_SIZE == 280
    assert org.max_cells == 5
    assert org.fsq_bus.max_radicals == 8
    assert org.fsq_bus.vocab_size == 4096
    assert stats["organism_total"] < 2_000_000
    assert stats["max_cells_projected_total"] <= 5_000_000


# ---------------------------------------------------------------------------
# 2. Priority 1: Scientific Integrity (MiniF2F, ROM Leak, Chat Math, Proof GRPO)
# ---------------------------------------------------------------------------

def test_minif2f_split_full_parse_and_honest_verifier(tmp_path: Path):
    valid_dir = tmp_path / "minif2f_lean4" / "valid"
    test_dir = tmp_path / "minif2f_lean4" / "test"
    valid_dir.mkdir(parents=True)
    test_dir.mkdir(parents=True)

    (valid_dir / "algebra_valid_1.lean").write_text(
        "import Mathlib\n"
        "theorem algebra_valid_1 (x y : ℝ) (h0 : x > 0) (h1 : y > 0) (h2 : x + y = 10) : "
        "(x + y)^2 = 100 := by\n  sorry\n",
        encoding="utf-8",
    )
    (test_dir / "imo_1988_p6.lean").write_text(
        "import Mathlib\n"
        "theorem imo_1988_p6 (a b : ℕ) (h0 : 0 < a ∧ 0 < b) (h1 : (a * b + 1) ∣ (a^2 + b^2)) : "
        "∃ k : ℕ, k^2 * (a * b + 1) = a^2 + b^2 := by\n  sorry\n",
        encoding="utf-8",
    )

    hub = RealDatasetHub(tmp_path)
    assert len(hub.minif2f_valid) == 1
    assert len(hub.minif2f_test) == 1
    assert {t.name for t in hub.minif2f_valid}.isdisjoint({t.name for t in hub.minif2f_test})

    imo = hub.minif2f_test[0]
    assert imo.source_kind == "minif2f"
    # Full hypotheses + goal preserved (not truncated to 48 chars!)
    assert "h1 :" in imo.statement and "⊢" in imo.statement and len(imo.statement) > 60
    # Must NEVER falsely mark IMO 1988 P6 as formally proved by `simp` without native Lean 4!
    valid_syn, proved, note = verify_lean_tactic("simp", imo, use_native_lean=False)
    assert valid_syn is True
    assert proved is False
    assert "unverified" in note.lower() or "lean 4" in note.lower()
    # Explicit heuristic check still available separately when labeled honestly
    assert check_tactic_class_match("simp", imo) is True

    # Built-in Mini-Mathlib tiny axioms still verify cleanly
    v_ok, p_ok, _ = verify_lean_tactic("rfl", MINI_MATHLIB_THEOREMS[0], use_native_lean=False)
    assert v_ok is True and p_ok is True


def test_minif2f_legacy_flat_layout_splits_cleanly(tmp_path: Path):
    flat_dir = tmp_path / "minif2f_lean4"
    flat_dir.mkdir(parents=True)
    for i in range(10):
        (flat_dir / f"thm_{i}.lean").write_text(
            f"theorem thm_{i} (n : ℕ) (h : n > 0) : n + 0 = n := by\n  sorry\n",
            encoding="utf-8",
        )
    hub = RealDatasetHub(tmp_path)
    v_names = {t.name for t in hub.minif2f_valid}
    t_names = {t.name for t in hub.minif2f_test}
    assert len(v_names) > 0 and len(t_names) > 0
    assert v_names.isdisjoint(t_names)
    assert len(v_names) + len(t_names) == 10


def test_rom_no_eval_answer_leak():
    class _DummyHub:
        sciq = [
            SciqRecord(
                question="What organelle makes ATP?",
                explanation="Mitochondria generate ATP inside cells.",
                answer="mitochondria",
            ),
            SciqRecord(
                question="Which planet is red?",
                explanation="Iron oxide dust covers the surface of the fourth planet from the Sun.",
                answer="Mars",
            ),
        ]
        minif2f = [
            LeanTheoremTask(
                name="imo_fake",
                statement="a + b = b + a",
                thinking_trace="ring",
                reference_tactic="ring",
                accepted_tactics=("ring",),
                concept_tags=("proof",),
                goal_complexity=1,
                source_kind="minif2f",
            )
        ]
        feynman = []

    rom = MiniRAGTruthStore(rom_path=None)
    n_before = len(rom)
    rom.index_from_real_hub(_DummyHub())
    added_facts = rom.facts[n_before:]
    # SciQ record whose explanation directly contains answer ("mitochondria") and MiniF2F tactics must NOT be indexed!
    assert all("imo_fake" not in f.key and "closes via" not in f.fact for f in added_facts)
    assert all("[mitochondria]" not in f.fact and "[Mars]" not in f.fact for f in added_facts)
    assert any("Iron oxide dust" in f.fact for f in added_facts)


def test_chat_calc_exact_vs_ood_clamped():
    # Exact chat <CALC> (no exponent clamp at 6, honest domain errors!)
    assert try_eval_user_math("What is 2^10?") == ("2^10", "1024")
    assert try_eval_user_math("Compute 10^400") is None
    assert try_eval_user_math("Calculate sqrt(-4)") is None
    assert try_eval_user_math("What is log(-1)?") is None
    assert safe_eval_chat_math("2**12") == 4096.0
    assert safe_eval_chat_math("sqrt(-9)") is None
    # Clamped OOD symbolic evaluator still safe for curve fitting
    assert safe_eval_expression("x**2 + 1", 3.0) == 10.0


def test_grpo_proof_skipped_without_native_lean_and_eval_disables_memory(tmp_path: Path):
    set_seed(7)
    org = _tiny_organism()
    tok = RawByteCodec()
    uni = ScientificUniverse(image_size=16, data_mode="synthetic")
    eng = CellularEvolutionEngine(
        organism=org,
        tokenizer=tok,
        universe=uni,
        runtime=resolve_device("cpu"),
        run_dir=tmp_path / "run",
        use_native_lean=False,
        seed=7,
    )
    gr = eng.run_grpo_evolution_phase(epoch="proof", steps=3, group_size=2, loops=2)
    assert gr["updates"] == 0

    sb = eng.evaluate_sandbox(epoch="language", num_trials=1, loops=2, use_reflection=False)
    assert sb["reports"]
    # No ROM hint injected during honest evaluation
    assert "ROM:" not in str(sb["reports"][0])


# ---------------------------------------------------------------------------
# 3. Priority 2: Isolated Subprocess Sandbox & Safe Checkpoints
# ---------------------------------------------------------------------------

def test_sandbox_subprocess_isolation_and_timeout():
    assert eval_pot_python("py: x = 6 * 7; ans = x + 1") == "43"

    # Must NEVER hang main process on 10**10 loop!
    t0 = time.perf_counter()
    res_hang = eval_pot_python("py: ans = sum(range(10**10))", timeout_s=0.8)
    dt = time.perf_counter() - t0
    assert res_hang is None
    assert dt < 2.5

    # Worker must auto-recover immediately after timeout
    assert eval_pot_python("py: ans = 12 + 30") == "42"

    # MBPP valid + timeout safety
    valid, ok, score, _ = verify_python_mbpp_detailed(
        "def add(a, b):\n    return a + b",
        ["assert add(2, 3) == 5", "assert add(-1, 1) == 0"],
    )
    assert valid is True and ok is True and score == 1.0

    t1 = time.perf_counter()
    v2, ok2, _, note2 = verify_python_mbpp_detailed(
        "def slow(n):\n    return sum(range(10**10))",
        ["assert slow(1) == 0"],
        timeout_s=0.8,
    )
    assert v2 is True and ok2 is False and (time.perf_counter() - t1) < 2.5
    assert "Timeout" in note2


def test_safe_checkpoint_weights_only_strict_and_backup(tmp_path: Path):
    set_seed(11)
    tok = RawByteCodec()
    org = _tiny_organism(hnet_target_ratio=3.5, bus_max_radicals=8, deltanet_loop_mode="ends")
    org.spore_bank.maybe_bud_spore(
        key_vec=torch.randn(64),
        summary_tokens=torch.randn(2, 64),
        lp_score=0.8,
        emp_score=0.9,
        force=True,
    )
    run_dir = tmp_path / "ckpt_test"
    save_organism_checkpoint(org, run_dir, tokenizer=tok, backup=False)
    org.spore_bank.save(run_dir / "episodic_spores.pt")

    loaded, _, _ = load_organism_checkpoint(run_dir, torch.device("cpu"), allow_migrate=False)
    assert loaded.hnet_target_ratio == pytest.approx(3.5)
    assert loaded.bus_max_radicals == 8
    assert loaded.deltanet_loop_mode == "ends"
    assert len(loaded.spore_bank) == 1

    # Atomic backup on chat /teach or /sleep writes
    save_organism_checkpoint(loaded, run_dir, tokenizer=tok, backup=True)
    assert (run_dir / "organism.pt.orig.bak").exists()
    assert (run_dir / "organism.pt.bak").exists()

    # Architecture mismatch must FAIL strictly unless --allow-migrate is set!
    raw = torch.load(run_dir / "organism.pt", map_location="cpu", weights_only=True)
    raw["state_dict"].pop("hnet_router.w_q.weight")
    torch.save(raw, run_dir / "organism.pt")

    with pytest.raises(RuntimeError, match="allow-migrate"):
        load_organism_checkpoint(run_dir, torch.device("cpu"), allow_migrate=False)

    migrated, _, _ = load_organism_checkpoint(run_dir, torch.device("cpu"), allow_migrate=True)
    assert migrated.d_model == 64


# ---------------------------------------------------------------------------
# 4. Priority 3: Exact Muon Scaling, Momentum Sync, PAD-Masked H-Net, Evolution
# ---------------------------------------------------------------------------

def test_muon_exact_moonlight_rms_and_momentum_preservation():
    torch.manual_seed(0)
    w = torch.nn.Parameter(torch.zeros(192, 256))
    b = torch.nn.Parameter(torch.zeros(192))
    opt = build_hybrid_muon_optimizer([("lin.weight", w), ("lin.bias", b)], base_lr=1.0, muon_lr_mult=1.0, weight_decay=0.0)
    w.grad = torch.randn_like(w)
    b.grad = torch.randn_like(b)
    opt.step()

    # Exact Moonlight update RMS = 0.20 (previously shrunk 13.9x to ~0.014!)
    actual_rms = float(w.detach().pow(2).mean().sqrt().item())
    assert 0.17 <= actual_rms <= 0.23, f"Expected Muon update RMS ~0.20, got {actual_rms:.4f}"

    # Verify momentum & AdamW state preserved across sync_hybrid_muon_optimizer
    buf_before = opt.state[w]["momentum_buffer"].clone()
    step_before = opt.state[b]["step"]
    w_new = torch.nn.Parameter(torch.zeros(192, 256))
    sync_hybrid_muon_optimizer(
        opt,
        [("lin.weight", w), ("lin.bias", b), ("new_cell.weight", w_new)],
        base_lr=0.5,
        muon_lr_mult=0.5,
        weight_decay=0.02,
        group_lr_scales={id(w): 0.15},
    )
    assert torch.allclose(opt.state[w]["momentum_buffer"], buf_before)
    assert opt.state[b]["step"] == step_before
    assert w_new not in opt.state  # Newborn cell starts cleanly fresh


def test_hnet_pad_masked_causality_and_overflow():
    torch.manual_seed(3)
    router = HNetByteRouter(d_model=64, router_dim=32, target_ratio=4.0)
    router.eval()

    x_short = torch.randn(2, 24, 64)
    vm_short = torch.ones(2, 24, dtype=torch.bool)
    p_short = router.chunk(x_short, valid_mask=vm_short)

    # Append 40 trailing PAD positions with different feature values -> ratio & prefix MUST be invariant!
    x_pad = torch.cat([x_short, torch.randn(2, 40, 64) * 5.0], dim=1)
    vm_pad = torch.cat([vm_short, torch.zeros(2, 40, dtype=torch.bool)], dim=1)
    p_pad = router.chunk(x_pad, valid_mask=vm_pad)

    assert float(p_pad.compression_ratio.item()) == pytest.approx(float(p_short.compression_ratio.item()), abs=1e-5)
    assert torch.allclose(p_pad.p_bound[:, :24], p_short.p_bound, atol=1e-6)
    assert float(p_pad.overflow_pct.item()) == 0.0

    # Tiny fixed_chunks must accurately report positive overflow_pct!
    p_ov = router.chunk(x_short, fixed_chunks=2, valid_mask=vm_short)
    assert float(p_ov.overflow_pct.item()) > 0.0

    # Strict causality check: mutating suffix bytes [12:] must have 0.00e+00 effect on dechunked prefix [:12]!
    x_mut = x_short.clone()
    x_mut[:, 12:, :] = torch.randn_like(x_mut[:, 12:, :]) * 3.0
    p_mut = router.chunk(x_mut, valid_mask=vm_short)
    d1 = router.dechunk(x_short, p_short.chunks, p_short)
    d2 = router.dechunk(x_mut, p_mut.chunks, p_mut)
    max_diff = float((d1[:, :12, :] - d2[:, :12, :]).abs().max().item())
    assert max_diff < 1e-5


def test_dynamic_batch_padding():
    tok = RawByteCodec()
    uni = ScientificUniverse(image_size=16, data_mode="synthetic")
    batch = uni.sample_batch("proof", batch_size=4, tokenizer=tok, max_seq_len=512, rng=random.Random(42))
    seq_len_in = batch["input_ids"].shape[1]
    assert seq_len_in < 256  # Much shorter than hard-padded 511!
    assert (seq_len_in + 1) % 8 == 0


def test_top_k_1_and_non_pad_verifier_head():
    set_seed(19)
    org = _tiny_organism(max_cells=3, top_k_cells=1)
    org.cells.append(org._make_cell(specialty="math_gen1", generation=1))
    # Force heterogeneous top-1 routing inside a batch of 2 samples
    with torch.no_grad():
        org.router[-1].weight.zero_()
        org.router[-1].bias.zero_()
        org.router[-1].weight[0, 0] = 10.0
        org.router[-1].weight[1, 0] = -10.0

    img = torch.zeros(2, 3, 16, 16)
    img[0] = 2.0
    img[1] = -2.0
    inp = torch.tensor(
        [
            [1, 65, 66, 67, 68, 2, 0, 0, 0, 0],
            [1, 70, 71, 72, 73, 2, 0, 0, 0, 0],
        ],
        dtype=torch.long,
    )
    out = org(img, inp, loops=3)
    assert out.logits.shape == (2, 10, BYTE_VOCAB_SIZE)
    assert out.verifier_logit is not None and out.verifier_logit.shape == (2,)

    # Verify verifier_logit does NOT read trailing PAD bytes!
    org.eval()
    org_nohnet = _tiny_organism(use_hnet=False, top_k_cells=1)
    org_nohnet.eval()
    inp_a = torch.tensor([[1, 80, 81, 82, 2, 0, 0, 0]], dtype=torch.long)
    inp_b = torch.tensor([[1, 80, 81, 82, 2]], dtype=torch.long)
    with torch.no_grad():
        va = org_nohnet(img[:1], inp_a, loops=2).verifier_logit[0].item()
        vb = org_nohnet(img[:1], inp_b, loops=2).verifier_logit[0].item()
    assert abs(va - vb) < 1e-4


def test_emergent_bus_communication_need_sweet_spot():
    torch.manual_seed(5)
    bus = EmergentLanguageBus(d_model=64, code_dim=24, init_vocab=2, max_vocab=8, num_factors=4)
    assert bus.num_active_symbols == 16
    assert bus.vocab_size == 4096

    # During cooldown, radicals must NOT grow
    z = torch.randn(4, 4, 24)
    r = torch.zeros(4, 4, 4, dtype=torch.long)
    d = torch.full((4, 4, 4), 1.5)
    bus._maybe_evolve_radicals(z, r, d, listener_errors=[0.8, 0.8, 0.8, 0.8])
    assert bus.num_active_symbols == 16

    # After cooldown, if listener has ZERO error, radicals must NOT bloat
    bus.total_steps.fill_(100)
    bus.radical_usage_ema[:, :2] = 0.5
    bus._maybe_evolve_radicals(z, r, d, listener_errors=[0.0, 0.0, 0.0, 0.0])
    assert bus.num_active_symbols == 16

    # After cooldown + utilized existing radicals + high listener error + novel vector -> buds 1 radical!
    bus._listener_err_ema = [0.6, 0.6, 0.6, 0.6]
    bus._maybe_evolve_radicals(z, r, d, listener_errors=[0.6, 0.6, 0.6, 0.6])
    assert bus.num_active_symbols == 24  # One channel grew 2 -> 3 (3 * 2 * 2 * 2 = 24)


def test_evolution_mitosis_momentum_expiry_and_controlled_surgery(tmp_path: Path):
    set_seed(23)
    org = _tiny_organism(max_cells=3, top_k_cells=2)
    tok = RawByteCodec()
    uni = ScientificUniverse(image_size=16, data_mode="synthetic")
    eng = CellularEvolutionEngine(
        organism=org,
        tokenizer=tok,
        universe=uni,
        runtime=resolve_device("cpu"),
        run_dir=tmp_path / "evo",
        tournament_candidates=2,
        tournament_eval_steps=1,
        seed=23,
    )
    eng.train_step("language", batch_size=4, loops=2)
    # Capture Cell 0's Muon momentum buffer before mitosis
    p0 = next(p for _, p in org.cells[0].named_parameters() if p.ndim == 2 and min(p.shape) >= 16)
    assert p0 in eng.optimizer.state
    mom_before = eng.optimizer.state[p0]["momentum_buffer"].clone()

    ev = eng.run_mitosis_tournament("math", batch_size=4, loops=2)
    assert ev.event_type == "mitosis"
    assert org.num_cells == 2
    assert p0 in eng.optimizer.state
    assert torch.allclose(eng.optimizer.state[p0]["momentum_buffer"], mom_before)

    # Test expiring non-root mother protection
    eng._protect_mother(1)
    assert 1 in eng._active_protected_cells()
    eng.global_step += eng.mother_protect_duration + 1
    assert 1 not in eng._active_protected_cells()
    assert 0 in eng._active_protected_cells()  # Cell 0 remains permanently protected!

    # Test controlled self-surgery (must record control arm baseline when action != KEEP)
    rec = eng.run_self_surgery_cycle("math", batch_size=4, recent_losses=[2.0, 1.9], jepa_surprise=0.5, loops=2)
    assert rec.action in {"KEEP", "MITOSIS", "REDO_NEURONS", "MERGE_CELLS", "REWIRE_LOOPS", "APOPTOSIS_REBIRTH"}
    if rec.action != "KEEP":
        assert "ctrl=" in rec.details


# ---------------------------------------------------------------------------
# 5. Priority 4 & Speedups: Exact Chunk Inference Cache, DeltaNet Ends, Streaming, MBPP
# ---------------------------------------------------------------------------

def test_exact_inference_cache_equivalence_and_streaming():
    set_seed(31)
    tok = RawByteCodec()
    org = _tiny_organism(default_loops=6, deltanet_loop_mode="ends")
    org.cells.append(org._make_cell(specialty="math_gen1", generation=1))
    org.eval()
    img = torch.randn(1, 3, 16, 16)
    cached_vis = org.vision_encoder(img)

    # Sequence where we append bytes step by step and compare cached 2-cell Colony vs full uncached forward
    prompt_ids = [tok.BOS_ID] + tok.encode_raw("<LANG>hello world|")
    prompt_len = len(prompt_ids)
    seq = list(prompt_ids)
    cache = {}
    plens = torch.tensor([prompt_len], dtype=torch.long)

    max_diff = 0.0
    for ch in "abcaaaaaaaa":  # Mix of chunk misses (verifies workspace cache!) + chunk hits!
        inp = torch.tensor([seq], dtype=torch.long)
        logits_cached, _ = org._forward_decode_step_cached(
            input_ids=inp,
            cached_vis=cached_vis,
            prompt_lens=plens,
            loops=4,
            forced_cell_idx=None,
            record_trace=False,
            latent_steps=0,
            cache=cache,
        )
        out_full = org.forward(
            images=None,
            input_ids=inp,
            loops=4,
            cached_vis_tokens=cached_vis,
            prompt_lens=plens,
            latent_steps=0,
        )
        diff = float((logits_cached - out_full.logits[:, -1, :]).abs().max().item())
        max_diff = max(max_diff, diff)
        seq.append(tok.encode_raw(ch)[0])

    assert "colony_workspace" in cache, "Expected prompt-invariant Colony Global Workspace to be cached!"
    assert cache.get("hits", 0) > 0, "Expected H-Net chunk-level core cache hits!"
    assert max_diff < 1e-4, f"Cached decode diverged from exact forward by {max_diff:.2e}"

    # Verify stream_infinite_text text API works across multiple windows
    long_doc = "Energy equals mass times the speed of light squared. " * 20
    st = org.stream_infinite_text(text=long_doc, tokenizer=tok, window_bytes=128, loops=2, record_spores=True)
    assert st["total_bytes"] > 500
    assert st["windows"] >= 4


def test_mbpp_unfiltered_official_test_split(tmp_path: Path):
    long_code = "def big_fn(x):\n" + ("    x = x + 1\n" * 40) + "    return x"
    assert len(long_code) > 420
    rows = [
        {"task_id": 15, "text": "Official test task long", "code": long_code, "test_list": ["assert big_fn(0) == 40"]},
        {"task_id": 600, "text": "Train task long", "code": long_code, "test_list": ["assert big_fn(0) == 40"]},
        {"task_id": 601, "text": "Train task short", "code": "def f(x):\n    return x + 1", "test_list": ["assert f(1) == 2"]},
    ]
    (tmp_path / "mbpp.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    hub = RealDatasetHub(tmp_path)
    # Official test task_id=15 MUST NOT be dropped by length filter!
    assert [r.task_id for r in hub.mbpp_test] == [15]
    # Train split keeps length filter (only task_id=601 kept, 600 filtered)
    assert [r.task_id for r in hub.mbpp] == [601]
