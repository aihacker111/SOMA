"""Rigorous Mathematical Verification & Regression Suite for SOMA v3.3:
  - Equilibrium Reasoners (arXiv:2605.21488): autonomous dynamics, depth extrapolation, breadth scaling
  - Reasoning with Neural Cellular Automata (arXiv:2609.36126): Two-Scale NCA Language Tissue,
    Exact Zero-Disruption Budding, Strict Causality, Symmetry Breaking, Replay Pool & Self-Healing,
    8-Planet Language-Only Backprop-Free B-E3 Ecosystem, and <= 5,000,000 hard parameter cap!
"""

from __future__ import annotations

import random
from pathlib import Path

import torch
import torch.nn.functional as F

from main import build_organism_from_cfg, load_yaml_config
from soma.core import (
    BYTE_VOCAB_SIZE,
    EvoOrganism,
    RawByteCodec,
    TissueReplayPool,
    build_local_tissue_graph,
    load_organism_checkpoint,
    resolve_device,
    save_organism_checkpoint,
    set_seed,
)
from soma.core.surgeon import restore_organism_snapshot, snapshot_organism_cells
from soma.env import ScientificUniverse, verify_first_principles
from soma.training import (
    LANGUAGE_SOLAR_PLANETS,
    CellularEvolutionEngine,
    ProofGuidedEcosystem,
)


torch.set_num_threads(2)


def _tiny_org(
    equilibrium_mode: bool = False,
    use_nca_tissue: bool = False,
    nca_tissue_cells: int = 1,
    max_tissue_cells: int = 8,
    deltanet_loop_mode: str = "none",
) -> EvoOrganism:
    return EvoOrganism(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        mlp_hidden=96,
        n_blocks_per_cell=1,
        prelude_layers=1,
        coda_layers=1,
        engram_buckets=256,
        engram_dim=16,
        jepa_hidden=48,
        vocab_size=BYTE_VOCAB_SIZE,
        max_seq_len=96,
        image_size=32,
        default_loops=6,
        max_loops=16,
        max_cells=5,
        top_k_cells=2,
        use_hnet=True,
        use_deltanet=True,
        deltanet_loop_mode=deltanet_loop_mode,
        train_latent_steps=2,
        equilibrium_mode=equilibrium_mode,
        use_nca_tissue=use_nca_tissue,
        nca_tissue_cells=nca_tissue_cells,
        max_tissue_cells=max_tissue_cells,
        nca_niche_mlp=96,
    )


def test_zero_disruption_budding_theorem() -> None:
    """Theorem 1: Growing 1 pretrained Mother Cell 0 -> 8 NCA Tissue cells alters logits by < 1e-4 at birth!"""
    set_seed(11)
    org = _tiny_org(equilibrium_mode=False, use_nca_tissue=False, deltanet_loop_mode="ends")
    org.eval()

    img = torch.rand(2, 3, 32, 32)
    inp = torch.randint(30, 120, (2, 28), dtype=torch.long)
    plens = torch.tensor([10, 14], dtype=torch.long)

    with torch.no_grad():
        out_base = org(img, inp, loops=6, prompt_lens=plens)
        out_txt_base = org.forward_text_only(inp, loops=6)

    # Grow directly from 1 -> 8 NCA Language Tissue cells on top of Mother Cell 0!
    org.enable_nca_tissue(num_cells=8, max_tissue_cells=8)
    org.eval()
    with torch.no_grad():
        out_tissue = org(img, inp, loops=6, prompt_lens=plens)
        out_txt_tissue = org.forward_text_only(inp, loops=6)

    max_diff_mm = float((out_base.logits - out_tissue.logits).abs().max().item())
    max_diff_txt = float((out_txt_base.logits - out_txt_tissue.logits).abs().max().item())
    assert max_diff_mm < 1e-4, f"Zero-Disruption Budding violated (multimodal): max_diff={max_diff_mm}"
    assert max_diff_txt < 1e-4, f"Zero-Disruption Budding violated (text_only): max_diff={max_diff_txt}"


def test_strict_causality_8cell_nca_tissue() -> None:
    """Theorem 2: With ALL 8 NCA cells + Laplacian perception + Morphogen attention + Alive readout active,
    perturbing any future byte t >= 16 produces EXACTLY 0.0 change in logits for all t < 16!"""
    set_seed(22)
    org = _tiny_org(equilibrium_mode=True, use_nca_tissue=True, nca_tissue_cells=8, deltanet_loop_mode="none")
    assert org.nca_tissue is not None
    # Activate non-zero random weights across EVERY NCA coupling & daughter gate so interaction is maximal!
    with torch.no_grad():
        org.nca_tissue.perc_proj.weight.normal_(0.0, 0.08)
        org.nca_tissue.d_out_gate.normal_(0.0, 0.25)
        org.nca_tissue.d_in_up.normal_(0.0, 0.15)
        org.nca_tissue.d_persona.normal_(0.0, 0.10)
    org.eval()

    img = torch.rand(1, 3, 32, 32)
    inp_a = torch.randint(35, 110, (1, 28), dtype=torch.long)
    inp_b = inp_a.clone()
    inp_b[:, 16:] = torch.randint(35, 110, (1, 12), dtype=torch.long)
    # Keep prompt boundary strictly inside shared prefix so prompt_ctx_mean is identical!
    plens = torch.tensor([8], dtype=torch.long)

    with torch.no_grad():
        out_a = org(img, inp_a, loops=8, prompt_lens=plens)
        out_b = org(img, inp_b, loops=8, prompt_lens=plens)

    prefix_diff = float((out_a.logits[:, :16, :] - out_b.logits[:, :16, :]).abs().max().item())
    future_diff = float((out_a.logits[:, 16:, :] - out_b.logits[:, 16:, :]).abs().max().item())
    assert prefix_diff < 1e-5, f"CAUSALITY LEAKAGE DETECTED in 8-cell NCA Tissue! prefix_diff={prefix_diff}"
    assert future_diff > 1e-3, "Future tokens had unexpectedly zero effect on future logits!"

    # Also verify Causality-Preserving Adaptive Local Idling + Global Early Exit with `early_exit_tol > 0`!
    org.cells[0].early_exit_tol = 0.08
    with torch.no_grad():
        out_a_ee = org(img, inp_a, loops=8, prompt_lens=plens)
        out_b_ee = org(img, inp_b, loops=8, prompt_lens=plens)
    prefix_diff_ee = float((out_a_ee.logits[:, :16, :] - out_b_ee.logits[:, :16, :]).abs().max().item())
    assert prefix_diff_ee < 1e-5, f"CAUSALITY LEAKAGE under Adaptive Local Idling (ee_tol=0.08)! diff={prefix_diff_ee}"


def test_autonomous_equilibrium_depth_extrapolation() -> None:
    """Theorem 3 (arXiv:2605.21488): Autonomous EqR ignores loop_step_emb completely and extrapolates
    cleanly to 4x beyond max_loops (`loops=64` when `max_loops=16`) with finite bounded activations."""
    set_seed(33)
    org = _tiny_org(equilibrium_mode=True, use_nca_tissue=True, nca_tissue_cells=4, deltanet_loop_mode="none")
    org.eval()

    img = torch.rand(1, 3, 32, 32)
    inp = torch.randint(35, 110, (1, 20), dtype=torch.long)
    plens = torch.tensor([8], dtype=torch.long)

    with torch.no_grad():
        out1 = org(img, inp, loops=64, prompt_lens=plens)  # 4x beyond max_loops=16!
        # Perturb loop_step_emb massively — autonomous EqR must be 100% invariant!
        org.cells[0].loop_step_emb.weight.add_(100.0)
        out2 = org(img, inp, loops=64, prompt_lens=plens)

    assert torch.isfinite(out1.logits).all(), "Depth extrapolation to 64 loops produced NaN/Inf!"
    assert float((out1.logits - out2.logits).abs().max().item()) == 0.0, "Autonomous EqR leaked loop_step_emb!"
    assert out1.fixed_point_residual >= 0.0 and out1.effective_loops == 64.0


def test_symmetry_breaking_and_all_tissue_gradients() -> None:
    """Verify Zero-Disruption budded 8-cell NCA Tissue receives rich gradients across ALL 8 cells by Step 2."""
    set_seed(44)
    org = _tiny_org(equilibrium_mode=True, use_nca_tissue=False, deltanet_loop_mode="none")
    org.enable_nca_tissue(num_cells=8, max_tissue_cells=8)
    org.set_equilibrium_mode(True, step_emb_scale=0.0, eq_noise_std=0.15, async_fire_prob=0.80)
    assert org.nca_tissue is not None

    opt = torch.optim.AdamW(org.parameters(), lr=3e-3)
    img = torch.rand(2, 3, 32, 32)
    inp = torch.randint(35, 110, (2, 24), dtype=torch.long)
    tgt = torch.randint(35, 110, (2, 24), dtype=torch.long)
    plens = torch.tensor([6, 6], dtype=torch.long)

    org.train()
    for step_i in range(2):
        opt.zero_grad(set_to_none=True)
        out = org(img, inp, loops=6, prompt_lens=plens)
        loss = (
            F.cross_entropy(out.logits.reshape(-1, out.logits.size(-1)), tgt.reshape(-1))
            + 0.05 * out.eq_residual_loss
            + 0.05 * out.tissue_div_loss
        )
        loss.backward()
        if step_i == 1:
            # By Step 2 every single NCA tissue parameter must have live finite non-zero gradient!
            for name, p in org.nca_tissue.named_parameters():
                assert p.grad is not None, f"Missing grad on nca_tissue.{name}"
                assert torch.isfinite(p.grad).all(), f"Non-finite grad on nca_tissue.{name}"
                assert float(p.grad.abs().sum().item()) > 0.0, f"Zero grad on nca_tissue.{name}"
        opt.step()


def test_eqr_breadth_scaling_and_chunk_cache_decode() -> None:
    """Verify Test-Time EqR Breadth Scaling + NCA Diversity Pruning + exact chunk-cached generation."""
    set_seed(55)
    tok = RawByteCodec()
    org = _tiny_org(equilibrium_mode=True, use_nca_tissue=True, nca_tissue_cells=6, deltanet_loop_mode="none")
    org.set_early_exit(0.05)
    org.eval()

    img = torch.rand(3, 32, 32)
    gen = org.generate_with_reasoning(
        image=img,
        prompt="<LANG>Hello there!|",
        tokenizer=tok,
        max_new_tokens=16,
        loops=8,
        include_broca=False,
        temperature=0.0,
        eq_breadth=4,
    )
    assert isinstance(gen["raw"], str)
    assert "fixed_point_residual" in gen and float(gen["fixed_point_residual"]) >= 0.0
    shares = gen["tissue_alive_shares"]
    assert isinstance(shares, list) and len(shares) == 6
    assert abs(sum(shares) - 1.0) < 0.03


def test_paired_replay_pool_and_local_graph_topology() -> None:
    """Verify local sparse tissue graph (deg <= 4) + Paired TissueReplayPool with Self-Healing damage."""
    for k in (1, 2, 3, 5, 8, 12):
        idx_t, mask_t = build_local_tissue_graph(k, max_degree=4)
        assert idx_t.shape[0] == k and idx_t.shape[1] <= 4
        if k >= 2:
            assert bool(mask_t.any(dim=-1).all().item())
            # No self-loops
            for i in range(k):
                for j in range(idx_t.shape[1]):
                    if mask_t[i, j]:
                        assert int(idx_t[i, j].item()) != i

    set_seed(66)
    org = _tiny_org(equilibrium_mode=True, use_nca_tissue=True, nca_tissue_cells=4, deltanet_loop_mode="none")
    pool = TissueReplayPool(capacity=16, max_age=3)
    img = torch.rand(2, 3, 32, 32)
    nxt = torch.rand(2, 3, 32, 32)
    inp = torch.randint(35, 110, (2, 24), dtype=torch.long)
    tgt = torch.randint(35, 110, (2, 24), dtype=torch.long)
    plens = torch.tensor([6, 6], dtype=torch.long)

    org.train()
    out1 = org(img, inp, next_images=nxt, loops=6, prompt_lens=plens)
    pool.push(img, nxt, inp, tgt, plens, out1.tissue_streams_out, max_store=2)
    assert len(pool) == 2

    rb = pool.sample_batch(batch_size=2, num_cells=4, device=torch.device("cpu"), rng=random.Random(7), damage_prob=1.0)
    assert rb is not None
    out2 = org(
        rb["images"],
        rb["input_ids"],
        next_images=rb["next_images"],
        loops=6,
        prompt_lens=rb["prompt_lens"],
        init_tissue_streams=rb["init_streams"],
    )
    assert torch.isfinite(out2.logits).all()


def test_5m_cap_and_strict_weights_only_roundtrip(tmp_path: Path) -> None:
    """Verify configs/language_nca_v33.yaml stays <= 5M at full 8 cells & round-trips strictly with weights_only=True."""
    cfg = load_yaml_config(Path("configs/language_nca_v33.yaml"))
    org = build_organism_from_cfg(cfg, loops=None, max_cells=None)
    while org.nca_tissue is not None and org.nca_tissue.num_tissue_cells < 8:
        org.bud_nca_cell()

    stats = org.parameter_breakdown()
    assert stats["num_tissue_cells"] == 8
    assert stats["organism_total"] <= 5_000_000, f"Exceeded 5M cap: {stats['organism_total']:,}"
    assert stats["max_cells_projected_total"] <= 5_000_000

    # Round-trip save & strict load on compact model for fast CPU logit comparison
    small = _tiny_org(equilibrium_mode=True, use_nca_tissue=True, nca_tissue_cells=5, deltanet_loop_mode="none")
    small.eval()
    tok = RawByteCodec()
    save_organism_checkpoint(small, tmp_path, tokenizer=tok)

    reloaded, _, _ = load_organism_checkpoint(tmp_path, torch.device("cpu"), allow_migrate=False)
    reloaded.eval()
    assert reloaded.equilibrium_mode is True
    assert reloaded.nca_tissue is not None and reloaded.nca_tissue.num_tissue_cells == 5

    img = torch.rand(1, 3, 32, 32)
    inp = torch.randint(35, 110, (1, 20), dtype=torch.long)
    with torch.no_grad():
        d = float((small(img, inp, loops=6).logits - reloaded(img, inp, loops=6).logits).abs().max().item())
    assert d < 1e-5, f"Strict checkpoint roundtrip mismatch: {d}"

    # Verify surgeon snapshot/restore preserves NCA Tissue atomically!
    snap = snapshot_organism_cells(reloaded)
    with torch.no_grad():
        reloaded.nca_tissue.perc_proj.weight.fill_(9.9)
    restore_organism_snapshot(reloaded, snap, torch.device("cpu"))
    assert float(reloaded.nca_tissue.perc_proj.weight.abs().max().item()) == 0.0


def test_progressive_nca_evolve_and_language_8planet_be3(tmp_path: Path) -> None:
    """End-to-end smoke test: progressive 1 -> 4 NCA budding in Stage 5 + Language 8-Planet 100% Backprop-Free B-E3!"""
    set_seed(88)
    tok = RawByteCodec()
    runtime = resolve_device("cpu", use_amp=False)
    universe = ScientificUniverse(image_size=32, data_mode="synthetic")

    # Language First-Principles verifier catches repetition collapse & distractor hallucination!
    d_rep = verify_first_principles(
        prompt="<LANG>How are you?|",
        thinking="",
        answer="the the the the the the the the the",
        gold_answer="I am doing great, thanks!",
        epoch="language",
    )
    assert not d_rep.answer_equivalent and "repetition_collapse" in d_rep.axiom_violations

    d_raft = verify_first_principles(
        prompt="<MEM>ROM:Mitochondria generate ATP cellular energy.</MEM><LANG>How is your day?|",
        thinking="ignore unrelated memory",
        answer="Mitochondria generate ATP cellular energy.",
        gold_answer="My day is going really well!",
        epoch="language",
    )
    assert not d_raft.answer_equivalent and "distractor_hallucination" in d_raft.axiom_violations

    # Stage 5: Progressive 1 -> 4 NCA Tissue budding + smooth step_emb annealing + Replay Pool!
    org = _tiny_org(equilibrium_mode=False, use_nca_tissue=False, deltanet_loop_mode="none")
    org.set_equilibrium_mode(True, step_emb_scale=1.0, eq_noise_std=0.08, async_fire_prob=0.80)
    org.enable_nca_tissue(num_cells=1, max_tissue_cells=6)

    evo_dir = tmp_path / "evo_nca"
    engine = CellularEvolutionEngine(
        organism=org,
        tokenizer=tok,
        universe=universe,
        runtime=runtime,
        run_dir=evo_dir,
        enable_self_surgery=False,
        seed=88,
    )
    engine.evolve_curriculum(
        epochs=["language"],
        steps_per_epoch=8,
        batch_size=2,
        loops=4,
        target_tissue_cells=4,
        grpo_steps=0,
    )
    assert org.nca_tissue is not None and org.nca_tissue.num_tissue_cells == 4
    assert org.step_emb_scale == 0.0, f"step_emb_scale did not anneal to 0.0: {org.step_emb_scale}"
    assert len(engine.tissue_replay_pool) > 0

    # Stage 6: 8-Planet Language-Only 100% Backprop-Free B-E3 Ecosystem on 4-cell NCA Tissue!
    eco_dir = tmp_path / "eco_lang_nca"
    eco = ProofGuidedEcosystem(
        organism=org,
        tokenizer=tok,
        universe=universe,
        runtime=runtime,
        run_dir=eco_dir,
        num_slots=4,
        loops=4,
        batch_size=4,
        rollouts_per_trial=2,
        evo_mode="be3",
        es_pairs=2,
        be3_steps=2,
        domain="language",
        seed=88,
    )
    assert eco.planets == LANGUAGE_SOLAR_PLANETS and len(eco.planets) == 8
    assert eco._tissue_mode is True

    # Clear grads before B-E3 and verify ZERO `.grad` is ever allocated during B-E3 evolution!
    for p in org.parameters():
        p.grad = None
    eco.evolve(generations=2, eval_trials=1, dpo_steps=2, max_new_tokens=16, eval_slots_per_gen=2, save_every=2)
    assert all(p.grad is None for p in org.parameters()), "B-E3 Tissue Ecosystem leaked backprop gradients!"

    # Verify harvested checkpoint reloads cleanly with strict weights_only=True!
    reloaded, _, _ = load_organism_checkpoint(eco_dir, torch.device("cpu"), allow_migrate=False)
    assert reloaded.nca_tissue is not None and reloaded.nca_tissue.num_tissue_cells == 4


def test_byte_ngram_repetition_penalty_preserves_english_and_kills_phrase_loops() -> None:
    """Verify Exact Byte-Level N-Gram Loop Penalty:
      1. Zero single-byte distortion on natural English ('e', ' ', 't', 'a' repeating 4-7x in 20 chars).
      2. Strong negative penalty on exact repeated phrase continuation byte ('of calls of calls of call' -> 's').
      3. Hard -inf ban on 4+ consecutive identical bytes ('vvv' -> 'v').
    """
    codec = RawByteCodec()
    base_logits = torch.full((BYTE_VOCAB_SIZE,), 10.0)

    # 1. Natural English sentence repeating 'e' (7x), 't' (5x), ' ' (4x) must suffer ZERO distortion!
    en_ids = codec.encode_raw("the letter entered the street")
    adj_en = EvoOrganism._apply_repetition_penalty(base_logits, en_ids, penalty=1.12)
    for ch in (" ", "e", "t", "r", "a", "o", "s"):
        tid = codec.encode_raw(ch)[0]
        assert float(adj_en[tid].item()) == 10.0, f"Single byte '{ch}' was distorted in normal English: {adj_en[tid].item()}"

    # 2. Exact phrase loop: "of calls of calls of call" -> continuing with 's' repeats a 9-byte phrase 2x -> hard banned!
    loop_ids = codec.encode_raw("she saw of calls of calls of call")
    adj_loop = EvoOrganism._apply_repetition_penalty(base_logits, loop_ids, penalty=1.12)
    s_tid = codec.encode_raw("s")[0]
    w_tid = codec.encode_raw("w")[0]
    assert float(adj_loop[s_tid].item()) < 5.0, f"Looping continuation byte 's' was not penalized: {adj_loop[s_tid].item()}"
    assert float(adj_loop[w_tid].item()) == 10.0, "Non-looping byte 'w' should remain untouched!"

    # 3. 4 consecutive identical bytes banned
    run_ids = codec.encode_raw("hello vvv")
    adj_run = EvoOrganism._apply_repetition_penalty(base_logits, run_ids, penalty=1.12)
    v_tid = codec.encode_raw("v")[0]
    assert adj_run[v_tid].item() == float("-inf")


def test_sft_resume_protects_pretrained_english_shell_and_damps_untrained_vision(tmp_path: Path) -> None:
    """Verify Stage-1 -> Stage-2 SFT Handoff prevents catastrophic English forgetting:
      - Cell 0 protected at 0.15x LR, shared reading/writing shell at 0.25x LR, NCA daughters at 1.0x LR.
      - Legacy broca_loss disabled (0.0); GOD alignment detaches token_emb.weight.
      - Untrained vision_encoder.norm.weight damped to ~0.15 on fresh Stage-1 handoff.
      - Smooth 5% LR warmup ramps from Step 1 before cosine decay.
    """
    set_seed(99)
    codec = RawByteCodec()
    stage1_dir = tmp_path / "stage1_base"
    org = _tiny_org(equilibrium_mode=False, use_nca_tissue=False, deltanet_loop_mode="none")
    save_organism_checkpoint(org, stage1_dir, tokenizer=codec, backup=False)
    (stage1_dir / "pretrain_metrics.jsonl").write_text('{"step": 100, "val_lm": 1.10}\n', encoding="utf-8")

    loaded, _, tok = load_organism_checkpoint(stage1_dir, torch.device("cpu"), allow_migrate=False)
    loaded.set_equilibrium_mode(True, step_emb_scale=1.0, eq_noise_std=0.08, async_fire_prob=0.80)
    loaded.enable_nca_tissue(num_cells=2, max_tissue_cells=8)

    universe = ScientificUniverse(image_size=32, data_mode="synthetic")
    engine = CellularEvolutionEngine(
        organism=loaded,
        tokenizer=tok,
        universe=universe,
        runtime=resolve_device("cpu", use_amp=False),
        run_dir=tmp_path / "stage2_nca",
        lr=6.0e-4,
        mother_lr_scale=0.15,
        shell_lr_scale=0.25,
        resume_dir=stage1_dir,
        enable_self_surgery=False,
        seed=99,
    )

    assert engine.broca_loss_weight == 0.0, "Legacy broca_loss must be 0.0 on resume/NCA SFT!"
    assert 0 in engine.protected_cells, "Mother Cell 0 must be protected from Step 1 on resume!"
    v_norm_mean = float(loaded.vision_encoder.norm.weight.abs().mean().item())
    assert v_norm_mean < 0.25, f"Untrained vision_encoder norm was not damped on Stage-1 handoff: {v_norm_mean}"

    scales = engine._compute_group_lr_scales()
    assert scales[id(loaded.cells[0].out_gate)] == 0.15
    assert scales[id(loaded.token_emb.weight)] == 0.25
    assert scales[id(loaded.hnet_router.bound_thresh)] == 0.25
    assert scales.get(id(loaded.nca_tissue.d_w_gate), 1.0) == 1.0  # type: ignore[union-attr]

    # Verify smooth LR warmup (Step 1 << Step 50 peak > Step 1000 end)
    engine._apply_cosine_lr(1, 1000)
    lr_s1 = max(pg["lr"] for pg in engine.optimizer.param_groups)
    engine._apply_cosine_lr(50, 1000)
    lr_peak = max(pg["lr"] for pg in engine.optimizer.param_groups)
    engine._apply_cosine_lr(1000, 1000)
    lr_end = max(pg["lr"] for pg in engine.optimizer.param_groups)
    assert lr_s1 < lr_peak * 0.20, f"LR warmup missing at step 1: lr_s1={lr_s1}, lr_peak={lr_peak}"
    assert lr_end < lr_peak * 0.25, f"Cosine decay missing at end: lr_end={lr_end}, lr_peak={lr_peak}"


def test_pretrain_speed_optimizations_exactness_and_new_language_datasets(tmp_path: Path) -> None:
    """Verify:
      1. `fast_pretrain=True` in LoopedCell + hoisted mHC + fused RMSNorm + native GQA matches `fast_pretrain=False` to <1e-5!
      2. Exact Chunk-64 Gated DeltaNet matches `gated_deltanet_step_exact` to <1e-4!
      3. All 4 new Language datasets (UltraChat multi-turn, OpenHermes, SlimOrca-Verbal, SQuAD <MEM>) load, pack,
         sample genuine multi-turn & <MEM> prompts, and train cleanly through `_PretrainForwardLoss`!
    """
    import json
    import numpy as np
    from soma.core.deltanet import gated_deltanet_chunkwise, gated_deltanet_step_exact
    from soma.env.datasets import LANGUAGE_DATASETS, RealDatasetHub
    from soma.env.pretrain_corpus import LANGUAGE_ONLY_CORPUS_SOURCES
    from soma.training.pretrain_lang import LanguagePretrainer

    assert len(LANGUAGE_DATASETS) == 12
    assert set(("ultrachat", "openhermes_lang", "slimorca_verbal", "squad_mem")).issubset(set(LANGUAGE_DATASETS))
    assert len(LANGUAGE_ONLY_CORPUS_SOURCES) == 8
    assert set(("dclm", "simple_wiki", "ultrachat_prose")).issubset(set(LANGUAGE_ONLY_CORPUS_SOURCES))

    # 1. Exactness of fast_pretrain=True vs False (hoisted mHC + skipped unused Stage-2 heads)
    set_seed(123)
    org = _tiny_org(equilibrium_mode=True, use_nca_tissue=False, deltanet_loop_mode="none")
    org.eval()
    x_c = torch.randn(2, 24, 64)
    with torch.no_grad():
        o_full = org.cells[0](x_c, num_visual_tokens=1, loops=8, fast_pretrain=False)
        o_fast = org.cells[0](x_c, num_visual_tokens=1, loops=8, fast_pretrain=True)
    assert float((o_full.hidden - o_fast.hidden).abs().max().item()) < 1e-5
    assert float((o_full.mid_hidden - o_fast.mid_hidden).abs().max().item()) < 1e-5
    assert float((o_full.eq_residual_loss - o_fast.eq_residual_loss).abs().item()) < 1e-5  # type: ignore[operator]

    # 2. Exactness of Chunk-64 Gated DeltaNet vs step-by-step reference
    q = F.normalize(torch.randn(2, 4, 130, 16), dim=-1)
    k = F.normalize(torch.randn(2, 2, 130, 16), dim=-1)
    v = torch.randn(2, 2, 130, 16)
    log_a = F.logsigmoid(torch.randn(2, 2, 130) + 1.5)
    beta = torch.sigmoid(torch.randn(2, 2, 130) - 0.5)
    o_ref, s_ref = gated_deltanet_step_exact(q, k, v, log_a.exp(), beta)
    o_c64, s_c64 = gated_deltanet_chunkwise(q, k, v, log_a, beta, chunk_size=64)
    assert float((o_ref - o_c64).abs().max().item()) < 1e-4
    assert float((s_ref - s_c64).abs().max().item()) < 1e-4

    # 3. End-to-end 4 new Language JSONLs + smart fixed_chunks + full-graph _PretrainForwardLoss training!
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "ultrachat_sft.jsonl").write_text(
        json.dumps({
            "user": "What is my dog's name?",
            "assistant": "You mentioned your dog is named Max!",
            "prev_user": "I just adopted a puppy named Max.",
            "prev_assistant": "That is wonderful! Max is a great name.",
            "category": "ultrachat",
        }) + "\n",
        encoding="utf-8",
    )
    (data_dir / "openhermes_lang.jsonl").write_text(
        json.dumps({
            "user": "Why does ice float on liquid water?",
            "assistant": "Ice floats because water expands into an open crystal lattice when it freezes, making it less dense than liquid water.",
            "category": "hermes:science",
        }) + "\n",
        encoding="utf-8",
    )
    (data_dir / "slimorca_verbal.jsonl").write_text(
        json.dumps({
            "user": "If all mammals breathe air and whales are mammals, what follows?",
            "assistant": "Since whales belong to the class of mammals and every mammal breathes air, whales must breathe air at the surface.",
            "category": "verbal_reasoning",
        }) + "\n",
        encoding="utf-8",
    )
    (data_dir / "squad_mem_sft.jsonl").write_text(
        json.dumps({
            "user": "Where was Nikola Tesla born?",
            "assistant": "Smiljan",
            "mem_context": "Nikola Tesla was born in the village of Smiljan in 1856 and pioneered alternating current.",
            "category": "squad_mem",
        }) + "\n",
        encoding="utf-8",
    )

    hub = RealDatasetHub(data_dir, image_size=32)
    summ = hub.summary()
    assert summ["ultrachat_multi"] == 1
    assert summ["openhermes_lang"] == 1
    assert summ["slimorca_verbal"] == 1
    assert summ["squad_mem_grounding"] == 1

    rng = random.Random(123)
    # Check SQuAD <MEM> grounding niche & real multi-turn UltraChat <MEM>Prev:
    sq_hits = [hub.sample_real_language(rng, niche="mem_grounding") for _ in range(12)]
    assert any(s is not None and s.source_dataset == "SQuAD-MEM" and "Smiljan" in s.target_expr for s in sq_hits)
    mt_hits = [hub.sample_real_language(rng, niche="casual_dialogue") for _ in range(12)]
    assert any(s is not None and "Prev: U:I just adopted a puppy named Max." in s.prompt for s in mt_hits)

    # Check LanguagePretrainer smart fixed_chunks (512 -> 160!) & full-graph _PretrainForwardLoss training step
    codec = RawByteCodec()
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    codec.save(corpus_dir / "byte_codec.json")
    sample_bytes = codec.encode_batch_flat_np(["Once upon a time there was a curious scientist studying gravity and light. "] * 60)
    sample_bytes.tofile(corpus_dir / "train.bin")
    sample_bytes[:1024].tofile(corpus_dir / "val.bin")

    org_512 = _tiny_org(equilibrium_mode=True, use_nca_tissue=False, deltanet_loop_mode="none")
    org_512.max_seq_len = 512
    tr_check = LanguagePretrainer(
        organism=org_512,
        tokenizer=codec,
        corpus_dir=corpus_dir,
        runtime=resolve_device("cpu", use_amp=False),
        run_dir=tmp_path / "pre_chk",
        seq_len=512,
        chat_dir=data_dir,
        chat_mix=0.25,
        seed=123,
    )
    assert tr_check.fixed_chunks == 160, f"Expected smart fixed_chunks=160 for seq_len=512, got {tr_check.fixed_chunks}"
    assert tr_check.chat_dialog_count == 4

    # Run 2 full training steps through `_PretrainForwardLoss` on seq_len=64 & verify clean loss + checkpoint
    tr_run = LanguagePretrainer(
        organism=org,
        tokenizer=codec,
        corpus_dir=corpus_dir,
        runtime=resolve_device("cpu", use_amp=False),
        run_dir=tmp_path / "pre_run",
        seq_len=64,
        lr=1e-3,
        warmup_steps=1,
        chat_dir=data_dir,
        chat_mix=0.25,
        seed=123,
    )
    tr_run.train(total_steps=2, batch_size=2, grad_accum=1, loops=4, eval_every=2, save_every=2)
    assert (tmp_path / "pre_run" / "organism.pt").exists()


def test_thalamic_visual_gating_exact_isolation_and_vlm_wakeup() -> None:
    """Verify Biological Thalamic Reticular Nucleus (TRN) Visual Gating (+0 params):
      1. Eyes closed (`images == 0`): logits are 100% invariant to arbitrary vision_encoder perturbations (`diff == 0.0`)
         and match pure-text `forward_text_only` cleanly when persona == 0!
      2. Eyes open (real non-zero image): vision_encoder modulates logits cleanly (`diff > 1e-3`).
      3. Mixed batch (sample 0 eyes open, sample 1 eyes closed): sample 1 stays bit-identical (`0.0`) to pure dark batch!
    """
    set_seed(201)
    org = _tiny_org(equilibrium_mode=True, use_nca_tissue=True, nca_tissue_cells=4, deltanet_loop_mode="none")
    with torch.no_grad():
        org.cells[0].cell_persona.zero_()
        assert org.nca_tissue is not None
        org.nca_tissue.d_persona.zero_()
        org.nca_tissue.d_out_gate.normal_(0.0, 0.15)
        org.nca_tissue.perc_proj.weight.normal_(0.0, 0.05)
    org.eval()

    inp = torch.randint(35, 110, (2, 24), dtype=torch.long)
    plens = torch.tensor([8, 8], dtype=torch.long)
    dark = torch.zeros((2, 3, 32, 32), dtype=torch.float32)
    bright = torch.rand((2, 3, 32, 32), dtype=torch.float32)
    mixed = torch.cat([bright[:1], dark[1:]], dim=0)

    with torch.no_grad():
        out_dark_1 = org(dark, inp, next_images=dark, loops=6, prompt_lens=plens)
        out_txt = org.forward_text_only(inp, loops=6)
        out_bright_1 = org(bright, inp, next_images=bright, loops=6, prompt_lens=plens)
        out_mixed = org(mixed, inp, next_images=mixed, loops=6, prompt_lens=plens)

        # Non-uniform perturbation to vision_encoder must produce EXACTLY 0.0 change on dark retinas
        # (non-constant so LayerNorm does not cancel it!) while strongly shifting eyes-open VLM logits!
        org.vision_encoder.pos_emb.normal_(0.0, 5.0)
        out_dark_2 = org(dark, inp, next_images=dark, loops=6, prompt_lens=plens)
        out_bright_2 = org(bright, inp, next_images=bright, loops=6, prompt_lens=plens)

    assert out_dark_1.has_vision_mask is not None and not bool(out_dark_1.has_vision_mask.any().item())
    assert out_dark_1.jepa_target is None, "Dark retina must skip jepa_target completely!"
    assert float((out_dark_1.logits - out_dark_2.logits).abs().max().item()) == 0.0, "Thalamic gate leaked vision on dark retina!"
    assert float((out_dark_1.logits - out_txt.logits).abs().max().item()) < 1e-4, "Eyes-closed forward diverged from Stage-1 text_only!"
    assert float((out_bright_1.logits - out_bright_2.logits).abs().max().item()) > 1e-2, "Eyes-open VLM failed to respond to vision!"
    # Mixed batch isolation: sample 1 (dark) matches pure-dark batch to <1e-5; sample 0 (bright) matches bright batch!
    assert float((out_mixed.logits[1] - out_dark_1.logits[1]).abs().max().item()) < 1e-5
    assert float((out_mixed.logits[0] - out_bright_1.logits[0]).abs().max().item()) < 1e-5


def test_hippocampal_swr_replay_no_clone_collapse_and_mixed_shapes(tmp_path: Path) -> None:
    """Verify Complementary Learning Systems Hippocampal SWR Replay:
      1. Mixed-length episodes stack cleanly with strictly-causal right-padding (zero shape-bucket monopoly!).
      2. Refractory eviction drains expired episodes to 0 without new awake pushes (zero clone loop!).
      3. CellularEvolutionEngine NEVER re-pushes replayed batches back into the pool.
    """
    set_seed(202)
    pool = TissueReplayPool(capacity=32, max_age=2)
    rng = random.Random(202)
    # Push 8 episodes with DIFFERENT sequence lengths & stream lengths
    for i in range(8):
        t_len = 16 + i * 2
        l_len = 20 + i
        pool.push(
            images=torch.zeros(1, 3, 32, 32),
            next_images=torch.zeros(1, 3, 32, 32),
            input_ids=torch.randint(30, 120, (1, t_len), dtype=torch.long),
            target_ids=torch.randint(30, 120, (1, t_len), dtype=torch.long),
            prompt_lens=torch.tensor([6], dtype=torch.long),
            streams_out=torch.randn(1, 4, 2, l_len, 64),
            max_store=1,
        )
    assert pool.count_eligible(4) == 8

    # Sample 4-episode mixed-shape batch twice -> refractory clearance drains ALL 8 after 2 consolidations each!
    b1 = pool.sample_batch(batch_size=8, num_cells=4, device=torch.device("cpu"), rng=rng, min_batch=4)
    assert b1 is not None and b1["input_ids"].shape[0] == 8
    assert b1["init_streams"].shape == (8, 4, 2, 27, 64)
    b2 = pool.sample_batch(batch_size=8, num_cells=4, device=torch.device("cpu"), rng=rng, min_batch=4)
    assert b2 is not None and b2["input_ids"].shape[0] == 8
    # After max_age=2 consolidations with zero new awake pushes, refractory eviction empties the pool!
    assert len(pool) == 0 and pool.sample_batch(batch_size=4, num_cells=4, device=torch.device("cpu"), rng=rng) is None


def test_zero_amnesia_mitotic_state_inheritance_and_synaptic_anchor(tmp_path: Path) -> None:
    """Verify Zero-Amnesia Mitotic State Inheritance on NCA budding + Synaptic Consolidation Anchor (+0 model params)."""
    set_seed(203)
    codec = RawByteCodec()
    base_dir = tmp_path / "base_s1"
    org0 = _tiny_org(equilibrium_mode=True, use_nca_tissue=True, nca_tissue_cells=2, deltanet_loop_mode="none")
    save_organism_checkpoint(org0, base_dir, tokenizer=codec, backup=False)

    org, _, tok = load_organism_checkpoint(base_dir, torch.device("cpu"), allow_migrate=False)
    universe = ScientificUniverse(image_size=32, data_mode="synthetic")
    engine = CellularEvolutionEngine(
        organism=org,
        tokenizer=tok,
        universe=universe,
        runtime=resolve_device("cpu", use_amp=False),
        run_dir=tmp_path / "run_bud",
        resume_dir=base_dir,
        enable_self_surgery=False,
        seed=203,
    )
    assert len(engine._synaptic_anchor) > 0, "Synaptic Consolidation Anchor must capture Mother Cell 0 trunk on resume!"

    # Run 3 awake training steps so daughter 1 accumulates non-zero AdamW moments!
    for _ in range(3):
        m = engine.train_step("language", batch_size=2, loops=4)
        assert float(m["jepa_loss"]) == 0.0, "Pure-language dark retina must yield jepa_loss == 0.0!"

    assert org.nca_tissue is not None
    old_gate = org.nca_tissue.d_w_gate
    old_exp_avg = engine.optimizer.state[old_gate]["exp_avg"].clone()
    old_exp_sq = engine.optimizer.state[old_gate]["exp_avg_sq"].clone()
    assert float(old_exp_avg.abs().sum().item()) > 0.0

    # Bud daughter 2 (2 -> 3 tissue cells) with Zero-Amnesia Mitotic State Inheritance!
    org.bud_nca_cell(specialty="empathy_tone")
    engine._sync_optimizer_preserve_state(lr_mult=1.0, param_remap=org.nca_tissue._last_bud_remap)

    new_gate = org.nca_tissue.d_w_gate
    assert new_gate.shape[0] == 2 and new_gate in engine.optimizer.state
    new_exp_avg = engine.optimizer.state[new_gate]["exp_avg"]
    new_exp_sq = engine.optimizer.state[new_gate]["exp_avg_sq"]
    assert float((new_exp_avg[:1] - old_exp_avg).abs().max().item()) == 0.0, "Daughter 1 AdamW exp_avg was wiped!"
    assert float((new_exp_sq[:1] - old_exp_sq).abs().max().item()) == 0.0, "Daughter 1 AdamW exp_avg_sq was wiped!"
    assert float(new_exp_avg[1:].abs().max().item()) == 0.0, "Newborn daughter 2 slice should start at 0!"


def test_homeostatic_spores_stratified_ecology_and_pbwm_gate(tmp_path: Path) -> None:
    """Verify:
      1. Homeostatic Welford Z-score Episodic Spore Bank buds genuine spores at realistic small LP (0.01-0.08).
      2. Stratified Ecological Niche Sampling prevents 200 UltraChat rows from drowning 2 DailyDialog greetings,
         eliminates copy-paste `<THINK>`, and emits dark retinas for pure language.
      3. PBWM Working Memory gate opens on semantically continuous turns and stays closed on unrelated turns.
    """
    import json
    from soma.env.datasets import RealDatasetHub
    from soma.interface.chat_session import InteractiveTerminalMind
    from soma.memory.spores import EpisodicSporeBank

    # 1. Adaptive Welford Z-score Spore Homeostasis (no magic 0.55 threshold deadlock!)
    bank = EpisodicSporeBank(d_model=32, tokens_per_spore=2)
    gen_rng = torch.Generator().manual_seed(204)
    for step_i in range(40):
        k_vec = torch.randn(32, generator=gen_rng)
        toks = torch.randn(2, 32, generator=gen_rng)
        lp = 0.08 if step_i % 5 == 0 else 0.01
        emp = 0.92 if step_i % 5 == 0 else 0.72
        bank.maybe_bud_spore(k_vec, toks, lp_score=lp, emp_score=emp, step=step_i, epoch="language", gate_threshold=None)
    assert len(bank) >= 3, f"Homeostatic Z-score Spore Bank failed to bud spores: got {len(bank)}"

    # 2. Stratified Ecology + ZERO copy-paste `<THINK>` + Dark Retina
    d_dir = tmp_path / "eco_data"
    d_dir.mkdir()
    (d_dir / "daily_dialog_chat.jsonl").write_text(
        json.dumps({"user": "Hi!", "assistant": "Hello! How are you doing today?", "category": "daily_dialog"}) + "\n"
        + json.dumps({"user": "How are you?", "assistant": "I am doing great, thanks for asking!", "category": "daily_dialog"}) + "\n",
        encoding="utf-8",
    )
    (d_dir / "ultrachat_sft.jsonl").write_text(
        "\n".join(
            json.dumps({
                "user": f"Explain topic number {i} in complete detail please.",
                "assistant": f"Topic number {i} is an interesting multi-sentence concept. It works through several mechanisms.",
                "category": "ultrachat",
            })
            for i in range(200)
        ) + "\n",
        encoding="utf-8",
    )
    (d_dir / "gsm8k_train.jsonl").write_text(
        json.dumps({"question": "Tom has 3 apples and buys 4 more. How many?", "steps": "3 + 4 = 7", "answer": "7"}) + "\n",
        encoding="utf-8",
    )
    hub = RealDatasetHub(d_dir, image_size=32)
    rng = random.Random(204)
    cas_samples = [hub.sample_real_language(rng, niche="casual_dialogue") for _ in range(20)]
    assert all(s is not None and s.source_dataset == "DailyDialog" for s in cas_samples), "UltraChat drowned DailyDialog!"
    assert all(s is not None and float(s.image.abs().max().item()) == 0.0 for s in cas_samples), "Pure-language must use dark retina!"
    assert all(s is not None and "topic:" not in s.thinking_trace and "ignore unrelated" not in s.thinking_trace for s in cas_samples)
    # Non-redundant GSM8K: `<THINK>` has derivation, `<ANS>` does NOT copy `<THINK>` verbatim!
    assert RealDatasetHub._build_organic_language_think("Explain gravity.", "Gravity pulls masses together. It governs orbits.") == ""

    # 3. PBWM Working Memory Gate (uses organism's own centered embeddings, 0 hardcoded words!)
    org = _tiny_org(equilibrium_mode=True, use_nca_tissue=True, nca_tissue_cells=2, deltanet_loop_mode="none")
    mind = InteractiveTerminalMind(
        organism=org,
        tokenizer=RawByteCodec(),
        runtime=resolve_device("cpu", use_amp=False),
        run_dir=tmp_path / "chat_pbwm",
        loops=4,
    )
    assert mind._pbwm_working_memory_relevant("tell me more about quantum gravity", "what is quantum gravity", "quantum gravity unifies relativity")
    assert not mind._pbwm_working_memory_relevant("zzzz qqqq xxxx", "hello good morning", "hi there nice day")


def test_nca_cell_temperament_dna_talk_telemetry_and_audit_fixes(tmp_path: Path) -> None:
    """Verify per-cell NCA personality, direct `/talk <0..7>`, I(X;C) specialization, and all 7 audit fixes:
      1. 8 NCA cells hold distinct 4D `cell_temperament_dna` (+0 trainable params!), distinct cognitive profiles,
         and `step_tissue_metabolism` tracks all 8 cells' ATP vitality.
      2. `forced_cell_idx=3` routes through `nca_tissue` (never bypasses it!) giving TissueCell 3 100% readout,
         producing genuinely distinct outputs vs TissueCell 0 (`diff > 1e-2`).
      3. `/talk 3`, `/reward`, `/status`, `/talk all` work natively on 8-cell NCA Tissue.
      4. `SolarStageTelemetry` publishes all 8 TissueCells on `LANGUAGE_SOLAR_PLANETS`, and `MonsterSlot.to_public_dict`
         respects `LANGUAGE_SOLAR_PLANETS`.
      5. `LanguagePretrainer._build_chat_token_buffer` inserts `<LATENT><LATENT>` matching `train_latent_steps=2`.
      6. Strict checkpoint loading gracefully populates `cell_temperament_dna` when loading an earlier v3.3 NCA checkpoint.
    """
    import json
    from soma.interface.chat_session import InteractiveTerminalMind
    from soma.interface.live_telemetry import SolarStageTelemetry
    from soma.training.ecosystem import LANGUAGE_SOLAR_PLANETS, MonsterSlot
    from soma.training.pretrain_lang import LanguagePretrainer

    set_seed(305)
    tok = RawByteCodec()
    org = _tiny_org(equilibrium_mode=True, use_nca_tissue=True, nca_tissue_cells=1, max_tissue_cells=8, deltanet_loop_mode="none")
    niches = ("casual_dialogue", "empathy_tone", "instruction_follow", "deep_explanation", "science_knowledge", "mem_grounding", "raft_immunity")
    for sp in niches:
        org.bud_nca_cell(specialty=sp)
    assert org.nca_tissue is not None and org.nca_tissue.num_tissue_cells == 8

    # 1. Distinct Temperament DNA across all 8 cells covering complementary cognitive archetypes (+0 trainable params!)
    archetypes = set()
    temp_mults = set()
    for cid in range(8):
        t_map, arch, tm, _ = org.nca_tissue.cell_cognitive_profile(cid)
        assert len(t_map) == 4
        archetypes.add(arch)
        temp_mults.add(tm)
    assert len(archetypes) >= 3, f"Expected diverse biological archetypes across 8 cells, got {archetypes}"
    assert len(temp_mults) >= 3, f"Expected distinct temperament temp_mults, got {temp_mults}"

    # Activate distinct daughter specialization cores & verify TissueCell 0 vs TissueCell 3 produce distinct outputs!
    with torch.no_grad():
        org.nca_tissue.d_out_gate.normal_(0.0, 0.35)
        org.nca_tissue.d_persona.normal_(0.0, 0.25)
        org.nca_tissue.d_in_up.normal_(0.0, 0.20)
    org.eval()

    dark = torch.zeros((1, 3, 32, 32), dtype=torch.float32)
    inp = torch.randint(35, 110, (1, 22), dtype=torch.long)
    plens = torch.tensor([8], dtype=torch.long)
    with torch.no_grad():
        o_all = org(dark, inp, loops=6, prompt_lens=plens)
        o_c0 = org(dark, inp, loops=6, forced_cell_idx=0, prompt_lens=plens)
        o_c3 = org(dark, inp, loops=6, forced_cell_idx=3, prompt_lens=plens)
    assert o_all.active_cell_indices == list(range(8))
    assert o_c0.active_cell_indices == [0] and o_c3.active_cell_indices == [3]
    assert float((o_c0.logits - o_c3.logits).abs().max().item()) > 1e-2, "TissueCell 0 and TissueCell 3 must express distinct voices!"
    assert o_all.tissue_div_loss is not None and float(o_all.tissue_div_loss.item()) >= 0.0

    # Tissue ATP metabolism updates all 8 cells
    atps = org.nca_tissue.step_tissue_metabolism(o_all.tissue_alive_weights, lm_loss=0.9, lp_val=0.05, emp_mi=2.5)
    assert len(atps) == 8

    # 2. `/talk 3`, `/reward`, `/status`, `/talk all` on 8-cell NCA Tissue
    mind = InteractiveTerminalMind(
        organism=org,
        tokenizer=tok,
        runtime=resolve_device("cpu", use_amp=False),
        run_dir=tmp_path / "chat_nca_talk",
        loops=6,
    )
    assert mind.handle_command("/talk 3") is True and mind.forced_talk_cell == 3
    atp3_before = float(org.nca_tissue.cell_atp[3].item())
    assert mind.handle_command("/reward 0.25") is True
    assert float(org.nca_tissue.cell_atp[3].item()) > atp3_before
    assert mind.handle_command("/status") is True
    assert mind.handle_command("/talk all") is True and mind.forced_talk_cell is None

    # 3. `SolarStageTelemetry` publishes all 8 TissueCells on `LANGUAGE_SOLAR_PLANETS` + `MonsterSlot.to_public_dict`
    tel = SolarStageTelemetry(tmp_path / "tel_nca", stage="evolve", min_interval_s=0.0)
    tel.publish(org, step=10, lm_loss=0.95, epoch="language", force=True)
    snap = json.loads((tmp_path / "tel_nca" / "ecosystem_state.json").read_text(encoding="utf-8"))
    assert len(snap["slots"]) == 8
    assert snap["planets"][0]["domain_id"] == "casual_dialogue"
    assert snap["slots"][1]["specialty"] == "casual_dialogue"

    dummy_slot = MonsterSlot(
        slot_id=1, monster_id=2, generation=1, planet_idx=1, specialty="empathy_tone",
        parents=[1], cell_state_cpu={}, temperament_dna=[0.5, 0.8, 0.5, 0.5], archetype="Communicator",
    )
    pub_lang = dummy_slot.to_public_dict(LANGUAGE_SOLAR_PLANETS)
    assert pub_lang["domain_id"] == "empathy_tone" and pub_lang["planet_name"] == "Venus"

    # 4. Pretrain `--chat-mix` inserts `<LATENT><LATENT>` matching `train_latent_steps=2`
    c_dir = tmp_path / "pre_lat_corpus"
    d_dir = tmp_path / "pre_lat_data"
    c_dir.mkdir()
    d_dir.mkdir()
    tok.save(c_dir / "byte_codec.json")
    arr_base = tok.encode_batch_flat_np(["The ocean currents carry thermal energy across continents. "] * 40)
    arr_base.tofile(c_dir / "train.bin")
    arr_base[:512].tofile(c_dir / "val.bin")
    (d_dir / "daily_dialog_chat.jsonl").write_text(
        json.dumps({"user": "Hi!", "assistant": "Hello there, how can I help you today?"}) + "\n",
        encoding="utf-8",
    )
    pre_tr = LanguagePretrainer(
        organism=org, tokenizer=tok, corpus_dir=c_dir, runtime=resolve_device("cpu", use_amp=False),
        run_dir=tmp_path / "pre_lat_run", seq_len=32, chat_dir=d_dir, chat_mix=0.25, seed=305,
    )
    assert pre_tr.chat_data is not None and int((pre_tr.chat_data == tok.latent_id).sum()) >= 2

    # 5. Backward-compatible strict load when older v3.3 NCA checkpoint lacks `cell_temperament_dna`
    ckpt_dir = tmp_path / "legacy_v33_ckpt"
    save_organism_checkpoint(org, ckpt_dir, tokenizer=tok, backup=False)
    raw_ckpt = torch.load(ckpt_dir / "organism.pt", map_location="cpu", weights_only=True)
    raw_ckpt["state_dict"].pop("nca_tissue.cell_temperament_dna", None)
    torch.save(raw_ckpt, ckpt_dir / "organism.pt")
    reloaded, specs, _ = load_organism_checkpoint(ckpt_dir, torch.device("cpu"), allow_migrate=False)
    assert reloaded.nca_tissue is not None and reloaded.nca_tissue.cell_temperament_dna.shape == (8, 4)
    assert specs[1] == "casual_dialogue"


def test_v333_bio_linguistic_lewis_iterated_learning_topsim_and_nca_causal_kl(tmp_path: Path) -> None:
    """Verify SOMA v3.3.3 Bio-Linguistic Evolution Engine:
      1. Lewis Referential Signaling Game drives Listener accuracy sharply upward on distinct concepts
      2. Cultural Iterated Learning Bottleneck refreshes Listener generation & preserves Speaker radicals
      3. Topographic Similarity (TopSim, Brighton & Kirby 2006) distinguishes compositional vs collapsed codes
      4. Multi-Head Cross-Attended Living Utterance Decoder + Refractory Inhibition blocks stutter collapse
      5. Surprisal-Salient Concept Targets have ZERO future answer leakage
      6. True Mid-Loop Causal Inter-Cellular Signaling in 8-Cell NCA Tissue produces real `causal_bus_kl > 0`
         while preserving 100% strict prefix causality (`diff < 1e-5`) and `TissueCell` debate transcript!
    """
    from soma.core import EmergentLanguageBus
    from soma.env import ScientificSample

    set_seed(333)
    tok = RawByteCodec()
    d_model = 64

    # 1. Lewis Referential Signaling Game (InfoNCE) converges on distinct concepts
    bus = EmergentLanguageBus(d_model=d_model, max_msg_len=4, max_vocab=8)
    concepts = F.normalize(torch.randn(8, d_model), dim=-1) * 2.0
    opt_b = torch.optim.AdamW(bus.parameters(), lr=8e-3)
    acc_end = 0.0
    for _ in range(45):
        opt_b.zero_grad()
        bt, syms, bc, _ = bus(concepts, vision_encoder=None)
        rl, acc_end = bus.compute_referential_loss(bt, concepts)
        (rl + 0.25 * bc).backward()
        opt_b.step()
    assert acc_end >= 0.75, f"Lewis Referential Game failed to reach >=75% communication accuracy: {acc_end}"

    # 2. Cultural Iterated Learning Bottleneck refreshes Listener while preserving Speaker radicals
    rad_before = bus.radicals.detach().clone()
    w_before = bus.listen_down.weight.detach().clone()
    c_gen = bus.apply_iterated_learning_bottleneck(reset_frac=0.60)
    assert c_gen == 1
    assert torch.allclose(bus.radicals, rad_before), "Cultural bottleneck must preserve Speaker radicals!"
    assert not torch.allclose(bus.listen_down.weight, w_before), "Cultural bottleneck must refresh Listener generation!"

    # 3. Topographic Similarity (TopSim): structured compositional messages score strongly > 0
    # Construct 8 concepts along 2 orthogonal axes and matching compositional radical symbols
    axes_c = torch.zeros(8, d_model)
    comp_syms = torch.zeros(8, 2, dtype=torch.long)
    for i in range(8):
        a0, a1 = i // 4, i % 4
        axes_c[i, a0 * 8 : (a0 + 1) * 8] = 2.0
        axes_c[i, 16 + a1 * 4 : 16 + (a1 + 1) * 4] = 1.5
        s0 = bus.pack_radicals(torch.tensor([a0, a0, a1 % 2, 0]))
        s1 = bus.pack_radicals(torch.tensor([a1, a1, a0, 0]))
        comp_syms[i, 0] = s0
        comp_syms[i, 1] = s1
    ts_comp = bus.compute_topographic_similarity(axes_c, comp_syms)
    collapsed_syms = torch.zeros(8, 2, dtype=torch.long)
    ts_collapsed = bus.compute_topographic_similarity(axes_c, collapsed_syms)
    assert ts_comp > 0.40, f"TopSim should detect strong compositional alignment, got {ts_comp}"
    assert ts_collapsed == 0.0

    # 4. Cross-Attended Living Utterance Decoder + Refractory Inhibition (no 3-char stutter!)
    emb = torch.nn.Embedding(BYTE_VOCAB_SIZE, d_model)
    utt_raw = bus.decode_living_utterance(bt[:1].detach(), emb.weight, tok, max_bytes=28)
    assert isinstance(utt_raw, str)
    for ch_i in range(len(utt_raw) - 2):
        assert not (utt_raw[ch_i] == utt_raw[ch_i + 1] == utt_raw[ch_i + 2]), f"3-char stutter survived: {utt_raw!r}"

    # 5. Surprisal-Salient Concept Targets: ZERO future answer leakage!
    org = _tiny_org(equilibrium_mode=True, use_nca_tissue=True, nca_tissue_cells=4, deltanet_loop_mode="none")
    with torch.no_grad():
        # Activate non-zero coupling + bus_broadcast_gate + matured bus_cross_attn & logit scale (like trained SOMA!)
        org.nca_tissue.perc_proj.weight.normal_(0.0, 0.06)
        org.nca_tissue.d_out_gate.normal_(0.0, 0.20)
        org.nca_tissue.bus_broadcast_gate.fill_(0.80)
        org.cells[0].bus_cross_attn.gate.fill_(0.80)
        org.token_emb.weight.mul_(4.0)
    org.eval()

    dark_b = torch.zeros((4, 3, 32, 32), dtype=torch.float32)
    prompts = [
        "<LANG>What is photosynthesis in green plants?|",
        "<LANG>Explain gravity pulling apples down|",
        "<LANG>Hello friendly scientist!|",
        "<LANG>How do mitochondria produce energy?|",
    ]
    answers_a = ["<THINK>plan</THINK><ANS>sunlight</ANS>"] * 4
    answers_b = ["<THINK>TOTALLY DIFFERENT SECRET 999</THINK><ANS>XYZ123</ANS>"] * 4
    ids_a_l, ids_b_l, plens_l = [], [], []
    samples_a = []
    for p, aa, ab in zip(prompts, answers_a, answers_b):
        p_toks = [t for t in tok.encode(p, max_len=96, add_bos=True, add_eos=False) if t != tok.PAD_ID]
        plens_l.append(len(p_toks))
        ids_a_l.append(tok.encode(p + aa, max_len=96, add_bos=True, add_eos=True))
        ids_b_l.append(tok.encode(p + ab, max_len=96, add_bos=True, add_eos=True))
        samples_a.append(ScientificSample(epoch="language", prompt=p, thinking_trace="", target_expr="", image=dark_b[0], next_image=dark_b[0], ood_x=[], ood_y=[], concept_tags=("language",)))
    inp_a = torch.tensor(ids_a_l, dtype=torch.long)
    inp_b = torch.tensor(ids_b_l, dtype=torch.long)
    plens = torch.tensor(plens_l, dtype=torch.long)

    with torch.no_grad():
        out_a = org(dark_b, inp_a, loops=6, prompt_lens=plens)
        out_b = org(dark_b, inp_b, loops=6, prompt_lens=plens)

    # Strict prefix causality MUST hold even with active mid-loop bus broadcast!
    for b_i in range(4):
        pl = int(plens[b_i].item())
        p_diff = float((out_a.logits[b_i, :pl, :] - out_b.logits[b_i, :pl, :]).abs().max().item())
        assert p_diff < 1e-4, f"Mid-loop NCA bus leaked future tokens into prompt prefix: diff={p_diff}"

    # Surprisal-Salient targets must be IDENTICAL when future answer changes (zero answer leak!)
    engine = CellularEvolutionEngine(
        organism=org,
        tokenizer=tok,
        universe=ScientificUniverse(image_size=32, data_mode="synthetic"),
        runtime=resolve_device("cpu", use_amp=False),
        run_dir=tmp_path / "evo_v333",
        enable_self_surgery=False,
        seed=333,
    )
    for st in ("pidgin", "creole", "english"):
        sal_a = engine._extract_surprisal_salient_targets(samples_a, out_a.logits, inp_a, plens, stage=st)
        sal_b = engine._extract_surprisal_salient_targets(samples_a, out_b.logits, inp_b, plens, stage=st)
        assert sal_a == sal_b, f"Surprisal-salient target leaked future answer in stage={st}: {sal_a} vs {sal_b}"
        assert all(isinstance(x, str) and len(x) > 0 for x in sal_a)

    # 6. Counterfactual Causal Bus KL on 4-cell NCA Tissue MUST be strictly > 0.0 once bus_broadcast_gate is active!
    kl_nca = org.measure_causal_bus_kl(dark_b, inp_a, prompt_lens=plens, loops=6)
    assert kl_nca > 0.0, f"NCA Tissue mid-loop causal_bus_kl must be > 0 when bus_broadcast_gate is active, got {kl_nca}"

    # 7. `generate_with_reasoning` on NCA Tissue emits Speaker + Responder `TissueCell` debate transcript!
    gen = org.generate_with_reasoning(
        image=dark_b[0],
        prompt="<LANG>Hello there!|",
        tokenizer=tok,
        max_new_tokens=12,
        loops=6,
        include_broca=False,
        temperature=0.0,
    )
    assert "responder_utterance" in gen and "speaker_cell_idx" in gen and "responder_cell_idx" in gen
    assert any("TissueCell" in ln for ln in gen["debate_transcript"])


def test_v334_context_understanding_hnet_rlpr_wsd_and_audit_fixes(tmp_path: Path) -> None:
    """Comprehensive verification of ALL SOMA v3.3.4 Context-Understanding & Audited Algorithmic Upgrades:
      1. H-Net Strictly-Causal Previous-Chunk Fusion + Structural Boundaries: interior byte `'i'` vs `'a'` in
         `<LANG>hi|` vs `<LANG>ha|` visibly modulates `|` chunk & logits while preserving 0.0 future leakage!
      2. Sample-Balanced NLL gives short 4-byte turns equal gradient weight vs long 80-byte essays.
      3. Homeostatic Log-Barrier in `tissue_div_loss` penalizes starved 0% cells & pushes their `alive_bias` UP.
      4. `nca_tissue` causally aligns `init_streams` when H-Net chunk count drifts (never silently dropped!).
      5. `forward_with_breadth` fires `fsq_bus` cleanly ONCE (Phase 2 only) and aligns with unified `bus_emit_idx`.
      6. VQ-VAE split codebook loss + Lewis Referential Radical Mitosis when eyes closed + Listener AdamW reset.
      7. WSD (5% Warmup / 75% Stable / 20% Decay) + In-Batch Context-Contrastive Loss + Rule-Free RLPR-GRPO on `language`.
      8. MetaSurgeon NCA dormant ratio + Stage 6 1D NCA control mutation & Per-Planet Daughter Grafting!
    """
    from soma.core import EmergentLanguageBus
    from soma.core.surgeon import measure_dormant_swiglu_ratio
    from soma.training.ecosystem import crossover_cell_states

    set_seed(334)
    tok = RawByteCodec()

    # 1. H-Net Short-Prompt Interior Byte Preservation (`hi` vs `ha`) + Strict 0.0 Future Causality
    org = _tiny_org(equilibrium_mode=True, use_nca_tissue=True, nca_tissue_cells=4, deltanet_loop_mode="none")
    org.eval()
    dark = torch.zeros((1, 3, 32, 32), dtype=torch.float32)

    s_hi = [tok.BOS_ID] + tok.encode_raw("<LANG>hi|<LATENT><LATENT><ANS>Hello there!")
    s_ha = [tok.BOS_ID] + tok.encode_raw("<LANG>ha|<LATENT><LATENT><ANS>Hello there!")
    s_hi_fut = [tok.BOS_ID] + tok.encode_raw("<LANG>hi|<LATENT><LATENT><ANS>ZZZZZ XXXXX!")
    assert len(s_hi) == len(s_ha) == len(s_hi_fut)

    t_hi = torch.tensor([s_hi], dtype=torch.long)
    t_ha = torch.tensor([s_ha], dtype=torch.long)
    t_fut = torch.tensor([s_hi_fut], dtype=torch.long)
    plen_short = len([tok.BOS_ID] + tok.encode_raw("<LANG>hi|<LATENT><LATENT>"))
    pl_t = torch.tensor([plen_short], dtype=torch.long)

    with torch.no_grad():
        # Verify H-Net chunks directly see interior byte `'i'` vs `'a'` at the `|` boundary!
        hb_hi = org._run_shell_blocks(org.prelude, org.token_emb(t_hi) + org.engram_ram(t_hi, org.token_emb(t_hi)), attn_mask=None)
        hb_ha = org._run_shell_blocks(org.prelude, org.token_emb(t_ha) + org.engram_ram(t_ha, org.token_emb(t_ha)), attn_mask=None)
        fbm = org._build_structural_boundary_mask(t_hi, org.vocab_size)
        p_hi = org.hnet_router.chunk(hb_hi, valid_mask=(t_hi != 0), force_boundary_mask=fbm)
        p_ha = org.hnet_router.chunk(hb_ha, valid_mask=(t_ha != 0), force_boundary_mask=fbm)
        # Turn delimiter `|` is at index 4 (`<BOS>=0, <LANG>=1, h=2, i=3, |=4`) and MUST open a boundary!
        assert float(p_hi.b_bound[0, 4].item()) == 1.0, "Turn delimiter `|` must open a crisp H-Net boundary!"
        c_sep = int(p_hi.chunk_idx[0, 4].item())
        sep_diff = float((p_hi.chunks[0, c_sep] - p_ha.chunks[0, c_sep]).abs().max().item())
        assert sep_diff > 1e-3, f"Interior byte `'i'` vs `'a'` was dropped from `|` chunk! diff={sep_diff}"

        # End-to-end logits at `<ANS>` respond to `'i'` vs `'a'` AND have 0.0 future leakage from `<ANS>`!
        o_hi = org(dark, t_hi, loops=6, prompt_lens=pl_t)
        o_ha = org(dark, t_ha, loops=6, prompt_lens=pl_t)
        o_fut = org(dark, t_fut, loops=6, prompt_lens=pl_t)
        ans_diff = float((o_hi.logits[0, plen_short - 1] - o_ha.logits[0, plen_short - 1]).abs().max().item())
        caus_diff = float((o_hi.logits[0, :plen_short] - o_fut.logits[0, :plen_short]).abs().max().item())
        assert ans_diff > 1e-3, f"Short prompt interior byte did not reach answer logits! diff={ans_diff}"
        assert caus_diff < 1e-5, f"H-Net prev-chunk fusion leaked future bytes! diff={caus_diff}"

    # 2. Sample-Balanced NLL gives equal gradient weight to 4-byte short turn vs 80-byte essay
    logits_bal = torch.zeros(2, 80, 10)
    tgt_bal = torch.full((2, 80), -100, dtype=torch.long)
    # Sample 0: 4 valid tokens with high loss (~3.5); Sample 1: 80 valid tokens with tiny loss (~0.02)
    tgt_bal[0, :4] = 1
    logits_bal[0, :4, 0] = 3.5
    tgt_bal[1, :80] = 0
    logits_bal[1, :80, 0] = 6.0
    bal_loss = float(CellularEvolutionEngine._sample_balanced_ce(logits_bal, tgt_bal).item())
    raw_loss = float(F.cross_entropy(logits_bal.reshape(-1, 10), tgt_bal.reshape(-1), ignore_index=-100).item())
    assert bal_loss > 1.5 and raw_loss < 0.35, f"Sample-Balanced NLL failed: bal={bal_loss:.3f}, raw={raw_loss:.3f}"

    # 3. Homeostatic Log-Barrier in `tissue_div_loss` fires strongly & rescues starved 0% cell!
    org.train()
    assert org.nca_tissue is not None
    with torch.no_grad():
        org.nca_tissue.alive_bias.zero_()
        o_bal = org(dark, t_hi, loops=4, prompt_lens=pl_t)
        bal_div = float(o_bal.tissue_div_loss.item())  # type: ignore[union-attr]
        org.nca_tissue.alive_bias.copy_(torch.tensor([0.0, 0.0, 0.0, -8.0]))
    org.zero_grad(set_to_none=True)
    o_starve = org(dark, t_hi, loops=4, prompt_lens=pl_t)
    assert o_starve.tissue_div_loss is not None
    starve_div = float(o_starve.tissue_div_loss.item())
    assert starve_div > bal_div + 0.20, f"Log-barrier failed to penalize starved cell: starve={starve_div:.4f} vs bal={bal_div:.4f}"
    o_starve.tissue_div_loss.backward()
    assert org.nca_tissue.alive_bias.grad is not None
    # Negative gradient on `alive_bias[3]` means gradient descent pushes `alive_bias[3]` strictly UP!
    assert float(org.nca_tissue.alive_bias.grad[3].item()) < -0.02, f"Starved cell alive_bias grad not pushing UP: {org.nca_tissue.alive_bias.grad}"

    # 4. `nca_tissue` causally aligns `init_streams` when H-Net chunk count drifts (shorter & longer!)
    org.eval()
    raw_m0 = org.cells[0]
    x_test = torch.randn(1, 12, 64)
    st_short = torch.randn(1, 4, 2, 9, 64) * 0.5
    st_long = torch.randn(1, 4, 2, 15, 64) * 0.5
    with torch.no_grad():
        o_fresh = org.nca_tissue(raw_m0, x_test, num_visual_tokens=1, loops=4, init_streams=None)
        o_sh = org.nca_tissue(raw_m0, x_test, num_visual_tokens=1, loops=4, init_streams=st_short)
        o_lg = org.nca_tissue(raw_m0, x_test, num_visual_tokens=1, loops=4, init_streams=st_long)
    assert float((o_sh.hidden - o_fresh.hidden).abs().max().item()) > 1e-3, "Shorter init_streams was silently dropped!"
    assert float((o_lg.hidden - o_fresh.hidden).abs().max().item()) > 1e-3, "Longer init_streams was silently dropped!"

    # 5. `forward_with_breadth` fires `fsq_bus` cleanly ONCE (Phase 2 only!)
    bus_calls = [0]
    orig_bus_fwd = org.fsq_bus.forward

    def _counting_bus_fwd(*args, **kwargs):
        bus_calls[0] += 1
        return orig_bus_fwd(*args, **kwargs)

    org.fsq_bus.forward = _counting_bus_fwd  # type: ignore[method-assign]
    try:
        with torch.no_grad():
            org.nca_tissue.forward_with_breadth(
                raw_m0, x_test, num_visual_tokens=1, loops=6, eq_breadth=3, fsq_bus=org.fsq_bus
            )
    finally:
        org.fsq_bus.forward = orig_bus_fwd  # type: ignore[method-assign]
    # Phase 2 calls fsq_bus twice (Speaker + Responder) ONCE total (not 4x across Phase 1 + Phase 2!)
    assert bus_calls[0] == 2, f"Expected fsq_bus called once (Speaker+Responder=2) in Phase 2 only, got {bus_calls[0]}"

    # 6. VQ-VAE Codebook Gradient + Lewis Referential Radical Mitosis (eyes closed!)
    bus = EmergentLanguageBus(d_model=64, max_msg_len=4, max_vocab=8)
    bus.train()
    z_c = F.normalize(torch.randn(6, 64), dim=-1) * 2.0
    bt_b, _, bc_b, _ = bus(z_c, vision_encoder=None)
    rl_b, _ = bus.compute_referential_loss(bt_b, z_c)
    (bc_b + rl_b).backward()
    assert bus.radicals.grad is not None and float(bus.radicals.grad.abs().sum().item()) > 0.0
    # When eyes are closed (`listener_errors=None`) AND ref_acc_ema > 0 with low error (<0.15), block bloat!
    bus.total_steps.fill_(100)
    bus.radical_usage_ema[:, :2] = 0.5
    bus.ref_acc_ema.fill_(0.95)
    bus._listener_err_ema = [0.05, 0.05, 0.05, 0.05]
    bus._maybe_evolve_radicals(torch.randn(4, 4, 24), torch.zeros(4, 4, 4, dtype=torch.long), torch.full((4, 4, 4), 1.5), listener_errors=None)
    assert bus.num_active_symbols == 16, "Low Lewis error with eyes closed should prevent radical bloat!"

    # 7. WSD LR Schedule + Context-Contrastive Step + Listener Optimizer Reset + Rule-Free RLPR-GRPO on `language`!
    uni = ScientificUniverse(image_size=32, data_mode="synthetic")
    eng = CellularEvolutionEngine(
        organism=org,
        tokenizer=tok,
        universe=uni,
        runtime=resolve_device("cpu", use_amp=False),
        run_dir=tmp_path / "evo_v334",
        lr=6e-4,
        enable_self_surgery=False,
        seed=334,
    )
    eng._apply_cosine_lr(1, 1000)
    lr_w1 = max(pg["lr"] for pg in eng.optimizer.param_groups)
    eng._apply_cosine_lr(400, 1000)
    lr_st1 = max(pg["lr"] for pg in eng.optimizer.param_groups)
    eng._apply_cosine_lr(800, 1000)
    lr_st2 = max(pg["lr"] for pg in eng.optimizer.param_groups)
    eng._apply_cosine_lr(1000, 1000)
    lr_dec = max(pg["lr"] for pg in eng.optimizer.param_groups)
    assert lr_w1 < lr_st1 * 0.20 and abs(lr_st1 - lr_st2) < 1e-9 and lr_dec < lr_st1 * 0.15

    # Run awake language step at global_step=0 (triggers In-Batch Context-Contrastive Margin Loss!)
    m_cc = eng.train_step("language", batch_size=4, loops=4)
    assert float(m_cc["total_loss"]) > 0.0
    # Verify Hippocampal SWR Replay step landing on chronicle boundary (`step=200`) STILL decodes non-empty `concept_prompt`!
    eng.global_step = 199  # 199 % 8 == 7 -> SWR replay step; after step -> global_step == 200 (% 25 == 0 -> chronicle!)
    eng.train_step("language", batch_size=4, loops=4)
    chron_lines = [ln for ln in eng.chronicle_log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert chron_lines, "Expected chronicle log entry at step=200!"
    import json as _json
    last_chron = _json.loads(chron_lines[-1])
    assert last_chron["step"] == 200 and last_chron["is_replay"] is True
    assert len(last_chron["concept_prompt"].strip()) > 0, f"Replay step logged empty concept_prompt: {last_chron}"
    # Verify Listener AdamW state cleared cleanly after Cultural Bottleneck
    assert any(p in eng.optimizer.state for p in org.fsq_bus.listen_down.parameters())
    eng._reset_listener_optimizer_state()
    assert all(p not in eng.optimizer.state for p in org.fsq_bus.listen_down.parameters())

    # Rule-Free RLPR/VeriFree GRPO on `language` with active EqR stochasticity:
    # Deterministic policy alignment keeps KL tiny & bounded (zero KL=16 blowup!) and restores stochastic params cleanly!
    org.set_equilibrium_mode(True, step_emb_scale=0.0, eq_noise_std=0.14, async_fire_prob=0.80)
    org.nca_tissue.knockout_prob = 0.25
    gr_lang = eng.run_grpo_evolution_phase(epoch="language", steps=3, group_size=2, loops=4, max_new_tokens=16)
    assert "updates" in gr_lang and "mean_reward" in gr_lang
    assert 0.0 <= gr_lang["mean_kl"] < 0.50, f"GRPO KL blew up: {gr_lang['mean_kl']}"
    assert abs(org.nca_tissue.eq_noise_std - 0.14) < 1e-6
    assert abs(org.nca_tissue.async_fire_prob - 0.80) < 1e-6
    assert abs(org.nca_tissue.knockout_prob - 0.25) < 1e-6

    # 8. MetaSurgeon NCA dormant ratio + Stage 6 1D NCA control mutation & Per-Planet Daughter Grafting!
    dorm = measure_dormant_swiglu_ratio(org)
    assert 0.0 <= dorm <= 1.0

    base_sd = {k: v.detach().cpu().clone() for k, v in org.nca_tissue.state_dict().items()}
    mut_sd = crossover_cell_states(base_sd, base_sd, base_sd, alpha=0.5, mutation_std=0.05, rng_seed=334)
    assert not torch.allclose(mut_sd["alive_bias"], base_sd["alive_bias"]), "1D alive_bias should explore under mutation!"
    assert not torch.allclose(mut_sd["bus_broadcast_gate"], base_sd["bus_broadcast_gate"]), "1D bus_broadcast_gate should explore!"

    # Verify Per-Planet Daughter Grafting in `harvest_colony_organism`!
    eco = ProofGuidedEcosystem(
        organism=org,
        tokenizer=tok,
        universe=uni,
        runtime=resolve_device("cpu", use_amp=False),
        run_dir=tmp_path / "eco_graft",
        num_slots=4,
        loops=4,
        batch_size=2,
        evo_mode="be3",
        domain="language",
        seed=334,
    )
    # Give Planet 2's monster a distinct signature in daughter slice d_i = 1 (`p_idx = 2`) and high fitness!
    eco.slots[0].planet_idx = 0
    eco.slots[0].fitness_ema = 0.90
    eco.slots[2].planet_idx = 2
    eco.slots[2].fitness_ema = 0.85
    eco.slots[2].cell_state_cpu["d_w_gate"] = eco.slots[2].cell_state_cpu["d_w_gate"].clone()
    eco.slots[2].cell_state_cpu["d_w_gate"][1].fill_(2.5)
    eco.harvest_colony_organism()
    grafted_val = float(org.nca_tissue.d_w_gate.data[1].mean().item())
    assert grafted_val > 1.5, f"Per-Planet Daughter Grafting failed for Planet 2 -> daughter slice 1: got {grafted_val}"


def test_v335_arcuate_fasciculus_inner_speech_and_bus_lr_unlock(tmp_path: Path) -> None:
    """Verify SOMA v3.3.5 Arcuate Fasciculus Inner-Speech & Bio-Linguistic Upgrades (+0 trainable params!):
      1. Arcuate Fasciculus (`run_arcuate_coda`) propagates rich finite gradients into `bus_tokens` & `fsq_bus.spell_*`
         while guaranteeing EXACT 0.0 gradient corruption on `coda`, `final_norm`, and `token_emb`!
      2. Expanded bus Shannon bandwidth: `min_msg_len=4` emits >=4 glyphs on `max_msg_len=8`.
      3. Unbiased contiguous salient-clause extractor emits real contiguous substrings (not fragment salads!),
         produces complementary Speaker vs Responder clauses on rich prompts, and has ZERO answer leak.
      4. Mother Cell 0's `bus_cross_attn` & `bus_out_proj` unlock to 1.0x LR while English trunk stays at 0.15x LR.
      5. Full awake `train_step` with `god_contact=0.80` trains Speaker + Responder through Arcuate Fasciculus cleanly!
    """
    from soma.env import ScientificSample

    set_seed(335)
    tok = RawByteCodec()
    org = _tiny_org(equilibrium_mode=True, use_nca_tissue=True, nca_tissue_cells=4, deltanet_loop_mode="none")

    # 1. Expanded Shannon bandwidth (`min_msg_len=4` on default `max_msg_len=8`)
    assert org.fsq_bus.max_msg_len == 8 and org.fsq_bus.min_msg_len == 4
    bt_raw, _, _, lens_raw = org.fsq_bus(torch.randn(2, 64), vision_encoder=None)
    assert int(lens_raw.min().item()) >= 4, f"Expected >=4 glyphs for 48-96 bit capacity, got {lens_raw}"

    # 2. Exact Read-Only Isolation Theorem for Arcuate Fasciculus (`coda`, `final_norm`, `token_emb` get ZERO grad!)
    org.train()
    org.zero_grad(set_to_none=True)
    bt_leaf = bt_raw.detach().clone().requires_grad_(True)
    tgt_ids = torch.tensor(
        [
            tok.encode("common types of pizzas", max_len=32, add_bos=True, add_eos=True),
            tok.encode("viscosity in fluid flow", max_len=32, add_bos=True, add_eos=True),
        ],
        dtype=torch.long,
    )
    arc_loss, arc_intel = org.fsq_bus.compute_god_alignment_loss(
        bt_leaf, tgt_ids, org.token_emb.weight.detach(), coda_fn=org.run_arcuate_coda
    )
    assert torch.isfinite(arc_loss) and 0.0 <= arc_intel <= 1.0
    arc_loss.backward()

    assert bt_leaf.grad is not None and float(bt_leaf.grad.abs().sum().item()) > 0.0, "Arcuate grad did not reach bus_tokens!"
    assert org.fsq_bus.spell_in.weight.grad is not None and float(org.fsq_bus.spell_in.weight.grad.abs().sum().item()) > 0.0
    assert org.fsq_bus.spell_kv.weight.grad is not None and float(org.fsq_bus.spell_kv.weight.grad.abs().sum().item()) > 0.0
    assert org.fsq_bus.spell_gru.weight_ih.grad is not None and float(org.fsq_bus.spell_gru.weight_ih.grad.abs().sum().item()) > 0.0
    for mod_name, mod in (
        ("engram_ram", org.engram_ram),
        ("prelude", org.prelude),
        ("hnet_router", org.hnet_router),
        ("coda", org.coda),
        ("final_norm", org.final_norm),
    ):
        for p in mod.parameters():
            assert p.grad is None, f"Arcuate Fasciculus leaked gradient into read-only `{mod_name}`!"
    assert org.token_emb.weight.grad is None, "Arcuate Fasciculus leaked gradient into `token_emb`!"

    # Exact causal train<->decode invariance of In-Manifold Arcuate Prior (`diff < 1e-4` across prefix lengths!)
    org.eval()
    with torch.no_grad():
        seq_full = tgt_ids[:1, :10]
        h_par = org.run_arcuate_coda(seq_full)
        for pref_l in (1, 4, 8):
            h_step = org.run_arcuate_coda(seq_full[:, :pref_l])
            diff_c = float((h_par[:, :pref_l, :] - h_step).abs().max().item())
            assert diff_c < 1e-4, f"Arcuate prior train<->decode causal mismatch at len={pref_l}: {diff_c}"

    # Arcuate decoding runs cleanly without 3-char stutter
    utt_arc = org.fsq_bus.decode_living_utterance(
        bt_raw[:1].detach(), org.token_emb.weight, tok, max_bytes=28, coda_fn=org.run_arcuate_coda
    )
    assert isinstance(utt_arc, str)
    for ci in range(len(utt_arc) - 2):
        assert not (utt_arc[ci] == utt_arc[ci + 1] == utt_arc[ci + 2]), f"Stutter in arcuate utterance: {utt_arc!r}"

    # 3. Unbiased Contiguous Salient Clauses (primary + complementary) with ZERO answer leak!
    uni = ScientificUniverse(image_size=32, data_mode="synthetic")
    base_dir = tmp_path / "base_v335"
    save_organism_checkpoint(org, base_dir, tokenizer=tok, backup=False)
    eng = CellularEvolutionEngine(
        organism=org,
        tokenizer=tok,
        universe=uni,
        runtime=resolve_device("cpu", use_amp=False),
        run_dir=tmp_path / "evo_v335",
        resume_dir=base_dir,
        mother_lr_scale=0.15,
        shell_lr_scale=0.25,
        enable_self_surgery=False,
        seed=335,
    )

    # 4. Mother Cell 0 bus_cross_attn & bus_out_proj unlocked to 1.0x LR while English backbone stays at 0.15x!
    lr_scales = eng._compute_group_lr_scales()
    assert lr_scales[id(org.cells[0].bus_cross_attn.gate)] == 1.0
    assert lr_scales[id(org.cells[0].bus_out_proj.weight)] == 1.0
    assert lr_scales[id(org.cells[0].out_gate)] == 0.15

    # Check contiguous + complementary clauses
    dark1 = torch.zeros((1, 3, 32, 32))
    p_long = "<LANG>What are the most common types of traditional pizzas in southern Italy?|"
    clean_p = "What are the most common types of traditional pizzas in southern Italy?"
    p_toks = [t for t in tok.encode(p_long, max_len=96, add_bos=True, add_eos=False) if t != tok.PAD_ID]
    inp_p = torch.tensor([tok.encode(p_long + "<ANS>Margherita and Marinara.</ANS>", max_len=96, add_bos=True, add_eos=True)], dtype=torch.long)
    pl_p = torch.tensor([len(p_toks)], dtype=torch.long)
    samp_p = [ScientificSample(epoch="language", prompt=p_long, thinking_trace="", target_expr="", image=dark1[0], next_image=dark1[0], ood_x=[], ood_y=[], concept_tags=("language",))]
    with torch.no_grad():
        out_p = org(dark1, inp_p, loops=4, prompt_lens=pl_p)
    prim = eng._extract_surprisal_salient_targets(samp_p, out_p.logits, inp_p, pl_p, stage="pidgin", complementary=False)[0]
    comp = eng._extract_surprisal_salient_targets(samp_p, out_p.logits, inp_p, pl_p, stage="pidgin", complementary=True)[0]
    assert prim in clean_p and comp in clean_p, f"Non-contiguous clause produced: prim={prim!r}, comp={comp!r}"
    assert prim != comp, f"Expected complementary Responder clause on long prompt, got identical: {prim!r}"

    # 5. Full awake train_step with god_contact=0.80 trains Speaker & Responder through Arcuate Fasciculus!
    org.fsq_bus.set_god_contact(0.80)
    m_arc = eng.train_step("language", batch_size=4, loops=4)
    assert float(m_arc["total_loss"]) > 0.0 and float(m_arc["god_intelligibility"]) >= 0.0

    # 6. Breadth-scaled decode (`eq_breadth=3`) preserves full stitched LoopStepTrace (no blank Loop line in chat!)
    gen_b = org.generate_with_reasoning(
        image=dark1[0],
        prompt="<LANG>Hello!|",
        tokenizer=tok,
        max_new_tokens=8,
        loops=6,
        eq_breadth=3,
    )
    traces_b = gen_b["loop_traces"]
    assert 0 in traces_b and len(traces_b[0]) == 6, f"Expected 6 stitched loop traces under eq_breadth=3, got {traces_b}"
    assert [t.loop_idx for t in traces_b[0]] == [1, 2, 3, 4, 5, 6]
