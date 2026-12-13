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
