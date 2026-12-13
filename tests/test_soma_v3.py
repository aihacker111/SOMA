"""Comprehensive Automated Verification Suite for SOMA v3.0.

Quantitatively verifies:
  1. Strict <=5M parameter cap + 0-param Biological Deep Thinking & Genome/ATP invariants
  2. Morphological + Temperament DNA mutation & ATP-driven Mitosis/Apoptosis (incl. exact router re-indexing)
  3. Strictly-causal Asymmetric Colony + confound-free counterfactual causal bus KL
  4. Diachronic Language Evolution toward GOD (Proto -> Pidgin -> Creole -> English) with 0 answer leak
  5. Strictly-causal train-aligned COCONUT <LATENT> slots (fixing Audit Bug #1)
  6. PAD-masked Memory Empowerment invariance (fixing Audit Bug #2) & real subprocess Tool Empowerment (Audit Bug #3)
  7. 0-Param Hippocampal Preplay + Thought Apoptosis + ACC Conflict Backtracking with Lateral Inhibition
  8. Endosymbiotic Assimilation (Colony -> 1 Mother + Mitochondrial Plasmids, Fisher EWC, atomic rollback & strict reload)
  9. GOD-Mode interactive chat commands (/talk, /listen colony, /deep, /reward, /penalize, /status)
"""

from __future__ import annotations

import copy
import json
import random
from pathlib import Path

import pytest
import torch

from soma.core import (
    BYTE_VOCAB_SIZE,
    CellMetabolism,
    EmergentLanguageBus,
    EvoOrganism,
    RawByteCodec,
    deliberate_with_preplay,
    describe_temperament,
    load_organism_checkpoint,
    mutate_cell_genome,
    resolve_device,
    set_seed,
)
from soma.core.empowerment import VariationalEmpowermentOrgan
from soma.env.sandbox import evaluate_process_steps
from soma.env.universe import ScientificUniverse
from soma.interface.chat_session import InteractiveTerminalMind
from soma.training.endosymbiosis import run_endosymbiotic_assimilation
from soma.training.evolution import CellularEvolutionEngine


torch.set_num_threads(2)


def _tiny_v3_organism(
    num_cells: int = 1,
    train_latent_steps: int = 0,
    top_k_cells: int = 2,
    use_hnet: bool = True,
) -> EvoOrganism:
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
        max_seq_len=160,
        image_size=16,
        default_loops=2,
        max_loops=12,
        max_cells=5,
        top_k_cells=top_k_cells,
        msg_len=4,
        use_hnet=use_hnet,
        use_deltanet=True,
        hnet_target_ratio=4.0,
        bus_max_radicals=8,
        deltanet_loop_mode="ends",
        train_latent_steps=train_latent_steps,
    )
    specs = ["math", "cs", "physics", "biology"]
    for i in range(1, num_cells):
        sp = specs[(i - 1) % len(specs)]
        child = copy.deepcopy(org.cells[0])
        child.specialty = sp
        child.generation = i
        with torch.no_grad():
            for p in child.parameters():
                p.add_(torch.randn_like(p) * 0.02)
        mutate_cell_genome(child, rng_std=0.12)
        org.cells.append(child)
    return org


# ---------------------------------------------------------------------------
# 1. Parameter Cap & 0-Param Deep Thinking / Genome Invariants
# ---------------------------------------------------------------------------


def test_v3_param_cap_and_zero_param_deep_thinking() -> None:
    set_seed(42)
    org_base = EvoOrganism(train_latent_steps=0)
    org_lat = EvoOrganism(train_latent_steps=2)

    s_base = org_base.parameter_breakdown()
    s_lat = org_lat.parameter_breakdown()

    # COCONUT, Genome/ATP, Variable Loops, and Preplay MUST add exactly 0 trainable params!
    assert s_base["per_cell"] == 744_385
    assert s_base["organism_total"] == s_lat["organism_total"]
    assert s_base["max_cells_projected_total"] <= 5_000_000
    assert s_base["epigenetic_plasmids"] == 0

    # Verify evolutionary DNA/ATP state are non-trainable buffers (0 trainable params)
    c0 = org_base.cells[0]
    for buf_name in ("temperament_dna", "atp_energy", "mem_mix_bias", "swiglu_plasticity_mask"):
        assert hasattr(c0, buf_name)
        buf = getattr(c0, buf_name)
        assert not buf.requires_grad


# ---------------------------------------------------------------------------
# 2. Morphological + Temperament DNA & ATP Apoptosis Router Alignment
# ---------------------------------------------------------------------------


def test_morphological_temperament_genome_and_atp_apoptosis_router_alignment(tmp_path: Path) -> None:
    set_seed(7)
    org = _tiny_v3_organism(num_cells=3)
    rng = random.Random(7)

    # Check morphological & temperament divergence between Mother (0) and Daughter (1)
    c0, c1, c2 = org.cells[0], org.cells[1], org.cells[2]
    assert not torch.allclose(c0.temperament_dna, c1.temperament_dna)
    assert float((c1.swiglu_plasticity_mask > 0.5).float().mean().item()) >= 0.85
    traits, arch = describe_temperament(c1.temperament_dna)
    assert isinstance(traits, dict) and isinstance(arch, str) and len(arch) > 0

    # Test CellMetabolism energy & GOD feedback
    metab = CellMetabolism()
    metab.apply_god_feedback(org.cells, [2], delta_atp=0.80)
    assert float(c2.atp_energy.item()) > 1.5
    assert metab.check_mitosis_candidate(org.cells, global_step=100, max_cells=5) == 2

    # Starve Cell 1 below apoptosis threshold while Cell 0 also low (Mother MUST be immune!)
    c0.atp_energy.fill_(0.05)
    c1.atp_energy.fill_(0.08)
    c2.atp_energy.fill_(1.10)
    assert metab.check_apoptosis_victim(org.cells, global_step=100) == 1

    # Now verify real apoptosis inside CellularEvolutionEngine shifts router[-1] & protected_cells cleanly!
    codec = RawByteCodec()
    universe = ScientificUniverse(image_size=16, data_mode="synthetic")
    engine = CellularEvolutionEngine(
        organism=org,
        tokenizer=codec,
        universe=universe,
        runtime=resolve_device("cpu", use_amp=False),
        run_dir=tmp_path / "evo_apop",
        eco_selection=True,
        enable_self_surgery=False,
        seed=7,
    )
    # Tag Cell 2's router row with a unique fingerprint before deleting Cell 1
    with torch.no_grad():
        router_head = org.router[-1]
        assert isinstance(router_head, torch.nn.Linear)
        router_head.weight[2].fill_(3.14159)
        router_head.bias[2].fill_(2.71828)
        c2_id = id(org.cells[2])

    engine.protected_cells = {0, 2}
    engine.protected_until = {2: 500}

    # Starve Cell 1 and run 1 curriculum step with eco_selection=True -> natural Apoptosis deletes Cell 1!
    c1.atp_energy.fill_(0.05)
    c2.atp_energy.fill_(1.10)
    engine.evolve_curriculum(epochs=["math"], steps_per_epoch=1, batch_size=2, loops=2, target_cells=0)

    assert org.num_cells == 2
    assert id(org.cells[1]) == c2_id, "Former Cell 2 must shift cleanly into index 1"
    # Verify Cell 2's router row shifted to index 1
    assert float(router_head.weight[1].mean().item()) > 2.5, "Router row for former Cell 2 must shift into slot 1"
    assert 1 in engine.protected_cells and 2 not in engine.protected_cells
    assert 1 in engine.protected_until and 2 not in engine.protected_until


# ---------------------------------------------------------------------------
# 3. Strictly-Causal Asymmetric Colony & Counterfactual Causal Bus KL
# ---------------------------------------------------------------------------


def test_asymmetric_colony_strict_causality_and_causal_bus_kl() -> None:
    set_seed(11)
    org = _tiny_v3_organism(num_cells=2, use_hnet=False)  # use_hnet=False gives exact 1:1 token causality check
    org.eval()
    codec = RawByteCodec()

    p_text = "<MATH>Compute the exact area of a rectangle with width 12 and height 7|"
    full_a = p_text + "<THINK>12*7=84</THINK><ANS>84</ANS>"
    full_b = p_text + "<THINK>COMPLETELY DIFFERENT FUTURE BYTES 99999</THINK><ANS>999</ANS>"

    p_ids = [t for t in codec.encode(p_text, max_len=160, add_bos=True, add_eos=False) if t != codec.PAD_ID]
    p_len = len(p_ids)
    ids_a = codec.encode(full_a, max_len=160, add_bos=True, add_eos=True)
    ids_b = codec.encode(full_b, max_len=160, add_bos=True, add_eos=True)
    L = min(len(ids_a), len(ids_b))

    imgs = torch.randn(1, 3, 16, 16)
    inp_a = torch.tensor([ids_a[:L]], dtype=torch.long)
    inp_b = torch.tensor([ids_b[:L]], dtype=torch.long)
    plens = torch.tensor([p_len], dtype=torch.long)

    with torch.no_grad():
        out_a = org(imgs, inp_a, loops=2, prompt_lens=plens, asymmetric_colony=True)
        out_b = org(imgs, inp_b, loops=2, prompt_lens=plens, asymmetric_colony=True)

    # Zero future leakage: logits at every position strictly inside prompt must be identical!
    prefix_diff = (out_a.logits[:, :p_len, :] - out_b.logits[:, :p_len, :]).abs().max().item()
    assert prefix_diff < 1e-5, f"Asymmetric colony leaked future bytes into prompt prefix: diff={prefix_diff}"
    assert out_a.bus_tokens_b is not None

    # Counterfactual causal bus KL must run cleanly and be finite non-negative
    imgs_b = torch.randn(4, 3, 16, 16)
    inp_batch = torch.cat([inp_a, inp_b, inp_a, inp_b], dim=0)
    plens_b = torch.tensor([p_len, p_len, p_len, p_len], dtype=torch.long)
    kl_val = org.measure_causal_bus_kl(imgs_b, inp_batch, prompt_lens=plens_b, loops=2)
    assert kl_val >= 0.0 and kl_val == kl_val  # finite non-negative


# ---------------------------------------------------------------------------
# 4. Diachronic Language Evolution toward GOD (Zero Answer Leak!)
# ---------------------------------------------------------------------------


def test_diachronic_language_evolution_toward_god() -> None:
    set_seed(19)
    codec = RawByteCodec()
    d_model = 64
    bus = EmergentLanguageBus(d_model=d_model, max_msg_len=4, max_vocab=8)
    emb = torch.nn.Embedding(BYTE_VOCAB_SIZE, d_model)

    # Check diachronic stage transitions
    bus.set_god_contact(0.0)
    assert bus.language_stage == "proto"
    bus.set_god_contact(0.30)
    assert bus.language_stage == "pidgin"
    bus.set_god_contact(0.65)
    assert bus.language_stage == "creole"
    bus.set_god_contact(0.90)
    assert bus.language_stage == "english"

    # Verify _strip_prompt_tags removes <MEM> and tags cleanly (zero answer/memory leak into GOD grounding!)
    clean_p1 = CellularEvolutionEngine._strip_prompt_tags("<MEM>ROM:secret answer</MEM><LANG>gravity pulls apples down|")
    clean_p2 = CellularEvolutionEngine._strip_prompt_tags("<MATH>compute sum of two numbers|")
    assert "secret answer" not in clean_p1 and "<LANG>" not in clean_p1
    assert "gravity pulls apples down" in clean_p1

    s1 = codec.encode(clean_p1, max_len=40, add_bos=True, add_eos=True)
    s2 = codec.encode(clean_p2, max_len=40, add_bos=True, add_eos=True)
    inp_god = torch.tensor([s1, s2], dtype=torch.long)

    # Fixed distinct sender vectors for each prompt
    bt = torch.randn(2, 4, d_model)
    with torch.no_grad():
        loss_a, intel_a = bus.compute_god_alignment_loss(bt, inp_god, emb.weight)

    # Train Living Byte-Utterance Head for 45 steps -> loss drops & intelligibility rises!
    opt = torch.optim.AdamW(bus.parameters(), lr=8e-3)
    loss_start = float(loss_a.item())
    intel_start = float(intel_a)
    for _ in range(45):
        opt.zero_grad()
        loss_g, intel_g = bus.compute_god_alignment_loss(bt, inp_god, emb.weight)
        loss_g.backward()
        opt.step()

    with torch.no_grad():
        loss_end, intel_end = bus.compute_god_alignment_loss(bt, inp_god, emb.weight)
        utt = bus.decode_living_utterance(bt[:1], emb.weight, codec, max_bytes=24)

    assert float(loss_end.item()) < loss_start * 0.65
    assert intel_end > intel_start
    assert isinstance(utt, str) and len(utt) > 0


# ---------------------------------------------------------------------------
# 5. Strictly-Causal Train-Aligned COCONUT <LATENT> Slots (Audit Bug #1 Fix)
# ---------------------------------------------------------------------------


def test_causal_coconut_latent_slots_zero_leakage_and_train_eval_alignment() -> None:
    set_seed(23)
    codec = RawByteCodec()
    universe = ScientificUniverse(image_size=16, data_mode="synthetic")
    rng = random.Random(23)

    batch = universe.sample_batch(
        epoch="math",
        batch_size=3,
        tokenizer=codec,
        max_seq_len=160,
        rng=rng,
        latent_steps=2,
    )
    inps = batch["input_ids"]
    tgts = batch["target_ids"]
    plens = batch["prompt_lens"]

    # Every sample must contain 2 <LATENT> slots right at the end of prompt AND target_ids == -100 there!
    lat_id = codec.latent_id
    for b in range(3):
        p_len = int(plens[b].item())
        assert int(inps[b, p_len - 1].item()) == lat_id
        assert int(inps[b, p_len - 2].item()) == lat_id
        # Target at positions predicting prompt + <LATENT> must be masked (-100)!
        assert (tgts[b, : max(p_len - 1, 0)] == -100).all()

    # Zero-future-leakage proof: mutating response bytes after <LATENT> MUST NOT alter logits on prompt+<LATENT>!
    org = _tiny_v3_organism(num_cells=1, train_latent_steps=2, use_hnet=False)
    org.eval()
    inps_mut = inps.clone()
    for b in range(3):
        p_len = int(plens[b].item())
        if p_len + 4 < inps_mut.shape[1]:
            inps_mut[b, p_len : p_len + 4] = 65  # 'A' bytes replacing response

    with torch.no_grad():
        out1 = org(batch["images"], inps, loops=2, prompt_lens=plens)
        out2 = org(batch["images"], inps_mut, loops=2, prompt_lens=plens)

    for b in range(3):
        p_len = int(plens[b].item())
        diff = (out1.logits[b, :p_len, :] - out2.logits[b, :p_len, :]).abs().max().item()
        assert diff < 1e-5, f"COCONUT <LATENT> leaked future response bytes: diff={diff}"

    # Verify generate_with_reasoning uses same <LATENT> slot mechanism cleanly with chunk cache
    gen = org.generate_with_reasoning(
        image=batch["images"][0],
        prompt="<MATH>2+2|",
        tokenizer=codec,
        max_new_tokens=16,
        loops=2,
        include_broca=False,
    )
    assert "living_utterance" in gen and "language_stage" in gen and "debate_transcript" in gen


# ---------------------------------------------------------------------------
# 6. Memory Empowerment PAD Invariance (Bug #2) & Real Tool Empowerment (Bug #3)
# ---------------------------------------------------------------------------


def test_memory_empowerment_pad_invariance_and_real_tool_empowerment() -> None:
    set_seed(31)
    codec = RawByteCodec()
    org = _tiny_v3_organism(num_cells=1, use_hnet=False)
    org.eval()

    text = "<MATH>Compute 3 * 9|<THINK>3 * 9 = 27</THINK><ANS>27</ANS>"
    raw = [t for t in codec.encode(text, max_len=120, add_bos=True, add_eos=True) if t != codec.PAD_ID]
    inp_short = torch.tensor([raw + [0] * 4], dtype=torch.long)
    inp_long = torch.tensor([raw + [0] * 60], dtype=torch.long)
    img = torch.randn(1, 3, 16, 16)

    with torch.no_grad():
        out_short = org(img, inp_short, loops=2)
        out_long = org(img, inp_long, loops=2)

    assert out_short.mem_emp_loss is not None and out_long.mem_emp_loss is not None
    # Because Memory Empowerment pools strictly over valid_byte_mask, extra trailing <PAD> must NOT alter mem_emp_loss!
    pad_diff = abs(float(out_short.mem_emp_loss.item()) - float(out_long.mem_emp_loss.item()))
    assert pad_diff < 1e-4, f"Memory Empowerment polluted by trailing <PAD>: diff={pad_diff}"

    # Audit Bug #3: Real isolated-subprocess Process/Tool Empowerment (no fake keyword hacks!)
    ok_res = evaluate_process_steps("2 + 3 = 5\npy: x = 4 * 5\nprint(x)", "20", epoch="math")
    assert ok_res["process_reward"] >= 0.25 and not ok_res["has_conflict"]
    assert VariationalEmpowermentOrgan.tool_empowerment_score("2 + 3 = 5\npy: x = 4 * 5\nprint(x)", "20", "close", False, epoch="math") >= 0.40

    crash_res = evaluate_process_steps("py: 1 / 0", "0", epoch="math")
    assert crash_res["has_conflict"] is True and crash_res["process_reward"] == 0.0

    bad_arith = evaluate_process_steps("2 + 2 = 99", "99", epoch="math")
    assert bad_arith["has_conflict"] is True and bad_arith["process_reward"] == 0.0

    fake_def = evaluate_process_steps("def broken((:", "def broken((:", epoch="cs")
    assert fake_def["has_conflict"] is True and fake_def["process_reward"] == 0.0
    assert VariationalEmpowermentOrgan.tool_empowerment_score("def broken((:", "def broken((:", "fail", False, epoch="cs") == 0.0


# ---------------------------------------------------------------------------
# 7. Biological Preplay + Thought Apoptosis + ACC Conflict Backtracking
# ---------------------------------------------------------------------------


def test_biological_preplay_apoptosis_and_acc_backtracking() -> None:
    set_seed(37)
    codec = RawByteCodec()
    org = _tiny_v3_organism(num_cells=1)
    org.eval()
    img = torch.randn(3, 16, 16)

    # Case A: Forced conflict -> MUST trigger ACC Backtracking with boosted depth!
    res_bt = deliberate_with_preplay(
        organism=org,
        image=img,
        prompt="<MATH>7 + 8|",
        tokenizer=codec,
        epoch="math",
        num_branches=3,
        max_new_tokens=16,
        loops=2,
        verify_fn=lambda ans, th: (False, "wrong"),
        allow_backtrack=True,
    )
    stats_bt = res_bt["preplay_stats"]
    assert stats_bt["branches_tested"] == 3
    assert stats_bt["backtracked"] is True
    assert stats_bt["loops_used"] > 2

    # Case B: Branch already verified -> NO wasted ACC backtracking!
    res_ok = deliberate_with_preplay(
        organism=org,
        image=img,
        prompt="<MATH>7 + 8|",
        tokenizer=codec,
        epoch="math",
        num_branches=3,
        max_new_tokens=16,
        loops=2,
        verify_fn=lambda ans, th: (True, "exact"),
        allow_backtrack=True,
    )
    assert res_ok["preplay_stats"]["backtracked"] is False


# ---------------------------------------------------------------------------
# 8. Endosymbiotic Assimilation: Shrink + Fisher EWC + Rollback + Strict Reload
# ---------------------------------------------------------------------------


def test_endosymbiotic_assimilation_shrink_fisher_reload_and_rollback(tmp_path: Path) -> None:
    set_seed(41)
    codec = RawByteCodec()
    runtime = resolve_device("cpu", use_amp=False)
    universe = ScientificUniverse(image_size=16, data_mode="synthetic")

    # Case A: Impossibly strict max_lang_degrade triggers atomic rollback (Colony untouched!)
    org_rb = _tiny_v3_organism(num_cells=3, train_latent_steps=2)
    w_before = org_rb.cells[0].blocks[0].qkv.weight.detach().clone()
    rep_rb = run_endosymbiotic_assimilation(
        organism=org_rb,
        tokenizer=codec,
        universe=universe,
        runtime=runtime,
        run_dir=tmp_path / "assim_rb",
        epochs=("language", "math", "cs"),
        steps=4,
        batch_size=2,
        loops=2,
        plasmid_rank=8,
        max_lang_degrade=-10.0,
        force_commit=False,
        seed=41,
    )
    assert rep_rb.committed is False
    assert org_rb.num_cells == 3
    assert len(org_rb.plasmids) == 0
    assert torch.allclose(org_rb.cells[0].blocks[0].qkv.weight, w_before)

    # Case B: Full Endosymbiotic Assimilation -> 3 cells shrink to 1 Mother + 2 Mitochondrial Plasmids!
    out_dir = tmp_path / "assim_ok"
    org_ok = _tiny_v3_organism(num_cells=3, train_latent_steps=2)
    rep_ok = run_endosymbiotic_assimilation(
        organism=org_ok,
        tokenizer=codec,
        universe=universe,
        runtime=runtime,
        run_dir=out_dir,
        epochs=("language", "math", "cs"),
        steps=8,
        batch_size=2,
        loops=2,
        plasmid_rank=8,
        ewc_lambda=0.08,
        force_commit=True,
        seed=41,
    )
    assert rep_ok.committed is True
    assert rep_ok.cells_before == 3 and rep_ok.cells_after == 1
    assert rep_ok.plasmids_absorbed == 2
    assert rep_ok.params_after < rep_ok.params_before
    assert rep_ok.param_reduction_pct > 25.0
    assert (out_dir / "organism.pt").exists()
    assert (out_dir / "assimilation_report.json").exists()

    # Strict reload (`weights_only=True`, `strict=True`, `allow_migrate=False`) must match bit-for-bit!
    reloaded, _, _ = load_organism_checkpoint(out_dir, device=torch.device("cpu"), allow_migrate=False)
    assert reloaded.num_cells == 1
    assert len(reloaded.plasmids) == 2
    assert reloaded.train_latent_steps == 2

    img = torch.randn(1, 3, 16, 16)
    inp = torch.tensor([codec.encode("<MATH>3+4|", max_len=48, add_bos=True, add_eos=False)], dtype=torch.long)
    org_ok.eval()
    reloaded.eval()
    with torch.no_grad():
        l1 = org_ok(img, inp, loops=2).logits
        l2 = reloaded(img, inp, loops=2).logits
    assert (l1 - l2).abs().max().item() < 1e-5


# ---------------------------------------------------------------------------
# 9. GOD-Mode Interactive Terminal Commands
# ---------------------------------------------------------------------------


def test_god_mode_chat_commands(tmp_path: Path) -> None:
    set_seed(53)
    codec = RawByteCodec()
    org = _tiny_v3_organism(num_cells=2)
    mind = InteractiveTerminalMind(
        organism=org,
        tokenizer=codec,
        runtime=resolve_device("cpu", use_amp=False),
        run_dir=tmp_path / "god_chat",
        loops=2,
    )
    assert mind.handle_command("/talk 1") is True
    assert mind.forced_talk_cell == 1
    assert mind.handle_command("/talk all") is True
    assert mind.forced_talk_cell is None

    assert mind.handle_command("/deep on") is True
    assert mind.deep_thinking is True
    assert mind.handle_command("/deep off") is True
    assert mind.deep_thinking is False

    atp_before = float(org.cells[0].atp_energy.item())
    god_before = float(org.fsq_bus.god_contact_level.item())
    assert mind.handle_command("/reward 0.3") is True
    assert float(org.cells[0].atp_energy.item()) > atp_before
    assert float(org.fsq_bus.god_contact_level.item()) > god_before

    atp_mid = float(org.cells[0].atp_energy.item())
    assert mind.handle_command("/penalize 0.2") is True
    assert float(org.cells[0].atp_energy.item()) < atp_mid

    assert mind.handle_command("/status") is True
    assert mind.handle_command("/listen colony") is True


# ---------------------------------------------------------------------------
# 10. Language-Mother + Super-Math-Daughter ONLY Dataset Suite & Zero Bleed
# ---------------------------------------------------------------------------


def test_lang_math_only_dataset_presets_parsers_and_stratified_sampling(tmp_path: Path) -> None:
    from soma.env import (
        LANG_MATH_CORPUS_SOURCES,
        LANG_MATH_DATASETS,
        LANGUAGE_DATASETS,
        MATH_DATASETS,
        RealDatasetHub,
        prepare_pretraining_corpus,
    )
    from soma.env.datasets import _extract_boxed_answer, _extract_python_pot_from_solution
    from soma.env.sandbox import eval_pot_python
    from soma.eval import LANG_MATH_BENCHMARK_TASKS

    # 1. Presets MUST strictly exclude Code / Physics / Biology / Lean!
    excluded_ds = {"code_alpaca", "magicoder", "aifeynman", "minif2f", "arc_agi", "mbpp", "dna_promoters"}
    assert set(LANG_MATH_DATASETS) == set(LANGUAGE_DATASETS) | set(MATH_DATASETS)
    assert excluded_ds.isdisjoint(set(LANG_MATH_DATASETS))
    assert "python_code" not in LANG_MATH_CORPUS_SOURCES
    assert {"humaneval", "mbpp", "minif2f", "mmlu_cs"}.isdisjoint(set(LANG_MATH_BENCHMARK_TASKS))

    # 2. Nested \boxed{} and safe TIR Python PoT extractors
    assert _extract_boxed_answer(r"Therefore the fraction is \boxed{\frac{3}{4}}.") == r"\frac{3}{4}"
    assert _extract_boxed_answer(r"Total = \boxed{12,345}") == "12345"
    assert _extract_boxed_answer(r"Value is \boxed{$42$}") == "42"

    safe_tir = "Step 1:\n```python\nx = 6 * 7\nprint(x + 3)\n```\nSo \\boxed{45}."
    pot_ok = _extract_python_pot_from_solution(safe_tir)
    assert pot_ok == "x = 6 * 7; ans = x + 3"
    assert eval_pot_python(f"py: {pot_ok}") == "45"

    unsafe_tir = "```python\nimport os\nos.system('echo pwned')\nprint(1)\n```"
    assert _extract_python_pot_from_solution(unsafe_tir) == ""

    # 3. Build synthetic data_dir containing all 6 Math JSONLs + 1 Chat JSONL + 1 AI-Feynman CSV
    data_dir = tmp_path / "data_lm"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "everyday_chat.jsonl").write_text(
        json.dumps({"user": "How are you?", "assistant": "I am doing great!", "category": "everyday"}) + "\n",
        encoding="utf-8",
    )
    math_files = {
        "gsm8k_train.jsonl": {"question": "What is 12 + 15?", "steps": "12+15=27", "pot": "ans = 12 + 15", "answer": "27", "category": "gsm8k", "difficulty": 1},
        "metamath_sft.jsonl": {"question": "Solve 3x = 18", "steps": "Divide by 3 to get 6", "pot": "", "answer": "6", "category": "metamath_math", "difficulty": 2},
        "orca_math_sft.jsonl": {"question": "Buy 4 apples at 3 dollars", "steps": "4*3=12", "pot": "", "answer": "12", "category": "orca_math", "difficulty": 1},
        "hendrycks_math_train.jsonl": {"question": "Find 2^5 - 2", "steps": "32 - 2 = 30", "pot": "", "answer": "30", "category": "hendrycks_algebra", "difficulty": 3},
        "numina_math_sft.jsonl": {"question": "Compute sum 1..10", "steps": "10*11/2=55", "pot": "ans = 10 * 11 // 2", "answer": "55", "category": "numina_tir", "difficulty": 2},
        "svamp_asdiv_sft.jsonl": {"question": "9 birds minus 4 birds", "steps": "9-4=5", "pot": "ans = 9 - 4", "answer": "5", "category": "svamp", "difficulty": 1},
    }
    for fname, rec in math_files.items():
        (data_dir / fname).write_text(json.dumps(rec) + "\n", encoding="utf-8")
    # Also drop a Feynman file to verify epoch="math" NEVER bleeds physics curves!
    (data_dir / "FeynmanEquations.csv").write_text(
        "Filename,Formula,v1_name,v1_low,v1_high\nI.6.2a,x*2,x,1,5\n",
        encoding="utf-8",
    )

    hub = RealDatasetHub(data_dir, image_size=16)
    s = hub.summary()
    assert s["math_sft_total"] == 6
    assert s["gsm8k_train"] == 1
    assert s["hendrycks_math_train"] == 1
    assert s["numina_math_sft"] == 1
    assert s["svamp_asdiv_sft"] == 1

    # Verify all 12 procedural PoT math templates execute with 100% exact ground truth in real sandbox!
    rng = random.Random(101)
    all_tpls = (
        "rows", "shop", "speed", "split", "discount", "linear_eq",
        "system_2x2", "ratio_prop", "geometry_area", "arithmetic_seq",
        "fractions_work", "combinatorics_mod",
    )
    for tpl in all_tpls:
        samp = hub._sample_procedural_pot_math(rng, forced_template=tpl)
        got = eval_pot_python(samp.thinking_trace)
        assert got == samp.target_expr, f"Procedural PoT '{tpl}' mismatch: got={got} vs expected={samp.target_expr}"

    # Verify 120 samples from epoch="math" hit multiple real math pools & ZERO AI-Feynman bleed!
    seen_sources = set()
    for _ in range(120):
        ms = hub.sample_real_physics_or_math("math", rng)
        assert ms is not None
        assert ms.source_dataset != "AI-Feynman", "AI-Feynman physics MUST NOT bleed into pure Math epoch!"
        seen_sources.add(ms.source_dataset)
    assert len(seen_sources) >= 5

    # 4. Verify pretrain_corpus packs `local_chat,local_math` cleanly into Raw UTF-8 uint16 memmaps
    corpus_dir = tmp_path / "corpus_lm"
    info = prepare_pretraining_corpus(
        corpus_dir=corpus_dir,
        data_dir=data_dir,
        sources=("local_chat", "local_math"),
        max_mb_per_source=1.0,
    )
    assert (corpus_dir / "train.bin").exists() and (corpus_dir / "byte_codec.json").exists()
    assert int(info["train_tokens"]) > 0

