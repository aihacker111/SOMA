"""Comprehensive Mathematical & End-to-End Verification Suite for SOMA v4."""

from __future__ import annotations

import copy
import random
from collections import deque
from pathlib import Path

import torch
import yaml

from soma.benchmark import StandardTransformerBaseline, run_scientific_proof_suite
from soma.chat import _StreamPrinter, stream_reply
from soma.data import generate_verifiable_task, prepare_all_datasets, verify_reasoning_answer
from soma.device import resolve_device, set_seed
from soma.dynamics import CorticalEvolutionEngine, CorticalReplayPool
from soma.model import SOMAConfig, SOMAOrganism, build_cortical_graph, load_checkpoint, save_checkpoint
from soma.muon import build_hybrid_muon_optimizer, sync_hybrid_muon_optimizer
from soma.tokenizer import SingleDigitBPETokenizer
from soma.train import _restore_stochasticity, _set_deterministic_alignment, run_align_rl, run_evolution, run_pretrain


def _tiny_cfg(init_cells: int = 1, max_cells: int = 4, vocab_size: int = 256) -> SOMAConfig:
    return SOMAConfig(
        vocab_size=vocab_size,
        emb_dim=32,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        prelude_mlp=96,
        coda_mlp=96,
        core_layers=2,
        core_mlp=128,
        niche_mlp=64,
        lens_rank=8,
        morph_dim=16,
        max_cells=max_cells,
        init_cells=init_cells,
        max_degree=4,
        max_seq_len=128,
        default_loops=6,
        min_train_loops=4,
        max_train_loops=6,
        bptt_loops=3,
    )


def test_micro_5m_parameter_cap_and_exact_projection() -> None:
    """Verify `configs/micro_5m.yaml` strictly obeys <= 5,000,000 params at K=8 and exact projection."""
    cfg_d = yaml.safe_load(Path("configs/micro_5m.yaml").read_text(encoding="utf-8"))
    cfg = SOMAConfig.from_dict(cfg_d["model"])
    model = SOMAOrganism(cfg)
    pb1 = model.parameter_breakdown()
    proj8 = pb1["projected_max_cells_params"]
    assert proj8 <= 5_000_000, f"Micro config exceeded 5M hard cap: {proj8:,}"

    for _ in range(cfg.max_cells - 1):
        model.bud_cell(parent_idx=0, mutation_std=0.0)
    pb8 = model.parameter_breakdown()
    assert pb8["num_cells"] == 8
    assert pb8["total_params"] == proj8, f"Projection mismatch: {pb8['total_params']} vs {proj8}"
    assert pb8["total_params"] <= 5_000_000

    # Iso-param Standard Transformer baseline sanity check
    base = StandardTransformerBaseline(
        vocab_size=cfg.vocab_size, emb_dim=cfg.emb_dim, d_model=cfg.d_model, n_layers=7,
        n_heads=cfg.n_heads, n_kv_heads=cfg.n_kv_heads, mlp_hidden=cfg.core_mlp,
    )
    assert 4_000_000 <= base.count_parameters() <= 5_500_000


def test_single_digit_bpe_and_non_truncated_chatml(tmp_path: Path) -> None:
    """Verify digits 0..9 NEVER merge and ChatML never truncates mid-sentence."""
    corpus = [
        "Calculate 2026 + 1984 = 4010 and 1234567890 carefully.",
        "Hello! How are you doing today? I am doing great, thank you!",
    ] * 25
    tok = SingleDigitBPETokenizer(vocab_size=512)
    tok.train_from_iterator(corpus, vocab_size=512, min_frequency=1)

    # Every individual digit must decode to a 1-digit token!
    num_ids = tok.encode_raw("2026")
    assert len(num_ids) == 4, f"Digits merged! '2026' encoded to {len(num_ids)} tokens: {num_ids}"
    assert tok.decode(num_ids, skip_special=True).strip() == "2026"

    # Save & load round-trip
    tok_p = tmp_path / "tokenizer.json"
    tok.save(tok_p)
    tok2 = SingleDigitBPETokenizer.load(tok_p)
    assert tok2.encode_raw("2026") == num_ids

    # ChatML multi-turn assistant-only loss mask & strict non-truncation filter
    msgs = [
        {"role": "user", "content": "Hi there!"},
        {"role": "assistant", "content": "Hello! How can I help you?"},
        {"role": "user", "content": "What is 12 + 34?"},
        {"role": "assistant", "content": "The answer is 46."},
    ]
    enc = tok2.encode_conversation(msgs, max_len=128)
    assert enc is not None
    inp, tgt = enc
    assert len(inp) == len(tgt)
    assert any(t == -100 for t in tgt) and any(t != -100 for t in tgt)
    # Must return None rather than truncating when max_len is too small!
    assert tok2.encode_conversation(msgs, max_len=10) is None


def test_small_world_cortical_graph_symmetry_and_diameter() -> None:
    """Verify K=2..8 cortical graph is undirected symmetric, self-loop-free, and diameter <= 2 at K=8."""
    for k in range(2, 9):
        nb_idx, nb_mask = build_cortical_graph(k, max_degree=4)
        adj = {i: set() for i in range(k)}
        for i in range(k):
            for s in range(nb_idx.shape[1]):
                if bool(nb_mask[i, s].item()):
                    j = int(nb_idx[i, s].item())
                    assert j != i, f"Self-loop in cortical graph at K={k}, node={i}"
                    adj[i].add(j)
        # Undirected symmetry
        for i in range(k):
            for j in adj[i]:
                assert i in adj[j], f"Asymmetric edge {i}->{j} at K={k}"
        # BFS diameter <= 2
        for src in range(k):
            dist = {src: 0}
            q = deque([src])
            while q:
                u = q.popleft()
                for v in adj[u]:
                    if v not in dist:
                        dist[v] = dist[u] + 1
                        q.append(v)
            assert len(dist) == k, f"Disconnected cortical graph at K={k}"
            assert max(dist.values()) <= 2, f"Diameter > 2 at K={k}: {max(dist.values())}"


def test_exact_strict_causality_zero_future_leak() -> None:
    """Verify ZERO future-token leakage across Local NCA Conv, Attention Lenses, Cortical Diffusion & Early Exit!"""
    set_seed(11)
    cfg = _tiny_cfg(init_cells=4, max_cells=4)
    cfg.early_exit_tol = 0.05
    model = SOMAOrganism(cfg).eval()
    # Activate non-zero cortical coupling, lenses, niches, and local conv weights!
    with torch.no_grad():
        model.perc_proj.weight.normal_(0.0, 0.05)
        model.d_q_up.normal_(0.0, 0.05)
        model.d_v_up.normal_(0.0, 0.05)
        model.d_niche_w2.normal_(0.0, 0.05)
        model.d_persona.normal_(0.0, 0.05)
        for layer in model.core_layers:
            layer.nca_conv.weight.normal_(0.0, 0.1)
            layer.grad_gate.fill_(0.5)

    x1 = torch.randint(12, 200, (2, 20), dtype=torch.long)
    x2 = x1.clone()
    x2[:, 10:] = torch.randint(12, 200, (2, 10), dtype=torch.long)

    with torch.no_grad():
        o1 = model(x1, loops=6, init_noise_std=0.0, enable_knockout=False)
        o2 = model(x2, loops=6, init_noise_std=0.0, enable_knockout=False)

    diff = float((o1.logits[:, :10, :] - o2.logits[:, :10, :]).abs().max().item())
    assert diff < 1e-5, f"Future token leakage detected! max prefix diff = {diff}"


def test_exact_zero_disruption_and_probability_splitting_mitosis() -> None:
    """Verify K=1->2 exact Zero-Disruption Birth & K=3->4 exact Probability-Splitting Continuity."""
    set_seed(22)
    cfg = _tiny_cfg(init_cells=1, max_cells=6)
    model = SOMAOrganism(cfg).eval()
    x = torch.randint(12, 200, (2, 16), dtype=torch.long)

    # 1. Exact Zero-Disruption at K=1 -> K=2
    with torch.no_grad():
        y1 = model(x, loops=6).logits
    model.bud_cell(parent_idx=0, mutation_std=0.0)
    assert model.num_cells == 2
    with torch.no_grad():
        y2 = model(x, loops=6).logits
    diff12 = float((y1 - y2).abs().max().item())
    assert diff12 < 1e-5, f"K=1->2 mitosis broke continuity: diff={diff12}"

    # 2. Exact Probability-Splitting at K=3 -> K=4 (when perc_proj == 0 & mutation_std == 0)
    model.bud_cell(parent_idx=0, mutation_std=0.0)
    with torch.no_grad():
        model.d_q_up.normal_(0.0, 0.05)
        model.d_niche_w2.normal_(0.0, 0.05)
        model.alive_bias.copy_(torch.tensor([0.3, -0.2, 0.5]))
        out3 = model(x, loops=6)
    model.bud_cell(parent_idx=1, mutation_std=0.0)
    assert model.num_cells == 4
    with torch.no_grad():
        out4 = model(x, loops=6)
    diff34 = float((out3.logits - out4.logits).abs().max().item())
    assert diff34 < 1e-4, f"Probability-splitting mitosis K=3->4 shifted output: diff={diff34}"

    # Verify Zero-Amnesia optimizer momentum preservation across mitosis remap
    opt = build_hybrid_muon_optimizer(model.named_parameters(), base_lr=1e-3)
    model.train()
    out_t = model(x, target_ids=x, loops=4)
    out_t.lm_loss.backward()
    opt.step()
    model.bud_cell(parent_idx=0, mutation_std=0.02)
    assert len(model._last_bud_remap) > 0
    sync_hybrid_muon_optimizer(opt, model.named_parameters(), base_lr=1e-3, param_remap=model._last_bud_remap)
    assert model.d_niche_w2 in opt.state and opt.state[model.d_niche_w2]["exp_avg"].shape == model.d_niche_w2.shape


def test_symmetric_differentiation_loss_and_eqr_breadth_trace() -> None:
    """Verify Log-Barrier penalizes cell collapse > 0, I(X;C) rises with specialization, and breadth stitches traces."""
    set_seed(33)
    model = SOMAOrganism(_tiny_cfg(init_cells=4, max_cells=4)).eval()
    y_dummy = torch.randn(2, 4, 10, 64)

    # Collapsed distribution (C1, C3 dead -> 0%) MUST yield high positive diff_loss!
    aw_dead = torch.tensor([0.50, 1e-5, 0.50, 1e-5]).view(1, 4, 1).expand(2, 4, 10)
    l_dead, _ = model._compute_differentiation_loss(aw_dead, y_dummy)
    # Specialized balanced distribution (each context picks a distinct crisp winner across batch!)
    aw_spec = torch.full((2, 4, 10), 0.01)
    aw_spec[0, 0, :5] = 0.97
    aw_spec[0, 1, 5:] = 0.97
    aw_spec[1, 2, :5] = 0.97
    aw_spec[1, 3, 5:] = 0.97
    aw_spec = aw_spec / aw_spec.sum(dim=1, keepdim=True)
    l_spec, mi_spec = model._compute_differentiation_loss(aw_spec, y_dummy)
    assert float(l_dead.item()) > float(l_spec.item()) + 1.0, f"Log-barrier failed to penalize collapse: {l_dead} vs {l_spec}"
    assert mi_spec > 1.0, f"Expected strong I(X;C) > 1.0 on specialized cells, got {mi_spec}"

    # EqR Breadth Scaling stitches exact full loop_trace!
    x1 = torch.randint(12, 200, (1, 14), dtype=torch.long)
    out_b = model.forward_with_breadth(x1, loops=8, breadth=3, record_trace=True)
    assert len(out_b.loop_trace) == 8
    assert [t.loop_idx for t in out_b.loop_trace] == [1, 2, 3, 4, 5, 6, 7, 8]


def test_grpo_deterministic_step0_kl_zero_and_outer_loop_es() -> None:
    """Verify Step-0 GRPO KL == 0.0 bit-for-bit AND Outer-Loop Antithetic ES guarantees monotonic fitness."""
    set_seed(44)
    rt = resolve_device("cpu", use_amp=False)
    cfg = _tiny_cfg(init_cells=4, max_cells=4)
    cfg.eq_noise_std = 0.15
    cfg.async_fire_prob = 0.75
    cfg.knockout_prob = 0.25
    cfg.early_exit_tol = 0.05
    model = SOMAOrganism(cfg)

    saved = _set_deterministic_alignment(model)
    ref_m = copy.deepcopy(model).eval()
    try:
        full_ids = torch.randint(12, 200, (3, 18), dtype=torch.long)
        plens = torch.tensor([6, 6, 6], dtype=torch.long)
        model.train()
        with torch.no_grad():
            _, _, ref_lp, _ = ref_m.compute_response_log_probs(full_ids, plens, pad_id=0, loops=6)
        _, _, pi_lp, mask = model.compute_response_log_probs(full_ids, plens, pad_id=0, loops=6)
        log_ratio = (ref_lp - pi_lp).clamp(-4.0, 4.0)
        k3_kl = ((torch.exp(log_ratio) - log_ratio - 1.0) * mask).sum() / mask.sum().clamp(min=1.0)
        assert float(k3_kl.item()) < 1e-6, f"Step-0 GRPO KL mismatch: {k3_kl.item()}"
    finally:
        _restore_stochasticity(model, saved)

    # Outer-Loop Antithetic ES monotonic selection + ReplayPool + Apoptosis->Rebirth
    evo = CorticalEvolutionEngine(runtime=rt, seed=44)
    vi = torch.randint(12, 200, (4, 16), dtype=torch.long)
    vt = vi.clone()
    rep = evo.evolve_cortical_genome_step(model, vi, vt, loops=4, pop_size=4, sigma=0.05)
    assert rep.fitness_after >= rep.fitness_before - 1e-6, f"ES degraded fitness: {rep}"

    pool = CorticalReplayPool(capacity=16, max_age=3)
    out = model(vi, target_ids=vt, loops=4, return_streams=True)
    assert out.streams_out is not None
    pool.push(vi, vt, out.streams_out, max_store=4)
    rb = pool.sample(batch_size=3, num_cells=4, device=rt.device, rng=random.Random(44), damage_prob=1.0)
    assert rb is not None and rb["init_streams"][0].shape[0] == 3

    # Starve C2 and verify Apoptosis -> Rebirth resurrects it
    model.cell_alive_ema[2] = 0.01
    model.cell_atp[2] = 0.20
    ap = evo.step_metabolism_and_apoptosis(model, out.alive_weights, lm_loss=1.5, allow_apoptosis=True)
    assert ap is not None and ap.event == "apoptosis_rebirth"
    assert float(model.cell_atp[2].item()) >= 0.99


def test_full_end_to_end_3loop_baldwin_pipeline_and_weights_only_ckpt(tmp_path: Path) -> None:
    """Full smoke test: Synthetic Data -> Stage 1 Pretrain -> Stage 2 Evolve (1->3 cells) -> Stage 3 RL -> Benchmark -> Checkpoint!"""
    set_seed(55)
    rt = resolve_device("cpu", use_amp=False)
    data_dir = tmp_path / "data"
    prepare_all_datasets(data_dir, vocab_size=320, synthetic_only=True, max_seq_len=96, seed=55)
    tok = SingleDigitBPETokenizer.load(data_dir / "tokenizer.json")

    # Verifiable reasoning generator & verifier sanity check
    rng = random.Random(55)
    for cat in ("var_track", "arithmetic", "logic", "grounded_ctx"):
        vt = generate_verifiable_task(rng, category=cat, min_depth=2, max_depth=3)
        ok, sc = verify_reasoning_answer(f"Reasoning: {vt.reference_trace}. Final answer is {vt.answer}.", vt)
        assert ok and sc == 1.0, f"Verifier failed on gold answer for {cat}: {vt}"

    # Stage 1: Embryo Pretraining (K=1)
    cfg = _tiny_cfg(init_cells=1, max_cells=4, vocab_size=tok.vocab_size)
    # Verify exact gradient parity between grad_checkpoint=True vs False (bit-exact math, ~4x lower VRAM!)
    cfg_ck = _tiny_cfg(init_cells=3, max_cells=4, vocab_size=tok.vocab_size)
    cfg_ck.eq_noise_std = 0.0
    cfg_ck.async_fire_prob = 1.0
    cfg_ck.knockout_prob = 0.0
    m_nock = SOMAOrganism(copy.deepcopy(cfg_ck))
    m_nock.cfg.grad_checkpoint = False
    m_ck = copy.deepcopy(m_nock)
    m_ck.cfg.grad_checkpoint = True
    x_gc = torch.randint(12, tok.vocab_size, (2, 16), dtype=torch.long)
    o_a = m_nock(x_gc, target_ids=x_gc, loops=6)
    (o_a.lm_loss + 0.05 * o_a.eq_loss + 0.12 * o_a.diff_loss).backward()
    o_b = m_ck(x_gc, target_ids=x_gc, loops=6)
    (o_b.lm_loss + 0.05 * o_b.eq_loss + 0.12 * o_b.diff_loss).backward()
    for (n1, p1), (_, p2) in zip(m_nock.named_parameters(), m_ck.named_parameters()):
        if p1.grad is not None and p2.grad is not None:
            gdiff = float((p1.grad - p2.grad).abs().max().item())
            assert gdiff < 1e-4, f"grad_checkpoint mismatch on {n1}: {gdiff}"
    # Verify BF16 autocast + grad_checkpoint works cleanly with BOTH cache_enabled=True and False!
    for cache_en in (True, False):
        m_ck.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, cache_enabled=cache_en):
            o_amp = m_ck(x_gc, target_ids=x_gc, loops=6)
            l_amp = o_amp.lm_loss + 0.05 * o_amp.eq_loss + 0.12 * o_amp.diff_loss
        l_amp.backward()

    model = SOMAOrganism(cfg)
    r1 = tmp_path / "stage1"
    run_pretrain(model, tok, data_dir, r1, rt, steps=3, batch_size=2, grad_accum=1, seq_len=32, eval_every=3, save_every=3, seed=55)
    assert (r1 / "organism.pt").exists()

    # Load strictly with `weights_only=True` and run Stage 2: Cortical Morphogenesis (1 -> 3 cells + ES!)
    m_loaded, _ = load_checkpoint(r1, device=rt.device)
    assert m_loaded.num_cells == 1
    r2 = tmp_path / "stage2"
    res2 = run_evolution(
        m_loaded, tok, data_dir, r2, rt,
        steps=6, batch_size=2, grad_accum=1, target_cells=3, tournament_candidates=2, es_every=5, es_pop=2, replay_every=3, seed=55,
    )
    assert res2["num_cells"] == 3 and (r2 / "organism.pt").exists()

    # Load strictly with `weights_only=True` and run Stage 3: Verifiable GRPO + DPO!
    m_evo, _ = load_checkpoint(r2, device=rt.device)
    assert m_evo.num_cells == 3
    r3 = tmp_path / "stage3"
    run_align_rl(m_evo, tok, data_dir, r3, rt, grpo_steps=2, grpo_group=2, dpo_steps=2, dpo_batch_size=2, loops=4, seed=55)
    assert (r3 / "organism.pt").exists()

    # Verify exact weights_only=True round-trip & Scientific Proof Suite!
    m_final, _ = load_checkpoint(r3, device=rt.device)
    assert m_final.num_cells == 3
    x_chk = torch.randint(12, tok.vocab_size, (1, 12), dtype=torch.long)
    with torch.no_grad():
        diff_ckpt = float((m_evo.eval()(x_chk, loops=4).logits - m_final.eval()(x_chk, loops=4).logits).abs().max().item())
    assert diff_ckpt < 1e-6

    rep = run_scientific_proof_suite(m_final, tok, rt, out_path=r3 / "proof.json", num_tasks=4, loop_schedule=(4, 6))
    assert (r3 / "proof.json").exists()
    assert len(rep["emergent_specialization"]) == 5


def _scripted_model(tok: SingleDigitBPETokenizer, script: list, prompt_len: int) -> SOMAOrganism:
    """Real `generate()` loop, but logits put all mass on `script[position]` (the runner-up is an ordinary letter)."""
    model = SOMAOrganism(_tiny_cfg(vocab_size=tok.vocab_size)).eval()
    real_forward = model.forward
    filler = tok.encode_raw("z")[0]

    def forward(inp, **kw):
        out = real_forward(inp, **kw)
        out.logits = torch.full_like(out.logits, -20.0)
        out.logits[..., filler] = 0.0
        pos = inp.shape[1] - prompt_len
        if pos < len(script):
            out.logits[..., script[pos]] = 20.0
        return out

    model.forward = forward
    return model


def _small_tok() -> SingleDigitBPETokenizer:
    tok = SingleDigitBPETokenizer(vocab_size=400)
    tok.train_from_iterator(["Hello! How can I help? 1 + 1 = 2 The answer is 2."] * 20, vocab_size=400, min_frequency=1)
    return tok


def test_generate_stops_at_end_and_can_think() -> None:
    """Regression: <END>/<THINK> used to be banned, so replies never stopped and never showed reasoning."""
    tok = _small_tok()
    prompt = tok.format_chat_prompt([{"role": "user", "content": "Hello!"}])
    script = [tok.THINK_ID] + tok.encode_raw("1 + 1 = 2") + [tok.END_THINK_ID] + tok.encode_raw("The answer is 2.") + [tok.END_ID]
    seen = []
    out = _scripted_model(tok, script, len(prompt)).generate(prompt, max_new_tokens=60, temperature=0.0, on_token=lambda t, _m: seen.append(t))
    assert out["gen_ids"] == script[:-1] and out["stop_id"] == tok.END_ID
    assert seen == out["gen_ids"], "every token must be streamed exactly once, in order"
    cut = _scripted_model(tok, script, len(prompt)).generate(prompt, max_new_tokens=3, temperature=0.0)
    assert cut["stop_id"] is None and len(cut["gen_ids"]) == 3


def test_chat_streams_thinking_then_answer(capsys) -> None:
    """Chat shows the <THINK> trace first, then the answer, never leaks tags, and handles every think mode."""
    tok = _small_tok()
    prompt = tok.format_chat_prompt([{"role": "user", "content": "Hello!"}])
    trace, answer = tok.encode_raw("1 + 1 = 2"), tok.encode_raw("The answer is 2. é")
    closed = trace + [tok.END_THINK_ID] + answer + [tok.END_ID]
    cases = {
        "auto": ([tok.THINK_ID] + closed, "1 + 1 = 2", "The answer is 2. é"),
        "on": ([tok.THINK_ID] + closed, "1 + 1 = 2", "The answer is 2. é"),
        "off": (answer + [tok.END_ID], "", "The answer is 2. é"),
    }
    for mode, (script, want_think, want_answer) in cases.items():
        model = _scripted_model(tok, script, len(prompt))
        pr = _StreamPrinter(model, tok, breadth=1, context="", type_delay=0.0)
        think, ans = stream_reply(model, tok, prompt, pr, think_mode=mode, max_new_tokens=60, temperature=0.0)
        shown = capsys.readouterr().out
        assert (think, ans) == (want_think, want_answer), mode
        assert "THINK>" not in shown and "<END>" not in shown and "\ufffd" not in shown
        assert ("Thinking" in shown) == bool(want_think)
        if want_think:
            assert shown.index(want_think) < shown.index("SOMA Says") < shown.index(want_answer)

    # A trace that never closes is cut at its budget and an answer still follows
    model = _scripted_model(tok, [tok.THINK_ID] + trace * 40, len(prompt))
    pr = _StreamPrinter(model, tok, breadth=1, context="", type_delay=0.0)
    think, ans = stream_reply(model, tok, prompt, pr, think_mode="on", max_new_tokens=40, temperature=0.0)
    assert think and ans
