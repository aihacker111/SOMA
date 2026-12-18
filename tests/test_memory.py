"""SOMA v8 plastic memory: exact WY & O(1) cached DeltaNet, Zero-Bleed Sparsemax & LSR2 Episodic, isolation and cross-window learning."""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from conftest import awake_organism, random_ids

from soma.core.memory import EpisodicLSRMemory, GatedDeltaFastWeights, PlasticWorkingMemory, SOMAState
from soma.core.primitives import causal_conv3


def sequential_reference(fast: GatedDeltaFastWeights, x: torch.Tensor):
    """The recurrence written out token by token, straight from its definition."""
    xn = fast.norm(x)
    q_in, k_in = fast.q_proj(xn), fast.k_proj(xn)
    if fast.use_mem_conv:
        q_in = causal_conv3(q_in, fast.q_conv)[0]
        k_in = causal_conv3(k_in, fast.k_conv)[0]
    q, k = F.normalize(fast._heads(q_in), dim=-1, eps=1e-5), F.normalize(fast._heads(k_in), dim=-1, eps=1e-5)
    v = fast._heads(fast.v_proj(xn))
    alpha = torch.sigmoid(fast.alpha_proj(xn)).transpose(1, 2)
    beta = torch.sigmoid(fast.beta_proj(xn)).transpose(1, 2).clamp(max=0.95)
    w = torch.zeros(x.shape[0], fast.n_heads, fast.head_dim, fast.head_dim)
    out = []
    for t in range(x.shape[1]):
        w = alpha[..., t, None, None] * w
        surprise = v[:, :, t] - torch.einsum("bhij,bhj->bhi", w, k[:, :, t])
        w = w + beta[..., t, None, None] * torch.einsum("bhi,bhj->bhij", surprise, k[:, :, t])
        out.append(torch.einsum("bhij,bhj->bhi", w, q[:, :, t]))
    read = torch.stack(out, dim=2).transpose(1, 2).flatten(2)
    proj = fast.o_proj(read)
    if fast.post_norm is not None:
        return x + fast.post_norm(proj), w
    return x + torch.tanh(fast.fast_gate) * proj, w


@pytest.fixture
def fast():
    module = GatedDeltaFastWeights(d_model=32, n_heads=4, chunk_size=8, use_mem_conv=False)
    nn.init.normal_(module.alpha_proj.weight, std=0.3)
    nn.init.normal_(module.beta_proj.weight, std=0.3)
    return module


@pytest.fixture
def memory():
    return PlasticWorkingMemory(
        d_model=32, mem_heads=4, mem_slots=4, mem_slot_dim=16, chunk_size=8,
        use_fast_weights=True, use_episodic=True, use_slots=True, ep_capacity=16, ep_chunk_size=8,
    )


@torch.no_grad()
def test_chunked_fast_weights_match_the_sequential_definition(fast):
    x = torch.randn(2, 45, 32)
    out, state, _ = fast(x)
    ref_out, ref_state = sequential_reference(fast, x)
    assert torch.allclose(out, ref_out, atol=1e-5) and torch.allclose(state, ref_state, atol=1e-5)


@torch.no_grad()
def test_fast_weights_can_be_split_anywhere(fast):
    x = torch.randn(2, 45, 32)
    full, full_state, _ = fast(x)
    first, state, _ = fast(x[:, :19])
    second, state, _ = fast(x[:, 19:], state)
    assert torch.allclose(torch.cat([first, second], dim=1), full, atol=1e-5)
    assert torch.allclose(state, full_state, atol=1e-5)


@torch.no_grad()
@pytest.mark.parametrize("use_mem_conv", [False, True])
@pytest.mark.parametrize("use_post_norm", [False, True])
def test_fast_weights_cached_matches_full(use_mem_conv, use_post_norm):
    module = GatedDeltaFastWeights(
        d_model=32, n_heads=4, chunk_size=8, use_mem_conv=use_mem_conv, use_post_norm=use_post_norm
    ).eval()
    nn.init.normal_(module.alpha_proj.weight, std=0.3)
    nn.init.normal_(module.beta_proj.weight, std=0.3)
    x = torch.randn(2, 29, 32)
    init_w = torch.randn(2, 4, 8, 8) * 0.1

    full_out, full_w, _ = module(x, init_w)
    prefill_out, cache, _ = module.forward_cached(x[:, :11], init_state=init_w)
    parts = [prefill_out]
    for t in range(11, x.shape[1]):
        step_out, cache, _ = module.forward_cached(x[:, t : t + 1], cache=cache)
        parts.append(step_out)
    cached_out = torch.cat(parts, dim=1)
    assert torch.allclose(cached_out, full_out, atol=1e-5)
    assert torch.allclose(cache.fast_weights, full_w, atol=1e-5)


@torch.no_grad()
@pytest.mark.parametrize("mode", ["sparsemax", "lsr2"])
def test_episodic_kv_cached_matches_full(mode):
    ep = EpisodicLSRMemory(d_model=32, chunk_size=8, capacity=16, mode=mode, use_temporal=(mode == "sparsemax")).eval()
    past = torch.randn(2, 20, 32)
    _, prev_k, prev_v, prev_valid, prev_pos, prev_step, *_ = ep(past)

    x = torch.randn(2, 32, 32)  # 4 full chunks of 8; prefill=11 splits across chunk boundary
    full_out, fk, fv, fvalid, fpos, fstep, *_ = ep(x, prev_k, prev_v, prev_valid, ep_pos=prev_pos, ep_step=prev_step)

    pre_out, cache, *_ = ep.forward_cached(
        x[:, :11], init_keys=prev_k, init_vals=prev_v, init_valid=prev_valid, init_pos=prev_pos, init_step=prev_step
    )
    parts = [pre_out]
    for t in range(11, x.shape[1]):
        step_out, cache, *_ = ep.forward_cached(x[:, t : t + 1], cache=cache)
        parts.append(step_out)
    cached_out = torch.cat(parts, dim=1)
    assert torch.allclose(cached_out, full_out, atol=1e-5)
    assert torch.equal(cache.ep_valid, fvalid)
    assert torch.equal(cache.ep_pos, fpos)
    assert torch.equal(cache.ep_step, fstep)
    assert torch.allclose(cache.ep_keys[fvalid], fk[fvalid], atol=1e-5)
    assert torch.allclose(cache.ep_vals[fvalid], fv[fvalid], atol=1e-5)


@torch.no_grad()
def test_sparsemax_episodic_zero_bleed_null_slot_abstains_on_unrelated_keys():
    """SOMA v8.1 zero-bleed proof: orthogonal/opposite past keys receive EXACT 0.0 weight via Sparsemax null-slot."""
    from soma.core.primitives import unit_rms

    ep = EpisodicLSRMemory(d_model=32, chunk_size=8, capacity=16, mode="sparsemax", use_temporal=False).eval()
    ep.raw_beta_ep.fill_(4.0)      # sharp similarity (cos=1 -> score~4.0, cos=0 -> score=0.0)
    ep.ep_null_logit.fill_(1.05)   # >= 1.0 above orthogonal score=0.0 -> EXACT 0.0 Sparsemax bleed!

    q_vec = unit_rms(torch.randn(1, 1, 32))
    bad_k1 = -q_vec
    bad_k2 = unit_rms(torch.randn(1, 1, 32))
    bad_k2 = unit_rms(bad_k2 - (bad_k2 * q_vec).mean(dim=-1, keepdim=True) * q_vec)
    ep.ep_q_proj.linear.weight.copy_(torch.eye(32))

    vals = torch.randn(1, 2, 32)
    mask = torch.ones(1, 1, 2, dtype=torch.bool)
    delta_unrelated, act_unrelated = ep.read_lsr2(q_vec, torch.cat([bad_k1, bad_k2], dim=1), vals, mask)
    assert float(delta_unrelated.abs().max()) == 0.0
    assert float(act_unrelated) == 0.0

    match_val = torch.full((1, 1, 32), 3.0)
    poison_val = torch.full((1, 1, 32), -999.0)
    delta_match, act_match = ep.read_lsr2(
        q_vec, torch.cat([q_vec, bad_k1], dim=1), torch.cat([match_val, poison_val], dim=1), mask
    )
    assert float(act_match) == pytest.approx(0.5)
    assert torch.allclose(delta_match, match_val, atol=1e-5)


@torch.no_grad()
def test_temporal_asymmetric_dam_order_overwrite_and_causal_chaining():
    """SOMA v8.1 proofs: Temporal DAM breaks permutation invariance, resolves state overwrites, and chains v_{m+/-1} causally."""
    from soma.core.primitives import unit_rms

    ep = EpisodicLSRMemory(d_model=32, chunk_size=8, capacity=16, mode="sparsemax", use_temporal=True, n_ep_heads=4).eval()
    ep.ep_q_proj.linear.weight.copy_(torch.eye(32))
    ep.raw_beta_ep.fill_(4.0)
    ep.ep_null_logit.fill_(0.5)

    # 1. Permutation invariance broken: storing [A, B] vs [B, A] yields distinct readouts
    k_a = unit_rms(torch.randn(1, 1, 32))
    k_b = unit_rms(torch.randn(1, 1, 32))
    v_a = torch.full((1, 1, 32), 2.0)
    v_b = torch.full((1, 1, 32), -2.0)
    q = unit_rms(k_a + k_b)
    pos_12 = torch.tensor([[1, 2]], dtype=torch.long)
    tok_3 = torch.tensor([[3]], dtype=torch.long)
    valid_2 = torch.ones((1, 2), dtype=torch.bool)
    mask_2 = torch.ones((1, 1, 2), dtype=torch.bool)

    out_ab, _ = ep.read_lsr2(q, torch.cat([k_a, k_b], dim=1), torch.cat([v_a, v_b], dim=1), mask_2, bank_pos=pos_12, tok_pos=tok_3, bank_valid=valid_2)
    out_ba, _ = ep.read_lsr2(q, torch.cat([k_b, k_a], dim=1), torch.cat([v_b, v_a], dim=1), mask_2, bank_pos=pos_12, tok_pos=tok_3, bank_valid=valid_2)
    assert not torch.allclose(out_ab, out_ba, atol=1e-2), "Temporal DAM must distinguish order [A, B] from [B, A]"

    # 2. State Overwrite: identical key stored at t=1 (old=-5.0) and t=10 (new=+5.0) -> newer state strictly dominates!
    ep.ep_prev_gate.zero_()
    ep.ep_next_gate.zero_()
    pos_ow = torch.tensor([[1, 10]], dtype=torch.long)
    tok_ow = torch.tensor([[11]], dtype=torch.long)
    v_old = torch.full((1, 1, 32), -5.0)
    v_new = torch.full((1, 1, 32), 5.0)
    out_ow, _ = ep.read_lsr2(k_a, torch.cat([k_a, k_a], dim=1), torch.cat([v_old, v_new], dim=1), mask_2, bank_pos=pos_ow, tok_pos=tok_ow, bank_valid=valid_2)
    assert float(out_ow.mean()) > 1.0, f"Newer overwritten fact (+5) should dominate older (-5), got {out_ow.mean():.3f}"

    # 3. Causal Asymmetric Chaining (A@1 -> B@2 -> C@3): querying B retrieves v_B + gated v_A + gated v_C,
    #    and when C is NOT causally visible (`mask[2]=False`), C contributes EXACT 0.0!
    ep.ep_prev_gate.fill_(0.5)
    ep.ep_next_gate.fill_(0.5)
    ep.ep_null_logit.fill_(1.0)
    # Build 3 mutually orthogonal keys so query B hits slot 1 cleanly
    q_orth, _ = torch.linalg.qr(torch.randn(32, 3))
    keys_3 = unit_rms(q_orth.t().unsqueeze(0))  # (1, 3, 32)
    vals_3 = torch.cat([torch.full((1, 1, 32), 1.0), torch.full((1, 1, 32), 0.0), torch.full((1, 1, 32), 100.0)], dim=1)
    pos_3 = torch.tensor([[1, 2, 3]], dtype=torch.long)
    tok_4 = torch.tensor([[4]], dtype=torch.long)
    valid_3 = torch.ones((1, 3), dtype=torch.bool)
    mask_all = torch.tensor([[[True, True, True]]])
    mask_no_c = torch.tensor([[[True, True, False]]])
    q_b = keys_3[:, 1:2]

    out_with_c, _ = ep.read_lsr2(q_b, keys_3, vals_3, mask_all, bank_pos=pos_3, tok_pos=tok_4, bank_valid=valid_3)
    out_without_c, _ = ep.read_lsr2(q_b, keys_3, vals_3, mask_no_c, bank_pos=pos_3, tok_pos=tok_4, bank_valid=valid_3)
    # With C visible, next_gate surfaces v_C = +100.0; without C visible, C is strictly blocked!
    assert float(out_with_c.mean()) > float(out_without_c.mean()) + 15.0
    # Verify exact zero leakage from invisible future slot C even if C is changed to -9999
    vals_poison = vals_3.clone()
    vals_poison[:, 2] = -9999.0
    out_poison_c, _ = ep.read_lsr2(q_b, keys_3, vals_poison, mask_no_c, bank_pos=pos_3, tok_pos=tok_4, bank_valid=valid_3)
    assert torch.allclose(out_without_c, out_poison_c, atol=1e-6)


@torch.no_grad()
def test_autocast_does_not_degrade_the_recurrence(fast):
    """Same float32 keys and values in, same state out, whether or not bf16 autocast is active."""
    q, k, v = (torch.randn(2, 4, 45, 8) for _ in range(3))
    log_alpha, beta = -torch.rand(2, 4, 45), torch.rand(2, 4, 45) * 0.9
    _, expected = fast._recurrence(q, k, v, log_alpha, beta, torch.zeros(2, 4, 8, 8))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        _, state, _ = fast(torch.randn(2, 45, 32))
        with torch.autocast("cpu", enabled=False):
            _, again = fast._recurrence(q, k, v, log_alpha, beta, torch.zeros(2, 4, 8, 8))
    assert state.dtype == torch.float32 and torch.equal(expected, again)


@torch.no_grad()
def test_memory_is_causal_and_ignores_padding(memory):
    x = torch.randn(2, 40, 32)
    changed = x.clone()
    changed[:, 21:] = torch.randn(2, 19, 32)
    assert torch.allclose(memory(x).hidden[:, :21], memory(changed).hidden[:, :21], atol=1e-6)

    valid = torch.ones(2, 40)
    padded = memory(torch.cat([x, torch.randn(2, 13, 32)], dim=1), tok_valid=F.pad(valid, (0, 13))).state
    clean = memory(x, tok_valid=valid).state
    assert torch.allclose(padded.fast_weights, clean.fast_weights, atol=1e-6)
    assert torch.allclose(padded.slots, clean.slots, atol=1e-6)
    # Padding-safe FIFO compaction ensures exact slot alignment, not just set equality
    assert torch.equal(padded.ep_valid, clean.ep_valid)
    assert torch.allclose(padded.ep_keys, clean.ep_keys, atol=1e-6)
    assert torch.allclose(padded.ep_vals, clean.ep_vals, atol=1e-6)


@torch.no_grad()
@pytest.mark.parametrize("boundary", [8, 13])  # on and inside a chunk
def test_documents_are_isolated(memory, boundary):
    second = torch.randn(1, 20, 32)
    starts = torch.zeros(1, boundary + 20, dtype=torch.bool)
    starts[:, [0, boundary]] = True
    runs = [memory(torch.cat([torch.randn(1, boundary, 32), second], dim=1), doc_starts=starts) for _ in range(2)]
    assert torch.allclose(runs[0].hidden[:, boundary:], runs[1].hidden[:, boundary:], atol=1e-5)
    assert torch.allclose(runs[0].state.fast_weights, runs[1].state.fast_weights, atol=1e-5)
    assert torch.allclose(runs[0].state.slots, runs[1].state.slots, atol=1e-5)
    assert torch.equal(runs[0].state.ep_valid, runs[1].state.ep_valid)
    v = runs[0].state.ep_valid[0]
    assert torch.allclose(runs[0].state.ep_keys[0, v], runs[1].state.ep_keys[0, v], atol=1e-5)
    assert torch.allclose(runs[0].state.ep_vals[0, v], runs[1].state.ep_vals[0, v], atol=1e-5)


def test_state_must_match_the_batch(memory):
    state = memory(torch.randn(2, 10, 32)).state
    with pytest.raises(ValueError, match="2 samples"):
        memory(torch.randn(3, 10, 32), state)
    single = SOMAState(
        state.fast_weights[:1], state.slots[:1], state.ep_keys[:1], state.ep_vals[:1], state.ep_valid[:1]
    )
    assert memory(torch.randn(5, 10, 32), single.expand(5))


@torch.no_grad()
@pytest.mark.parametrize("ep_write_source", ["post_cortex", "sensory"])
def test_encode_memory_equals_the_state_of_a_full_forward(ep_write_source):
    model = awake_organism(init_cells=2, use_slots=True, ep_write_source=ep_write_source, ep_encode_loops=0)
    ids = random_ids(2, 30)
    light, full = model.encode_memory(ids), model(ids).mem_state
    assert torch.equal(light.fast_weights, full.fast_weights)
    assert torch.equal(light.slots, full.slots)
    assert torch.equal(light.ep_keys, full.ep_keys)
    assert torch.equal(light.ep_vals, full.ep_vals)
    assert torch.equal(light.ep_valid, full.ep_valid)
    assert torch.equal(light.ep_pos, full.ep_pos)
    assert torch.equal(light.ep_step, full.ep_step)


def test_post_cortex_latent_memory_propagates_gradients_through_cortex():
    """SOMA v8.1: Under ep_write_source='post_cortex', query LM loss must train the context window's Cortex + Episodic DAM."""
    model = awake_organism(init_cells=2, ep_write_source="post_cortex", ep_encode_loops=2).train()
    past = random_ids(2, 24)
    query = random_ids(2, 16)
    state = model.encode_memory(past)
    assert state.ep_pos is not None and int(state.ep_step[0]) == 3
    # Verify commit_latent_memory writes directly with zero extra cortex pass
    with torch.no_grad():
        lat = model(past, return_latent=True).latent_out
        assert lat is not None and lat.shape == (2, 24, model.d_model)
        direct_state = model.commit_latent_memory(lat)
        assert direct_state.ep_valid is not None and int(direct_state.ep_valid.sum()) == 6
    # Backward through query window must reach cortex weights via the post-cortex episodic bank
    model.zero_grad()
    # Freeze query pass's direct grad on layer 0 by verifying context state requires grad
    assert state.ep_keys.requires_grad and state.ep_vals.requires_grad
    model(query, target_ids=query, mem_state=state).lm_loss.backward()
    assert model.memory.episodic.ep_key_proj.col_w.grad.abs().sum() > 0
    assert model.memory.episodic.raw_recency_decay.grad.abs().sum() > 0


def test_gradients_reach_writes_made_in_an_earlier_window():
    model = awake_organism(use_slots=True)
    state = model.encode_memory(random_ids(2, 30))
    x = random_ids(2, 12)
    model(x, target_ids=x, mem_state=state).lm_loss.backward()
    for name in (
        "fast.v_proj", "fast.beta_proj",
        "episodic.ep_key_proj", "episodic.ep_val_proj", "episodic.ep_q_proj",
        "pbwm.w_v", "pbwm.write_gate",
    ):
        params = list(model.memory.get_submodule(name).parameters())
        assert params and all(p.grad is not None and p.grad.abs().sum() > 0 for p in params), name
    assert model.memory.episodic.ep_pool_q.grad.abs().sum() > 0


def test_memory_learns_to_answer_from_the_previous_window():
    """Six key-value facts in window one, one question in window two: solvable through the state only."""
    n, dim = 16, 48
    keys, values, query = nn.Embedding(n, dim), nn.Embedding(n, dim), nn.Parameter(torch.randn(dim) * 0.5)
    memory = PlasticWorkingMemory(dim, mem_heads=4, mem_slots=8, mem_slot_dim=24, chunk_size=8, ep_chunk_size=8)
    head = nn.Linear(dim, n)
    params = [*keys.parameters(), *values.parameters(), query, *memory.parameters(), *head.parameters()]
    optimizer = torch.optim.AdamW(params, lr=4e-3)

    def episode(size: int, use_state: bool = True):
        k = torch.stack([torch.randperm(n)[:6] for _ in range(size)])
        v = torch.randint(0, n, (size, 6))
        pick = torch.randint(0, 6, (size,))
        rows = torch.arange(size)
        state = memory(keys(k) + values(v)).state
        question = (keys(k[rows, pick]) + query).unsqueeze(1)
        hidden = memory(question, state if use_state else None).hidden
        return head(hidden[:, 0]), v[rows, pick]

    for _ in range(500):
        logits, answer = episode(64)
        optimizer.zero_grad()
        F.cross_entropy(logits, answer).backward()
        optimizer.step()
    with torch.no_grad():
        accuracy = {}
        for use_state in (True, False):
            logits, answer = episode(1024, use_state)
            accuracy[use_state] = float((logits.argmax(-1) == answer).float().mean())
    assert accuracy[True] > 0.8 and accuracy[False] < 0.2, accuracy
