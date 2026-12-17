"""SOMA v6 plastic memory: exact WY & O(1) cached DeltaNet, KV Episodic LSR2, isolation and cross-window learning."""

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
    q_in, k_in, v_in = fast.q_proj(xn), fast.k_proj(xn), fast.v_proj(xn)
    if fast.use_mem_conv:
        q_in = F.silu(causal_conv3(q_in, fast.q_conv)[0])
        k_in = F.silu(causal_conv3(k_in, fast.k_conv)[0])
        v_in = F.silu(causal_conv3(v_in, fast.v_conv)[0])
    q, k = F.normalize(fast._heads(q_in), dim=-1, eps=1e-4), F.normalize(fast._heads(k_in), dim=-1, eps=1e-4)
    v = fast._heads(v_in)
    alpha = torch.sigmoid(fast.alpha_proj(xn)).transpose(1, 2)
    beta = (2.0 * torch.sigmoid(fast.beta_proj(xn))).transpose(1, 2).clamp(max=1.95)
    w = torch.zeros(x.shape[0], fast.n_heads, fast.head_dim, fast.head_dim)
    out = []
    for t in range(x.shape[1]):
        w = alpha[..., t, None, None] * w
        surprise = v[:, :, t] - torch.einsum("bhij,bhj->bhi", w, k[:, :, t])
        w = w + beta[..., t, None, None] * torch.einsum("bhi,bhj->bhij", surprise, k[:, :, t])
        out.append(torch.einsum("bhij,bhj->bhi", w, q[:, :, t]))
    read = fast.out_norm(torch.stack(out, dim=2)).transpose(1, 2).flatten(2)
    proj = fast.o_proj(read * F.silu(fast.g_proj(xn)))
    if fast.fast_gate is not None:
        return x + torch.tanh(fast.fast_gate) * proj, w
    return x + proj, w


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
def test_episodic_kv_cached_matches_full():
    ep = EpisodicLSRMemory(d_model=32, chunk_size=8, capacity=16).eval()
    past = torch.randn(2, 20, 32)
    _, prev_k, prev_v, prev_valid, *_ = ep(past)

    x = torch.randn(2, 32, 32)  # 4 full chunks of 8; prefill=11 splits across chunk boundary
    full_out, fk, fv, fvalid, *_ = ep(x, prev_k, prev_v, prev_valid)

    pre_out, cache, *_ = ep.forward_cached(x[:, :11], init_keys=prev_k, init_vals=prev_v, init_valid=prev_valid)
    parts = [pre_out]
    for t in range(11, x.shape[1]):
        step_out, cache, *_ = ep.forward_cached(x[:, t : t + 1], cache=cache)
        parts.append(step_out)
    cached_out = torch.cat(parts, dim=1)
    assert torch.allclose(cached_out, full_out, atol=1e-5)
    assert torch.equal(cache.ep_valid, fvalid)
    assert torch.allclose(cache.ep_keys[fvalid], fk[fvalid], atol=1e-5)
    assert torch.allclose(cache.ep_vals[fvalid], fv[fvalid], atol=1e-5)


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
def test_encode_memory_equals_the_state_of_a_full_forward():
    model = awake_organism(init_cells=2, use_slots=True)
    ids = random_ids(2, 30)
    light, full = model.encode_memory(ids), model(ids).mem_state
    assert torch.equal(light.fast_weights, full.fast_weights)
    assert torch.equal(light.slots, full.slots)
    assert torch.equal(light.ep_keys, full.ep_keys)
    assert torch.equal(light.ep_vals, full.ep_vals)
    assert torch.equal(light.ep_valid, full.ep_valid)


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


@torch.no_grad()
def test_gated_deltanet_householder_beta_above_one_matches_sequential():
    """Verify negative-eigenvalue Householder regime (beta in (1, 1.95)) is exact across WY chunking and caching."""
    module = GatedDeltaFastWeights(d_model=32, n_heads=4, chunk_size=8, use_mem_conv=True, use_post_norm=True).eval()
    nn.init.normal_(module.alpha_proj.weight, std=0.3)
    nn.init.normal_(module.beta_proj.weight, std=0.5)
    nn.init.constant_(module.beta_proj.bias, 1.5)  # 2 * sigmoid(1.5) ~ 1.64 (Householder sign-flip regime!)
    x = torch.randn(2, 29, 32)
    out, state, mean_beta = module(x)
    assert mean_beta > 1.2, f"Expected Householder beta > 1.2, got {mean_beta}"
    ref_out, ref_state = sequential_reference(module, x)
    assert torch.allclose(out, ref_out, atol=1e-4) and torch.allclose(state, ref_state, atol=1e-4)

    pre, cache, _ = module.forward_cached(x[:, :13])
    parts = [pre]
    for t in range(13, x.shape[1]):
        step_out, cache, _ = module.forward_cached(x[:, t : t + 1], cache=cache)
        parts.append(step_out)
    assert torch.allclose(torch.cat(parts, dim=1), out, atol=1e-4)
    assert torch.allclose(cache.fast_weights, state, atol=1e-4)
