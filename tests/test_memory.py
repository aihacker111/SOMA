"""Plastic memory: exact math, causality, isolation of documents, and whether it can be trained to remember."""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from conftest import awake_organism, random_ids

from soma.core.memory import GatedDeltaFastWeights, PlasticWorkingMemory, SOMAState


def sequential_reference(fast: GatedDeltaFastWeights, x: torch.Tensor):
    """The recurrence written out token by token, straight from its definition."""
    xn = fast.norm(x)
    q, k = (F.normalize(fast._heads(p(xn)), dim=-1) for p in (fast.q_proj, fast.k_proj))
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
    return x + torch.tanh(fast.fast_gate) * fast.o_proj(read), w


@pytest.fixture
def fast():
    module = GatedDeltaFastWeights(d_model=32, n_heads=4, chunk_size=8)
    nn.init.normal_(module.alpha_proj.weight, std=0.3)
    nn.init.normal_(module.beta_proj.weight, std=0.3)
    return module


@pytest.fixture
def memory():
    return PlasticWorkingMemory(d_model=32, mem_heads=4, mem_slots=4, mem_slot_dim=16, chunk_size=8)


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


def test_state_must_match_the_batch(memory):
    state = memory(torch.randn(2, 10, 32)).state
    with pytest.raises(ValueError, match="2 samples"):
        memory(torch.randn(3, 10, 32), state)
    assert memory(torch.randn(5, 10, 32), SOMAState(*(t[:1] for t in (state.fast_weights, state.slots))).expand(5))


@torch.no_grad()
def test_encode_memory_equals_the_state_of_a_full_forward():
    model = awake_organism(init_cells=2)
    ids = random_ids(2, 30)
    light, full = model.encode_memory(ids), model(ids).mem_state
    assert torch.equal(light.fast_weights, full.fast_weights) and torch.equal(light.slots, full.slots)


def test_gradients_reach_writes_made_in_an_earlier_window():
    model = awake_organism()
    state = model.encode_memory(random_ids(2, 30))
    x = random_ids(2, 12)
    model(x, target_ids=x, mem_state=state).lm_loss.backward()
    for name in ("fast.v_proj", "fast.beta_proj", "pbwm.w_v", "pbwm.write_gate"):
        assert model.memory.get_submodule(name).weight.grad.abs().sum() > 0, name


def test_memory_learns_to_answer_from_the_previous_window():
    """Six key-value facts in window one, one question in window two: solvable through the state only."""
    n, dim = 16, 48
    keys, values, query = nn.Embedding(n, dim), nn.Embedding(n, dim), nn.Parameter(torch.randn(dim) * 0.5)
    memory = PlasticWorkingMemory(dim, mem_heads=4, mem_slots=8, mem_slot_dim=24, chunk_size=8)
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
