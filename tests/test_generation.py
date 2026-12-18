"""Decoding: stopping, thinking, streaming, exact KV-cached generation, breadth selection and memory during chat."""

import pytest
import torch
from conftest import awake_organism, script_model, tiny_config

from soma.core import SOMAOrganism
from soma.core.generation import _Branch, _niche_capped_prune, generate, generate_batch, score_responses
from soma.interface.session import ChatSession, ChatSettings, MessageTooLong
from soma.interface.terminal import ReplyPrinter, TerminalChat


@pytest.fixture
def model(tokenizer):
    return SOMAOrganism(tiny_config(vocab_size=tokenizer.vocab_size, default_loops=2))


@pytest.fixture
def prompt(tokenizer):
    return tokenizer.encode_prompt([{"role": "user", "content": "Hi!"}])


def _reply(tok, thought, answer):
    think = [tok.THINK_ID, *tok.encode_raw(thought), tok.END_THINK_ID] if thought else []
    return [*think, *tok.encode_raw(answer), tok.END_ID]


def test_replies_stop_and_stream_in_order(model, tokenizer, prompt):
    """Regression: <END> and <THINK> used to be forbidden, so replies never stopped and never showed a thought."""
    reply = _reply(tokenizer, "1 + 1 = 2", "The answer is 2.")
    script_model(model, len(prompt), [reply], filler=tokenizer.encode_raw("z")[0])
    streamed = []
    gen = generate(model, prompt, 60, temperature=0.0, on_token=lambda t, _: streamed.append(t))
    assert gen.ended_naturally and gen.gen_ids == reply[:-1] == streamed
    short = generate(model, prompt, 3, temperature=0.0)
    assert not short.ended_naturally and len(short.gen_ids) == 3


@pytest.mark.parametrize("cells", [1, 4])
def test_cached_generation_matches_uncached_exactly(tokenizer, cells):
    """Greedy generation with H-LPT SOMACache must produce identical tokens to uncached full recomputation."""
    model = awake_organism(vocab_size=tokenizer.vocab_size, init_cells=cells, default_loops=4)
    prompt = tokenizer.encode_prompt([{"role": "user", "content": "Tell me about math and numbers."}])
    past = torch.tensor([tokenizer.encode_history([{"role": "user", "content": "My lucky number is 42."}])])
    with torch.no_grad():
        state = model.encode_memory(past)
    cached = generate(model, prompt, max_new_tokens=18, loops=4, mem_state=state, temperature=0.0, use_cache=True)
    uncached = generate(model, prompt, max_new_tokens=18, loops=4, mem_state=state, temperature=0.0, use_cache=False)
    assert cached.gen_ids == uncached.gen_ids
    assert cached.ended_naturally == uncached.ended_naturally


@pytest.mark.parametrize("think_mode", ["auto", "on", "off"])
def test_fast_rollout_matches_reference_decoder_bit_for_bit(tokenizer, think_mode):
    """Vectorized zero-sync GPU GRPO decoder must match the reference decoder identically."""
    model = awake_organism(vocab_size=tokenizer.vocab_size, init_cells=4, default_loops=4)
    prompt = tokenizer.encode_prompt([{"role": "user", "content": "Solve 12 + 34 step by step."}])
    past = torch.tensor([tokenizer.encode_history([{"role": "user", "content": "Remember x = 7."}])])
    with torch.no_grad():
        state = model.encode_memory(past)

    fast = generate_batch(
        model, prompt, temperatures=[0.0, 0.0, 0.0, 0.0], max_new_tokens=20, loops=4,
        mem_state=state, think_mode=think_mode, max_think_tokens=6, fast_rollout=True,
    )
    ref = generate_batch(
        model, prompt, temperatures=[0.0, 0.0, 0.0, 0.0], max_new_tokens=20, loops=4,
        mem_state=state, think_mode=think_mode, max_think_tokens=6, fast_rollout=False,
    )
    for f, r in zip(fast, ref):
        assert f.gen_ids == r.gen_ids
        assert f.ended_naturally == r.ended_naturally
        assert f.fp_residual == pytest.approx(r.fp_residual, abs=1e-5)


@pytest.mark.parametrize("cells", [1, 4])
def test_static_cortex_runner_matches_full_forward_and_tracks_live_weights(tokenizer, cells):
    """Static single-token FoX runner (used by CUDA Graph) must match full forward and reflect in-place weight edits."""
    import copy
    from soma.core.generation import _STATIC_RUNNERS, clear_decode_graphs
    from soma.core.morphogenesis import bud_cell

    model = awake_organism(vocab_size=tokenizer.vocab_size, init_cells=cells, default_loops=4)
    prompt = tokenizer.encode_prompt([{"role": "user", "content": "Compute 19 + 27 - 8 step by step."}])
    past = torch.tensor([tokenizer.encode_history([{"role": "user", "content": "My lucky number is 42."}])])
    with torch.no_grad():
        state = model.encode_memory(past)

    # First rollout populates the static runner cache; must match reference decoder bit-for-bit
    fast1 = generate_batch(
        model, prompt, temperatures=[0.0, 0.0], max_new_tokens=24, loops=4,
        mem_state=state, think_mode="auto", max_think_tokens=8, fast_rollout=True,
    )
    ref1 = generate_batch(
        model, prompt, temperatures=[0.0, 0.0], max_new_tokens=24, loops=4,
        mem_state=state, think_mode="auto", max_think_tokens=8, fast_rollout=False,
    )
    assert model in _STATIC_RUNNERS and len(_STATIC_RUNNERS[model]) == 1
    runner = next(iter(_STATIC_RUNNERS[model].values()))
    assert runner.n_kv_sets == 1  # H-LPT Shared Loop-1 KV: 75% less KV VRAM!
    for f, r in zip(fast1, ref1):
        assert f.gen_ids == r.gen_ids
        assert f.fp_residual == pytest.approx(r.fp_residual, abs=1e-5)

    # In-place weight update (like AdamW.step()) must be read immediately by the cached runner
    with torch.no_grad():
        model.motor.ffn.w2_col.add_(0.15)
    fast2 = generate_batch(
        model, prompt, temperatures=[0.0, 0.0], max_new_tokens=16, loops=4,
        mem_state=state, fast_rollout=True,
    )
    ref2 = generate_batch(
        model, prompt, temperatures=[0.0, 0.0], max_new_tokens=16, loops=4,
        mem_state=state, fast_rollout=False,
    )
    for f, r in zip(fast2, ref2):
        assert f.gen_ids == r.gen_ids
        assert f.fp_residual == pytest.approx(r.fp_residual, abs=1e-5)

    # deepcopy must still work even with active cached runners (WeakKeyDictionary isolation)
    cloned = copy.deepcopy(model)
    assert cloned.num_cells == model.num_cells

    # Mitosis must automatically invalidate old runner and match reference at K+1
    if cells < model.cfg.max_cells:
        bud_cell(model, parent=0, mutation_std=0.025, seed=99)
        fast3 = generate_batch(model, prompt, temperatures=[0.0, 0.0], max_new_tokens=12, loops=4, fast_rollout=True)
        ref3 = generate_batch(model, prompt, temperatures=[0.0, 0.0], max_new_tokens=12, loops=4, fast_rollout=False)
        for f, r in zip(fast3, ref3):
            assert f.gen_ids == r.gen_ids
    clear_decode_graphs(model)
    assert len(_STATIC_RUNNERS.get(model, {})) == 0


def test_think_modes(model, tokenizer, prompt):
    thought, answer = tokenizer.encode_raw("1 + 1 = 2"), tokenizer.encode_raw("It is 2.")
    endless = [tokenizer.THINK_ID, *thought * 20]
    filler = tokenizer.encode_raw("z")[0]
    script_model(model, len(prompt), [endless], filler)
    gen = generate(model, prompt, 40, temperature=0.0, max_think_tokens=10)
    close = gen.gen_ids.index(tokenizer.END_THINK_ID)
    assert close <= 12 and len(gen.gen_ids) > close + 1, "an endless thought is closed and an answer follows"
    off = generate(model, prompt, 10, temperature=0.0, think_mode="off")
    assert tokenizer.THINK_ID not in off.gen_ids
    on = generate(model, prompt, 10, temperature=0.0, think_mode="on")
    assert on.gen_ids[0] == tokenizer.THINK_ID and on.gen_ids.count(tokenizer.THINK_ID) >= 1
    assert answer


def test_breadth_does_not_prefer_stock_replies():
    """Regression: choosing the lowest residual picked the shortest and emptiest reply."""

    def branch(length, logprob, varentropy, residual, finished=True):
        b = _Branch()
        b.ids, b.finished = [20] * length, finished
        for _ in range(length):
            b.record(logprob, varentropy, residual)
        return b

    curt = branch(4, -0.30, 1.0, 0.004)
    full = branch(22, -0.55, 1.2, 0.008)
    rambling = branch(22, -0.55, 1.2, 0.008, finished=False)
    assert max((curt, full, rambling), key=lambda b: b.score(22.0)) is full


def test_niche_capped_diversity_pruning_prevents_homogeneous_beam_collapse():
    """Reasoning-NCA diversity pruning must cap duplicate prefix buckets and preserve distinct reasoning paths."""
    def make_branch(ids, logprob):
        b = _Branch()
        b.ids = list(ids)
        for _ in ids:
            b.record(logprob, 1.0, 0.01)
        return b

    # 3 near-duplicate high-scoring branches sharing the same niche sig (ids[:4] + ids[-2:]), plus 1 diverse runner-up
    b1 = make_branch([10, 20, 30, 40, 50, 60, 70], -0.10)
    b2 = make_branch([10, 20, 30, 40, 51, 60, 70], -0.11)
    b3 = make_branch([10, 20, 30, 40, 52, 60, 70], -0.12)
    diverse = make_branch([99, 88, 77, 66, 55, 44, 33], -0.20)
    branches = [b1, b2, b3, diverse]
    _niche_capped_prune(branches, max_per_niche=2, keep_min=2)
    alive = [b for b in branches if not b.pruned]
    assert len(alive) == 3
    assert b1 in alive and b2 in alive and diverse in alive and b3.pruned


def test_breadth_returns_the_whole_winning_reply(model, tokenizer, prompt):
    reply = _reply(tokenizer, "", "The answer is 2.")
    script_model(model, len(prompt), [reply], filler=tokenizer.encode_raw("z")[0])
    streamed = []
    gen = generate(model, prompt, 40, breadth=3, temperature=0.0, on_token=lambda t, _: streamed.append(t))
    assert gen.gen_ids == reply[:-1] == streamed and gen.ended_naturally


def test_scores_cover_exactly_the_response(tokenizer, prompt):
    model = awake_organism(vocab_size=tokenizer.vocab_size, init_cells=3, default_loops=4)
    reply = _reply(tokenizer, "", "It is 2.")
    ids = torch.tensor([[*prompt, *reply, 0, 0, 0]])
    past = torch.tensor([tokenizer.encode_history([{"role": "user", "content": "My name is Minh."}])])
    state = model.encode_memory(past)
    score = score_responses(model.eval(), ids, torch.tensor([len(prompt)]))
    score_mem = score_responses(model.eval(), ids, torch.tensor([len(prompt)]), mem_state=state)
    assert int(score.mask.sum()) == len(reply)
    assert score.sum_logprob.item() == pytest.approx((score.token_logprob * score.mask).sum().item())
    assert score.alive_weights is not None and score.alive_weights.shape[:2] == (1, 3)
    assert score.diff_loss is not None
    assert not torch.allclose(score.token_logprob, score_mem.token_logprob)


# ---------------------------------------------------------------------- chat session

def _chat(model, tokenizer, **settings):
    values = dict(loops=2, max_new_tokens=24, temperature=0.0, think_mode="off")
    return ChatSession(model, tokenizer, ChatSettings(**{**values, **settings}))


def test_each_turn_is_either_in_the_window_or_in_memory(model, tokenizer, monkeypatch):
    chat = _chat(model, tokenizer)
    memorized = []
    original = tokenizer.encode_history
    monkeypatch.setattr(model, "encode_memory", _spy(model.encode_memory, memorized))
    said = []
    for i in range(12):
        said.append(f"message number {i} about my long day")
        chat.reply(said[-1])
    assert chat.state is not None and memorized, "old turns must move to memory"
    in_window = [m["content"] for m in chat.window if m["role"] == "user"]
    in_memory = "".join(tokenizer.decode(ids, skip_special=False) for ids in memorized)
    assert chat.memorized_turns + len(in_window) == 12
    for text in said:
        assert (text in in_window) != (text in in_memory), text
    assert len(original(chat.window)) <= chat.prompt_budget + 30


def _spy(fn, log):
    def wrapper(ids, *args, **kwargs):
        log.append(ids[0].tolist())
        return fn(ids, *args, **kwargs)

    return wrapper


def test_session_limits_and_reset(model, tokenizer):
    chat = _chat(model, tokenizer)
    with pytest.raises(MessageTooLong):
        chat.reply("word " * 400)
    assert chat.window == []
    chat.reply("Hi!")
    chat.clear()
    assert chat.window == [] and chat.state is None


def test_memory_state_changes_the_reply_distribution(model, tokenizer, prompt):
    model.eval()
    with torch.no_grad():
        state = model.encode_memory(torch.tensor([tokenizer.encode_history([{"role": "user", "content": "I am Minh."}])]))
        ids = torch.tensor([prompt])
        assert not torch.allclose(model(ids).logits, model(ids, mem_state=state).logits)


def test_terminal_shows_thought_then_answer(model, tokenizer, prompt, capsys):
    reply = _reply(tokenizer, "1 + 1 = 2", "The answer is 2.")
    script_model(model, len(prompt), [reply], filler=tokenizer.encode_raw("z")[0])
    ui = TerminalChat(_chat(model, tokenizer, think_mode="auto", max_new_tokens=60), type_delay=0.0)
    result = ui.answer("Hi!")
    shown = capsys.readouterr().out
    assert (result.thought, result.answer) == ("1 + 1 = 2", "The answer is 2.")
    assert shown.index("Thinking") < shown.index("1 + 1 = 2") < shown.index("SOMA Says") < shown.index("The answer is 2.")
    assert "THINK>" not in shown and "<END>" not in shown
    assert ui.session.window[-1]["content"] == "The answer is 2.", "history keeps the answer without its thought"


def test_interrupting_a_reply_keeps_the_session_usable(model, tokenizer, monkeypatch, capsys):
    ui = TerminalChat(_chat(model, tokenizer), type_delay=0.0)

    def interrupt(self, token, telemetry):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(ReplyPrinter, "on_token", interrupt)
        assert ui.answer("Hi!") is None
    assert ui.session.window == [] and "stopped" in capsys.readouterr().out
    assert ui.answer("Hi!") is not None


def test_terminal_commands(model, tokenizer, capsys):
    ui = TerminalChat(_chat(model, tokenizer))
    for line in ("/loops 5", "/breadth 99", "/langevin 0.75", "/think on", "/talk 0", "/ctx Tom is tall.", "/stats", "/help", "/talk 9"):
        name, _, arg = line.partition(" ")
        ui.commands[name](arg)
    s = ui.session
    assert (s.settings.loops, s.settings.breadth, s.settings.think_mode, s.settings.forced_cell) == (5, 8, "on", 0)
    assert s.settings.langevin_temp == pytest.approx(0.75)
    assert s.context == "Tom is tall." and "Usage: /talk" in capsys.readouterr().out
