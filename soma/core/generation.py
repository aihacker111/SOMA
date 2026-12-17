"""Autoregressive decoding, breadth search over latent initializations, and response scoring."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, NamedTuple, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F

from ..corpus.tokenizer import SingleDigitBPETokenizer as Tok
from .config import LoopTraceStep, SOMAOutput
from .memory import SOMAState
from .organism import SOMAOrganism

THINK_MODES = ("auto", "on", "off")
DEFAULT_STOP_IDS = (Tok.EOS_ID, Tok.END_ID)

# Structural tags an assistant reply can never contain. <END>/<EOS> must stay sampleable, or replies never stop.
_STRUCTURAL_IDS = (Tok.PAD_ID, Tok.BOS_ID, Tok.UNK_ID, Tok.SYS_ID, Tok.USER_ID, Tok.ASST_ID, Tok.CTX_ID, Tok.END_CTX_ID)

# Branch score weights, see `_Branch.score`
_W_VARENTROPY = 0.10
_W_RESIDUAL = 1.0
_W_BREVITY = 1.0
_W_UNFINISHED = 0.5
_BREADTH_NOISE = 0.12


@dataclass
class Telemetry:
    """What the cortex looked like while producing the first token."""

    eff_loops: float = 0.0
    surprise_lr: float = 0.0
    slot_write: float = 0.0
    alive_shares: List[float] = field(default_factory=lambda: [1.0])
    loop_trace: List[LoopTraceStep] = field(default_factory=list)
    synaptic_affinity: Optional[List[List[float]]] = None


@dataclass
class Generation:
    gen_ids: List[int]
    ended_naturally: bool  # a stop token was sampled, rather than running out of budget
    fp_residual: float
    score: float
    telemetry: Telemetry
    atp_cost: float = 0.0


TokenCallback = Callable[[int, Telemetry], None]


class _Branch:
    """One candidate reply and the running statistics used to rank it against its siblings."""

    def __init__(self) -> None:
        self.ids: List[int] = []
        self.finished = False
        self.logprob = self.varentropy = self.residual = self.atp_cost = 0.0
        self.steps = 0

    def record(self, logprob: float, varentropy: float, residual: float, atp_cost: float = 0.0) -> None:
        self.logprob += logprob
        self.varentropy += varentropy
        self.residual += residual
        self.atp_cost += atp_cost
        self.steps += 1

    def score(self, typical_length: float) -> float:
        """Calibrated confidence: likely, with stable uncertainty, converged, finished and not cut short.

        Likelihood or residual alone prefers stock replies such as "Yes, it is.", so a reply much shorter than
        its siblings pays a BLEU-style brevity penalty.
        """
        n = max(self.steps, 1)
        brevity = max(0.0, typical_length / max(len(self.ids), 1) - 1.0)
        return (
            self.logprob / n
            - _W_VARENTROPY * self.varentropy / n
            - _W_RESIDUAL * self.residual / n
            - _W_BREVITY * brevity
            - (0.0 if self.finished else _W_UNFINISHED)
        )


class _Uncertainty(NamedTuple):
    log_probs: torch.Tensor
    varentropy: torch.Tensor


def _uncertainty(logits: torch.Tensor) -> _Uncertainty:
    """Log-probabilities and varentropy (variance of surprisal) of `(B, V)` logits."""
    log_p = F.log_softmax(logits, dim=-1)
    p = log_p.exp()
    entropy = -(p * log_p).sum(dim=-1, keepdim=True)
    return _Uncertainty(log_p, (p * (-log_p - entropy).pow(2)).sum(dim=-1))


def _penalize_repetition(logits: torch.Tensor, recent: Sequence[int], penalty: float) -> None:
    if penalty <= 1.0 or not recent:
        return
    idx = torch.tensor(sorted(set(recent)), device=logits.device)
    chosen = logits[idx]
    logits[idx] = torch.where(chosen > 0, chosen / penalty, chosen * penalty)


def _sample(logits: torch.Tensor, temperature: float, top_p: float) -> int:
    if temperature <= 1e-4:
        return int(logits.argmax())
    probs, order = torch.sort(F.softmax(logits / temperature, dim=-1), descending=True)
    outside = probs.cumsum(dim=-1) - probs >= top_p  # always keeps the most likely token
    probs = probs.masked_fill(outside, 0.0)
    return int(order[torch.multinomial(probs, 1)])


def _telemetry(out: SOMAOutput) -> Telemetry:
    affinity = out.synaptic_affinity
    return Telemetry(
        eff_loops=round(out.eff_loops, 2),
        surprise_lr=round(out.surprise_lr, 3),
        slot_write=round(out.slot_write, 3),
        alive_shares=[round(v, 3) for v in out.alive_weights[0].float().mean(dim=-1).tolist()],
        loop_trace=out.loop_trace,
        synaptic_affinity=None if affinity is None else affinity[0].float().tolist(),
    )


@torch.no_grad()
def _decode_branches_fast(
    model: SOMAOrganism,
    prompt_ids: Sequence[int],
    temperatures: Sequence[float],
    noise: Union[float, torch.Tensor],
    max_new_tokens: int,
    mem_state: Optional[SOMAState],
    loops: Optional[int],
    top_p: float,
    repetition_penalty: float,
    forced_cell: Optional[int],
    think_mode: str,
    think_budget: int,
    stop_ids: Sequence[int],
) -> List[_Branch]:
    """Zero-sync-per-token vectorized GPU decoder for cached GRPO rollouts (mathematically exact)."""
    device = next(model.parameters()).device
    n_branches = len(temperatures)
    stop_set = set(stop_ids)
    forbidden = [t for t in _STRUCTURAL_IDS if t not in stop_set]
    if think_mode == "off":
        forbidden += [Tok.THINK_ID, Tok.END_THINK_ID]

    n_forced = 1 if think_mode == "on" else 0
    if mem_state is not None:
        mem_state = mem_state.detach().to(device).expand(n_branches)

    temps_t = torch.tensor(temperatures, dtype=torch.float32, device=device)
    greedy_mask = temps_t <= 1e-4
    all_greedy = bool(greedy_mask.all())
    any_greedy = bool(greedy_mask.any())
    inv_temps = (1.0 / temps_t.clamp_min(1e-4)).unsqueeze(1)
    forbidden_t = torch.tensor(forbidden, dtype=torch.long, device=device)
    stop_t = torch.tensor(sorted(stop_set), dtype=torch.long, device=device)

    pad_t = torch.tensor(Tok.PAD_ID, dtype=torch.long, device=device)
    neg1_t = torch.tensor(-1, dtype=torch.long, device=device)
    end_think_t = torch.tensor(Tok.END_THINK_ID, dtype=torch.long, device=device)

    gen_buf = torch.full((n_branches, max_new_tokens), Tok.PAD_ID, dtype=torch.long, device=device)
    gen_len = torch.full((n_branches,), n_forced, dtype=torch.long, device=device)
    recent = torch.full((n_branches, 48), -1, dtype=torch.long, device=device)
    finished = torch.zeros(n_branches, dtype=torch.bool, device=device)
    in_think = torch.full((n_branches,), think_mode == "on", dtype=torch.bool, device=device)
    closed_think = torch.zeros(n_branches, dtype=torch.bool, device=device)
    just_closed = torch.zeros(n_branches, dtype=torch.bool, device=device)
    think_steps = torch.full((n_branches,), n_forced, dtype=torch.long, device=device)
    res_sum = torch.zeros(n_branches, dtype=torch.float32, device=device)
    step_cnt = torch.zeros(n_branches, dtype=torch.long, device=device)

    rec_pos = 0
    if n_forced:
        gen_buf[:, 0] = Tok.THINK_ID
        recent[:, 0] = Tok.THINK_ID
        rec_pos = 1

    prompt_row = [*prompt_ids, *([Tok.THINK_ID] if n_forced else [])]
    prefill_inp = torch.tensor([prompt_row] * n_branches, dtype=torch.long, device=device)
    last_tok = torch.full((n_branches,), Tok.PAD_ID, dtype=torch.long, device=device)
    cache = None
    stop_mask_v: Optional[torch.Tensor] = None
    vocab_size = 0

    was_training = model.training
    model.eval()
    try:
        for step in range(max_new_tokens - n_forced):
            if step == 0:
                out = model(
                    prefill_inp, loops=loops, mem_state=mem_state, forced_cell=forced_cell,
                    init_noise_std=noise, enable_knockout=False, record_trace=False, use_cache=True,
                    max_cache_len=len(prompt_row) + max_new_tokens,
                )
                cache = out.cache
                logits = out.logits[:, -1].float()
                vocab_size = logits.shape[-1]
                stop_mask_v = torch.zeros(vocab_size, dtype=torch.bool, device=device)
                stop_mask_v[stop_t] = True
            else:
                out = model(
                    last_tok.unsqueeze(1), loops=loops, forced_cell=forced_cell,
                    init_noise_std=noise, enable_knockout=False, record_trace=False, cache=cache,
                )
                cache = out.cache
                logits = out.logits[:, 0].float()

            logits.index_fill_(1, forbidden_t, float("-inf"))
            block_stop = in_think | just_closed
            if step == 0:
                logits.index_fill_(1, stop_t, float("-inf"))
            else:
                logits = logits.masked_fill(block_stop.unsqueeze(1) & stop_mask_v.unsqueeze(0), float("-inf"))
            logits[:, Tok.END_THINK_ID] = torch.where(in_think, logits[:, Tok.END_THINK_ID], float("-inf"))

            if repetition_penalty > 1.0 and rec_pos > 0:
                valid_r = recent >= 0
                rep_mask = torch.zeros((n_branches, vocab_size + 1), dtype=torch.bool, device=device)
                rep_mask.scatter_(1, torch.where(valid_r, recent, vocab_size), True)
                rm = rep_mask[:, :vocab_size]
                penalized = torch.where(logits > 0, logits / repetition_penalty, logits * repetition_penalty)
                logits = torch.where(rm, penalized, logits)

            if all_greedy:
                tokens = logits.argmax(dim=-1)
            else:
                probs, order = torch.sort(F.softmax(logits * inv_temps, dim=-1), dim=-1, descending=True)
                outside = probs.cumsum(dim=-1) - probs >= top_p
                probs = probs.masked_fill(outside, 0.0)
                sampled = order.gather(1, torch.multinomial(probs, 1)).squeeze(1)
                tokens = torch.where(greedy_mask, logits.argmax(dim=-1), sampled) if any_greedy else sampled

            force_close = in_think & (think_steps > think_budget)
            tokens = torch.where(force_close, end_think_t, tokens)

            active = ~finished
            res_sum = res_sum + out.fp_residual_per_sample.float() * active.float()
            step_cnt = step_cnt + active.long()

            is_stop = stop_mask_v[tokens]
            emit = active & (~is_stop)
            pos = n_forced + step
            gen_buf[:, pos] = torch.where(emit, tokens, pad_t)
            gen_len = gen_len + emit.long()
            recent[:, rec_pos % 48] = torch.where(emit, tokens, neg1_t)
            rec_pos += 1

            hit_end_think = emit & (tokens == Tok.END_THINK_ID)
            hit_think = emit & (tokens == Tok.THINK_ID)
            closed_think = closed_think | hit_end_think
            in_think = (~closed_think) & (in_think | hit_think)
            just_closed = torch.where(emit, tokens == Tok.END_THINK_ID, just_closed)
            think_steps = think_steps + (emit & in_think).long()

            finished = finished | (active & is_stop)
            last_tok = torch.where(emit, tokens, pad_t)
            if (step + 1) % 4 == 0 and bool(finished.all()):
                break
    finally:
        model.train(was_training)

    buf_cpu = gen_buf.tolist()
    len_cpu = gen_len.tolist()
    fin_cpu = finished.tolist()
    res_cpu = res_sum.tolist()
    cnt_cpu = step_cnt.tolist()
    branches: List[_Branch] = []
    for i in range(n_branches):
        b = _Branch()
        b.ids = buf_cpu[i][: len_cpu[i]]
        b.finished = bool(fin_cpu[i])
        b.residual = float(res_cpu[i])
        b.steps = int(cnt_cpu[i])
        branches.append(b)
    return branches


@torch.no_grad()
def _decode_branches(
    model: SOMAOrganism,
    prompt_ids: Sequence[int],
    temperatures: Sequence[float],
    noise: Union[float, torch.Tensor] = 0.0,
    max_new_tokens: int = 192,
    mem_state: Optional[SOMAState] = None,
    loops: Optional[int] = None,
    top_p: float = 0.90,
    repetition_penalty: float = 1.08,
    forced_cell: Optional[int] = None,
    think_mode: str = "auto",
    max_think_tokens: Optional[int] = None,
    stop_ids: Sequence[int] = DEFAULT_STOP_IDS,
    on_token: Optional[TokenCallback] = None,
    use_cache: bool = True,
    fast_rollout: bool = False,
) -> Tuple[List[_Branch], Telemetry]:
    if think_mode not in THINK_MODES:
        raise ValueError(f"think_mode must be one of {THINK_MODES}, got {think_mode!r}.")
    room = model.cfg.max_seq_len - len(prompt_ids)
    if room < 2:
        raise ValueError(f"The prompt ({len(prompt_ids)} tokens) leaves no room in a {model.cfg.max_seq_len}-token window.")
    max_new_tokens = min(max_new_tokens, room)
    think_budget = max_new_tokens // 2 if max_think_tokens is None else max_think_tokens

    kv_cached = (
        use_cache
        and "forward" not in model.__dict__
        and model.cfg.core_arch != "all_selective"
        and not model.cfg.use_slots
    )
    if fast_rollout and kv_cached and on_token is None:
        return (
            _decode_branches_fast(
                model, prompt_ids, temperatures, noise, max_new_tokens, mem_state, loops, top_p,
                repetition_penalty, forced_cell, think_mode, think_budget, stop_ids,
            ),
            Telemetry(),
        )

    device = next(model.parameters()).device
    n_branches = len(temperatures)
    branches = [_Branch() for _ in range(n_branches)]
    if think_mode == "on":
        for b in branches:
            b.ids.append(Tok.THINK_ID)
    stop_set = set(stop_ids)
    forbidden = [t for t in _STRUCTURAL_IDS if t not in stop_set]
    if think_mode == "off":
        forbidden += [Tok.THINK_ID, Tok.END_THINK_ID]
    n_forced = len(branches[0].ids)

    if mem_state is not None:
        mem_state = mem_state.detach().to(device).expand(n_branches)

    cache = None

    telemetry = Telemetry()
    was_training = model.training
    model.eval()
    try:
        if n_branches == 1 and on_token is not None:
            for t in branches[0].ids:
                on_token(t, telemetry)
        for step in range(max_new_tokens - n_forced):
            if all(b.finished for b in branches):
                break
            if kv_cached:
                if step == 0:
                    inp = torch.tensor([[*prompt_ids, *b.ids] for b in branches], device=device)
                    out = model(
                        inp, loops=loops, mem_state=mem_state, forced_cell=forced_cell,
                        init_noise_std=noise, enable_knockout=False, record_trace=True, use_cache=True,
                    )
                    cache = out.cache
                    all_logits = out.logits[:, -1].float()
                else:
                    inp = torch.tensor(
                        [[Tok.PAD_ID if b.finished else b.ids[-1]] for b in branches], device=device
                    )
                    out = model(
                        inp, loops=loops, forced_cell=forced_cell,
                        init_noise_std=noise, enable_knockout=False, cache=cache,
                    )
                    cache = out.cache
                    all_logits = out.logits[:, 0].float()
            else:
                width = max(len(b.ids) for b in branches)
                window = torch.tensor(
                    [[*prompt_ids, *b.ids, *([Tok.PAD_ID] * (width - len(b.ids)))] for b in branches], device=device
                )
                out = model(
                    window, loops=loops, mem_state=mem_state, forced_cell=forced_cell,
                    init_noise_std=noise, enable_knockout=False, record_trace=step == 0,
                )
                last = torch.tensor([len(prompt_ids) + len(b.ids) - 1 for b in branches], device=device)
                all_logits = out.logits[torch.arange(n_branches, device=device), last].float()

            if step == 0:
                telemetry = _telemetry(out)

            log_probs, varentropy = _uncertainty(all_logits)
            residuals = out.fp_residual_per_sample.tolist()
            atp_costs = (
                out.atp_cost_per_sample.tolist() if out.atp_cost_per_sample is not None else [0.0] * n_branches
            )

            for i, b in enumerate(branches):
                if b.finished:
                    continue
                thinking = Tok.THINK_ID in b.ids and Tok.END_THINK_ID not in b.ids
                just_closed_think = bool(b.ids) and b.ids[-1] == Tok.END_THINK_ID
                logits = all_logits[i].clone()
                logits[forbidden] = float("-inf")
                if step == 0 or thinking or just_closed_think:
                    logits[list(stop_set)] = float("-inf")  # never stop empty or mid-<THINK>
                if not thinking:
                    logits[Tok.END_THINK_ID] = float("-inf")  # never emit stray </THINK>
                _penalize_repetition(logits, b.ids[-48:], repetition_penalty)
                if thinking and len(b.ids) - b.ids.index(Tok.THINK_ID) > think_budget:
                    token = Tok.END_THINK_ID
                else:
                    token = _sample(logits, temperatures[i], top_p)
                b.record(float(log_probs[i, token]), float(varentropy[i]), residuals[i], atp_costs[i])
                if token in stop_set:
                    b.finished = True
                    continue
                b.ids.append(token)
                if n_branches == 1 and on_token is not None:
                    on_token(token, telemetry)
    finally:
        model.train(was_training)
    return branches, telemetry


@torch.no_grad()
def generate_batch(
    model: SOMAOrganism,
    prompt_ids: Sequence[int],
    temperatures: Sequence[float],
    max_new_tokens: int = 192,
    mem_state: Optional[SOMAState] = None,
    loops: Optional[int] = None,
    top_p: float = 0.90,
    repetition_penalty: float = 1.08,
    forced_cell: Optional[int] = None,
    think_mode: str = "auto",
    max_think_tokens: Optional[int] = None,
    stop_ids: Sequence[int] = DEFAULT_STOP_IDS,
    use_cache: bool = True,
    fast_rollout: bool = True,
) -> List[Generation]:
    """Sample `len(temperatures)` independent replies for the same prompt in one batched cached pass."""
    if not temperatures:
        return []
    branches, telemetry = _decode_branches(
        model, prompt_ids, temperatures, 0.0, max_new_tokens, mem_state, loops, top_p,
        repetition_penalty, forced_cell, think_mode, max_think_tokens, stop_ids, None,
        use_cache=use_cache, fast_rollout=fast_rollout,
    )
    typical = float(torch.tensor([len(b.ids) for b in branches], dtype=torch.float32).median())
    return [
        Generation(
            gen_ids=b.ids,
            ended_naturally=b.finished,
            fp_residual=b.residual / max(b.steps, 1),
            score=b.score(typical),
            telemetry=telemetry,
            atp_cost=b.atp_cost / max(b.steps, 1),
        )
        for b in branches
    ]


@torch.no_grad()
def generate(
    model: SOMAOrganism,
    prompt_ids: Sequence[int],
    max_new_tokens: int = 192,
    mem_state: Optional[SOMAState] = None,
    loops: Optional[int] = None,
    breadth: int = 1,
    temperature: float = 0.65,
    top_p: float = 0.90,
    repetition_penalty: float = 1.08,
    forced_cell: Optional[int] = None,
    think_mode: str = "auto",
    max_think_tokens: Optional[int] = None,
    stop_ids: Sequence[int] = DEFAULT_STOP_IDS,
    on_token: Optional[TokenCallback] = None,
    use_cache: bool = True,
) -> Generation:
    """Generate one reply with exact per-loop KV-cache and O(1) DeltaNet stepping."""
    device = next(model.parameters()).device
    breadth = max(1, min(int(breadth), 8))
    noise: Union[float, torch.Tensor] = 0.0
    if breadth > 1:
        noise = torch.full((breadth,), _BREADTH_NOISE, device=device)
        noise[0] = 0.0
    branches, telemetry = _decode_branches(
        model, prompt_ids, [temperature] * breadth, noise, max_new_tokens, mem_state, loops, top_p,
        repetition_penalty, forced_cell, think_mode, max_think_tokens, stop_ids,
        on_token if breadth == 1 else None, use_cache=use_cache,
    )

    typical = float(torch.tensor([len(b.ids) for b in branches], dtype=torch.float32).median())
    scores = [b.score(typical) for b in branches]
    best = max(range(breadth), key=scores.__getitem__)
    winner = branches[best]
    if breadth > 1 and on_token is not None:
        for t in winner.ids:
            on_token(t, telemetry)
    return Generation(
        gen_ids=winner.ids,
        ended_naturally=winner.finished,
        fp_residual=winner.residual / max(winner.steps, 1),
        score=scores[best],
        telemetry=telemetry,
        atp_cost=winner.atp_cost / max(winner.steps, 1),
    )


class ResponseScore(NamedTuple):
    mean_logprob: torch.Tensor                   # (B,)
    sum_logprob: torch.Tensor                    # (B,)
    entropy: torch.Tensor                        # scalar
    token_logprob: torch.Tensor                  # (B, T-1)
    mask: torch.Tensor                           # (B, T-1), 1 on response tokens
    alive_weights: Optional[torch.Tensor] = None # (B, K, T-1)
    diff_loss: Optional[torch.Tensor] = None


def score_responses(
    model: SOMAOrganism,
    full_ids: torch.Tensor,
    prompt_lens: torch.Tensor,
    pad_id: int = 0,
    loops: Optional[int] = None,
    mem_state: Optional[SOMAState] = None,
    compute_entropy: bool = True,
) -> ResponseScore:
    """Log-probabilities of the response part of `prompt + response` sequences (used by GRPO, DPO, and evolve-rl)."""
    inputs, targets = full_ids[:, :-1], full_ids[:, 1:]
    out = model(inputs, loops=loops, mem_state=mem_state, init_noise_std=0.0, enable_knockout=False, pad_id=pad_id)
    position = torch.arange(targets.shape[1], device=targets.device).unsqueeze(0)
    mask = ((position >= prompt_lens.unsqueeze(1) - 1) & (targets != pad_id)).float()
    if compute_entropy:
        log_p = F.log_softmax(out.logits.float(), dim=-1)
        token_lp = log_p.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        entropy = (-(log_p.exp() * log_p).sum(dim=-1) * mask).sum() / mask.sum().clamp(min=1.0)
    else:
        token_lp = -F.cross_entropy(out.logits.float().transpose(1, 2), targets, reduction="none")
        entropy = token_lp.new_zeros(())
    sum_lp = (token_lp * mask).sum(dim=1)
    return ResponseScore(
        sum_lp / mask.sum(dim=1).clamp(min=1.0), sum_lp, entropy, token_lp, mask, out.alive_weights, out.diff_loss
    )
