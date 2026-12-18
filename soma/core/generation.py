"""Autoregressive decoding, breadth search over latent initializations, and response scoring."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple, Union
import weakref

import torch
import torch.nn.functional as F

from ..corpus.tokenizer import SingleDigitBPETokenizer as Tok
from .config import LoopTraceStep, SOMACache, SOMAOutput
from .memory import SOMAState
from .organism import SOMAOrganism, _SOFTPLUS_ONE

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


_STATIC_RUNNERS: "weakref.WeakKeyDictionary[SOMAOrganism, Dict[Tuple[Any, ...], _CortexStaticStepRunner]]" = (
    weakref.WeakKeyDictionary()
)
_MAX_CACHED_RUNNERS = 2


def clear_decode_graphs(model: SOMAOrganism) -> None:
    """Release cached CUDA Graph single-token decode runners (e.g. right after mitosis)."""
    cache = _STATIC_RUNNERS.get(model)
    if cache is not None:
        cache.clear()


def _bucket_cache_len(needed: int, max_seq_len: int) -> int:
    for b in (256, 512, 1024):
        if needed <= b <= max_seq_len:
            return b
    return min(max(needed, 2), max_seq_len)


def _can_use_static_runner(model: SOMAOrganism, noise: Union[float, torch.Tensor], forced_cell: Optional[int]) -> bool:
    if forced_cell is not None or model.cfg.use_slots or "forward" in model.__dict__:
        return False
    if isinstance(noise, torch.Tensor) or float(noise) != 0.0:
        return False
    return all(getattr(layer, "_orig_mod", layer).mixer_type == "fox" for layer in model.core_layers)


class _CortexStaticStepRunner:
    """Zero-allocation, fixed-shape single-token cortex runner with automatic CUDA Graph replay.

    Replays the entire recurrent cortex (`total_loops x core_layers + diffusion + episodic LSR2 + consensus +
    motor + vocab readout`) in a single GPU graph launch (~12-15x faster rollout decoding on CUDA with zero
    mathematical approximation). Safe across AdamW in-place weight updates and auto-invalidated on mitosis.
    """

    def __init__(
        self,
        model: SOMAOrganism,
        n_branches: int,
        total_loops: int,
        max_buf: int,
        act_dtype: torch.dtype,
        out_dtype: torch.dtype,
        use_amp: bool,
        amp_dtype: torch.dtype,
        device: torch.device,
        capture_cuda_graph: bool = True,
    ) -> None:
        self.model = model
        self.n_branches = n_branches
        self.total_loops = total_loops
        self.max_buf = max_buf
        self.act_dtype = act_dtype
        self.use_amp = use_amp
        self.amp_dtype = amp_dtype
        self.device = device
        self.raw_layers = [getattr(layer, "_orig_mod", layer) for layer in model.core_layers]
        self.raw_motor = getattr(model.motor, "_orig_mod", model.motor)
        self.has_ep = model.memory.episodic is not None and model.ep_loop_gate is not None

        c = model.cfg
        k_cells = model.num_cells
        self.branch_start = max(0, total_loops - c.branch_loops) if (k_cells > 1 and c.branch_loops > 0) else 0

        # Static input buffers
        self.in_stream = torch.zeros((n_branches, 1, model.d_model), device=device, dtype=act_dtype)
        self.in_cos = torch.ones((1, 1, 1, model.head_dim // 2), device=device, dtype=act_dtype)
        self.in_sin = torch.zeros((1, 1, 1, model.head_dim // 2), device=device, dtype=act_dtype)
        self.in_tok_valid = torch.ones((n_branches, 1), device=device, dtype=torch.float32)
        self.in_pos = torch.ones((1,), device=device, dtype=torch.long)
        self.in_prev_pos = torch.zeros((1,), device=device, dtype=torch.long)
        self.pos_table = torch.arange(max_buf + 1, device=device, dtype=torch.long)
        self.arange_buf = torch.arange(max_buf, device=device, dtype=torch.long)

        if self.has_ep:
            ep_cap = model.memory.episodic.capacity
            self.in_ep_keys: Optional[torch.Tensor] = torch.zeros((n_branches, ep_cap, model.d_model), device=device, dtype=torch.float32)
            self.in_ep_vals: Optional[torch.Tensor] = torch.zeros((n_branches, ep_cap, model.d_model), device=device, dtype=torch.float32)
            self.in_ep_mask: Optional[torch.Tensor] = torch.zeros((n_branches, 1, ep_cap), device=device, dtype=torch.bool)
        else:
            self.in_ep_keys = self.in_ep_vals = self.in_ep_mask = None

        # Pre-allocated zero-initialized KV + FoX forget buffers per (loop, layer)
        self.k_bufs: List[List[torch.Tensor]] = []
        self.v_bufs: List[List[torch.Tensor]] = []
        self.g_bufs: List[List[torch.Tensor]] = []
        for loop_idx in range(total_loops):
            k_step = k_cells if (k_cells > 1 and loop_idx >= self.branch_start) else 1
            n_row = n_branches * k_step
            ks, vs, gs = [], [], []
            for _ in self.raw_layers:
                ks.append(torch.zeros((n_row, c.n_kv_heads, max_buf, model.head_dim), device=device, dtype=act_dtype))
                vs.append(torch.zeros((n_row, c.n_kv_heads, max_buf, model.head_dim), device=device, dtype=act_dtype))
                gs.append(torch.zeros((n_row, c.n_heads, max_buf), device=device, dtype=torch.float32))
            self.k_bufs.append(ks)
            self.v_bufs.append(vs)
            self.g_bufs.append(gs)

        # Static output buffers
        self.out_logits = torch.zeros((n_branches, 1, c.vocab_size), device=device, dtype=out_dtype)
        self.out_fp_res = torch.zeros((n_branches,), device=device, dtype=torch.float32)
        self._graph: Optional[Any] = None

        if capture_cuda_graph and device.type == "cuda":
            self._capture()

    def _run_cortex(self) -> None:
        model = self.model
        c = model.cfg
        k_cells = model.num_cells
        stream = self.in_stream
        dtype = stream.dtype

        x_stem = model._stem_input(stream)
        x_cells = model._cell_inputs(stream)
        anc_gain = torch.sigmoid(model.anchor_gate).to(dtype)
        anchors_stem = anc_gain * model.inject_norm(x_stem)
        anchors_cells = anc_gain * model.inject_norm(x_cells)

        gains = F.softplus(model.epigenetic_genes + _SOFTPLUS_ONE).to(dtype)
        diff_gain = gains[None, :, 2, None, None]
        temp_scale_all = gains[None, :, 3, None, None]
        temp_scale_stem = temp_scale_all[:, :1]
        ep_gain_all = gains[None, :, 4, None, None]
        ep_gain_stem = ep_gain_all[:, :1]
        daughters_all = model._daughter_weights(gains)
        no_daughters = [None] * len(self.raw_layers)

        step_cap = 0 if model.step_emb is None else max(0, min(model.step_emb.shape[0], c.max_train_loops) - 1)
        need_cell_energy = k_cells > 1 and model._has_shared_dam
        z = model.loop_norm(x_stem if self.branch_start > 0 else x_cells)
        kv_valid = (self.arange_buf <= self.in_pos).view(1, 1, 1, self.max_buf)

        cell_energy: Optional[torch.Tensor] = None
        residual = z.new_zeros((self.n_branches, 1, 1), dtype=torch.float32)

        for step in range(self.total_loops):
            multi = k_cells > 1 and step >= self.branch_start
            if multi and z.shape[1] == 1:
                z_d = z + model.d_persona.to(dtype)[None, :, None, :]
                z = torch.cat([z, z_d], dim=1)

            step_cue = None if model.step_emb is None else model.step_emb[min(step, step_cap)].to(dtype)
            anc = anchors_cells if multi else anchors_stem
            h = model.loop_norm(z + anc if step_cue is None else z + anc + step_cue)
            if multi and k_cells > 1:
                h, _ = model.engine.diffuse(
                    h, model.morphogen_dna, diff_gain, model.neighbor_idx, model.neighbor_mask, None
                )

            cell_energy = None
            d_list = daughters_all if multi else no_daughters
            t_scale = temp_scale_all if multi else temp_scale_stem
            e_gain = ep_gain_all if multi else ep_gain_stem

            for idx, (layer, private) in enumerate(zip(self.raw_layers, d_list)):
                want_e = multi and need_cell_energy and layer.is_dam
                h, e_layer = layer.forward_static_step(
                    h, self.in_cos, self.in_sin,
                    self.k_bufs[step][idx], self.v_bufs[step][idx], self.g_bufs[step][idx],
                    self.in_pos, self.in_prev_pos, kv_valid,
                    private, self.in_tok_valid, want_e, t_scale if layer.is_dam else None,
                )
                if e_layer is not None:
                    cell_energy = e_layer if cell_energy is None else (cell_energy + e_layer)

            if self.has_ep and self.in_ep_keys is not None and self.in_ep_vals is not None and self.in_ep_mask is not None:
                ep_delta, _ = model.memory.episodic.read_lsr2(
                    h, self.in_ep_keys, self.in_ep_vals, self.in_ep_mask, ep_gain=e_gain
                )
                h = h + torch.tanh(model.ep_loop_gate).to(dtype) * ep_delta

            z_new = model.loop_norm(h)
            residual = (z_new - z).float().pow(2).mean(dim=-1).add(1e-8).sqrt()
            z = z_new

        if z.shape[1] == 1:
            y_out = z[:, 0]
            alive = z.new_ones((self.n_branches, 1, 1))
        else:
            y_out, alive = model.engine.consensus(z, model.morphogen_dna, model.alive_bias, None, None, cell_energy)

        gate = model.out_gate.to(y_out.dtype)
        h_dec = stream + gate * (y_out - stream)
        logits = model.adapter.decode(self.raw_motor(h_dec))
        n_tok = self.in_tok_valid.sum(dim=-1).clamp(min=1.0)
        fp_per_sample = (((alive.float() * residual).sum(dim=1)) * self.in_tok_valid).sum(dim=-1) / n_tok

        self.out_logits.copy_(logits)
        self.out_fp_res.copy_(fp_per_sample)

    def _capture(self) -> None:
        try:
            # cache_enabled=False is mandatory for CUDA Graphs + AMP so FP32->BF16 weight casts are recorded
            # inside the graph and always read fresh in-place AdamW-updated parameters on every replay.
            with torch.no_grad(), torch.amp.autocast(
                device_type="cuda", dtype=self.amp_dtype, enabled=self.use_amp, cache_enabled=False
            ):
                side = torch.cuda.Stream(device=self.device)
                side.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(side):
                    for _ in range(3):
                        self._run_cortex()
                torch.cuda.current_stream(self.device).wait_stream(side)
                torch.cuda.synchronize(self.device)

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=side):
                    self._run_cortex()
                self._graph = graph
        except RuntimeError as exc:
            print(f"  [note] CUDA Graph decode capture skipped ({exc}); using eager static step.", flush=True)
            self._graph = None

    @torch.no_grad()
    def load_prefill(self, cache: SOMACache) -> None:
        p_len = cache.seq_pos
        for loop_idx, layer_caches in enumerate(cache.loop_caches):
            for idx, lc in enumerate(layer_caches):
                assert lc is not None and lc.k is not None and lc.v is not None and lc.g is not None
                self.k_bufs[loop_idx][idx].zero_()
                self.k_bufs[loop_idx][idx][:, :, :p_len].copy_(lc.k[:, :, :p_len])
                self.v_bufs[loop_idx][idx].zero_()
                self.v_bufs[loop_idx][idx][:, :, :p_len].copy_(lc.v[:, :, :p_len])
                self.g_bufs[loop_idx][idx].zero_()
                self.g_bufs[loop_idx][idx][:, :, :p_len].copy_(lc.g[:, :, :p_len])

    @torch.no_grad()
    def step(
        self,
        stream: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        ep_keys: Optional[torch.Tensor],
        ep_vals: Optional[torch.Tensor],
        ep_mask: Optional[torch.Tensor],
        tok_valid: torch.Tensor,
        pos_int: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        self.in_stream.copy_(stream)
        self.in_cos.copy_(cos)
        self.in_sin.copy_(sin)
        self.in_tok_valid.copy_(tok_valid)
        self.in_pos.copy_(self.pos_table[pos_int : pos_int + 1])
        self.in_prev_pos.copy_(self.pos_table[pos_int - 1 : pos_int])
        if self.has_ep and ep_keys is not None and ep_vals is not None and ep_mask is not None:
            assert self.in_ep_keys is not None and self.in_ep_vals is not None and self.in_ep_mask is not None
            self.in_ep_keys.copy_(ep_keys)
            self.in_ep_vals.copy_(ep_vals)
            self.in_ep_mask.copy_(ep_mask)
        if self._graph is not None:
            self._graph.replay()
        elif self.use_amp:
            with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=True):
                self._run_cortex()
        else:
            self._run_cortex()
        return self.out_logits, self.out_fp_res


def _get_static_runner(
    model: SOMAOrganism,
    n_branches: int,
    total_loops: int,
    max_buf: int,
    act_dtype: torch.dtype,
    out_dtype: torch.dtype,
    device: torch.device,
) -> _CortexStaticStepRunner:
    use_amp = torch.is_autocast_enabled(device.type)
    amp_dtype = torch.get_autocast_dtype(device.type) if use_amp else act_dtype
    ptr_sig = (
        model.adapter.tok_emb.weight.data_ptr(),
        model.morphogen_dna.data_ptr(),
        model.d_q_up.data_ptr(),
        model.d_niche_gate.data_ptr(),
    )
    key = (model.num_cells, n_branches, total_loops, max_buf, act_dtype, out_dtype, use_amp, amp_dtype, ptr_sig)
    cache = _STATIC_RUNNERS.get(model)
    if cache is None:
        cache = {}
        _STATIC_RUNNERS[model] = cache
    runner = cache.get(key)
    if runner is None:
        if len(cache) >= _MAX_CACHED_RUNNERS:
            cache.pop(next(iter(cache)))
        runner = _CortexStaticStepRunner(
            model, n_branches, total_loops, max_buf, act_dtype, out_dtype, use_amp, amp_dtype, device
        )
        cache[key] = runner
    return runner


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
    runner: Optional[_CortexStaticStepRunner] = None
    delta_cache = None
    ep_cache = None
    seq_pos = 0
    use_static_runner = _can_use_static_runner(model, noise, forced_cell)
    total_loops = max(1, int(loops or model.cfg.default_loops))
    stop_mask_v: Optional[torch.Tensor] = None
    vocab_size = 0

    was_training = model.training
    model.eval()
    try:
        for step in range(max_new_tokens - n_forced):
            if step == 0:
                max_cl = None if use_static_runner else (len(prompt_row) + max_new_tokens)
                out = model(
                    prefill_inp, loops=total_loops, mem_state=mem_state, forced_cell=forced_cell,
                    init_noise_std=noise, enable_knockout=False, record_trace=False, use_cache=True,
                    max_cache_len=max_cl,
                )
                cache = out.cache
                logits = out.logits[:, -1].float()
                fp_res_step = out.fp_residual_per_sample.float()
                vocab_size = logits.shape[-1]
                stop_mask_v = torch.zeros(vocab_size, dtype=torch.bool, device=device)
                stop_mask_v[stop_t] = True
                if use_static_runner and cache is not None and (max_new_tokens - n_forced) > 1:
                    first_lc = cache.loop_caches[0][0]
                    if first_lc is not None and first_lc.k is not None:
                        max_buf = _bucket_cache_len(len(prompt_row) + max_new_tokens, model.cfg.max_seq_len)
                        runner = _get_static_runner(
                            model, n_branches, total_loops, max_buf, first_lc.k.dtype, out.logits.dtype, device
                        )
                        runner.load_prefill(cache)
                        delta_cache = cache.sensory_delta
                        ep_cache = cache.sensory_ep
                        seq_pos = cache.seq_pos
                        cache = None
            elif runner is not None:
                percept = model.perceive(
                    last_tok.unsqueeze(1), None, False, Tok.PAD_ID, Tok.BOS_ID,
                    pos_offset=seq_pos, delta_cache=delta_cache, ep_cache=ep_cache, use_cache=True,
                )
                delta_cache, ep_cache = percept.memory.delta_cache, percept.memory.ep_cache
                step_logits, fp_res_step = runner.step(
                    percept.stream, percept.cos, percept.sin,
                    percept.ep_key_bank, percept.ep_val_bank, percept.ep_read_mask,
                    percept.tok_valid, seq_pos,
                )
                seq_pos += 1
                logits = step_logits[:, 0].float()
            else:
                out = model(
                    last_tok.unsqueeze(1), loops=total_loops, forced_cell=forced_cell,
                    init_noise_std=noise, enable_knockout=False, record_trace=False, cache=cache,
                )
                cache = out.cache
                logits = out.logits[:, 0].float()
                fp_res_step = out.fp_residual_per_sample.float()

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
            res_sum = res_sum + fp_res_step * active.float()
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
    niche_loss: Optional[torch.Tensor] = None


def score_responses(
    model: SOMAOrganism,
    full_ids: torch.Tensor,
    prompt_lens: torch.Tensor,
    pad_id: int = 0,
    loops: Optional[int] = None,
    mem_state: Optional[SOMAState] = None,
    compute_entropy: bool = True,
    target_niche: Optional[torch.Tensor] = None,
    niche_token_mask: Optional[torch.Tensor] = None,
    niche_strength: float = 0.65,
) -> ResponseScore:
    """Log-probabilities of the response part of `prompt + response` sequences (used by GRPO, DPO, and evolve-rl)."""
    inputs, targets = full_ids[:, :-1], full_ids[:, 1:]
    out = model(
        inputs, loops=loops, mem_state=mem_state, init_noise_std=0.0, enable_knockout=False, pad_id=pad_id,
        target_niche=target_niche, niche_token_mask=niche_token_mask, niche_strength=niche_strength,
    )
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
        sum_lp / mask.sum(dim=1).clamp(min=1.0), sum_lp, entropy, token_lp, mask,
        out.alive_weights, out.diff_loss, out.niche_loss,
    )
