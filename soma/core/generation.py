"""Autoregressive decoding, H-LPT CUDA Graph stepping, and SOMA v8.2 Self-Calibrated Auto-Breadth/Temp/Verifier.

When `model.cfg.use_self_calibration` is enabled (SOMA v8.2):
  - Per-token temperature is learned inside `adapter.temp_head` -> sampling runs directly at `T = 1.0` (zero Entropix curve!).
  - Auto-Breadth & `<THINK>` gating are read directly from `model.meta_head` (`argmax` over `{1, 2, 4}` and `think_logit > 0`).
  - Multi-branch ranking uses `model.value_head` (internal learned verifier, zero extra forward passes!).
  - Multi-branch exploration uses SOMA's own learned heteroscedastic `langevin_sigma` (`init_noise_std = 0.0`).

Older v8.1 checkpoints (`use_self_calibration=False`) remain 100% supported via clean fallback.
"""

from __future__ import annotations

import math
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

_STRUCTURAL_IDS = (Tok.PAD_ID, Tok.BOS_ID, Tok.UNK_ID, Tok.SYS_ID, Tok.USER_ID, Tok.ASST_ID, Tok.CTX_ID, Tok.END_CTX_ID)

# Legacy v8.1 fallback weights (unused when `use_self_calibration=True`)
_W_VARENTROPY = 0.10
_W_RESIDUAL = 1.0
_W_BREVITY = 0.15
_W_UNFINISHED = 0.5
_BREADTH_NOISE_LEGACY = 0.12
_BREADTH_TIERS = (1, 2, 4)


@dataclass
class Telemetry:
    """What the SOMA v8.2 organism looked like while producing the first token."""

    eff_loops: float = 0.0
    surprise_lr: float = 0.0
    slot_write: float = 0.0
    engram_gate: float = 0.0
    null_weight: float = 0.0
    langevin_sigma: float = 0.0
    alive_shares: List[float] = field(default_factory=lambda: [1.0])
    loop_trace: List[LoopTraceStep] = field(default_factory=list)
    gng_edges: Optional[List[Tuple[int, int]]] = None
    plasmid_shares: Optional[List[List[float]]] = None   # (K, M) orbiting plasmid routing shares at token 0
    chosen_breadth: int = 1
    breadth_reason: str = ""
    temp_mode: str = ""


@dataclass
class Generation:
    gen_ids: List[int]
    ended_naturally: bool
    fp_residual: float
    score: float
    telemetry: Telemetry
    atp_cost: float = 0.0


TokenCallback = Callable[[int, Telemetry], None]


class _Branch:
    """One candidate reply and the running statistics / internal value scores used to rank it."""

    def __init__(self) -> None:
        self.ids: List[int] = []
        self.finished = False
        self.pruned = False
        self.logprob = self.varentropy = self.residual = self.atp_cost = 0.0
        self.steps = 0
        self.value_sum = 0.0
        self.last_value = 0.0
        self.value_steps = 0

    def record(self, logprob: float, varentropy: float, residual: float, atp_cost: float = 0.0) -> None:
        self.logprob += logprob
        self.varentropy += varentropy
        self.residual += residual
        self.atp_cost += atp_cost
        self.steps += 1

    def record_value(self, value: float) -> None:
        self.value_sum += value
        self.last_value = value
        self.value_steps += 1

    def score(self, typical_length: float, use_learned_value: bool = False) -> float:
        if use_learned_value and self.value_steps > 0:
            mean_val = self.value_sum / float(self.value_steps)
            return 0.5 * mean_val + 0.5 * self.last_value - (0.0 if self.finished else _W_UNFINISHED)
        n = max(self.steps, 1)
        brevity = max(0.0, typical_length / max(len(self.ids), 1) - 1.0)
        return (
            self.logprob / n
            - _W_VARENTROPY * self.varentropy / n
            - _W_RESIDUAL * self.residual / n
            - _W_BREVITY * brevity
            - (0.0 if self.finished else _W_UNFINISHED)
        )


def _niche_capped_prune(
    branches: List[_Branch], use_learned_value: bool = False, max_per_niche: int = 1, keep_min: int = 2
) -> None:
    active = [i for i, b in enumerate(branches) if not b.finished and not b.pruned and len(b.ids) >= 6]
    if len(active) <= keep_min:
        return
    typical = float(torch.tensor([len(branches[i].ids) for i in active], dtype=torch.float32).median())
    niches: Dict[Tuple[int, ...], List[int]] = {}
    for idx in active:
        ids = branches[idx].ids
        sig = tuple(ids[:4] + ids[-2:])
        niches.setdefault(sig, []).append(idx)

    survivors = len(active)
    for group in niches.values():
        if len(group) <= max_per_niche:
            continue
        ranked = sorted(group, key=lambda i: branches[i].score(typical, use_learned_value), reverse=True)
        for drop_idx in ranked[max_per_niche:]:
            if survivors <= keep_min:
                break
            branches[drop_idx].pruned = True
            branches[drop_idx].finished = True
            survivors -= 1


class _Uncertainty(NamedTuple):
    log_probs: torch.Tensor
    entropy: torch.Tensor
    varentropy: torch.Tensor


def _uncertainty(logits: torch.Tensor) -> _Uncertainty:
    """Log-probabilities, Shannon entropy, and varentropy (variance of surprisal) of `(B, V)` logits."""
    log_p = F.log_softmax(logits, dim=-1)
    p = log_p.exp()
    entropy = -(p * log_p).sum(dim=-1, keepdim=True)
    varentropy = (p * (-log_p - entropy).pow(2)).sum(dim=-1)
    return _Uncertainty(log_p, entropy.squeeze(-1), varentropy)


def _legacy_adaptive_temperature(
    norm_entropy: float,
    varentropy: float,
    thinking: bool,
    after_think: bool,
    branch_idx: int,
    n_branches: int,
) -> float:
    """Fallback temperature curve used ONLY for older v8.1 checkpoints without `adapter.temp_head`."""
    if n_branches > 1 and branch_idx == 0:
        if thinking or after_think:
            return 0.0
        return max(0.0, min(0.35, 1.2 * (norm_entropy - 0.10)))
    if thinking:
        if n_branches == 1:
            return max(0.10, min(0.35, 0.10 + 0.65 * norm_entropy + (0.06 if varentropy >= 1.5 else 0.0)))
        return max(0.35, min(0.75, 0.35 + 0.10 * (branch_idx - 1) + 0.45 * norm_entropy))
    if after_think:
        if norm_entropy < 0.14 and varentropy < 0.9:
            return 0.10 if branch_idx == 0 else min(0.30, 0.15 + 0.05 * branch_idx)
        return max(0.15, min(0.60, 0.15 + 1.25 * norm_entropy + (0.06 * branch_idx if n_branches > 1 else 0.0)))
    base = 0.18 if (norm_entropy < 0.10 and varentropy < 0.8) else (0.18 + 1.85 * norm_entropy)
    if n_branches > 1 and branch_idx >= 1:
        base += 0.07 * branch_idx + (0.06 if varentropy >= 2.0 else 0.0)
    return max(0.15, min(0.82, base))


def _penalize_repetition(logits: torch.Tensor, recent: Sequence[int], penalty: float) -> None:
    if penalty <= 1.0 or not recent:
        return
    idx = torch.tensor(sorted(set(recent)), device=logits.device)
    chosen = logits[idx]
    logits[idx] = torch.where(chosen > 0, chosen / penalty, chosen * penalty)


def _block_repeat_ngrams(logits: torch.Tensor, seq: Sequence[int], n: int = 4) -> None:
    """Format guardrail: block repeated 4-grams in final reply (stops word loops while allowing 10000)."""
    if n < 2 or len(seq) < n - 1:
        return
    prefix = tuple(seq[-(n - 1) :])
    banned = set()
    for i in range(len(seq) - n + 1):
        if tuple(seq[i : i + n - 1]) == prefix:
            banned.add(seq[i + n - 1])
    if not banned:
        return
    finite_cnt = int((logits > float("-inf")).sum().item())
    if finite_cnt <= len(banned):
        return
    logits[sorted(banned)] = float("-inf")


def _sample(logits: torch.Tensor, temperature: float, top_p: float) -> int:
    if temperature <= 1e-4:
        return int(logits.argmax())
    probs, order = torch.sort(F.softmax(logits / temperature, dim=-1), descending=True)
    outside = probs.cumsum(dim=-1) - probs >= top_p
    probs = probs.masked_fill(outside, 0.0)
    return int(order[torch.multinomial(probs, 1)])


def _telemetry(
    model: SOMAOrganism,
    out: SOMAOutput,
    chosen_breadth: int = 1,
    breadth_reason: str = "",
    temp_mode: str = "",
) -> Telemetry:
    edges: List[Tuple[int, int]] = []
    if model.num_cells > 1:
        k = model.num_cells
        adj = model.gng_edges.detach().cpu().tolist()
        for i in range(k):
            for j in range(i + 1, k):
                if adj[i][j]:
                    edges.append((i, j))
    null_w = 0.0 if out.null_weight is None else float(out.null_weight[0].float().mean().item())
    p_shares: Optional[List[List[float]]] = None
    if out.plasmid_weights is not None and out.plasmid_weights.ndim == 4:
        p_shares = [[round(v, 3) for v in row] for row in out.plasmid_weights[0].float().mean(dim=-1).tolist()]
    return Telemetry(
        eff_loops=round(out.eff_loops, 2),
        surprise_lr=round(out.surprise_lr, 3),
        slot_write=round(out.slot_write, 3),
        engram_gate=round(out.engram_gate, 3),
        null_weight=round(null_w, 3),
        langevin_sigma=round(out.langevin_sigma, 4),
        alive_shares=[round(v, 3) for v in out.alive_weights[0].float().mean(dim=-1).tolist()],
        loop_trace=out.loop_trace,
        gng_edges=edges if edges else None,
        plasmid_shares=p_shares,
        chosen_breadth=chosen_breadth,
        breadth_reason=breadth_reason,
        temp_mode=temp_mode,
    )


_STATIC_RUNNERS: "weakref.WeakKeyDictionary[SOMAOrganism, Dict[Tuple[Any, ...], _CortexStaticStepRunner]]" = (
    weakref.WeakKeyDictionary()
)
_MAX_CACHED_RUNNERS = 6


def clear_decode_graphs(model: SOMAOrganism) -> None:
    cache = _STATIC_RUNNERS.get(model)
    if cache is not None:
        cache.clear()


def _bucket_cache_len(needed: int, max_seq_len: int) -> int:
    for b in (256, 512, 1024):
        if needed <= b <= max_seq_len:
            return b
    return min(max(needed, 2), max_seq_len)


def _can_use_static_runner(
    model: SOMAOrganism,
    noise: Union[float, torch.Tensor],
    forced_cell: Optional[int],
    langevin_temp: Optional[Union[float, torch.Tensor]] = None,
) -> bool:
    if forced_cell is not None or model.cfg.use_slots or "forward" in model.__dict__:
        return False
    if isinstance(noise, torch.Tensor) or float(noise) != 0.0:
        return False
    if langevin_temp is not None:
        if isinstance(langevin_temp, torch.Tensor):
            if bool((langevin_temp > 0).any()):
                return False
        elif float(langevin_temp) > 0.0:
            return False
    elif model.cfg.use_stochastic_loops and model.cfg.langevin_eval_temp > 0.0:
        return False
    return all(getattr(layer, "_orig_mod", layer).mixer_type == "fox" for layer in model.core_layers)


class _CortexStaticStepRunner:
    """Zero-allocation, fixed-shape single-token SOMA v8.2 cortex runner (RIM + Orbiting Plasmids) with CUDA Graph replay."""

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
        # PA2 Orbiting Cortical Plasmids run inside the captured graph too (same math as the full forward)
        self.has_plasmids = model.plasmids_per_cell > 0 and model.plasmid_down is not None
        self.use_shared_kv = bool(model.cfg.use_shared_kv)
        self.n_kv_sets = 1 if self.use_shared_kv else total_loops

        c = model.cfg
        self.in_stream = torch.zeros((n_branches, 1, model.d_model), device=device, dtype=act_dtype)
        self.in_cos = torch.ones((1, 1, 1, model.head_dim // 2), device=device, dtype=act_dtype)
        self.in_sin = torch.zeros((1, 1, 1, model.head_dim // 2), device=device, dtype=act_dtype)
        self.in_tok_valid = torch.ones((n_branches, 1), device=device, dtype=torch.float32)
        self.in_pos = torch.ones((1,), device=device, dtype=torch.long)
        self.in_prev_pos = torch.zeros((1,), device=device, dtype=torch.long)
        self.in_kv_start = torch.zeros((n_branches, 1, 1, 1), device=device, dtype=torch.long)
        self.pos_table = torch.arange(max_buf + 1, device=device, dtype=torch.long)
        self.arange_buf = torch.arange(max_buf, device=device, dtype=torch.long)

        if self.has_ep:
            ep_cap = model.memory.episodic.capacity
            self.in_ep_keys: Optional[torch.Tensor] = torch.zeros((n_branches, ep_cap, model.d_model), device=device, dtype=torch.float32)
            self.in_ep_vals: Optional[torch.Tensor] = torch.zeros((n_branches, ep_cap, model.d_model), device=device, dtype=torch.float32)
            self.in_ep_mask: Optional[torch.Tensor] = torch.zeros((n_branches, 1, ep_cap), device=device, dtype=torch.bool)
            self.in_ep_pos: Optional[torch.Tensor] = torch.zeros((n_branches, ep_cap), device=device, dtype=torch.long)
            self.in_ep_tok_pos: Optional[torch.Tensor] = torch.ones((n_branches, 1), device=device, dtype=torch.long)
            self.in_ep_valid: Optional[torch.Tensor] = torch.zeros((n_branches, ep_cap), device=device, dtype=torch.bool)
        else:
            self.in_ep_keys = self.in_ep_vals = self.in_ep_mask = None
            self.in_ep_pos = self.in_ep_tok_pos = self.in_ep_valid = None

        self.k_bufs: List[List[torch.Tensor]] = []
        self.v_bufs: List[List[torch.Tensor]] = []
        self.g_bufs: List[List[torch.Tensor]] = []
        for _ in range(self.n_kv_sets):
            ks, vs, gs = [], [], []
            for _ in self.raw_layers:
                ks.append(torch.zeros((n_branches, c.n_kv_heads, max_buf, model.head_dim), device=device, dtype=act_dtype))
                vs.append(torch.zeros((n_branches, c.n_kv_heads, max_buf, model.head_dim), device=device, dtype=act_dtype))
                gs.append(torch.zeros((n_branches, c.n_heads, max_buf), device=device, dtype=torch.float32))
            self.k_bufs.append(ks)
            self.v_bufs.append(vs)
            self.g_bufs.append(gs)

        self.out_logits = torch.zeros((n_branches, 1, c.vocab_size), device=device, dtype=out_dtype)
        self.out_fp_res = torch.zeros((n_branches,), device=device, dtype=torch.float32)
        self._graph: Optional[Any] = None

        if capture_cuda_graph and device.type == "cuda":
            self._capture()

    def _run_cortex(self) -> None:
        model = self.model
        c = model.cfg
        stream = self.in_stream
        dtype = stream.dtype

        x_stem = stream.unsqueeze(1)
        anc_gain = torch.sigmoid(model.anchor_gate).to(dtype)
        anchors_stem = anc_gain * model.inject_norm(x_stem)
        gains = F.softplus(model.epigenetic_genes + _SOFTPLUS_ONE).to(dtype)

        step_cap = 0 if model.step_emb is None else max(0, min(model.step_emb.shape[0], c.max_train_loops) - 1)
        z = model.loop_norm(x_stem)
        ws_slots = model.workspace.init_state(self.n_branches, 1, dtype) if model.workspace is not None else None
        infi_state = model._infiloop_init(z[:, 0])
        buf_pos = self.arange_buf.view(1, 1, 1, self.max_buf)
        kv_valid = (buf_pos >= self.in_kv_start) & (buf_pos <= self.in_pos)
        residual = z.new_zeros((self.n_branches, 1, 1), dtype=torch.float32)

        for step in range(self.total_loops):
            step_cue = None if model.step_emb is None else model.step_emb[min(step, step_cap)].to(dtype)
            h_base = model.loop_norm(z + anchors_stem if step_cue is None else z + anchors_stem + step_cue)

            if model.workspace is not None and ws_slots is not None:
                h_ws, ws_slots, alive_s, _, _ = model.workspace.step(
                    h_base[:, 0], ws_slots,
                    model.cell_key, model.cell_bias, model.cell_down, model.cell_up, model.cell_ws_proj,
                    gains[:, 2], forced_cell=None, live_mask=None, do_knockout=False,
                )
                h = h_ws.unsqueeze(1)
            else:
                h = h_base
                alive_s = h_base.new_ones((self.n_branches, model.num_cells, 1)) / float(model.num_cells)

            plasmid_w = model._route_plasmids(h_base[:, 0], alive_s) if self.has_plasmids else None
            t_scale, e_gain = model._route_epigenetic_gains(alive_s, gains)
            kv_slot = 0 if self.use_shared_kv else step
            write_kv = (step == 0) or (not self.use_shared_kv)

            for idx, layer in enumerate(self.raw_layers):
                h, _ = layer.forward_static_step(
                    h, self.in_cos, self.in_sin,
                    self.k_bufs[kv_slot][idx], self.v_bufs[kv_slot][idx], self.g_bufs[kv_slot][idx],
                    self.in_pos, self.in_prev_pos, kv_valid,
                    self.in_tok_valid, False, t_scale if layer.is_dam else None, write_kv=write_kv,
                )
                if plasmid_w is not None:
                    h = model._apply_plasmids(h, plasmid_w, idx)

            if self.has_ep and self.in_ep_keys is not None and self.in_ep_vals is not None and self.in_ep_mask is not None:
                ep_delta, _ = model.memory.episodic.read_lsr2(
                    h, self.in_ep_keys, self.in_ep_vals, self.in_ep_mask, ep_gain=e_gain,
                    bank_pos=self.in_ep_pos, tok_pos=self.in_ep_tok_pos, bank_valid=self.in_ep_valid,
                )
                h = h + torch.tanh(model.ep_loop_gate).to(dtype) * ep_delta

            z_cand = model.loop_norm(h)
            if infi_state is not None:
                h_next, infi_state, _ = model._infiloop_update(infi_state, z_cand[:, 0])
                z_new = h_next.unsqueeze(1)
            else:
                z_new = z_cand

            residual = (z_new - z).float().pow(2).mean(dim=-1).add(1e-8).sqrt()
            z = z_new

        y_out = z[:, 0]
        gate = model.out_gate.to(y_out.dtype)
        h_dec = stream + gate * (y_out - stream)
        logits = model.adapter.decode(self.raw_motor(h_dec))
        n_tok = self.in_tok_valid.sum(dim=-1).clamp(min=1.0)
        fp_per_sample = (residual[:, 0] * self.in_tok_valid).sum(dim=-1) / n_tok

        self.out_logits.copy_(logits)
        self.out_fp_res.copy_(fp_per_sample)

    def _capture(self) -> None:
        try:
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
    def load_prefill(self, cache: SOMACache, kv_start: Optional[torch.Tensor] = None) -> None:
        p_len = cache.seq_pos
        if kv_start is None:
            self.in_kv_start.zero_()
        else:
            self.in_kv_start.copy_(kv_start.to(device=self.device, dtype=torch.long).view(self.n_branches, 1, 1, 1))
        for loop_idx, layer_caches in enumerate(cache.loop_caches[: self.n_kv_sets]):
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
        ep_pos: Optional[torch.Tensor] = None,
        ep_tok_pos: Optional[torch.Tensor] = None,
        ep_valid: Optional[torch.Tensor] = None,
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
            if self.in_ep_pos is not None and ep_pos is not None:
                self.in_ep_pos.copy_(ep_pos)
            if self.in_ep_tok_pos is not None and ep_tok_pos is not None:
                self.in_ep_tok_pos.copy_(ep_tok_pos)
            if self.in_ep_valid is not None and ep_valid is not None:
                self.in_ep_valid.copy_(ep_valid)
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
        model.cell_key.data_ptr(),
        model.cell_down.data_ptr(),
        model.cell_up.data_ptr(),
        0 if model.plasmid_down is None else model.plasmid_down.data_ptr(),
        0 if model.plasmid_up is None else model.plasmid_up.data_ptr(),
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
    prompt_rows: Sequence[Sequence[int]],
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
    """Zero-sync-per-token vectorized GPU decoder (resets repetition penalty right at `</THINK>`)."""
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

    rows = [[*p, *([Tok.THINK_ID] if n_forced else [])] for p in prompt_rows]
    max_p = max(len(r) for r in rows)
    min_p = min(len(r) for r in rows)
    if max_p == min_p:
        prefill_inp = torch.tensor(rows, dtype=torch.long, device=device)
        left_pad_t: Optional[torch.Tensor] = None
    else:
        pad_lens = [max_p - len(r) for r in rows]
        prefill_inp = torch.tensor(
            [[Tok.PAD_ID] * pl + r for pl, r in zip(pad_lens, rows)], dtype=torch.long, device=device
        )
        left_pad_t = torch.tensor(pad_lens, dtype=torch.long, device=device)

    last_tok = torch.full((n_branches,), Tok.PAD_ID, dtype=torch.long, device=device)
    cache = None
    runner: Optional[_CortexStaticStepRunner] = None
    delta_cache = None
    ep_cache = None
    engram_cache = None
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
                max_cl = None if use_static_runner else (max_p + max_new_tokens)
                out = model(
                    prefill_inp, loops=total_loops, mem_state=mem_state, forced_cell=forced_cell,
                    init_noise_std=noise, enable_knockout=False, record_trace=False, use_cache=True,
                    max_cache_len=max_cl, left_pad_lens=left_pad_t,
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
                        max_buf = _bucket_cache_len(max_p + max_new_tokens, model.cfg.max_seq_len)
                        runner = _get_static_runner(
                            model, n_branches, total_loops, max_buf, first_lc.k.dtype, out.logits.dtype, device
                        )
                        runner.load_prefill(cache, kv_start=left_pad_t)
                        delta_cache = cache.sensory_delta
                        ep_cache = cache.sensory_ep
                        engram_cache = cache.engram
                        seq_pos = cache.seq_pos
                        cache = None
            elif runner is not None:
                percept = model.perceive(
                    last_tok.unsqueeze(1), None, False, Tok.PAD_ID, Tok.BOS_ID,
                    pos_offset=seq_pos, delta_cache=delta_cache, ep_cache=ep_cache,
                    engram_cache=engram_cache, use_cache=True,
                )
                delta_cache, ep_cache, engram_cache = (
                    percept.memory.delta_cache, percept.memory.ep_cache, percept.engram_cache
                )
                step_logits, fp_res_step = runner.step(
                    percept.stream, percept.cos, percept.sin,
                    percept.ep_key_bank, percept.ep_val_bank, percept.ep_read_mask,
                    percept.tok_valid, seq_pos,
                    ep_pos=percept.ep_bank_pos, ep_tok_pos=percept.ep_tok_pos, ep_valid=percept.ep_bank_valid,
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
            if step > 0:
                logits[:, Tok.THINK_ID] = float("-inf")
            else:
                block_think = in_think | closed_think
                logits[:, Tok.THINK_ID] = torch.where(block_think, float("-inf"), logits[:, Tok.THINK_ID])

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
            recent = torch.where(hit_end_think.unsqueeze(1), neg1_t, recent)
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
    temperatures: Sequence[Optional[float]],
    noise: Union[float, torch.Tensor] = 0.0,
    max_new_tokens: int = 192,
    mem_state: Optional[SOMAState] = None,
    loops: Optional[int] = None,
    top_p: float = 0.90,
    repetition_penalty: float = 1.12,
    no_repeat_ngram: int = 4,
    forced_cell: Optional[int] = None,
    think_mode: str = "auto",
    max_think_tokens: Optional[int] = None,
    stop_ids: Sequence[int] = DEFAULT_STOP_IDS,
    on_token: Optional[TokenCallback] = None,
    use_cache: bool = True,
    fast_rollout: bool = False,
    diversity_prune: bool = False,
    langevin_temp: Optional[Union[float, torch.Tensor]] = None,
    prefill_out: Optional[SOMAOutput] = None,
    breadth_reason: str = "",
) -> Tuple[List[_Branch], Telemetry]:
    if think_mode not in THINK_MODES:
        raise ValueError(f"think_mode must be one of {THINK_MODES}, got {think_mode!r}.")
    room = model.cfg.max_seq_len - len(prompt_ids)
    if room < 2:
        raise ValueError(f"The prompt ({len(prompt_ids)} tokens) leaves no room in a {model.cfg.max_seq_len}-token window.")
    max_new_tokens = min(max_new_tokens, room)
    think_budget = max_new_tokens // 2 if max_think_tokens is None else max_think_tokens

    has_auto_temp = any(t is None for t in temperatures)
    has_learned_temp = getattr(model.adapter, "temp_head", None) is not None
    has_learned_meta = getattr(model, "meta_head", None) is not None
    has_learned_value = getattr(model, "value_head", None) is not None

    kv_cached = (
        use_cache
        and "forward" not in model.__dict__
        and model.cfg.core_arch != "all_selective"
        and not model.cfg.use_slots
    )
    if (
        fast_rollout
        and kv_cached
        and not has_auto_temp
        and on_token is None
        and not diversity_prune
        and langevin_temp is None
    ):
        fixed_temps = [float(t) for t in temperatures if t is not None]
        return (
            _decode_branches_fast(
                model, [prompt_ids] * len(fixed_temps), fixed_temps, noise, max_new_tokens, mem_state, loops,
                top_p, repetition_penalty, forced_cell, think_mode, think_budget, stop_ids,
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
    log_vocab = math.log(max(2, model.cfg.vocab_size))
    temp_mode_str = ("learned" if has_learned_temp else "auto") if has_auto_temp else f"{float(temperatures[0] or 0.0):.2f}"

    if mem_state is not None:
        mem_state = mem_state.detach().to(device).expand(n_branches)

    cache = None
    telemetry = Telemetry(chosen_breadth=n_branches, breadth_reason=breadth_reason, temp_mode=temp_mode_str)
    prune_step = max(8, max_new_tokens // 3)
    allow_think_step0 = True
    was_training = model.training
    model.eval()
    try:
        if n_branches == 1 and on_token is not None:
            for t in branches[0].ids:
                on_token(t, telemetry)
        for step in range(max_new_tokens - n_forced):
            if all(b.finished for b in branches):
                break
            if diversity_prune and n_branches >= 4 and step == prune_step:
                _niche_capped_prune(branches, use_learned_value=has_learned_value, max_per_niche=1, keep_min=2)
                if all(b.finished for b in branches):
                    break

            if kv_cached:
                if step == 0:
                    if prefill_out is not None and n_branches == 1 and n_forced == 0 and prefill_out.cache is not None:
                        out = prefill_out
                    else:
                        inp = torch.tensor([[*prompt_ids, *b.ids] for b in branches], device=device)
                        out = model(
                            inp, loops=loops, mem_state=mem_state, forced_cell=forced_cell,
                            init_noise_std=noise, enable_knockout=False, record_trace=True, use_cache=True,
                            langevin_temp=langevin_temp,
                        )
                    cache = out.cache
                    all_logits = out.logits[:, -1].float()
                    val_step = None if out.value_pred is None else out.value_pred[:, -1].float().tolist()
                else:
                    inp = torch.tensor(
                        [[Tok.PAD_ID if b.finished else b.ids[-1]] for b in branches], device=device
                    )
                    out = model(
                        inp, loops=loops, forced_cell=forced_cell,
                        init_noise_std=noise, enable_knockout=False, cache=cache,
                        langevin_temp=langevin_temp,
                    )
                    cache = out.cache
                    all_logits = out.logits[:, 0].float()
                    val_step = None if out.value_pred is None else out.value_pred[:, 0].float().tolist()
            else:
                width = max(len(b.ids) for b in branches)
                window = torch.tensor(
                    [[*prompt_ids, *b.ids, *([Tok.PAD_ID] * (width - len(b.ids)))] for b in branches], device=device
                )
                out = model(
                    window, loops=loops, mem_state=mem_state, forced_cell=forced_cell,
                    init_noise_std=noise, enable_knockout=False, record_trace=step == 0,
                    langevin_temp=langevin_temp,
                )
                last = torch.tensor([len(prompt_ids) + len(b.ids) - 1 for b in branches], device=device)
                idx_b = torch.arange(n_branches, device=device)
                all_logits = out.logits[idx_b, last].float()
                val_step = None if out.value_pred is None else out.value_pred[idx_b, last].float().tolist()

            if step == 0:
                telemetry = _telemetry(model, out, n_branches, breadth_reason, temp_mode_str)

            log_probs, entropies, varentropy = _uncertainty(all_logits)
            if step == 0 and think_mode == "auto":
                if has_learned_meta and out.meta_logits is not None:
                    # Learned 0.5 boundary (`think_logit > 0`) from SOMA's own meta_head!
                    allow_think_step0 = float(out.meta_logits[0, -1, 0].item()) > 0.0
                else:
                    allow_think_step0 = float(log_probs[0, Tok.THINK_ID].exp().item()) >= 0.35

            residuals = out.fp_residual_per_sample.tolist()
            atp_costs = (
                out.atp_cost_per_sample.tolist() if out.atp_cost_per_sample is not None else [0.0] * n_branches
            )

            for i, b in enumerate(branches):
                if b.finished:
                    continue
                if step >= 1 and val_step is not None:
                    b.record_value(float(val_step[i]))

                after_think = Tok.END_THINK_ID in b.ids
                thinking = (Tok.THINK_ID in b.ids) and (not after_think)
                just_closed_think = bool(b.ids) and b.ids[-1] == Tok.END_THINK_ID

                logits = all_logits[i].clone()
                logits[forbidden] = float("-inf")
                if step == 0 or thinking or just_closed_think:
                    logits[list(stop_set)] = float("-inf")
                if not thinking:
                    logits[Tok.END_THINK_ID] = float("-inf")
                if step > 0 or thinking or after_think:
                    logits[Tok.THINK_ID] = float("-inf")
                elif think_mode == "auto" and not allow_think_step0:
                    logits[Tok.THINK_ID] = float("-inf")

                recent_seq = b.ids[b.ids.index(Tok.END_THINK_ID) + 1 :] if after_think else b.ids
                _penalize_repetition(logits, recent_seq[-48:], repetition_penalty)
                if no_repeat_ngram >= 2 and not thinking:
                    _block_repeat_ngrams(logits, recent_seq, no_repeat_ngram)

                if thinking and len(b.ids) - b.ids.index(Tok.THINK_ID) > think_budget:
                    token = Tok.END_THINK_ID
                else:
                    t_spec = temperatures[i]
                    if t_spec is None:
                        if has_learned_temp:
                            # v8.2: logits are already calibrated per-token by `adapter.temp_head`!
                            # Branch 0 stays greedy MAP during/after <THINK> when multi-branch; else pure T=1.0.
                            step_temp = 0.0 if (n_branches > 1 and i == 0 and (thinking or after_think)) else 1.0
                        else:
                            step_temp = _legacy_adaptive_temperature(
                                float(entropies[i]) / log_vocab,
                                float(varentropy[i]),
                                thinking=thinking,
                                after_think=after_think,
                                branch_idx=i,
                                n_branches=n_branches,
                            )
                    else:
                        step_temp = float(t_spec)
                    token = _sample(logits, step_temp, top_p)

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
def _probe_auto_breadth(
    model: SOMAOrganism,
    prompt_ids: Sequence[int],
    mem_state: Optional[SOMAState],
    loops: Optional[int],
    forced_cell: Optional[int],
    think_mode: str,
    use_cache: bool,
) -> Tuple[int, str, Optional[SOMAOutput]]:
    """Run 1 fast prefill probe (~5ms) to choose breadth in {1, 2, 4}.

    - SOMA v8.2 (`model.meta_head` present): reads SOMA's own learned `meta_head` directly (`argmax` over `{1, 2, 4}`
      and `think_logit > 0`), with ZERO external thresholds!
    - SOMA v8.1 fallback: uses intrinsic `p_think` / `fp_0` / `ve_0` signals.
    When `chosen_breadth == 1`, returns `prefill_out` so `_decode_branches` reuses it with 0ms waste.
    """
    if think_mode == "on":
        return 4, "auto:think=on", None

    device = next(model.parameters()).device
    kv_cached = (
        use_cache
        and "forward" not in model.__dict__
        and model.cfg.core_arch != "all_selective"
        and not model.cfg.use_slots
    )
    was_training = model.training
    model.eval()
    try:
        inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        ms = None if mem_state is None else mem_state.detach().to(device)
        out = model(
            inp, loops=loops, mem_state=ms, forced_cell=forced_cell,
            init_noise_std=0.0, enable_knockout=False, record_trace=True, use_cache=kv_cached,
            langevin_temp=0.0,
        )
    finally:
        model.train(was_training)

    # SOMA v8.2: 100% learned Metacognitive Controller (`meta_head`) — zero hardcoded thresholds!
    if model.meta_head is not None and out.meta_logits is not None:
        meta_last = out.meta_logits[0, -1].float()
        think_logit = float(meta_last[0].item())
        p_meta_think = 0.0 if think_mode == "off" else float(torch.sigmoid(meta_last[0]).item())
        tier = int(meta_last[1:4].argmax().item())
        chosen = _BREADTH_TIERS[tier]
        if think_mode == "off" and chosen == 4:
            chosen = 2
        if chosen == 1:
            return 1, f"meta:fast(t={p_meta_think:.0%})", (out if kv_cached else None)
        tag = f"meta:t={p_meta_think:.0%}" if think_logit > 0.0 else f"meta:hard(t={p_meta_think:.0%})"
        return chosen, tag, None

    # Legacy v8.1 fallback (when loading older checkpoints without `meta_head`)
    last_logits = out.logits[:, -1].float()
    log_p, _, ve = _uncertainty(last_logits)
    p_think = 0.0 if think_mode == "off" else float(log_p[0, Tok.THINK_ID].exp().item())
    ve_0 = float(ve[0].item())
    fp_0 = float(out.fp_residual_per_sample[0].item())

    if p_think >= 0.50:
        return 4, f"auto:think={p_think:.0%}", None
    if fp_0 >= 0.08:
        return 4, f"auto:fp={fp_0:.3f}", None
    if p_think >= 0.35:
        return 2, f"auto:think={p_think:.0%}", None
    if fp_0 >= 0.045:
        return 2, f"auto:fp={fp_0:.3f}", None
    return 1, f"auto:fast(ve={ve_0:.1f})", (out if kv_cached else None)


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
    if not temperatures:
        return []
    use_val = getattr(model, "value_head", None) is not None and not fast_rollout
    branches, telemetry = _decode_branches(
        model, prompt_ids, list(temperatures), 0.0, max_new_tokens, mem_state, loops, top_p,
        repetition_penalty, 0, forced_cell, think_mode, max_think_tokens, stop_ids, None,
        use_cache=use_cache, fast_rollout=fast_rollout,
    )
    typical = float(torch.tensor([len(b.ids) for b in branches], dtype=torch.float32).median())
    return [
        Generation(
            gen_ids=b.ids,
            ended_naturally=b.finished and not b.pruned,
            fp_residual=b.residual / max(b.steps, 1),
            score=b.score(typical, use_learned_value=use_val),
            telemetry=telemetry,
            atp_cost=b.atp_cost / max(b.steps, 1),
        )
        for b in branches
    ]


@torch.no_grad()
def generate_multi_prompt(
    model: SOMAOrganism,
    prompts: Sequence[Sequence[int]],
    max_new_tokens: int = 192,
    mem_states: Optional[Sequence[Optional[SOMAState]]] = None,
    loops: Optional[int] = None,
    temperature: float = 0.0,
    top_p: float = 0.90,
    repetition_penalty: float = 1.08,
    forced_cell: Optional[int] = None,
    think_mode: str = "auto",
    max_think_tokens: Optional[int] = None,
    stop_ids: Sequence[int] = DEFAULT_STOP_IDS,
    use_cache: bool = True,
) -> List[Generation]:
    """Decode `len(prompts)` distinct prompts in ONE batched CUDA-Graph pass using exact left-padding."""
    if not prompts:
        return []
    if len(prompts) == 1:
        ms = None if mem_states is None else mem_states[0]
        return generate_batch(
            model, prompts[0], [temperature], max_new_tokens=max_new_tokens, mem_state=ms, loops=loops,
            top_p=top_p, repetition_penalty=repetition_penalty, forced_cell=forced_cell,
            think_mode=think_mode, max_think_tokens=max_think_tokens, stop_ids=stop_ids, use_cache=use_cache,
        )

    max_p = max(len(p) for p in prompts)
    room = model.cfg.max_seq_len - max_p
    can_stack_mem = (
        mem_states is None
        or all(s is None for s in mem_states)
        or all(s is not None for s in mem_states)
    )
    can_fast = (
        use_cache
        and room >= 4
        and can_stack_mem
        and _can_use_static_runner(model, 0.0, forced_cell)
    )
    if not can_fast:
        out_list: List[Generation] = []
        for idx, p in enumerate(prompts):
            ms = None if mem_states is None else mem_states[idx]
            out_list.append(
                generate_batch(
                    model, p, [temperature], max_new_tokens=max_new_tokens, mem_state=ms, loops=loops,
                    top_p=top_p, repetition_penalty=repetition_penalty, forced_cell=forced_cell,
                    think_mode=think_mode, max_think_tokens=max_think_tokens, stop_ids=stop_ids, use_cache=use_cache,
                )[0]
            )
        return out_list

    budget = min(max_new_tokens, room)
    think_budget = budget // 2 if max_think_tokens is None else min(max_think_tokens, budget)
    device = next(model.parameters()).device
    stacked_mem: Optional[SOMAState] = None
    if mem_states is not None and all(s is not None for s in mem_states):
        stacked_mem = SOMAState.stack([s.detach().to(device) for s in mem_states if s is not None])

    branches = _decode_branches_fast(
        model, prompts, [temperature] * len(prompts), 0.0, budget, stacked_mem, loops,
        top_p, repetition_penalty, forced_cell, think_mode, think_budget, stop_ids,
    )
    typical = float(torch.tensor([len(b.ids) for b in branches], dtype=torch.float32).median())
    return [
        Generation(
            gen_ids=b.ids,
            ended_naturally=b.finished and not b.pruned,
            fp_residual=b.residual / max(b.steps, 1),
            score=b.score(typical),
            telemetry=Telemetry(),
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
    breadth: Union[int, str] = "auto",
    temperature: Union[float, str, None] = "auto",
    top_p: float = 0.90,
    repetition_penalty: float = 1.12,
    no_repeat_ngram: int = 4,
    forced_cell: Optional[int] = None,
    think_mode: str = "auto",
    max_think_tokens: Optional[int] = None,
    stop_ids: Sequence[int] = DEFAULT_STOP_IDS,
    on_token: Optional[TokenCallback] = None,
    use_cache: bool = True,
    langevin_temp: Optional[float] = None,
) -> Generation:
    """Generate one reply using SOMA v8.2's internal learned `meta_head`, `temp_head`, `value_head` & `langevin_sigma`."""
    device = next(model.parameters()).device
    use_self_cal = bool(model.cfg.use_self_calibration)
    use_val = getattr(model, "value_head", None) is not None

    prefill_out: Optional[SOMAOutput] = None
    breadth_reason = ""
    if isinstance(breadth, str):
        is_auto_b = breadth.strip().lower() == "auto"
        n_breadth = 0 if is_auto_b else int(breadth)
    else:
        n_breadth = int(breadth)
        is_auto_b = n_breadth <= 0

    if is_auto_b:
        n_breadth, breadth_reason, prefill_out = _probe_auto_breadth(
            model, prompt_ids, mem_state, loops, forced_cell, think_mode, use_cache
        )
    else:
        n_breadth = max(1, min(n_breadth, 8))

    if temperature is None or (isinstance(temperature, str) and temperature.strip().lower() == "auto"):
        temp_list: List[Optional[float]] = [None] * n_breadth
    else:
        t_val = float(temperature)
        temp_list = [None] * n_breadth if t_val < 0.0 else [t_val] * n_breadth

    noise: Union[float, torch.Tensor] = 0.0
    l_temp: Optional[Union[float, torch.Tensor]] = langevin_temp
    if n_breadth > 1:
        if use_self_cal and model.cfg.use_stochastic_loops:
            # v8.2: 100% learned heteroscedastic Langevin exploration (no hardcoded external noise!)
            noise = 0.0
            if l_temp is None:
                l_temp = torch.ones((n_breadth,), device=device)
                l_temp[0] = 0.0
        else:
            noise = torch.full((n_breadth,), _BREADTH_NOISE_LEGACY, device=device)
            noise[0] = 0.0
            if l_temp is None and model.cfg.use_stochastic_loops:
                l_temp = torch.ones((n_breadth,), device=device)
                l_temp[0] = 0.0

    branches, telemetry = _decode_branches(
        model, prompt_ids, temp_list, noise, max_new_tokens, mem_state, loops, top_p,
        repetition_penalty, no_repeat_ngram, forced_cell, think_mode, max_think_tokens, stop_ids,
        on_token if n_breadth == 1 else None, use_cache=use_cache, diversity_prune=(n_breadth >= 4),
        langevin_temp=l_temp, prefill_out=prefill_out, breadth_reason=breadth_reason,
    )

    candidates = [b for b in branches if not b.pruned] or branches
    typical = float(torch.tensor([len(b.ids) for b in candidates], dtype=torch.float32).median())
    scores = [b.score(typical, use_learned_value=use_val) for b in candidates]
    best = max(range(len(candidates)), key=scores.__getitem__)
    winner = candidates[best]
    if n_breadth > 1 and on_token is not None:
        for t in winner.ids:
            on_token(t, telemetry)
    return Generation(
        gen_ids=winner.ids,
        ended_naturally=winner.finished and not winner.pruned,
        fp_residual=winner.residual / max(winner.steps, 1),
        score=scores[best],
        telemetry=telemetry,
        atp_cost=winner.atp_cost / max(winner.steps, 1),
    )


class ResponseScore(NamedTuple):
    mean_logprob: torch.Tensor
    sum_logprob: torch.Tensor
    entropy: torch.Tensor
    token_logprob: torch.Tensor
    mask: torch.Tensor
    alive_weights: Optional[torch.Tensor] = None
    diff_loss: Optional[torch.Tensor] = None
    dam_sparsity_loss: Optional[torch.Tensor] = None
    per_token_ce: Optional[torch.Tensor] = None
    meta_logits: Optional[torch.Tensor] = None
    value_pred: Optional[torch.Tensor] = None
    plasmid_weights: Optional[torch.Tensor] = None     # (B, K, M, T-1) orbiting plasmid routing (for RL-ATP)


def score_responses(
    model: SOMAOrganism,
    full_ids: torch.Tensor,
    prompt_lens: torch.Tensor,
    pad_id: int = 0,
    loops: Optional[int] = None,
    mem_state: Optional[SOMAState] = None,
    compute_entropy: bool = True,
) -> ResponseScore:
    inputs, targets = full_ids[:, :-1], full_ids[:, 1:]
    out = model(
        inputs, loops=loops, mem_state=mem_state, init_noise_std=0.0, enable_knockout=False, pad_id=pad_id,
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
        out.alive_weights, out.diff_loss, out.dam_sparsity_loss, (-token_lp).detach(),
        out.meta_logits, out.value_pred, out.plasmid_weights,
    )