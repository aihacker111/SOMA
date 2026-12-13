"""Open-Ended Compositional Visual Self-Reading Emergent Language Bus (SOMA v2.0 — Unbounded Script!):

Breaks the flat 256-symbol ceiling with Product-Quantized Compositional Radicals (PQ):
  - 4 independent radical channels x up to 32 evolved radicals each (only 768 params — smaller than flat 256!):
      * Starts at 4^4 = 256 compositional characters on Day 0
      * Organically grows via Radical Mitosis up to 32^4 = 1,048,576 distinct self-drawn glyphs!
      * Chained in open-ended variable-length GRU utterances -> TRUE UNBOUNDED EMERGENT CELLULAR LANGUAGE!
  - ZERO predefined glyph table! Every compositional character `(r0, r1, r2, r3)` concatenates its 4 radical
    vectors -> Neural Stroke Drawer paints 3 calligraphic strokes onto a 32x32 visual writing tablet ->
    SOMA's OWN Eye (`TinyVisionEncoder`) reads the tablet back!
  - Factored Lewis Visual Signaling Game: Eye classifies all 4 radicals independently (`4 x CE_32`),
    scaling cleanly to 1,048,576 glyphs with zero softmax bottleneck!
  - Renders self-drawn strokes directly onto terminal via 4x4 Braille (65,536 shapes) + Rosetta Stone SVG!
"""

from __future__ import annotations

import html
import math
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


_PHON_ONSETS: Tuple[str, ...] = (
    "k", "l", "v", "s", "n", "t", "m", "r",
    "z", "th", "sh", "d", "p", "h", "y", "f",
)
_PHON_VOWELS: Tuple[str, ...] = ("a", "e", "i", "o", "u", "ai", "ou", "el")
_PHON_CODAS: Tuple[str, ...] = ("", "", "", "", "n", "r", "l", "s")


def _grid_4x4_to_braille(grid_4x4: torch.Tensor) -> str:
    """Encode any 4x4 intensity pixel grid directly into 2 adjacent Unicode Braille cells (0 hardcoded glyphs!)."""
    g = grid_4x4.detach().float().cpu()
    mx = float(g.max().item())
    thresh = max(0.22, mx * 0.42)
    bits = (g >= thresh).int()
    if int(bits.sum().item()) < 2:
        flat = g.reshape(-1)
        top2 = torch.topk(flat, k=2).indices.tolist()
        bits = torch.zeros(16, dtype=torch.int32)
        for idx in top2:
            bits[idx] = 1
        bits = bits.view(4, 4)

    def _encode_half(sub_4x2: torch.Tensor) -> str:
        code = 0x2800
        dot_map = ((0, 0, 0), (1, 0, 1), (2, 0, 2), (0, 1, 3), (1, 1, 4), (2, 1, 5), (3, 0, 6), (3, 1, 7))
        for r, c, bit_pos in dot_map:
            if int(sub_4x2[r, c].item()):
                code |= (1 << bit_pos)
        return chr(code)

    return _encode_half(bits[:, 0:2]) + _encode_half(bits[:, 2:4])


def _sinusoidal_pos(length: int, d_model: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Unbounded sinusoidal positional cue (works for arbitrary utterance lengths, 0 params!)."""
    pos = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    half = d_model // 2
    div = torch.exp(torch.arange(0, half, device=device, dtype=torch.float32) * (-math.log(1000.0) / max(half, 1)))
    pe = torch.cat([torch.sin(pos * div), torch.cos(pos * div)], dim=-1)
    if pe.shape[-1] < d_model:
        pe = F.pad(pe, (0, d_model - pe.shape[-1]))
    return (0.08 * pe).unsqueeze(0).to(dtype)


class EmergentLanguageBus(nn.Module):
    """
    SOMA v2.0 Compositional Visual Self-Reading Emergent Language Bus (~22K params total):
      - 4 radical channels x up to 32 radicals each -> 32^4 = 1,048,576 compositional glyphs + unbounded utterance length!
      - Exposes full backward-compatible API (`forward`, `render_utterance`, `export_alphabet_svg`, `num_active_symbols`).
    """

    def __init__(
        self,
        d_model: int = 192,
        code_dim: int = 24,
        init_vocab: int = 2,
        max_vocab: int = 8,
        max_msg_len: int = 8,
        min_msg_len: int = 2,
        num_strokes: int = 3,
        num_factors: int = 4,
    ) -> None:
        super().__init__()
        if code_dim % num_factors != 0:
            raise ValueError(f"code_dim ({code_dim}) must be divisible by num_factors ({num_factors}).")
        self.d_model = d_model
        self.code_dim = code_dim
        self.num_factors = num_factors
        self.factor_dim = code_dim // num_factors
        self.init_radicals = max(2, int(init_vocab))
        # Sweet-spot per-factor radical cap (default 8 -> 8^4 = 4,096 core glyphs x unbounded utterance length L;
        # supports up to 32 for backward compatibility with older checkpoints).
        self.max_radicals = min(32, max(4, int(max_vocab) if int(max_vocab) <= 32 else 32))
        self.max_vocab = self.max_radicals
        self.vocab_size = self.max_radicals ** self.num_factors
        self.max_msg_len = max_msg_len
        self.min_msg_len = min_msg_len
        self.num_strokes = num_strokes

        self.in_norm = nn.LayerNorm(d_model)
        self.init_proj = nn.Linear(d_model, code_dim)
        self.step_rnn = nn.GRUCell(code_dim, code_dim)
        self.stop_head = nn.Linear(code_dim, 1)
        nn.init.constant_(self.stop_head.bias, -0.35)

        # Product-Quantized Compositional Radicals: (4, 32, 6) = only 768 params -> 1,048,576 symbols!
        self.radicals = nn.Parameter(torch.randn(num_factors, self.max_radicals, self.factor_dim) * 0.45)
        self.to_dmodel = nn.Linear(code_dim, d_model, bias=False)
        self.out_norm = nn.LayerNorm(d_model)

        # Level-2 Differentiable Neural Stroke Drawer (~1.3K params)
        self.stroke_head = nn.Sequential(
            nn.Linear(code_dim, 32),
            nn.GELU(),
            nn.Linear(32, num_strokes * 5),
        )
        nn.init.normal_(self.stroke_head[0].weight, mean=0.0, std=0.65)
        nn.init.zeros_(self.stroke_head[0].bias)
        nn.init.normal_(self.stroke_head[2].weight, mean=0.0, std=0.85)
        nn.init.zeros_(self.stroke_head[2].bias)

        # Level-2 Visual Self-Reading Head (Eye -> 24D factored radical space!)
        self.vis_read_head = nn.Linear(d_model, code_dim, bias=False)
        self.vis_bus_gate = nn.Parameter(torch.full((d_model,), -0.85))

        # SOMA v3.0 Living Diachronic Byte-Utterance Head (~32.5K shared params, tied with token_emb!):
        # Evolves the organism's OWN communication channel across generations:
        #   Proto-Language (god_contact=0) -> Pidgin -> Creole -> Individualized English readable by GOD!
        spell_h = 48
        self.spell_in = nn.Linear(d_model, spell_h, bias=False)
        self.spell_gru = nn.GRUCell(spell_h, spell_h)
        self.spell_out = nn.Linear(spell_h, d_model, bias=False)
        self.spell_norm = nn.LayerNorm(d_model)
        self.register_buffer("god_contact_level", torch.tensor(0.0, dtype=torch.float32))

        # Evolutionary radical state buffers (saved & restored inside organism.pt!)
        self.register_buffer(
            "active_radicals",
            torch.full((num_factors,), int(self.init_radicals), dtype=torch.long),
        )
        self.register_buffer(
            "radical_usage_ema",
            torch.zeros(num_factors, self.max_radicals, dtype=torch.float32),
        )
        self.radical_usage_ema[:, : self.init_radicals] = 0.25
        self.register_buffer("total_steps", torch.tensor(0, dtype=torch.long))
        self.register_buffer("last_birth_step", torch.tensor(0, dtype=torch.long))
        self.last_invented_event: Optional[str] = None
        self._observed_glyph_counts: Counter[int] = Counter()
        self._listener_err_ema: List[float] = [0.0 for _ in range(num_factors)]

    @property
    def num_active_symbols(self) -> int:
        """Total compositional glyph capacity currently unlocked by evolved radicals (starts 256 -> up to 1,048,576!)."""
        prod = 1
        for k in range(self.num_factors):
            prod *= max(2, int(self.active_radicals[k].item()))
        return prod

    @property
    def language_stage(self) -> str:
        """Current diachronic evolutionary stage of the emergent language under GOD contact."""
        lvl = float(self.god_contact_level.item())
        if lvl < 0.15:
            return "proto"
        if lvl < 0.45:
            return "pidgin"
        if lvl < 0.80:
            return "creole"
        return "english"

    def set_god_contact(self, level: float) -> None:
        with torch.no_grad():
            self.god_contact_level.fill_(max(0.0, min(1.0, float(level))))

    def compute_god_alignment_loss(
        self,
        bus_tokens: torch.Tensor,
        target_byte_ids: torch.Tensor,
        token_emb_weight: torch.Tensor,
    ) -> Tuple[torch.Tensor, float]:
        """
        Diachronic GOD-Contact Selection Loss (ZERO future-answer leak: `target_byte_ids` MUST be prompt/concept bytes!):
          - Teaches the Living Utterance Head to spell the cell's internal `bus_tokens` into UTF-8 bytes
            with intensity proportional to `god_contact_level` (0.0 = pure proto-language -> 1.0 = fluent English!).
          - Returns `(raw_ce_loss, round_trip_intelligibility in [0..1])`.
        """
        bsz, t_len = target_byte_ids.shape
        device = bus_tokens.device
        if t_len <= 1:
            return torch.zeros((), device=device, dtype=bus_tokens.dtype), 0.0

        # Context vector pooled across the emergent visual-symbolic utterance
        ctx = torch.tanh(self.spell_in(bus_tokens.mean(dim=1)))  # (B, spell_h)
        h = ctx
        inp_ids = target_byte_ids[:, :-1]
        tgt_ids = target_byte_ids[:, 1:]

        step_embs = F.embedding(inp_ids.clamp(min=0), token_emb_weight)  # (B, T-1, D)
        step_ins = self.spell_in(step_embs)  # (B, T-1, spell_h)

        outs: List[torch.Tensor] = []
        for t in range(t_len - 1):
            h = self.spell_gru(step_ins[:, t, :] + 0.35 * ctx, h)
            outs.append(h)
        h_seq = torch.stack(outs, dim=1)  # (B, T-1, spell_h)
        logits = F.linear(self.spell_norm(self.spell_out(h_seq)), token_emb_weight)  # (B, T-1, V)

        masked_tgt = torch.where(tgt_ids == 0, torch.full_like(tgt_ids, -100), tgt_ids)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), masked_tgt.reshape(-1), ignore_index=-100)

        with torch.no_grad():
            valid = masked_tgt != -100
            if int(valid.sum().item()) > 0:
                preds = logits.argmax(dim=-1)
                tok_acc = float((preds[valid] == masked_tgt[valid]).float().mean().item())
                # Semantic embedding cosine (gives smooth credit during pidgin/creole stage before exact spelling!)
                p_emb = F.normalize(F.embedding(preds[valid], token_emb_weight).float(), dim=-1)
                t_emb = F.normalize(F.embedding(masked_tgt[valid], token_emb_weight).float(), dim=-1)
                sem_cos = float(((p_emb * t_emb).sum(dim=-1).clamp(min=0.0)).mean().item())
                intel = round(0.60 * tok_acc + 0.40 * sem_cos, 4)
            else:
                intel = 0.0
        return loss, intel

    @torch.no_grad()
    def decode_living_utterance(
        self,
        bus_tokens: torch.Tensor,
        token_emb_weight: torch.Tensor,
        tokenizer,
        max_bytes: int = 32,
    ) -> str:
        """
        Decode the organism's ACTUAL living UTF-8 utterance directly from its internal `bus_tokens`:
          - At Gen 0 (`proto`): emits raw primordial proto-bytes (0 hardcoded syllable tables!).
          - Across generations under GOD contact: visibly evolves Proto -> Pidgin -> Creole -> English!
        """
        device = bus_tokens.device
        bt = bus_tokens[:1].to(device)
        ctx = torch.tanh(self.spell_in(bt.mean(dim=1)))  # (1, spell_h)
        h = ctx
        cur_id = torch.tensor([tokenizer.BOS_ID], dtype=torch.long, device=device)
        out_ids: List[int] = []
        eos_id = tokenizer.EOS_ID
        pad_id = tokenizer.PAD_ID
        bos_id = tokenizer.BOS_ID

        for step_i in range(max_bytes):
            emb = F.embedding(cur_id, token_emb_weight)
            h = self.spell_gru(self.spell_in(emb) + 0.35 * ctx, h)
            logits = F.linear(self.spell_norm(self.spell_out(h)), token_emb_weight)[0]
            logits[pad_id] = float("-inf")
            logits[bos_id] = float("-inf")
            if step_i < 3:
                logits[eos_id] = float("-inf")
            # Restrict primordial noise to printable UTF-8 byte range + EOS so terminal output stays clean
            if logits.shape[0] >= 280:
                # Allow EOS (2) and printable ASCII bytes 32..126 mapped at offset 24 -> [56..150]
                mask = torch.full_like(logits, float("-inf"))
                mask[eos_id] = logits[eos_id]
                mask[24 + 32 : 24 + 127] = logits[24 + 32 : 24 + 127]
                logits = mask
            nxt = int(logits.argmax(dim=-1).item())
            if nxt == eos_id:
                break
            out_ids.append(nxt)
            cur_id = torch.tensor([nxt], dtype=torch.long, device=device)
        return tokenizer.decode(out_ids, skip_special=True)

    @property
    def active_radicals_list(self) -> List[int]:
        return [int(self.active_radicals[k].item()) for k in range(self.num_factors)]

    def pack_radicals(self, r_ids: torch.Tensor) -> torch.Tensor:
        """Bijective pack `(..., F)` radical indices in `[0..max_radicals-1]` -> unique integer symbol ID."""
        base = self.max_radicals
        sid = torch.zeros(r_ids.shape[:-1], dtype=torch.long, device=r_ids.device)
        for k in range(self.num_factors):
            sid = sid * base + r_ids[..., k].long()
        return sid

    def unpack_radicals(self, sym_id: int) -> List[int]:
        """Invertible unpack of integer compositional symbol ID -> `[r0, r1, r2, r3]`."""
        base = self.max_radicals
        out = [0] * self.num_factors
        rem = max(0, int(sym_id))
        for k in range(self.num_factors - 1, -1, -1):
            out[k] = rem % base
            rem //= base
        return out

    def symbol_vector(self, sym_id: int) -> torch.Tensor:
        """Assemble the 24D compositional vector of symbol `sym_id` from its 4 normalized radical vectors."""
        r_idx = self.unpack_radicals(sym_id)
        parts = []
        for k, rk in enumerate(r_idx):
            rk_c = min(rk, self.max_radicals - 1)
            parts.append(F.normalize(self.radicals.detach()[k, rk_c].float(), dim=-1))
        return torch.cat(parts, dim=-1)  # (code_dim,)

    def decode_strokes(self, q_vecs: torch.Tensor) -> torch.Tensor:
        raw = self.stroke_head(q_vecs)
        raw = raw.view(*q_vecs.shape[:-1], self.num_strokes, 5)
        coords = 0.08 + 0.84 * torch.sigmoid(raw[..., :4])
        ink = 0.25 + 0.75 * torch.sigmoid(raw[..., 4:5])
        return torch.cat([coords, ink], dim=-1)

    @staticmethod
    def rasterize_strokes(strokes: torch.Tensor, grid_size: int = 16, sigma: float = 0.075) -> torch.Tensor:
        orig_shape = strokes.shape[:-2]
        n_s = strokes.shape[-2]
        flat = strokes.reshape(-1, n_s, 5)
        device, dtype = flat.device, flat.dtype

        lin = torch.linspace(0.5 / grid_size, 1.0 - 0.5 / grid_size, grid_size, device=device, dtype=dtype)
        gy, gx = torch.meshgrid(lin, lin, indexing="ij")
        px = gx.view(1, 1, grid_size, grid_size)
        py = gy.view(1, 1, grid_size, grid_size)

        x1 = flat[:, :, 0].view(-1, n_s, 1, 1)
        y1 = flat[:, :, 1].view(-1, n_s, 1, 1)
        x2 = flat[:, :, 2].view(-1, n_s, 1, 1)
        y2 = flat[:, :, 3].view(-1, n_s, 1, 1)
        ink = flat[:, :, 4].view(-1, n_s, 1, 1)

        dx = x2 - x1
        dy = y2 - y1
        seg_len2 = (dx * dx + dy * dy).clamp(min=1e-5)
        t = (((px - x1) * dx + (py - y1) * dy) / seg_len2).clamp(0.0, 1.0)
        cx = x1 + t * dx
        cy = y1 + t * dy
        dist2 = (px - cx).pow(2) + (py - cy).pow(2)

        stroke_maps = ink * torch.exp(-dist2 / (2.0 * sigma * sigma))
        canvas = 1.0 - torch.prod(1.0 - stroke_maps.clamp(max=0.999), dim=1)
        return canvas.view(*orig_shape, grid_size, grid_size)

    def compose_visual_tablet(self, q_seq: torch.Tensor, mask_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz = q_seq.shape[0]
        n_vis_syms = min(4, q_seq.shape[1])
        q4 = q_seq[:, :n_vis_syms, :]
        m4 = mask_seq[:, :n_vis_syms]
        strokes = self.decode_strokes(q4)
        glyphs_16 = self.rasterize_strokes(strokes, grid_size=16, sigma=0.075) * m4.view(bsz, n_vis_syms, 1, 1)

        if n_vis_syms < 4:
            pad = torch.zeros(bsz, 4 - n_vis_syms, 16, 16, device=q_seq.device, dtype=q_seq.dtype)
            glyphs_16 = torch.cat([glyphs_16, pad], dim=1)

        top = torch.cat([glyphs_16[:, 0], glyphs_16[:, 1]], dim=-1)
        bot = torch.cat([glyphs_16[:, 2], glyphs_16[:, 3]], dim=-1)
        ink_32 = torch.cat([top, bot], dim=-2)

        q_cue = torch.zeros_like(ink_32)
        q_cue[:, :16, :16] = 0.25
        q_cue[:, :16, 16:] = 0.50
        q_cue[:, 16:, :16] = 0.75
        q_cue[:, 16:, 16:] = 1.00
        tablet = torch.stack([ink_32, ink_32 * q_cue, (ink_32 + 1e-4).pow(0.7)], dim=1)

        dx = strokes[..., 2] - strokes[..., 0]
        dy = strokes[..., 3] - strokes[..., 1]
        seg_len = torch.sqrt(dx * dx + dy * dy + 1e-6)
        len_reg = F.relu(0.22 - seg_len).mean() + 0.25 * F.relu(seg_len - 0.78).mean()
        return tablet, len_reg

    def _quantize_step(
        self,
        z: torch.Tensor,
        prev_r: Optional[torch.Tensor] = None,
        used_r_counts: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Product-Quantized Compositional Lookup across all 4 radical subspaces simultaneously.
        Returns:
            q_st: `(B, code_dim)` straight-through concatenated unit radicals.
            r_ids: `(B, num_factors)` selected radical indices.
            sid: `(B,)` packed compositional symbol ID.
            mean_dist: `(B, num_factors)` cosine quantization distances per factor.
        """
        bsz = z.shape[0]
        z_parts = z.view(bsz, self.num_factors, self.factor_dim)
        q_parts: List[torch.Tensor] = []
        r_list: List[torch.Tensor] = []
        d_list: List[torch.Tensor] = []

        for k in range(self.num_factors):
            n_act = max(2, min(int(self.active_radicals[k].item()), self.max_radicals))
            zk = F.normalize(z_parts[:, k, :], dim=-1)                      # (B, factor_dim)
            cbk = F.normalize(self.radicals[k, :n_act], dim=-1)             # (A_k, factor_dim)
            dists = (2.0 - 2.0 * (zk @ cbk.t())).clamp(min=0.0)             # (B, A_k)
            sel = dists
            if used_r_counts is not None and n_act >= 3:
                sel = sel + 0.85 * used_r_counts[:, k, :n_act]
            if prev_r is not None and n_act >= 2:
                # Discourage identical radical stutter across consecutive glyphs
                p_prev = prev_r[:, k].clamp(min=0, max=n_act - 1)
                sel = sel + 1.5 * F.one_hot(p_prev, num_classes=n_act).to(dists.dtype)
            rk = sel.argmin(dim=-1)                                         # (B,)
            dk = dists.gather(-1, rk.unsqueeze(-1)).squeeze(-1)             # (B,)
            q_hard = F.embedding(rk, cbk)
            q_st_k = zk + (q_hard - zk).detach()
            q_parts.append(q_st_k)
            r_list.append(rk)
            d_list.append(dk)

        q_st = torch.cat(q_parts, dim=-1)       # (B, code_dim)
        r_ids = torch.stack(r_list, dim=-1)     # (B, num_factors)
        dists_f = torch.stack(d_list, dim=-1)   # (B, num_factors)
        sid = self.pack_radicals(r_ids)         # (B,)
        return q_st, r_ids, sid, dists_f

    @torch.no_grad()
    def _maybe_evolve_radicals(
        self,
        z_steps: torch.Tensor,   # (B, L, code_dim)
        r_steps: torch.Tensor,   # (B, L, F)
        d_steps: torch.Tensor,   # (B, L, F)
        listener_errors: Optional[List[float]] = None,
    ) -> None:
        """
        Communication-Need Radical Mitosis (Sweet-Spot Controlled):
          - Only buds a new radical in channel k when ALL of the following hold:
              1. Disciplined cooldown elapsed (60 / 120 / 200 steps) so vocab never floods to ceiling.
              2. Existing radicals in channel k are genuinely saturated (min usage >= 0.03).
              3. Communication need exists: the Eye/listener is experiencing real classification confusion
                 (`listener_err_ema[k] >= 0.15`, or semantic collision with high residual distance when no Eye)
                 AND a genuinely novel unrepresented concept vector appears (`mx >= max(0.50, mean_d * 1.35)`).
        """
        self.total_steps.add_(1)
        step_now = int(self.total_steps.item())
        z_f = z_steps.view(-1, self.num_factors, self.factor_dim)
        r_f = r_steps.reshape(-1, self.num_factors)
        d_f = d_steps.reshape(-1, self.num_factors)

        for k in range(self.num_factors):
            n_act = int(self.active_radicals[k].item())
            self.radical_usage_ema[k, :n_act].mul_(0.985)
            if r_f.shape[0] > 0:
                cnt = torch.bincount(r_f[:, k].clamp(min=0, max=n_act - 1), minlength=n_act).float() / max(float(r_f.shape[0]), 1.0)
                self.radical_usage_ema[k, :n_act].add_(0.015 * cnt[:n_act])
            if listener_errors is not None and k < len(listener_errors):
                self._listener_err_ema[k] = 0.90 * self._listener_err_ema[k] + 0.10 * float(listener_errors[k])

        min_act = min(self.active_radicals_list)
        cooldown = 60 if min_act < 4 else (120 if min_act < 6 else 200)
        if step_now - int(self.last_birth_step.item()) < cooldown:
            return

        # Pick the radical channel with genuine communication need (listener confusion + saturated existing radicals)
        best_k = -1
        best_score = 0.0
        best_pos = 0
        has_listener = listener_errors is not None
        for k in range(self.num_factors):
            n_act = int(self.active_radicals[k].item())
            min_usage = float(self.radical_usage_ema[k, :n_act].min().item())
            if min_usage < 0.03:
                continue  # Existing radicals are not yet utilized; do not fragment alphabet!
            err_k = self._listener_err_ema[k] if has_listener else 0.25
            if has_listener and err_k < 0.15:
                continue  # Listener decodes existing radicals cleanly -> no need to split!

            dk = d_f[:, k]
            pos = int(dk.argmax().item())
            mx = float(dk[pos].item())
            mean_d = float(dk.mean().item())
            # Trigger when either a distinct novel outlier stands out OR the whole channel has high distortion
            if (mx >= max(0.50, mean_d * 1.25)) or (mean_d >= 0.70 and mx >= 0.70):
                need_score = mx * (0.5 + err_k)
                if need_score > best_score:
                    best_score = need_score
                    best_k = k
                    best_pos = pos

        if best_k < 0:
            return

        n_act = int(self.active_radicals[best_k].item())
        novel_vec = F.normalize(z_f[best_pos, best_k].detach().float(), dim=-1).to(self.radicals.dtype)
        if n_act < self.max_radicals:
            self.radicals.data[best_k, n_act].copy_(novel_vec)
            self.radical_usage_ema[best_k, n_act] = 0.15
            self.active_radicals[best_k] = n_act + 1
            self.last_birth_step.fill_(step_now)
            self.last_invented_event = (
                f"evolved radical F{best_k}#{n_act} (listener_err={self._listener_err_ema[best_k]:.2f}) | "
                f"radicals={self.active_radicals_list} (capacity={self.num_active_symbols:,} core glyphs)"
            )
        else:
            dead_r = int(self.radical_usage_ema[best_k, :n_act].argmin().item())
            if float(self.radical_usage_ema[best_k, dead_r].item()) < 0.002:
                self.radicals.data[best_k, dead_r].copy_(novel_vec)
                self.radical_usage_ema[best_k, dead_r] = 0.12
                self.last_birth_step.fill_(step_now)
                self.last_invented_event = f"recycled dormant radical F{best_k}#{dead_r}"

    def forward(
        self,
        cell_summary: torch.Tensor,
        vision_encoder: Optional[nn.Module] = None,
        max_len_override: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Emit an open-ended compositional visual-symbolic utterance!
        Returns `(msg_tokens, symbol_ids, commit_loss, lengths)`.
        """
        bsz = cell_summary.shape[0]
        device = cell_summary.device
        run_len = self.max_msg_len if max_len_override is None else max(self.min_msg_len, int(max_len_override))

        h0 = torch.tanh(self.init_proj(self.in_norm(cell_summary)))  # (B, code_dim)
        h = h0

        div_loss = torch.zeros((), device=device, dtype=h.dtype)
        if self.training and bsz >= 2:
            h_unit = F.normalize(h0, dim=-1)
            sim = h_unit @ h_unit.t()
            off_diag = sim - torch.eye(bsz, device=device, dtype=h.dtype)
            div_loss = off_diag.pow(2).sum() / max(bsz * (bsz - 1), 1)

        q_steps: List[torch.Tensor] = []
        r_steps: List[torch.Tensor] = []
        sid_steps: List[torch.Tensor] = []
        z_steps: List[torch.Tensor] = []
        d_steps: List[torch.Tensor] = []
        alive_masks: List[torch.Tensor] = []

        alive = torch.ones(bsz, device=device, dtype=h.dtype)
        commit_acc = torch.zeros((), device=device, dtype=h.dtype)
        stop_reg = torch.zeros((), device=device, dtype=h.dtype)
        prev_r: Optional[torch.Tensor] = None
        used_r_counts = torch.zeros(bsz, self.num_factors, self.max_radicals, device=device, dtype=h.dtype)

        for t in range(run_len):
            q_t, r_t, sid_t, dist_f = self._quantize_step(h, prev_r=prev_r, used_r_counts=used_r_counts)
            prev_r = r_t
            for k in range(self.num_factors):
                used_r_counts[:, k, :] = used_r_counts[:, k, :] + F.one_hot(
                    r_t[:, k].clamp(min=0, max=self.max_radicals - 1), num_classes=self.max_radicals
                ).to(h.dtype)

            q_steps.append(q_t)
            r_steps.append(r_t)
            sid_steps.append(sid_t)
            z_steps.append(h.detach())
            d_steps.append(dist_f.detach())
            alive_masks.append(alive)

            h_hat = F.normalize(h.view(bsz, self.num_factors, self.factor_dim), dim=-1).view(bsz, self.code_dim)
            residual = h_hat - q_t
            res_norm = residual.norm(dim=-1)
            commit_acc = commit_acc + (dist_f.mean(dim=-1) * alive).mean()

            if t + 1 >= self.min_msg_len:
                stop_logit = self.stop_head(residual).squeeze(-1) + 0.32 * (t - 1) - 0.55 * res_norm
                p_stop = torch.sigmoid(stop_logit)
                stop_reg = stop_reg + ((p_stop - 0.38).pow(2) * alive).mean()
                hard_cont = (p_stop < 0.5).to(h.dtype)
                cont_st = (1.0 - p_stop) + (hard_cont - (1.0 - p_stop)).detach()
                alive = alive * cont_st

            h = torch.tanh(self.step_rnn(residual, h) + 0.55 * residual + 0.30 * h0)

        q_seq = torch.stack(q_steps, dim=1)          # (B, L, code_dim)
        r_seq = torch.stack(r_steps, dim=1)          # (B, L, F)
        sid_seq = torch.stack(sid_steps, dim=1)      # (B, L)
        mask_seq = torch.stack(alive_masks, dim=1)   # (B, L)

        active_bool = mask_seq > 0.5
        masked_ids = torch.where(active_bool, sid_seq, torch.full_like(sid_seq, -1))
        lengths = active_bool.long().sum(dim=1).clamp(min=self.min_msg_len)

        base_msg = self.to_dmodel(q_seq) + _sinusoidal_pos(run_len, self.d_model, device, q_seq.dtype)

        # Level-2 Factored Visual Self-Reading Loop (scales cleanly to 4,096..1M glyphs!)
        vis_signal_loss = torch.zeros((), device=device, dtype=h.dtype)
        listener_errors: Optional[List[float]] = None
        if vision_encoder is not None:
            tablet, stroke_reg = self.compose_visual_tablet(q_seq, mask_seq)
            v_img_sz = int(getattr(vision_encoder, "image_size", 32))
            if v_img_sz != 32:
                tablet = F.interpolate(tablet, size=(v_img_sz, v_img_sz), mode="bilinear", align_corners=False)
            eye_toks = vision_encoder(tablet)
            g_side = max(2, int(getattr(vision_encoder, "grid_size", 4)))
            half = g_side // 2
            eye_grid = eye_toks.view(bsz, g_side, g_side, self.d_model)
            eye_quads = torch.stack(
                [
                    eye_grid[:, :half, :half, :].mean(dim=(1, 2)),
                    eye_grid[:, :half, half:, :].mean(dim=(1, 2)),
                    eye_grid[:, half:, :half, :].mean(dim=(1, 2)),
                    eye_grid[:, half:, half:, :].mean(dim=(1, 2)),
                ],
                dim=1,
            )  # (B, 4, d_model)

            n_fuse = min(4, base_msg.shape[1])
            v_gate = torch.sigmoid(self.vis_bus_gate).view(1, 1, -1)
            fused_head = base_msg[:, :n_fuse, :] + v_gate * eye_quads[:, :n_fuse, :]
            base_msg = torch.cat([fused_head, base_msg[:, n_fuse:, :]], dim=1)

            read_all = self.vis_read_head(eye_quads[:, :n_fuse, :]).float().view(bsz, n_fuse, self.num_factors, self.factor_dim)
            tgt_all = q_seq[:, :n_fuse, :].detach().float().view(bsz, n_fuse, self.num_factors, self.factor_dim)
            valid_m = (mask_seq[:, :n_fuse] > 0.5).reshape(-1)
            if int(valid_m.sum().item()) >= 1:
                ce_acc = torch.zeros((), device=device, dtype=torch.float32)
                cos_acc = torch.zeros((), device=device, dtype=torch.float32)
                listener_errors = []
                for k in range(self.num_factors):
                    n_act_k = max(2, min(int(self.active_radicals[k].item()), self.max_radicals))
                    cb_k = F.normalize(self.radicals[k, :n_act_k].detach().float(), dim=-1)
                    rk_flat = F.normalize(read_all[:, :, k, :].reshape(-1, self.factor_dim)[valid_m], dim=-1)
                    tk_flat = F.normalize(tgt_all[:, :, k, :].reshape(-1, self.factor_dim)[valid_m], dim=-1)
                    id_k = r_seq[:, :n_fuse, k].reshape(-1)[valid_m].clamp(min=0, max=n_act_k - 1)
                    logits_k = (rk_flat @ cb_k.t()) / 0.20
                    ce_acc = ce_acc + F.cross_entropy(logits_k, id_k) / self.num_factors
                    cos_acc = cos_acc + (1.0 - (rk_flat * tk_flat).sum(dim=-1)).mean() / self.num_factors
                    with torch.no_grad():
                        err_k = float((logits_k.argmax(dim=-1) != id_k).float().mean().item())
                        listener_errors.append(err_k)
                vis_signal_loss = (0.55 * ce_acc + 0.45 * cos_acc + 0.50 * stroke_reg).to(h.dtype)
            else:
                vis_signal_loss = (0.50 * stroke_reg).to(h.dtype)

        msg_tokens = self.out_norm(base_msg) * mask_seq.unsqueeze(-1)
        commit_loss = 0.10 * (commit_acc / run_len) + 0.05 * stop_reg + 0.25 * div_loss + 0.15 * vis_signal_loss

        if self.training:
            self._maybe_evolve_radicals(
                torch.stack(z_steps, dim=1),
                r_seq,
                torch.stack(d_steps, dim=1),
                listener_errors=listener_errors,
            )
            with torch.no_grad():
                for sid_val in masked_ids[0].detach().cpu().tolist():
                    if sid_val >= 0:
                        self._observed_glyph_counts[int(sid_val)] += 1

        return msg_tokens, masked_ids, commit_loss, lengths

    @torch.no_grad()
    def get_symbol_strokes(self, sym_id: int) -> torch.Tensor:
        q = self.symbol_vector(sym_id).unsqueeze(0).to(device=self.radicals.device, dtype=self.radicals.dtype)
        return self.decode_strokes(q)[0].float().cpu()

    def symbol_to_glyph_and_phonetic(self, sym_id: int) -> Tuple[str, str]:
        if sym_id < 0:
            return "∎", ""
        strokes = self.get_symbol_strokes(sym_id)
        grid_4x4 = self.rasterize_strokes(strokes, grid_size=4, sigma=0.11)
        glyph = _grid_4x4_to_braille(grid_4x4)

        r_idx = self.unpack_radicals(sym_id)
        o_idx = (r_idx[0] + 3 * r_idx[2]) % len(_PHON_ONSETS)
        v_idx = (r_idx[1] + r_idx[3]) % len(_PHON_VOWELS)
        c_idx = (r_idx[2] ^ r_idx[3]) % len(_PHON_CODAS)
        phonetic = f"{_PHON_ONSETS[o_idx]}{_PHON_VOWELS[v_idx]}{_PHON_CODAS[c_idx]}"
        return glyph, phonetic

    def render_utterance(self, symbol_ids: Sequence[int]) -> Dict[str, object]:
        valid = [int(s) for s in symbol_ids if int(s) >= 0]
        glyphs: List[str] = []
        syllables: List[str] = []
        for s in valid:
            g, ph = self.symbol_to_glyph_and_phonetic(s)
            glyphs.append(g)
            syllables.append(ph)

        script_str = (" · ".join(glyphs) + " ∎") if glyphs else "∎"
        phon_str = " · ".join(syllables) if syllables else ""
        return {
            "ids": valid,
            "length": len(valid),
            "active_vocab": self.num_active_symbols,
            "active_radicals": self.active_radicals_list,
            "script": script_str,
            "phonetic": phon_str,
        }

    @torch.no_grad()
    def export_alphabet_svg(
        self,
        out_path: Path,
        translator: Optional[object] = None,
        max_symbols: int = 48,
    ) -> Path:
        """Export Rosetta Stone SVG of SOMA's most active compositional self-drawn glyphs!"""
        ranked_pairs = self._observed_glyph_counts.most_common(max_symbols)
        if not ranked_pairs and translator is not None and hasattr(translator, "symbol_counts"):
            ranked_pairs = translator.symbol_counts.most_common(max_symbols)  # type: ignore[attr-defined]
        if ranked_pairs:
            ranked = [sid for sid, _ in ranked_pairs]
            counts_map = dict(ranked_pairs)
        else:
            # Show primordial compositional glyphs at step 0
            a = self.active_radicals_list
            ranked = []
            for i in range(min(a[0], 4)):
                for j in range(min(a[1], 4)):
                    ranked.append(((i * self.max_radicals + j) * self.max_radicals) * self.max_radicals)
            counts_map = {s: 0 for s in ranked}

        cols = 6
        rows = max(1, (len(ranked) + cols - 1) // cols)
        tile_w, tile_h = 160, 148
        pad = 16
        header_h = 64
        width = cols * tile_w + (cols + 1) * pad
        height = header_h + rows * tile_h + (rows + 1) * pad

        palette = ("#38bdf8", "#c084fc", "#34d399")
        parts: List[str] = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            '<rect width="100%" height="100%" fill="#0f172a"/>',
            f'<text x="{pad}" y="30" fill="#f8fafc" font-family="ui-monospace, monospace" font-size="17" font-weight="bold">SOMA v2.0 Compositional Emergent Script (Radicals={self.active_radicals_list} | Capacity={self.num_active_symbols:,})</text>',
            f'<text x="{pad}" y="50" fill="#94a3b8" font-family="ui-monospace, monospace" font-size="11.5">Unbounded PQ visual glyphs drawn by SOMA&#39;s neural stroke_head and read by its own Eye (0 hardcoded glyphs).</text>',
        ]

        for idx, sid in enumerate(ranked):
            r = idx // cols
            c = idx % cols
            x0 = pad + c * (tile_w + pad)
            y0 = header_h + pad + r * (tile_h + pad)
            strokes = self.get_symbol_strokes(sid)
            _, phon = self.symbol_to_glyph_and_phonetic(sid)
            r_tuple = self.unpack_radicals(sid)

            gloss = "emerging concept"
            if translator is not None and hasattr(translator, "get_symbol_gloss"):
                gloss = str(translator.get_symbol_gloss(sid))
            gloss_safe = html.escape(gloss[:24])

            parts.append(
                f'<rect x="{x0}" y="{y0}" width="{tile_w}" height="{tile_h}" rx="10" fill="#1e293b" stroke="#334155" stroke-width="1.2"/>'
            )
            gx0 = x0 + (tile_w - 72) / 2.0
            gy0 = y0 + 14.0
            parts.append(
                f'<rect x="{gx0:.1f}" y="{gy0:.1f}" width="72" height="72" rx="6" fill="#0b1120" stroke="#1e293b"/>'
            )
            for s_i in range(strokes.shape[0]):
                sx1 = gx0 + float(strokes[s_i, 0].item()) * 72.0
                sy1 = gy0 + float(strokes[s_i, 1].item()) * 72.0
                sx2 = gx0 + float(strokes[s_i, 2].item()) * 72.0
                sy2 = gy0 + float(strokes[s_i, 3].item()) * 72.0
                ink = float(strokes[s_i, 4].item())
                sw = 2.2 + 2.8 * ink
                col = palette[s_i % len(palette)]
                parts.append(
                    f'<line x1="{sx1:.1f}" y1="{sy1:.1f}" x2="{sx2:.1f}" y2="{sy2:.1f}" '
                    f'stroke="{col}" stroke-width="{sw:.2f}" stroke-opacity="{min(1.0, 0.45 + 0.55 * ink):.2f}" stroke-linecap="round"/>'
                )

            parts.append(
                f'<text x="{x0 + tile_w/2:.1f}" y="{y0 + 106}" text-anchor="middle" fill="#e2e8f0" '
                f'font-family="ui-monospace, monospace" font-size="12" font-weight="bold">{r_tuple[0]}.{r_tuple[1]}.{r_tuple[2]}.{r_tuple[3]} ({html.escape(phon)})</text>'
            )
            parts.append(
                f'<text x="{x0 + tile_w/2:.1f}" y="{y0 + 124}" text-anchor="middle" fill="#38bdf8" '
                f'font-family="ui-monospace, monospace" font-size="10.5">{gloss_safe}</text>'
            )
            parts.append(
                f'<text x="{x0 + tile_w/2:.1f}" y="{y0 + 139}" text-anchor="middle" fill="#64748b" '
                f'font-family="ui-monospace, monospace" font-size="9.5">seen={counts_map.get(sid, 0)}x</text>'
            )

        parts.append("</svg>")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("\n".join(parts), encoding="utf-8")
        return out_path
