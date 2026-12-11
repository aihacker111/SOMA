"""Open-Ended Visual Self-Reading Emergent Language Bus (SOMA v1.0 — Level 2):
  - ZERO predefined glyph table! Every symbol's written shape is DRAWN BY A NEURAL STROKE HEAD
    (3 continuous strokes [x1, y1, x2, y2, ink] -> differentiable rasterizer -> 32x32 reading tablet).
  - Visual Self-Reading Loop (Lewis Signaling Game):
      1. Cell A emits discrete concepts from its organically growing codebook (4 -> 256+ symbols).
      2. Neural Stroke Drawer paints those symbols onto a 32x32 visual tablet (fully differentiable!).
      3. SOMA's OWN Eye (`TinyVisionEncoder`) reads the drawn tablet -> sends visual tokens to Cell B & Broca!
      4. Gradients flow from Cell B & Lewis Visual Discrimination Loss straight back into the stroke coordinates,
         so the organism EVOLVES visually clear, distinct calligraphic characters on its own!
  - Renders self-drawn strokes directly onto terminal via 4x4 pixel-grid Braille (65,536 shapes, 0 hardcodes)
    AND exports a high-resolution Rosetta Stone bilingual vector table (`emergent_alphabet.svg`).
"""

from __future__ import annotations

import html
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
    """Encode any 4x4 binary/intensity pixel grid directly into 2 adjacent Unicode Braille cells (0 hardcoded glyphs!)."""
    g = grid_4x4.detach().float().cpu()
    # Adaptive ink threshold so every drawn stroke shows crisply on terminal
    mx = float(g.max().item())
    thresh = max(0.22, mx * 0.42)
    bits = (g >= thresh).int()
    if int(bits.sum().item()) < 2:
        # Guarantee at least the 2 brightest ink pixels are lit
        flat = g.reshape(-1)
        top2 = torch.topk(flat, k=2).indices.tolist()
        bits = torch.zeros(16, dtype=torch.int32)
        for idx in top2:
            bits[idx] = 1
        bits = bits.view(4, 4)

    # Standard Unicode Braille dot layout per 2x4 cell:
    #   (row 0, col 0)=bit 0, (1,0)=bit 1, (2,0)=bit 2, (3,0)=bit 6
    #   (row 0, col 1)=bit 3, (1,1)=bit 4, (2,1)=bit 5, (3,1)=bit 7
    def _encode_half(sub_4x2: torch.Tensor) -> str:
        code = 0x2800
        dot_map = ((0, 0, 0), (1, 0, 1), (2, 0, 2), (0, 1, 3), (1, 1, 4), (2, 1, 5), (3, 0, 6), (3, 1, 7))
        for r, c, bit_pos in dot_map:
            if int(sub_4x2[r, c].item()):
                code |= (1 << bit_pos)
        return chr(code)

    left = _encode_half(bits[:, 0:2])
    right = _encode_half(bits[:, 2:4])
    return left + right


class EmergentLanguageBus(nn.Module):
    """
    Self-inventing visual+symbolic communication channel between SOMA cells (~27K params total).
    Exposes:
      - forward(cell_summary, vision_encoder=None) -> (msg_tokens, symbol_ids, commit_loss, lengths)
      - render_utterance(symbol_ids) -> {"script": "⠦⣱ · ⠜⣆ ∎", "phonetic": "ro-nain · ...", "active_vocab": int}
      - export_alphabet_svg(path, translator=None) -> high-res Rosetta Stone SVG of self-drawn glyphs!
    """

    def __init__(
        self,
        d_model: int = 128,
        code_dim: int = 24,
        init_vocab: int = 4,
        max_vocab: int = 256,
        max_msg_len: int = 10,
        min_msg_len: int = 2,
        num_strokes: int = 3,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.code_dim = code_dim
        self.init_vocab = init_vocab
        self.max_vocab = max_vocab
        self.vocab_size = max_vocab  # Compatibility with translator / inspection
        self.max_msg_len = max_msg_len
        self.min_msg_len = min_msg_len
        self.num_strokes = num_strokes

        self.in_norm = nn.LayerNorm(d_model)
        self.init_proj = nn.Linear(d_model, code_dim)
        self.step_rnn = nn.GRUCell(code_dim, code_dim)
        self.stop_head = nn.Linear(code_dim, 1)
        nn.init.constant_(self.stop_head.bias, -0.35)

        self.codebook = nn.Parameter(torch.randn(max_vocab, code_dim) * 0.35)
        self.to_dmodel = nn.Linear(code_dim, d_model, bias=False)
        self.pos_emb = nn.Parameter(torch.randn(1, max_msg_len, d_model) * 0.02)
        self.out_norm = nn.LayerNorm(d_model)

        # Level-2 Differentiable Neural Stroke Drawer (~1.3K params):
        # Maps each symbol's 24D vector -> `num_strokes` calligraphic strokes [x1, y1, x2, y2, ink]!
        self.stroke_head = nn.Sequential(
            nn.Linear(code_dim, 32),
            nn.GELU(),
            nn.Linear(32, num_strokes * 5),
        )
        # Bold initial stroke spread (zero bias on layer 0 + wide gain) so every symbol immediately explores distinct shapes
        nn.init.normal_(self.stroke_head[0].weight, mean=0.0, std=0.65)
        nn.init.zeros_(self.stroke_head[0].bias)
        nn.init.normal_(self.stroke_head[2].weight, mean=0.0, std=0.85)
        nn.init.zeros_(self.stroke_head[2].bias)
        # Level-2 Visual Self-Reading Head: lets SOMA's Eye decode drawn glyphs back to concept space!
        self.vis_read_head = nn.Linear(d_model, code_dim, bias=False)
        self.vis_bus_gate = nn.Parameter(torch.full((d_model,), -0.85))  # sigmoid ~= 0.30 visual fusion

        # Evolutionary state buffers (saved & restored inside organism.pt!)
        self.register_buffer("active_vocab", torch.tensor(int(init_vocab), dtype=torch.long))
        self.register_buffer("symbol_usage_ema", torch.zeros(max_vocab, dtype=torch.float32))
        self.symbol_usage_ema[:init_vocab] = 0.25
        self.register_buffer("total_steps", torch.tensor(0, dtype=torch.long))
        self.register_buffer("last_birth_step", torch.tensor(0, dtype=torch.long))
        self.last_invented_event: Optional[str] = None

    @property
    def num_active_symbols(self) -> int:
        return int(self.active_vocab.item())

    def decode_strokes(self, q_vecs: torch.Tensor) -> torch.Tensor:
        """
        Differentiably predict calligraphic stroke parameters `(..., S, 5)` from unit symbol vectors:
          `[x1, y1, x2, y2, ink]` with endpoints in `[0.08, 0.92]` and ink in `[0.25, 1.0]`.
        """
        raw = self.stroke_head(q_vecs)
        raw = raw.view(*q_vecs.shape[:-1], self.num_strokes, 5)
        coords = 0.08 + 0.84 * torch.sigmoid(raw[..., :4])
        ink = 0.25 + 0.75 * torch.sigmoid(raw[..., 4:5])
        return torch.cat([coords, ink], dim=-1)

    @staticmethod
    def rasterize_strokes(strokes: torch.Tensor, grid_size: int = 16, sigma: float = 0.075) -> torch.Tensor:
        """
        Pure-PyTorch 100% Differentiable Line-Segment Rasterizer!
        Args:
            strokes: `(..., S, 5)` containing `[x1, y1, x2, y2, ink]` in `[0, 1]`.
            grid_size: Output square raster resolution (`16` for 32x32 2x2 tablet, `4` for terminal Braille).
        Returns:
            Smooth ink intensity map `(..., grid_size, grid_size)` in `[0, 1]`.
        """
        orig_shape = strokes.shape[:-2]
        n_s = strokes.shape[-2]
        flat = strokes.reshape(-1, n_s, 5)  # (N, S, 5)
        device, dtype = flat.device, flat.dtype

        lin = torch.linspace(0.5 / grid_size, 1.0 - 0.5 / grid_size, grid_size, device=device, dtype=dtype)
        gy, gx = torch.meshgrid(lin, lin, indexing="ij")  # (H, W)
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

        stroke_maps = ink * torch.exp(-dist2 / (2.0 * sigma * sigma))  # (N, S, H, W)
        # Smooth probabilistic union across strokes (differentiable, bounded in [0, 1])
        canvas = 1.0 - torch.prod(1.0 - stroke_maps.clamp(max=0.999), dim=1)
        return canvas.view(*orig_shape, grid_size, grid_size)

    def compose_visual_tablet(self, q_seq: torch.Tensor, mask_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Draw the first 4 symbols of each utterance onto a `32x32x3` visual writing tablet (2x2 quadrants of 16x16)
        for SOMA's OWN `TinyVisionEncoder` to read! Also returns stroke geometry regularization loss.
        """
        bsz = q_seq.shape[0]
        n_vis_syms = min(4, q_seq.shape[1])
        q4 = q_seq[:, :n_vis_syms, :]  # (B, 4, D)
        m4 = mask_seq[:, :n_vis_syms]  # (B, 4)
        strokes = self.decode_strokes(q4)  # (B, 4, S, 5)
        glyphs_16 = self.rasterize_strokes(strokes, grid_size=16, sigma=0.075) * m4.view(bsz, n_vis_syms, 1, 1)

        # Pad to 4 quadrants if sequence shorter than 4
        if n_vis_syms < 4:
            pad = torch.zeros(bsz, 4 - n_vis_syms, 16, 16, device=q_seq.device, dtype=q_seq.dtype)
            glyphs_16 = torch.cat([glyphs_16, pad], dim=1)

        # Tile 4 self-drawn 16x16 glyphs into one 32x32 tablet (top-left, top-right, bottom-left, bottom-right)
        top = torch.cat([glyphs_16[:, 0], glyphs_16[:, 1]], dim=-1)     # (B, 16, 32)
        bot = torch.cat([glyphs_16[:, 2], glyphs_16[:, 3]], dim=-1)     # (B, 16, 32)
        ink_32 = torch.cat([top, bot], dim=-2)                          # (B, 32, 32)

        # 3-channel visual tablet: Ch0=ink, Ch1=quadrant reading-order cue, Ch2=soft contrast edge (NaN-safe at 0)
        q_cue = torch.zeros_like(ink_32)
        q_cue[:, :16, :16] = 0.25
        q_cue[:, :16, 16:] = 0.50
        q_cue[:, 16:, :16] = 0.75
        q_cue[:, 16:, 16:] = 1.00
        tablet = torch.stack([ink_32, ink_32 * q_cue, (ink_32 + 1e-4).pow(0.7)], dim=1)  # (B, 3, 32, 32)

        # Gentle calligraphy prior: encourage real visible stroke lengths (>= 0.22) so characters aren't tiny dots!
        dx = strokes[..., 2] - strokes[..., 0]
        dy = strokes[..., 3] - strokes[..., 1]
        seg_len = torch.sqrt(dx * dx + dy * dy + 1e-6)
        len_reg = F.relu(0.22 - seg_len).mean() + 0.25 * F.relu(seg_len - 0.78).mean()
        return tablet, len_reg

    def _quantize_step(
        self,
        z: torch.Tensor,
        prev_ids: Optional[torch.Tensor] = None,
        used_counts: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Unit-hypersphere cosine nearest-neighbor lookup inside alive vocabulary `[0 .. active_vocab-1]`."""
        n_act = max(2, min(int(self.active_vocab.item()), self.max_vocab))
        z_hat = F.normalize(z, dim=-1)
        cb_hat = F.normalize(self.codebook[:n_act], dim=-1)  # (V_act, D)
        dists = (2.0 - 2.0 * (z_hat @ cb_hat.t())).clamp(min=0.0)
        sel_dists = dists
        if used_counts is not None and n_act >= 3:
            sel_dists = sel_dists + 1.25 * used_counts[:, :n_act]
        if prev_ids is not None and n_act >= 2:
            valid_prev = prev_ids.clamp(min=0, max=n_act - 1)
            stutter_mask = F.one_hot(valid_prev, num_classes=n_act).to(dists.dtype)
            sel_dists = sel_dists + 1e3 * stutter_mask
        ids = sel_dists.argmin(dim=-1)  # (B,)
        min_dists = dists.gather(-1, ids.unsqueeze(-1)).squeeze(-1)
        q_hard = F.embedding(ids, cb_hat)
        q_st = z_hat + (q_hard - z_hat).detach()
        return q_st, ids, min_dists

    @torch.no_grad()
    def _maybe_evolve_vocabulary(
        self,
        z_samples: torch.Tensor,
        ids_samples: torch.Tensor,
        min_dists: torch.Tensor,
    ) -> None:
        """Organic Lexical Mitosis & Apoptosis driven by unit-sphere novelty."""
        self.total_steps.add_(1)
        step_now = int(self.total_steps.item())
        n_act = int(self.active_vocab.item())

        self.symbol_usage_ema[:n_act].mul_(0.985)
        flat_ids = ids_samples.reshape(-1)
        if flat_ids.numel() > 0:
            counts = torch.bincount(flat_ids, minlength=n_act).float() / max(float(flat_ids.numel()), 1.0)
            self.symbol_usage_ema[:n_act].add_(0.015 * counts[:n_act])

        cooldown = 8 if n_act < 16 else (18 if n_act < 64 else 35)
        if step_now - int(self.last_birth_step.item()) < cooldown:
            return

        flat_d = min_dists.reshape(-1)
        flat_z = z_samples.reshape(-1, self.code_dim)
        best_idx = int(flat_d.argmax().item())
        max_dist = float(flat_d[best_idx].item())
        mean_dist = float(flat_d.mean().item())

        birth_thresh = max(0.55, mean_dist * 1.35)
        if max_dist < birth_thresh:
            return

        novel_vec = F.normalize(flat_z[best_idx].detach().float(), dim=-1).to(self.codebook.dtype)
        if n_act < self.max_vocab:
            new_id = n_act
            self.codebook.data[new_id].copy_(novel_vec)
            self.symbol_usage_ema[new_id] = 0.20
            self.active_vocab.fill_(n_act + 1)
            self.last_birth_step.fill_(step_now)
            glyph, phon = self.symbol_to_glyph_and_phonetic(new_id)
            self.last_invented_event = f"drew new symbol #{new_id} '{glyph}' ({phon}) | active_vocab={n_act + 1}"
        else:
            dead_id = int(self.symbol_usage_ema[:n_act].argmin().item())
            if float(self.symbol_usage_ema[dead_id].item()) < 0.002:
                self.codebook.data[dead_id].copy_(novel_vec)
                self.symbol_usage_ema[dead_id] = 0.15
                self.last_birth_step.fill_(step_now)
                glyph, phon = self.symbol_to_glyph_and_phonetic(dead_id)
                self.last_invented_event = f"recycled dormant symbol #{dead_id} -> '{glyph}' ({phon})"

    def forward(
        self,
        cell_summary: torch.Tensor,
        vision_encoder: Optional[nn.Module] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            cell_summary: Causal prefix summary `(B, d_model)`.
            vision_encoder: Optional SOMA Eye (`TinyVisionEncoder`) for Level-2 Visual Self-Reading!
        Returns:
            msg_tokens: `(B, max_msg_len, d_model)` fused symbolic + visual-read message tokens.
            symbol_ids: `(B, max_msg_len)` discrete IDs (`-1` after `<STOP>`).
            commit_loss: Scalar VQ + diversity + Lewis Visual Signaling loss.
            lengths: `(B,)` actual emitted utterance length per item in batch.
        """
        bsz = cell_summary.shape[0]
        device = cell_summary.device
        h0 = torch.tanh(self.init_proj(self.in_norm(cell_summary)))  # (B, code_dim)
        h = h0

        div_loss = torch.zeros((), device=device, dtype=h.dtype)
        if self.training and bsz >= 2:
            h_unit = F.normalize(h0, dim=-1)
            sim = h_unit @ h_unit.t()
            off_diag = sim - torch.eye(bsz, device=device, dtype=h.dtype)
            div_loss = off_diag.pow(2).sum() / max(bsz * (bsz - 1), 1)

        q_steps: List[torch.Tensor] = []
        id_steps: List[torch.Tensor] = []
        z_steps: List[torch.Tensor] = []
        dist_steps: List[torch.Tensor] = []
        alive_masks: List[torch.Tensor] = []

        alive = torch.ones(bsz, device=device, dtype=h.dtype)
        commit_acc = torch.zeros((), device=device, dtype=h.dtype)
        stop_reg = torch.zeros((), device=device, dtype=h.dtype)
        prev_ids: Optional[torch.Tensor] = None
        used_counts = torch.zeros(bsz, self.max_vocab, device=device, dtype=h.dtype)

        for t in range(self.max_msg_len):
            q_t, id_t, dist_t = self._quantize_step(h, prev_ids=prev_ids, used_counts=used_counts)
            prev_ids = id_t
            used_counts = used_counts + F.one_hot(id_t.clamp(min=0, max=self.max_vocab - 1), num_classes=self.max_vocab).to(h.dtype)
            q_steps.append(q_t)
            id_steps.append(id_t)
            z_steps.append(h.detach())
            dist_steps.append(dist_t.detach())
            alive_masks.append(alive)

            h_hat = F.normalize(h, dim=-1)
            residual = h_hat - q_t
            res_norm = residual.norm(dim=-1)
            commit_acc = commit_acc + (dist_t * alive).mean()

            if t + 1 >= self.min_msg_len:
                stop_logit = self.stop_head(residual).squeeze(-1) + 0.32 * (t - 1) - 0.55 * res_norm
                p_stop = torch.sigmoid(stop_logit)
                stop_reg = stop_reg + ((p_stop - 0.38).pow(2) * alive).mean()
                hard_cont = (p_stop < 0.5).to(h.dtype)
                cont_st = (1.0 - p_stop) + (hard_cont - (1.0 - p_stop)).detach()
                alive = alive * cont_st

            h = torch.tanh(self.step_rnn(residual, h) + 0.55 * residual + 0.30 * h0)

        q_seq = torch.stack(q_steps, dim=1)          # (B, L, code_dim)
        id_seq = torch.stack(id_steps, dim=1)        # (B, L)
        mask_seq = torch.stack(alive_masks, dim=1)   # (B, L)

        active_bool = mask_seq > 0.5
        masked_ids = torch.where(active_bool, id_seq, torch.full_like(id_seq, -1))
        lengths = active_bool.long().sum(dim=1).clamp(min=self.min_msg_len)

        base_msg = self.to_dmodel(q_seq) + self.pos_emb  # (B, L, d_model)

        # Level-2 Visual Self-Reading Loop:
        # Draw the utterance onto a 32x32 tablet -> SOMA's OWN Eye reads it -> fuses into bus_tokens + Lewis Signaling Loss!
        vis_signal_loss = torch.zeros((), device=device, dtype=h.dtype)
        if vision_encoder is not None:
            tablet, stroke_reg = self.compose_visual_tablet(q_seq, mask_seq)  # (B, 3, 32, 32)
            v_img_sz = int(getattr(vision_encoder, "image_size", 32))
            if v_img_sz != 32:
                tablet = F.interpolate(tablet, size=(v_img_sz, v_img_sz), mode="bilinear", align_corners=False)
            # TinyVisionEncoder produces g x g tokens (4x4 for 32px) -> pool each quadrant into 4 glyph tokens!
            eye_toks = vision_encoder(tablet)  # (B, g*g, d_model)
            g_side = max(2, int(getattr(vision_encoder, "grid_size", 4)))
            half = g_side // 2
            eye_grid = eye_toks.view(bsz, g_side, g_side, self.d_model)
            q_tl = eye_grid[:, :half, :half, :].mean(dim=(1, 2))
            q_tr = eye_grid[:, :half, half:, :].mean(dim=(1, 2))
            q_bl = eye_grid[:, half:, :half, :].mean(dim=(1, 2))
            q_br = eye_grid[:, half:, half:, :].mean(dim=(1, 2))
            eye_quads = torch.stack([q_tl, q_tr, q_bl, q_br], dim=1)  # (B, 4, d_model)

            # Fuse what the Eye saw directly into the first 4 bus_tokens sent to Cell B & Broca!
            n_fuse = min(4, base_msg.shape[1])
            v_gate = torch.sigmoid(self.vis_bus_gate).view(1, 1, -1)
            fused_head = base_msg[:, :n_fuse, :] + v_gate * eye_quads[:, :n_fuse, :]
            base_msg = torch.cat([fused_head, base_msg[:, n_fuse:, :]], dim=1)

            # True Lewis Visual Signaling Game (Active-Codebook Discrimination):
            # SOMA's Eye must identify WHICH exact active symbol ID `#sid` was written in each quadrant!
            # Works cleanly even at B=1 and with zero duplicate-label collision across a batch.
            n_act = max(2, min(int(self.active_vocab.item()), self.max_vocab))
            cb_hat = F.normalize(self.codebook[:n_act].detach().float(), dim=-1)  # (V_act, D)
            read_vecs = F.normalize(self.vis_read_head(eye_quads[:, :n_fuse, :]).float(), dim=-1)  # (B, 4, D)
            tgt_vecs = F.normalize(q_seq[:, :n_fuse, :].detach().float(), dim=-1)                  # (B, 4, D)
            valid_m = (mask_seq[:, :n_fuse] > 0.5).reshape(-1)
            if int(valid_m.sum().item()) >= 1:
                r_flat = read_vecs.reshape(-1, self.code_dim)[valid_m]
                t_flat = tgt_vecs.reshape(-1, self.code_dim)[valid_m]
                id_flat = id_seq[:, :n_fuse].reshape(-1)[valid_m].clamp(min=0, max=n_act - 1)
                lewis_logits = (r_flat @ cb_hat.t()) / 0.20  # (M, V_act)
                ce_vis = F.cross_entropy(lewis_logits, id_flat)
                cos_vis = (1.0 - (r_flat * t_flat).sum(dim=-1)).mean()
                vis_signal_loss = (0.55 * ce_vis + 0.45 * cos_vis + 0.50 * stroke_reg).to(h.dtype)
            else:
                vis_signal_loss = (0.50 * stroke_reg).to(h.dtype)

        msg_tokens = self.out_norm(base_msg) * mask_seq.unsqueeze(-1)
        commit_loss = 0.10 * (commit_acc / self.max_msg_len) + 0.05 * stop_reg + 0.25 * div_loss + 0.15 * vis_signal_loss

        if self.training:
            self._maybe_evolve_vocabulary(
                torch.stack(z_steps, dim=1),
                id_seq,
                torch.stack(dist_steps, dim=1),
            )

        return msg_tokens, masked_ids, commit_loss, lengths

    @torch.no_grad()
    def get_symbol_strokes(self, sym_id: int) -> torch.Tensor:
        """Return this symbol's own learned `(num_strokes, 5)` stroke coordinates `[x1, y1, x2, y2, ink]`."""
        q = F.normalize(self.codebook.detach()[sym_id : sym_id + 1].float(), dim=-1).to(self.codebook.dtype)
        return self.decode_strokes(q)[0].float().cpu()

    def symbol_to_glyph_and_phonetic(self, sym_id: int) -> Tuple[str, str]:
        """
        Render symbol's OWN self-drawn neural strokes onto a 4x4 Braille pixel matrix (0 hardcoded glyphs!)
        and derive a smooth pronounceable syllable from its whitened neural vector.
        """
        if sym_id < 0 or sym_id >= self.max_vocab:
            return "∎", ""
        # 1. Pure neural stroke drawing -> 4x4 pixel grid -> 2-cell Unicode Braille (65,536 shapes!)
        strokes = self.get_symbol_strokes(sym_id)
        grid_4x4 = self.rasterize_strokes(strokes, grid_size=4, sigma=0.11)
        glyph = _grid_4x4_to_braille(grid_4x4)

        # 2. Phonetic reading from whitened orthogonal vector projection
        n_act = max(2, min(int(self.active_vocab.item()), self.max_vocab))
        cb = F.normalize(self.codebook.detach()[:n_act].float().cpu(), dim=-1)
        center = cb.mean(dim=0)
        std = cb.std(dim=0, unbiased=False).clamp(min=1e-3)
        raw_v = F.normalize(self.codebook.detach()[sym_id].float().cpu(), dim=-1)
        v_norm = (raw_v - center) / std
        if not hasattr(self, "_ortho_proj") or self._ortho_proj.shape[0] != self.code_dim:
            gen = torch.Generator().manual_seed(202605)
            mat = torch.randn(self.code_dim, self.code_dim, generator=gen)
            q_mat, _ = torch.linalg.qr(mat)
            self._ortho_proj = q_mat
        v = v_norm @ self._ortho_proj

        o_idx = ((1 if v[7].item() >= 0 else 0) << 3) | ((1 if v[8].item() >= 0 else 0) << 2) | ((1 if v[9].item() >= 0 else 0) << 1) | (1 if v[10].item() >= 0 else 0)
        v_idx = ((1 if v[11].item() >= 0 else 0) << 2) | ((1 if v[12].item() >= 0 else 0) << 1) | (1 if v[13].item() >= 0 else 0)
        c_idx = ((1 if v[14].item() >= 0 else 0) << 2) | ((1 if v[15].item() >= 0 else 0) << 1) | (1 if v[16].item() >= 0 else 0)
        phonetic = f"{_PHON_ONSETS[o_idx]}{_PHON_VOWELS[v_idx]}{_PHON_CODAS[c_idx]}"
        return glyph, phonetic

    def render_utterance(self, symbol_ids: Sequence[int]) -> Dict[str, object]:
        """Render a variable-length cellular message using SOMA's OWN self-drawn 4x4 pixel characters."""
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
        """
        Export SOMA's high-resolution Rosetta Stone bilingual alphabet (`emergent_alphabet.svg`):
        Draws every self-invented character's REAL continuous neural strokes alongside its decoded English meaning!
        """
        n_act = self.num_active_symbols
        usage = self.symbol_usage_ema[:n_act].detach().cpu().tolist()
        ranked = sorted(range(n_act), key=lambda i: usage[i], reverse=True)[:max_symbols]

        cols = 6
        rows = max(1, (len(ranked) + cols - 1) // cols)
        tile_w, tile_h = 160, 148
        pad = 16
        header_h = 64
        width = cols * tile_w + (cols + 1) * pad
        height = header_h + rows * tile_h + (rows + 1) * pad

        palette = ("#38bdf8", "#c084fc", "#34d399")  # Soft cyan, violet, emerald strokes
        parts: List[str] = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            '<rect width="100%" height="100%" fill="#0f172a"/>',
            f'<text x="{pad}" y="30" fill="#f8fafc" font-family="ui-monospace, monospace" font-size="18" font-weight="bold">SOMA Self-Invented Emergent Alphabet (Rosetta Stone — {n_act} Active Glyphs)</text>',
            f'<text x="{pad}" y="50" fill="#94a3b8" font-family="ui-monospace, monospace" font-size="12">Every character below is drawn directly from SOMA&#39;s neural stroke_head and read by its own Eye (0 hardcoded glyphs).</text>',
        ]

        for idx, sid in enumerate(ranked):
            r = idx // cols
            c = idx % cols
            x0 = pad + c * (tile_w + pad)
            y0 = header_h + pad + r * (tile_h + pad)
            strokes = self.get_symbol_strokes(sid)
            _, phon = self.symbol_to_glyph_and_phonetic(sid)

            gloss = "emerging concept"
            if translator is not None and hasattr(translator, "get_symbol_gloss"):
                gloss = str(translator.get_symbol_gloss(sid))
            gloss_safe = html.escape(gloss[:24])

            parts.append(
                f'<rect x="{x0}" y="{y0}" width="{tile_w}" height="{tile_h}" rx="10" fill="#1e293b" stroke="#334155" stroke-width="1.2"/>'
            )
            # Draw box for 72x72 calligraphic glyph centered in upper card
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
                f'font-family="ui-monospace, monospace" font-size="13" font-weight="bold">#{sid:03d} ({html.escape(phon)})</text>'
            )
            parts.append(
                f'<text x="{x0 + tile_w/2:.1f}" y="{y0 + 124}" text-anchor="middle" fill="#38bdf8" '
                f'font-family="ui-monospace, monospace" font-size="10.5">{gloss_safe}</text>'
            )
            parts.append(
                f'<text x="{x0 + tile_w/2:.1f}" y="{y0 + 139}" text-anchor="middle" fill="#64748b" '
                f'font-family="ui-monospace, monospace" font-size="9.5">usage={usage[sid]:.3f}</text>'
            )

        parts.append("</svg>")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("\n".join(parts), encoding="utf-8")
        return out_path
