"""Open-Ended Emergent Cellular Language Bus (SOMA v0.9):
  - NO fixed 64-symbol vocabulary or fixed 4-token length!
  - Starts at birth with only 4 primordial symbols (`active_vocab = 4`) and organically INVENTS
    new discrete symbols (Lexical Mitosis, up to 256+) whenever cells encounter novel concepts!
  - Recycles dormant symbols via Lexical Apoptosis (usage EMA decay).
  - Recurrent variable-length emitter (`2..10` symbols + self-learned `<STOP>` gate) so simple thoughts
    stay brief (`◈ ⟡ ∎`) while complex math/physics/emotion thoughts grow longer structured sentences.
  - Deterministic Vector-to-Glyph & Phonetic Morphology renders each invented symbol's OWN learned
    neural vector into SOMA's visual script (e.g. `◈ˊ ⟐˚ ⍦ · ⬡ ∎` / `ka-vel-thi · sor`).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# Clean, terminal-safe geometric cellular radicals (16 primary shapes) + subtle strokes (8 modifiers)
_PRIMARY_GLYPHS: Tuple[str, ...] = (
    "◈", "⟡", "⟐", "⟁", "⬡", "⬢", "⏣", "⌬",
    "⍟", "⍦", "⍜", "◬", "◭", "◮", "⟠", "⟣",
)
_MODIFIER_STROKES: Tuple[str, ...] = ("", "ˊ", "ˋ", "˚", "ˆ", "˜", "˙", "ʹ")
_PHON_ONSETS: Tuple[str, ...] = (
    "k", "l", "v", "s", "n", "t", "m", "r",
    "z", "th", "sh", "d", "p", "h", "y", "f",
)
_PHON_VOWELS: Tuple[str, ...] = ("a", "e", "i", "o", "u", "ai", "ou", "el")
_PHON_CODAS: Tuple[str, ...] = ("", "", "", "", "n", "r", "l", "s")


class EmergentLanguageBus(nn.Module):
    """
    Self-inventing discrete communication channel between SOMA cells (~17K params).
    Exposes:
      - forward(cell_summary) -> (msg_tokens, symbol_ids, commit_loss, lengths)
      - render_script(symbol_ids) -> {"glyphs": "◈ˊ ⟐˚ ⍦ ∎", "phonetic": "ka-vel-thi", "active_vocab": int}
    """

    def __init__(
        self,
        d_model: int = 128,
        code_dim: int = 24,
        init_vocab: int = 4,
        max_vocab: int = 256,
        max_msg_len: int = 10,
        min_msg_len: int = 2,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.code_dim = code_dim
        self.init_vocab = init_vocab
        self.max_vocab = max_vocab
        self.vocab_size = max_vocab  # Compatibility with translator / inspection
        self.max_msg_len = max_msg_len
        self.min_msg_len = min_msg_len

        self.in_norm = nn.LayerNorm(d_model)
        self.init_proj = nn.Linear(d_model, code_dim)
        self.step_rnn = nn.GRUCell(code_dim, code_dim)
        self.stop_head = nn.Linear(code_dim, 1)
        nn.init.constant_(self.stop_head.bias, -0.35)

        self.codebook = nn.Parameter(torch.randn(max_vocab, code_dim) * 0.35)
        self.to_dmodel = nn.Linear(code_dim, d_model, bias=False)
        self.pos_emb = nn.Parameter(torch.randn(1, max_msg_len, d_model) * 0.02)
        self.out_norm = nn.LayerNorm(d_model)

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
        # Bounded squared Euclidean distance on unit sphere in [0.0, 4.0] -> eliminates norm drift & vocab spam!
        dists = (2.0 - 2.0 * (z_hat @ cb_hat.t())).clamp(min=0.0)
        sel_dists = dists
        if used_counts is not None and n_act >= 3:
            # Strong in-sentence anti-repeat penalty stops cyclic `[7, 8, 10, 14, 7, 10, 14]` tails!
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
        """
        Organic Lexical Mitosis & Apoptosis:
          - Update EMA usage of alive symbols.
          - When a novel thought vector cannot be expressed accurately by any existing symbol
            (`max_dist > dynamic_threshold`) after a short cooldown, INVENT a brand-new symbol!
          - If codebook hits capacity, recycle the most dormant symbol (Lexical Apoptosis).
        """
        self.total_steps.add_(1)
        step_now = int(self.total_steps.item())
        n_act = int(self.active_vocab.item())

        # Decay & update usage EMA for currently active symbols
        self.symbol_usage_ema[:n_act].mul_(0.985)
        flat_ids = ids_samples.reshape(-1)
        if flat_ids.numel() > 0:
            counts = torch.bincount(flat_ids, minlength=n_act).float() / max(float(flat_ids.numel()), 1.0)
            self.symbol_usage_ema[:n_act].add_(0.015 * counts[:n_act])

        # Cooldown prevents explosive vocabulary spam on step 1
        cooldown = 8 if n_act < 16 else (18 if n_act < 64 else 35)
        if step_now - int(self.last_birth_step.item()) < cooldown:
            return

        # Find the most novel unexpressed thought vector in this batch
        flat_d = min_dists.reshape(-1)
        flat_z = z_samples.reshape(-1, self.code_dim)
        best_idx = int(flat_d.argmax().item())
        max_dist = float(flat_d[best_idx].item())
        mean_dist = float(flat_d.mean().item())

        # Adaptive cosine novelty threshold on unit sphere [0, 4]: only invents truly distinct concepts!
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
            self.last_invented_event = f"invented symbol #{new_id} '{glyph}' ({phon}) | active_vocab={n_act + 1}"
        else:
            # Lexical Apoptosis: recycle the least-used symbol if deeply dormant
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
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            cell_summary: Causal prefix summary `(B, d_model)`.
        Returns:
            msg_tokens: `(B, max_msg_len, d_model)` masked variable-length message tokens for Cross-Attention.
            symbol_ids: `(B, max_msg_len)` discrete IDs (`-1` after self-learned `<STOP>`).
            commit_loss: Scalar VQ commitment + length regularization loss.
            lengths: `(B,)` actual emitted utterance length per item in batch.
        """
        bsz = cell_summary.shape[0]
        device = cell_summary.device
        h0 = torch.tanh(self.init_proj(self.in_norm(cell_summary)))  # (B, code_dim)
        h = h0

        # Batch contrastive diversity loss prevents mode collapse onto the same emergent phrase across different prompts!
        div_loss = torch.zeros((), device=device, dtype=h.dtype)
        if self.training and bsz >= 2:
            h_unit = F.normalize(h0, dim=-1)
            sim = h_unit @ h_unit.t()  # (B, B)
            off_diag = sim - torch.eye(bsz, device=device, dtype=h.dtype)
            div_loss = (off_diag.pow(2).sum() / max(bsz * (bsz - 1), 1))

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

            # True unit-sphere Residual VQ subtraction: `h_hat - q_t` shrinks smoothly as thought is expressed,
            # letting the <STOP> gate fire organically at 3-7 symbols instead of always hitting max_msg_len=10!
            h_hat = F.normalize(h, dim=-1)
            residual = h_hat - q_t
            res_norm = residual.norm(dim=-1)

            commit_acc = commit_acc + (dist_t * alive).mean()

            # Adaptive variable-length <STOP> gate driven by unit-sphere residual norm!
            if t + 1 >= self.min_msg_len:
                stop_logit = self.stop_head(residual).squeeze(-1) + 0.32 * (t - 1) - 0.55 * res_norm
                p_stop = torch.sigmoid(stop_logit)
                stop_reg = stop_reg + ((p_stop - 0.38).pow(2) * alive).mean()
                hard_cont = (p_stop < 0.5).to(h.dtype)
                cont_st = (1.0 - p_stop) + (hard_cont - (1.0 - p_stop)).detach()
                alive = alive * cont_st

            # Prompt-anchored residual advance: keeps EVERY symbol position grounded to `h0` (kills universal tail orbit!)
            h = torch.tanh(self.step_rnn(residual, h) + 0.55 * residual + 0.30 * h0)

        q_seq = torch.stack(q_steps, dim=1)          # (B, L, code_dim)
        id_seq = torch.stack(id_steps, dim=1)        # (B, L)
        mask_seq = torch.stack(alive_masks, dim=1)   # (B, L)

        # Mask inactive tail positions with -1 in symbol_ids and zero in msg_tokens
        active_bool = mask_seq > 0.5
        masked_ids = torch.where(active_bool, id_seq, torch.full_like(id_seq, -1))
        lengths = active_bool.long().sum(dim=1).clamp(min=self.min_msg_len)

        msg_tokens = self.out_norm(self.to_dmodel(q_seq) + self.pos_emb) * mask_seq.unsqueeze(-1)
        commit_loss = 0.10 * (commit_acc / self.max_msg_len) + 0.05 * stop_reg + 0.25 * div_loss

        if self.training:
            self._maybe_evolve_vocabulary(
                torch.stack(z_steps, dim=1),
                id_seq,
                torch.stack(dist_steps, dim=1),
            )

        return msg_tokens, masked_ids, commit_loss, lengths

    def symbol_to_glyph_and_phonetic(self, sym_id: int) -> Tuple[str, str]:
        """Deterministically derive a distinct emergent glyph & syllable from the symbol's whitened unit vector."""
        if sym_id < 0 or sym_id >= self.max_vocab:
            return "∎", ""
        n_act = max(2, min(int(self.active_vocab.item()), self.max_vocab))
        cb = F.normalize(self.codebook.detach()[:n_act].float().cpu(), dim=-1)
        center = cb.mean(dim=0)
        std = cb.std(dim=0, unbiased=False).clamp(min=1e-3)
        raw_v = F.normalize(self.codebook.detach()[sym_id].float().cpu(), dim=-1)
        v_norm = (raw_v - center) / std
        # Fixed orthogonal projection spreads correlated axes evenly across glyph & phonetic bits (0 extra params!)
        if not hasattr(self, "_ortho_proj") or self._ortho_proj.shape[0] != self.code_dim:
            gen = torch.Generator().manual_seed(202605)
            mat = torch.randn(self.code_dim, self.code_dim, generator=gen)
            q_mat, _ = torch.linalg.qr(mat)
            self._ortho_proj = q_mat
        v = v_norm @ self._ortho_proj
        # 4 sign bits -> 16 geometric primary radicals (nearby vectors still share strokes!)
        b0 = 1 if v[0].item() >= 0 else 0
        b1 = 1 if v[1].item() >= 0 else 0
        b2 = 1 if v[2].item() >= 0 else 0
        b3 = 1 if v[3].item() >= 0 else 0
        rad_idx = (b0 << 3) | (b1 << 2) | (b2 << 1) | b3

        # Next 3 sign bits -> 8 modifier strokes
        m0 = 1 if v[4].item() >= 0 else 0
        m1 = 1 if v[5].item() >= 0 else 0
        m2 = 1 if v[6].item() >= 0 else 0
        mod_idx = (m0 << 2) | (m1 << 1) | m2

        # Next dimensions -> onset + vowel + coda syllable
        o_idx = ((1 if v[7].item() >= 0 else 0) << 3) | ((1 if v[8].item() >= 0 else 0) << 2) | ((1 if v[9].item() >= 0 else 0) << 1) | (1 if v[10].item() >= 0 else 0)
        v_idx = ((1 if v[11].item() >= 0 else 0) << 2) | ((1 if v[12].item() >= 0 else 0) << 1) | (1 if v[13].item() >= 0 else 0)
        c_idx = ((1 if v[14].item() >= 0 else 0) << 2) | ((1 if v[15].item() >= 0 else 0) << 1) | (1 if v[16].item() >= 0 else 0)

        glyph = f"{_PRIMARY_GLYPHS[rad_idx]}{_MODIFIER_STROKES[mod_idx]}"
        phonetic = f"{_PHON_ONSETS[o_idx]}{_PHON_VOWELS[v_idx]}{_PHON_CODAS[c_idx]}"
        return glyph, phonetic

    def render_utterance(self, symbol_ids: Sequence[int]) -> Dict[str, object]:
        """Render a variable-length cellular message into SOMA's visual emergent script + phonetic reading."""
        valid = [int(s) for s in symbol_ids if int(s) >= 0]
        glyphs: List[str] = []
        syllables: List[str] = []
        for s in valid:
            g, ph = self.symbol_to_glyph_and_phonetic(s)
            glyphs.append(g)
            syllables.append(ph)

        # Group into readable 2-glyph cellular "words" separated by ·, ending with stop glyph ∎
        word_groups: List[str] = []
        phon_groups: List[str] = []
        for i in range(0, len(glyphs), 2):
            word_groups.append("".join(glyphs[i : i + 2]))
            phon_groups.append("-".join(syllables[i : i + 2]))

        script_str = (" · ".join(word_groups) + " ∎") if word_groups else "∎"
        phon_str = " · ".join(phon_groups) if phon_groups else ""
        return {
            "ids": valid,
            "length": len(valid),
            "active_vocab": self.num_active_symbols,
            "script": script_str,
            "phonetic": phon_str,
        }
