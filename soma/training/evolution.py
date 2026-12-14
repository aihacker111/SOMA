"""Cellular Evolution Engine v2.0:
  - Multi-Epoch Real-Data Curriculum (Language, Math, Proof, Physics, Biology, CS)
  - Hybrid Muon+AdamW with Momentum-Preserving Mitosis/Surgery & Expiring Mother Protection
  - Held-Out Tournament Selection + Controlled Self-Surgery (with Adapt-Only Control Arm)
  - Honest Sandbox Evaluation (ROM/Hippocampus disabled during eval; native Lean 4 gate on Proof GRPO)
  - Shared Hippocampus + REM Sleep Self-Play + Tier-3 Episodic Spores + metrics.jsonl logging
"""

from __future__ import annotations

import copy
import json
import math
import random
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from soma.core.byte_codec import BYTE_VOCAB_SIZE
from soma.core.cell import LoopedCell
from soma.core.checkpoint import save_organism_checkpoint
from soma.core.device import RuntimeDevice, autocast_context
from soma.core.empowerment import VariationalEmpowermentOrgan
from soma.core.genome import CellMetabolism, mutate_cell_genome
from soma.core.nca_tissue import TissueReplayPool
from soma.core.organism import EvoOrganism
from soma.core.surgeon import (
    SURGERY_ACTIONS,
    SurgeryRecord,
    apply_merge_cells_surgery,
    apply_redo_neuron_surgery,
    apply_rewire_loops_surgery,
    build_brain_telemetry,
    restore_organism_snapshot,
    should_trigger_organic_mitosis,
    snapshot_organism_cells,
)
from soma.core.tokenizer import SymbolTokenizer
from soma.core.progress import LiveProgressBar as _LiveProgressBar, format_duration as _fmt_duration
from soma.env.sandbox import SymbolicLibrary, evaluate_process_steps, verify_in_sandbox
from soma.env.universe import ScientificUniverse
from soma.interface.live_telemetry import SolarStageTelemetry
from soma.memory.hippocampus import SharedHippocampus
from soma.memory.mini_rag import MiniRAGTruthStore
from soma.memory.spores import EpisodicSporeBank
from soma.memory.translator import CellularLanguageTranslator, format_reasoning_report
from soma.modalities.vocal_tract import save_wav_16k
from .muon import HybridMuonAdamW, build_hybrid_muon_optimizer, set_hybrid_muon_lr, sync_hybrid_muon_optimizer


@dataclass
class EvolutionEvent:
    step: int
    epoch: str
    event_type: str
    mother_cell: int
    child_cell: int
    specialty: str
    tournament_scores: List[float]
    total_params: int


class CellularEvolutionEngine:
    """Orchestrates multi-epoch evolution of an EvoOrganism on CUDA, CPU, or MPS."""

    def __init__(
        self,
        organism: EvoOrganism,
        tokenizer: SymbolTokenizer,
        universe: ScientificUniverse,
        runtime: RuntimeDevice,
        run_dir: Path,
        lr: float = 1.5e-3,
        mother_lr_scale: float = 0.15,
        shell_lr_scale: float = 0.25,
        mutation_std: float = 0.015,
        tournament_candidates: int = 3,
        tournament_eval_steps: int = 6,
        jepa_loss_weight: float = 0.35,
        deep_supervision_weight: float = 0.25,
        halt_kl_weight: float = 0.05,
        load_balance_weight: float = 0.02,
        broca_loss_weight: Optional[float] = None,
        vocal_loss_weight: float = 0.0,
        sleep_replay_steps: int = 4,
        enable_self_surgery: bool = True,
        use_native_lean: bool = False,
        resume_dir: Optional[Path] = None,
        eco_selection: bool = False,
        asymmetric_colony: bool = True,
        variable_loops: bool = True,
        seed: int = 42,
    ) -> None:
        self.organism = organism.to(runtime.device)
        self.tokenizer = tokenizer
        self.universe = universe
        self.runtime = runtime
        self.run_dir = run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.base_lr = lr
        self.mother_lr_scale = mother_lr_scale
        self.shell_lr_scale = shell_lr_scale
        self.mutation_std = mutation_std
        self.tournament_candidates = tournament_candidates
        self.tournament_eval_steps = tournament_eval_steps
        self.jepa_loss_weight = jepa_loss_weight
        self.deep_supervision_weight = deep_supervision_weight
        self.halt_kl_weight = halt_kl_weight
        self.load_balance_weight = load_balance_weight
        # Disable legacy broca_loss when resuming pretrained base or using NCA Tissue:
        # `forward_broca_translate` bypasses Prelude+H-Net+Coda and corrupts Cell 0 + final_norm + token_emb!
        # Living Utterance (`fsq_bus`) handles GOD language without touching Cell 0.
        if broca_loss_weight is None:
            self.broca_loss_weight = (
                0.0 if (resume_dir is not None or getattr(organism, "nca_tissue", None) is not None) else 0.15
            )
        else:
            self.broca_loss_weight = float(broca_loss_weight)
        self.vocal_loss_weight = vocal_loss_weight
        self.sleep_replay_steps = sleep_replay_steps
        self.enable_self_surgery = enable_self_surgery
        self.use_native_lean = use_native_lean
        self.eco_selection = bool(eco_selection)
        self.asymmetric_colony = bool(asymmetric_colony)
        self.variable_loops = bool(variable_loops)
        self.metabolism = CellMetabolism()
        self.rng = random.Random(seed)

        self.resume_dir = resume_dir
        if runtime.mode == "cuda":
            torch.set_float32_matmul_precision("high")
        self.library = SymbolicLibrary.load(resume_dir / "symbolic_library.json") if (resume_dir is not None and resume_dir.exists()) else SymbolicLibrary()
        self.rom_rag = MiniRAGTruthStore(rom_path=(resume_dir / "truth_rom.jsonl") if (resume_dir is not None and (resume_dir / "truth_rom.jsonl").exists()) else (self.run_dir / "truth_rom.jsonl"))
        if self.universe.real_hub is not None and self.universe.real_hub.has_any():
            self.rom_rag.index_from_real_hub(self.universe.real_hub, max_per_dataset=120)

        # Load persisted Tier-3 Unbounded Episodic Spore Bank (0 trainable params!)
        if resume_dir is not None and (resume_dir / "episodic_spores.pt").exists():
            self.organism.spore_bank = EpisodicSporeBank.load(
                resume_dir / "episodic_spores.pt", d_model=self.organism.d_model
            )
        self._lp_ema: float = 0.0
        self._lp_var_ema: float = 0.05
        self._emp_mi_ema: float = 0.0
        self._lm_ema: float = 0.0
        # Complementary Learning Systems: Hippocampal SWR Buffer (awake-only encoding, refractory max_age=2!)
        self.tissue_replay_pool = TissueReplayPool(capacity=96, max_age=2)
        self._anneal_step_emb: bool = (
            bool(getattr(self.organism, "equilibrium_mode", False))
            and float(getattr(self.organism, "step_emb_scale", 0.0)) > 0.0
        )
        self._init_step_emb_scale: float = float(getattr(self.organism, "step_emb_scale", 1.0))
        # Biological Synaptic Consolidation Anchor (Frey & Morris 1997 / Kirkpatrick EWC, +0 model params!):
        # Elastically tethers Mother Cell 0's pretrained trunk so English fluency is preserved directionally
        # while allowing Attention to rotate cleanly to read SFT dialogue prompts!
        self._synaptic_anchor: List[tuple[nn.Parameter, torch.Tensor]] = []
        if resume_dir is not None and len(self.organism.cells) > 0:
            raw_m0 = getattr(self.organism.cells[0], "_orig_mod", self.organism.cells[0])
            self._synaptic_anchor = [
                (p, p.detach().clone())
                for n, p in raw_m0.named_parameters()
                if p.requires_grad and p.ndim >= 2 and ("blocks." in n or "input_inject" in n)
            ]

        if resume_dir is not None and resume_dir.exists():
            self.hippocampus = SharedHippocampus.load(resume_dir / "hippocampus_memories.json")
            dict_p = resume_dir / "cellular_dictionary.json"
            self.translator = (
                CellularLanguageTranslator.load(dict_p)
                if dict_p.exists()
                else CellularLanguageTranslator(vocab_size=self.organism.fsq_bus.vocab_size)
            )
            hist_p = resume_dir / "evolution_history.json"
            if hist_p.exists():
                self.history = [EvolutionEvent(**ev) for ev in json.loads(hist_p.read_text(encoding="utf-8"))]
            else:
                self.history = []
            # Protect Root Cell 0 immediately on --resume from Pretrain / NCA Tissue / Multi-cell!
            is_fresh_pretrain_handoff = (
                (resume_dir / "pretrain_metrics.jsonl").exists()
                and not hist_p.exists()
            )
            has_multi = (
                self.organism.num_cells > 1
                or self.organism.nca_tissue is not None
                or is_fresh_pretrain_handoff
            )
            self.protected_cells = {0} if has_multi else set()
            self.protected_until: Dict[int, int] = {}
            self.global_step = self.history[-1].step if self.history else 0
            # Stage-1 -> Stage-2 Zero-Shock Vision Damping: Stage 1 pretrain is text-only (vision_encoder untrained).
            # Damp vision LayerNorm scale (1.0 -> 0.15) so 16 random visual tokens don't drown out short prompts like "hi"!
            if is_fresh_pretrain_handoff and hasattr(self.organism, "vision_encoder"):
                with torch.no_grad():
                    v_norm = getattr(self.organism.vision_encoder, "norm", None)
                    if v_norm is not None and hasattr(v_norm, "weight") and v_norm.weight is not None:
                        if float(v_norm.weight.abs().mean().item()) > 0.5:
                            v_norm.weight.mul_(0.15)
                    tv_norm = getattr(self.organism.target_vision_encoder, "norm", None)
                    if tv_norm is not None and hasattr(tv_norm, "weight") and tv_norm.weight is not None:
                        if float(tv_norm.weight.abs().mean().item()) > 0.5:
                            tv_norm.weight.mul_(0.15)
        else:
            self.hippocampus = SharedHippocampus(max_memories=256)
            self.translator = CellularLanguageTranslator(vocab_size=self.organism.fsq_bus.vocab_size)
            self.history = []
            self.protected_cells = set()
            self.protected_until = {}
            self.global_step = 0
        self.mother_protect_duration: int = 250  # Temporary protection for non-root mother cells (expires automatically!)

        self.lang_log_path = self.run_dir / "emergent_language.jsonl"
        self.chronicle_log_path = self.run_dir / "language_chronicle.jsonl"
        self.metrics_log_path = self.run_dir / "metrics.jsonl"
        self.telemetry = SolarStageTelemetry(self.run_dir, stage="evolve", min_interval_s=1.5)
        if resume_dir is None or resume_dir.resolve() != self.run_dir.resolve():
            for p in (self.lang_log_path, self.chronicle_log_path, self.metrics_log_path):
                if p.exists():
                    p.unlink()

        self.surgery_history: List[SurgeryRecord] = []
        if resume_dir is not None and (resume_dir / "surgery_history.json").exists():
            self.surgery_history = [
                SurgeryRecord(**r) for r in json.loads((resume_dir / "surgery_history.json").read_text(encoding="utf-8"))
            ]

        self.scaler = torch.amp.GradScaler(
            "cuda",
            enabled=(runtime.use_amp and runtime.mode == "cuda" and runtime.amp_dtype == torch.float16),
        )
        self.optimizer = self._build_optimizer(lr_mult=1.0)
        self.surgeon_optimizer = torch.optim.AdamW(self.organism.meta_surgeon.parameters(), lr=3e-3, weight_decay=1e-4)

    def _cell_specialties(self) -> Dict[int, str]:
        tissue = getattr(self.organism, "nca_tissue", None)
        if tissue is not None:
            return {i: sp for i, sp in enumerate(tissue.cell_specialties)}
        return {i: c.specialty for i, c in enumerate(self.organism.cells)}

    def _active_protected_cells(self) -> set[int]:
        """Cell 0 stays protected once colonies form; non-root mothers expire automatically after N steps."""
        active = set(self.protected_cells)
        expired = [cid for cid, until_step in self.protected_until.items() if self.global_step >= until_step]
        for cid in expired:
            self.protected_until.pop(cid, None)
            if cid != 0:
                active.discard(cid)
        self.protected_cells = active
        return active

    def _protect_mother(self, mother_idx: int) -> None:
        if mother_idx == 0:
            self.protected_cells.add(0)
        else:
            self.protected_cells.add(mother_idx)
            self.protected_until[mother_idx] = self.global_step + self.mother_protect_duration

    def _compute_group_lr_scales(self) -> Dict[int, float]:
        protected = self._active_protected_cells()
        group_scales: Dict[int, float] = {}
        # When resuming a pretrained base, protect the English reading/writing shell (0.25x LR) and
        # Mother Cell 0 (0.15x LR) while letting newborn NCA Tissue daughters / adapters learn at full 1.0x LR!
        if self.resume_dir is not None and self.shell_lr_scale < 1.0:
            shell_prefixes = ("token_emb.", "engram_ram.", "prelude.", "hnet_router.", "coda.", "final_norm.")
            for name, p in self.organism.named_parameters():
                if any(name.startswith(pref) for pref in shell_prefixes):
                    group_scales[id(p)] = float(self.shell_lr_scale)
        for idx, cell in enumerate(self.organism.cells):
            base_scale = self.mother_lr_scale if idx in protected else 1.0
            for n_c, p in cell.named_parameters():
                # Keep Mother Cell 0's English backbone protected at `mother_lr_scale`, while unlocking its
                # inter-cellular speech mouth (`bus_out_proj`) & ears (`bus_cross_attn`) at full 1.0x LR!
                if n_c.startswith("bus_cross_attn.") or n_c.startswith("bus_out_proj."):
                    group_scales[id(p)] = 1.0
                else:
                    group_scales[id(p)] = base_scale
        return group_scales

    def _evolution_named_params(self):
        surgeon_ids = {id(p) for p in self.organism.meta_surgeon.parameters()}
        return [(n, p) for n, p in self.organism.named_parameters() if id(p) not in surgeon_ids and p.requires_grad]

    def _build_optimizer(self, lr_mult: float = 1.0) -> HybridMuonAdamW:
        eff_lr = self.base_lr * lr_mult
        # Exact Moonlight RMS=0.20 scaling: use gentle muon_lr_mult=0.5 in Stage 2 Evolution!
        return build_hybrid_muon_optimizer(
            self._evolution_named_params(),
            base_lr=eff_lr,
            muon_lr_mult=0.5,
            weight_decay=0.02,
            group_lr_scales=self._compute_group_lr_scales(),
        )

    def _sync_optimizer_preserve_state(
        self,
        lr_mult: float = 1.0,
        param_remap: Optional[Sequence[tuple[nn.Parameter, nn.Parameter]]] = None,
    ) -> None:
        """Update optimizer groups after mitosis/budding/apoptosis/surgery while preserving 100% of surviving momentum!"""
        eff_lr = self.base_lr * lr_mult
        if isinstance(self.optimizer, HybridMuonAdamW):
            sync_hybrid_muon_optimizer(
                self.optimizer,
                self._evolution_named_params(),
                base_lr=eff_lr,
                muon_lr_mult=0.5,
                weight_decay=0.02,
                group_lr_scales=self._compute_group_lr_scales(),
                param_remap=param_remap,
            )
        else:
            self.optimizer = self._build_optimizer(lr_mult=lr_mult)

    def _apply_cosine_lr(self, step_in_epoch: int, total_steps: int) -> None:
        """WSD (Warmup -> Stable -> Decay) LR schedule (MiniCPM / SmolLM2):
        5% linear warmup -> 75% stable peak LR (lets NCA budding & specialization mature!) -> 20% sharp cosine decay."""
        # Expire any temporary non-root mother cell protections cleanly without dropping momentum!
        had_expired = any(self.global_step >= until for until in self.protected_until.values())
        if had_expired:
            self._sync_optimizer_preserve_state(lr_mult=1.0)
        tot = max(total_steps, 1)
        warmup = min(300, max(10, int(0.05 * tot))) if tot >= 40 else 0
        stable_end = max(warmup, int(0.80 * tot)) if tot >= 40 else warmup
        if warmup > 0 and step_in_epoch <= warmup:
            mult = 0.05 + 0.95 * (float(step_in_epoch) / float(warmup))
        elif step_in_epoch <= stable_end:
            mult = 1.0
        else:
            decay_steps = max(1, tot - stable_end)
            progress = min(1.0, max(0.0, float(step_in_epoch - stable_end) / float(decay_steps)))
            mult = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * progress))
        set_hybrid_muon_lr(self.optimizer, self.base_lr * mult)

    def _reset_listener_optimizer_state(self) -> None:
        """Clear stale AdamW/Muon momentum on `fsq_bus.listen_*` right after Cultural Iterated Learning Bottleneck."""
        bus = getattr(self.organism, "fsq_bus", None)
        if bus is None:
            return
        for mod_name in ("listen_down", "listen_conv", "listen_attn", "listen_out"):
            mod = getattr(bus, mod_name, None)
            if mod is not None:
                for p in mod.parameters():
                    self.optimizer.state.pop(p, None)

    @staticmethod
    def _sample_balanced_ce(
        logits: torch.Tensor,
        target_ids: torch.Tensor,
        label_smoothing: float = 0.0,
    ) -> torch.Tensor:
        """Sample-Balanced Byte NLL (+0 params): gives EVERY turn in the batch equal gradient weight
        regardless of byte length so 250-byte essays never drown 15-byte greetings/short QA by 10x!"""
        bsz, seq_t, vocab = logits.shape
        tok_ce = F.cross_entropy(
            logits.reshape(-1, vocab),
            target_ids.reshape(-1),
            ignore_index=-100,
            label_smoothing=label_smoothing,
            reduction="none",
        ).view(bsz, seq_t)
        valid = (target_ids != -100).to(tok_ce.dtype)
        per_sample_cnt = valid.sum(dim=1)
        has_valid = per_sample_cnt > 0.5
        if not bool(has_valid.any().item()):
            return tok_ce.sum() * 0.0
        per_sample_nll = (tok_ce * valid).sum(dim=1) / per_sample_cnt.clamp(min=1.0)
        return per_sample_nll[has_valid].mean()

    def _compute_losses(self, out, target_ids: torch.Tensor, label_smoothing: float = 0.0) -> Dict[str, torch.Tensor]:
        lm_loss = self._sample_balanced_ce(out.logits, target_ids, label_smoothing=label_smoothing)
        mid_lm_loss = self._sample_balanced_ce(out.mid_logits, target_ids, label_smoothing=label_smoothing)
        # MTP 2-Step Lookahead Loss: predicts target_ids[:, 1:] from mtp_logits[:, :-1]
        if getattr(out, "mtp_logits", None) is not None and target_ids.shape[1] > 1:
            mtp_loss = self._sample_balanced_ce(out.mtp_logits[:, :-1, :], target_ids[:, 1:])
        else:
            mtp_loss = torch.zeros_like(lm_loss)

        # Thalamic Visual Gating: compute JEPA + VICReg ONLY on samples with active retinal input (`has_vision_mask`).
        # When eyes are closed (pure language), NEVER run VICReg on dark retinas!
        vis_mask = getattr(out, "has_vision_mask", None)
        has_active_vis = (out.jepa_target is not None) and (vis_mask is None or bool(vis_mask.any().item()))
        if has_active_vis and out.jepa_target is not None:
            if vis_mask is not None and not bool(vis_mask.all().item()):
                jp_p = out.jepa_pred[vis_mask].float()
                jp_t = out.jepa_target[vis_mask].float().detach()
                z = out.jepa_current[vis_mask].float()
                gs_sub = out.gaussian_surprisal[vis_mask] if getattr(out, "gaussian_surprisal", None) is not None else None
            else:
                jp_p = out.jepa_pred.float()
                jp_t = out.jepa_target.float().detach()
                z = out.jepa_current.float()
                gs_sub = getattr(out, "gaussian_surprisal", None)

            p_n = F.normalize(jp_p, dim=-1)
            t_n = F.normalize(jp_t, dim=-1)
            pred_loss = (1.0 - (p_n * t_n).sum(dim=-1)).mean()

            # Exact arXiv:1703.01732 Gaussian Dynamics NLL calibration (teaches calibrated variance sigma^2!)
            if gs_sub is not None and gs_sub.numel() > 0:
                gauss_nll = gs_sub.mean().to(pred_loss.dtype).clamp(-2.0, 6.0)
                pred_loss = pred_loss + 0.20 * F.relu(gauss_nll + 1.0)

            if z.shape[0] >= 4:
                std = torch.sqrt(z.var(dim=0, unbiased=False) + 1e-4)
                var_loss = F.relu(1.0 - std).mean()
                zc = z - z.mean(dim=0, keepdim=True)
                cov = (zc.t() @ zc) / max(z.shape[0] - 1, 1)
                off_diag = cov - torch.diag(torch.diag(cov))
                n_pairs = max(z.shape[1] * max(z.shape[1] - 1, 1), 1)
                cov_loss = off_diag.pow(2).sum() / n_pairs
                jepa_loss = pred_loss + 0.50 * var_loss + 0.25 * cov_loss
            else:
                jepa_loss = pred_loss
        else:
            jepa_loss = torch.zeros_like(lm_loss)

        bus_commit = out.bus_commit_loss if out.bus_commit_loss is not None else torch.zeros_like(lm_loss)
        hnet_ratio = out.hnet_ratio_loss if getattr(out, "hnet_ratio_loss", None) is not None else torch.zeros_like(lm_loss)
        niche_div = out.niche_div_loss if getattr(out, "niche_div_loss", None) is not None else torch.zeros_like(lm_loss)
        social_emp = out.social_emp_loss if getattr(out, "social_emp_loss", None) is not None else torch.zeros_like(lm_loss)
        mem_emp = out.mem_emp_loss if getattr(out, "mem_emp_loss", None) is not None else torch.zeros_like(lm_loss)

        # Monotonic Depth Loss (+0 params): deeper recurrent loops MUST strictly improve over mid loops!
        mono_depth_loss = F.relu(lm_loss - mid_lm_loss.detach() + 0.01)
        eq_res = (
            out.eq_residual_loss
            if getattr(out, "eq_residual_loss", None) is not None
            else torch.zeros_like(lm_loss)
        )
        tissue_div = (
            out.tissue_div_loss
            if getattr(out, "tissue_div_loss", None) is not None
            else torch.zeros_like(lm_loss)
        )
        ref_l = (
            out.ref_loss
            if getattr(out, "ref_loss", None) is not None
            else torch.zeros_like(lm_loss)
        )

        total = (
            lm_loss
            + self.deep_supervision_weight * mid_lm_loss
            + 0.06 * mono_depth_loss
            + 0.12 * mtp_loss
            + self.jepa_loss_weight * jepa_loss
            + self.halt_kl_weight * out.halt_kl_loss
            + self.load_balance_weight * out.load_balance_loss
            + 0.25 * bus_commit
            + 0.12 * ref_l
            + 0.15 * hnet_ratio
            + 0.04 * niche_div
            + 0.03 * social_emp
            + 0.16 * mem_emp
            + 0.04 * eq_res
            + 0.10 * tissue_div
        )
        return {
            "total": total,
            "lm": lm_loss,
            "mid_lm": mid_lm_loss,
            "mtp": mtp_loss,
            "jepa": jepa_loss,
            "halt_kl": out.halt_kl_loss,
            "lb": out.load_balance_loss,
            "ref": ref_l,
        }

    @staticmethod
    def _strip_prompt_tags(prompt_text: str) -> str:
        """Extract clean prompt concept text (NEVER touches response/answer!) for GOD-contact grounding."""
        import re

        txt = re.sub(r"<MEM>.*?</MEM>", "", prompt_text, flags=re.DOTALL)
        txt = re.sub(r"<[A-Z_/]+>", "", txt)
        txt = txt.replace("|", " ").strip()
        return " ".join(txt.split())[:40]

    @torch.no_grad()
    def _extract_surprisal_salient_targets(
        self,
        samples: Sequence[Any],
        logits: torch.Tensor,
        input_ids: torch.Tensor,
        prompt_lens: torch.Tensor,
        stage: str,
        complementary: bool = False,
    ) -> List[str]:
        """
        Unbiased Contiguous Surprisal-Salient Clause Extractor (0% hardcoded stopwords, 0% answer leak!):
        Uses the organism's OWN strictly-causal prompt surprisal `I(t) = -log P(x_{t+1} | x_{<=t})` (strictly
        inside `t < prompt_len - 1`) to select the highest-information CONTIGUOUS grammatical phrase:
          - Position-normalizes word #0 (`0.55x` when `len(words) >= 3`) to remove artificial zero-context
            initial-word entropy bias (so 'What'/'Can'/'I' no longer hijack every target!).
          - Always emits a contiguous grammatical clause (`<=22` chars pidgin, `<=30` creole, `<=36` english)
            rather than disconnected fragment words.
          - When `complementary=True` (for Responder cell), selects a complementary non-overlapping facet of the
            same prompt when available -> two cells articulate distinct, meaningful English facets!
        """
        import re

        bsz = min(len(samples), int(logits.shape[0]))
        results: List[str] = []
        log_probs = F.log_softmax(logits.detach().float(), dim=-1)
        max_span_chars = 22 if stage == "pidgin" else (30 if stage == "creole" else 36)

        for b in range(bsz):
            s = samples[b]
            raw_clean = re.sub(r"<MEM>.*?</MEM>", "", str(s.prompt), flags=re.DOTALL)
            raw_clean = re.sub(r"<[A-Z_/]+>", "", raw_clean).replace("|", " ").strip()
            clean = " ".join(raw_clean.split())[:120]
            if not clean:
                results.append(str(getattr(s, "epoch", "language")))
                continue
            words = clean.split()
            if len(words) <= 2 or len(clean) <= max_span_chars:
                results.append(clean[:max_span_chars])
                continue

            # Compute strictly-causal prompt-only byte surprisal (NEVER reads >= prompt_len!)
            p_len = max(2, min(int(prompt_lens[b].item()), int(input_ids.shape[1]) - 1))
            tgt_p = input_ids[b, 1:p_len]
            lp_p = log_probs[b, : p_len - 1, :]
            byte_surp = (-lp_p.gather(-1, tgt_p.unsqueeze(-1)).squeeze(-1)).cpu().tolist()
            p_ids_list = tgt_p.cpu().tolist()
            byte_chars: List[Tuple[str, float]] = []
            for tid, surp in zip(p_ids_list, byte_surp):
                if 24 + 32 <= tid < 24 + 127:
                    byte_chars.append((chr(tid - 24), float(surp)))
            p_str = "".join(ch for ch, _ in byte_chars).lower()

            word_scores: List[Tuple[int, str, float]] = []
            search_pos = 0
            for w_idx, w in enumerate(words):
                w_low = w.lower()
                found = p_str.find(w_low, search_pos)
                if found >= 0:
                    span_vals = [byte_chars[k][1] for k in range(found, min(found + len(w_low), len(byte_chars)))]
                    score = sum(span_vals) / max(len(span_vals), 1)
                    search_pos = found + len(w_low)
                else:
                    score = 0.25 * math.log1p(len(w_low))
                # Pure Shannon position-bias correction: word #0 right after `<LANG>` has zero prior context!
                if w_idx == 0 and len(words) >= 3:
                    score *= 0.55
                word_scores.append((w_idx, w, score))

            # Enumerate all contiguous grammatical spans fitting within `max_span_chars`
            spans: List[Tuple[float, int, int, str]] = []
            for start_i in range(len(word_scores)):
                acc_w: List[str] = []
                acc_s: List[float] = []
                cur_len = 0
                for j in range(start_i, len(word_scores)):
                    wj = word_scores[j][1]
                    add_l = len(wj) + (1 if acc_w else 0)
                    if cur_len + add_l > max_span_chars and acc_w:
                        break
                    acc_w.append(wj)
                    acc_s.append(word_scores[j][2])
                    cur_len += add_l
                    # Information density: rewards rich multi-word phrases over single stray tokens
                    density = sum(acc_s) / math.sqrt(float(len(acc_s)))
                    spans.append((density, start_i, j, " ".join(acc_w)))

            if not spans:
                results.append(clean[:max_span_chars])
                continue

            spans.sort(key=lambda x: x[0], reverse=True)
            best_primary = spans[0]
            if not complementary:
                results.append(best_primary[3][:max_span_chars])
            else:
                # Responder picks the strongest complementary (low-overlap) clause of the same prompt!
                p_lo, p_hi = best_primary[1], best_primary[2]
                picked = best_primary[3]
                for _, lo, hi, sp_txt in spans[1:]:
                    overlap = max(0, min(hi, p_hi) - max(lo, p_lo) + 1)
                    if overlap == 0 and len(sp_txt) >= 5:
                        picked = sp_txt
                        break
                results.append(picked[:max_span_chars])
        return results

    def train_step(self, epoch: str, batch_size: int, loops: Optional[int] = None) -> Dict[str, object]:
        self.organism.train()
        tissue = getattr(self.organism, "nca_tissue", None)
        # Biological Hippocampal SWR Consolidation: 12.5% diverse awake-episode replay (never 1-sample clone loops!)
        min_swr_batch = min(max(2, batch_size // 4), 8)
        use_replay = (
            tissue is not None
            and (self.global_step % 8 == 7)
            and self.tissue_replay_pool.count_eligible(tissue.num_tissue_cells) >= min_swr_batch
        )
        replay_b = (
            self.tissue_replay_pool.sample_batch(
                batch_size=min(batch_size, 16),
                num_cells=tissue.num_tissue_cells,
                device=self.runtime.device,
                rng=self.rng,
                damage_prob=0.50,
                damage_noise_std=0.14,
                min_batch=min_swr_batch,
            )
            if (use_replay and tissue is not None)
            else None
        )
        init_tissue_streams: Optional[torch.Tensor] = None
        if replay_b is not None:
            images = replay_b["images"]
            next_images = replay_b["next_images"]
            input_ids = replay_b["input_ids"]
            target_ids = replay_b["target_ids"]
            prompt_lens = replay_b["prompt_lens"]
            init_tissue_streams = replay_b["init_streams"]
            samples = []
        else:
            batch = self.universe.sample_batch(
                epoch=epoch,
                batch_size=batch_size,
                tokenizer=self.tokenizer,
                max_seq_len=self.organism.max_seq_len,
                rng=self.rng,
                latent_steps=int(getattr(self.organism, "train_latent_steps", 0)),
            )
            images = batch["images"].to(self.runtime.device)
            next_images = batch["next_images"].to(self.runtime.device)
            input_ids = batch["input_ids"].to(self.runtime.device)
            target_ids = batch["target_ids"].to(self.runtime.device)
            prompt_lens = batch["prompt_lens"].to(self.runtime.device)
            samples = batch["samples"]

        # Variable-Loop Recurrence (+0 params): train across varying depths so inference loop scaling truly works!
        eff_loops = loops if loops is not None else self.organism.default_loops
        step_loops = eff_loops
        if self.variable_loops and eff_loops >= 8 and self.rng.random() < 0.30:
            step_loops = self.rng.randint(max(4, eff_loops // 2), eff_loops)

        self.optimizer.zero_grad(set_to_none=True)
        broca_loss_val = 0.0
        god_intel_val = 0.0
        vocal_loss_val = 0.0
        # Keep label smoothing at 0.0 for byte-level LM: smoothing smears probability onto control/special tags!
        lm_smooth = 0.0
        has_multi_cells = (self.organism.num_cells >= 2) or (tissue is not None and tissue.num_tissue_cells >= 2)
        use_asym = self.asymmetric_colony and has_multi_cells
        # Stochastic 50% Asymmetric Lewis Masking (matches Dropout): odd daughters experience BOTH masked
        # communication-pressure steps AND unmasked eval-distribution steps — eliminates train/eval distribution shift!
        step_asym = use_asym and (self.rng.random() < 0.50)
        with autocast_context(self.runtime):
            out = self.organism(
                images,
                input_ids,
                next_images=next_images,
                loops=step_loops,
                prompt_lens=prompt_lens,
                asymmetric_colony=step_asym,
                init_tissue_streams=init_tissue_streams,
            )
            losses = self._compute_losses(out, target_ids, label_smoothing=lm_smooth)
            total_loss = losses["total"]

            # Safe Bounded Opening-Span SimPO Context-Contrastive Loss (+0 params, 0% hardcoding!):
            #   - Uses EXACT SAME `asymmetric_colony=step_asym` as `out` -> MATHEMATICALLY ZERO mask shortcut!
            #   - Evaluates ONLY the first 24 opening response bytes (where prompt relevance is decided, never harming grammar).
            #   - Filters false negatives (skips pairs whose prompt features have cosine sim > 0.65).
            #   - Uses bounded log-sigmoid with clamped `neg_nll` ceiling (NEVER unbounded gradient ascent on English!).
            if (
                replay_b is None
                and epoch == "language"
                and int(input_ids.shape[0]) >= 4
                and (self.global_step % 4 == 0)
                and float(losses["lm"].detach().item()) < 2.2
            ):
                k_c = min(int(input_ids.shape[0]), 6)
                pad_id_c = int(self.tokenizer.PAD_ID)
                max_l_c = int(self.organism.max_seq_len)
                # Prompt-feature similarity filter to avoid penalizing accidentally-similar prompts (e.g. two greetings!)
                p_feats = (
                    F.normalize(out.spore_candidate[0][:k_c].detach().float(), dim=-1)
                    if getattr(out, "spore_candidate", None) is not None
                    else None
                )
                neg_inps: List[List[int]] = []
                neg_tgts: List[List[int]] = []
                neg_plens: List[int] = []
                pos_keep_idx: List[int] = []
                open_span = 24
                for ci in range(k_c):
                    cj = (ci + 1) % k_c
                    if p_feats is not None and float((p_feats[ci] * p_feats[cj]).sum().item()) > 0.65:
                        continue
                    pi_len = max(1, min(int(prompt_lens[ci].item()), int(input_ids.shape[1])))
                    p_toks_i = [t for t in input_ids[ci, :pi_len].tolist() if t != pad_id_c]
                    r_toks_j = [t for t in target_ids[cj].tolist() if t != -100 and t != pad_id_c][:open_span]
                    if len(p_toks_i) < 2 or len(r_toks_j) < 2:
                        continue
                    neg_full = (p_toks_i + r_toks_j)[:max_l_c]
                    if len(neg_full) <= len(p_toks_i) + 1:
                        continue
                    neg_inps.append(neg_full[:-1])
                    neg_tgts.append([-100] * (len(p_toks_i) - 1) + neg_full[len(p_toks_i) :])
                    neg_plens.append(len(p_toks_i))
                    pos_keep_idx.append(ci)
                if len(neg_inps) >= 2:
                    n_max_l = max(len(x) for x in neg_inps)
                    neg_inp_t = torch.tensor(
                        [x + [pad_id_c] * (n_max_l - len(x)) for x in neg_inps],
                        dtype=torch.long,
                        device=self.runtime.device,
                    )
                    neg_tgt_t = torch.tensor(
                        [y + [-100] * (n_max_l - len(y)) for y in neg_tgts],
                        dtype=torch.long,
                        device=self.runtime.device,
                    )
                    neg_pl_t = torch.tensor(neg_plens, dtype=torch.long, device=self.runtime.device)
                    idx_t = torch.tensor(pos_keep_idx, dtype=torch.long, device=self.runtime.device)

                    # Matched per-sample opening-span NLL (first `open_span` response bytes from already-computed `out.logits`!)
                    pos_logits_sub = out.logits.index_select(0, idx_t)
                    pos_tgt_sub = target_ids.index_select(0, idx_t)
                    pos_pl_sub = prompt_lens.index_select(0, idx_t).unsqueeze(1)
                    pos_t_grid = torch.arange(pos_tgt_sub.shape[1], device=self.runtime.device).unsqueeze(0)
                    pos_open_m = (pos_tgt_sub != -100) & (pos_t_grid < (pos_pl_sub - 1 + open_span))
                    pos_tok_ce = F.cross_entropy(
                        pos_logits_sub.reshape(-1, pos_logits_sub.size(-1)),
                        pos_tgt_sub.reshape(-1),
                        ignore_index=-100,
                        reduction="none",
                    ).view(pos_logits_sub.shape[0], pos_logits_sub.shape[1])
                    pos_v = pos_open_m.to(pos_tok_ce.dtype)
                    pos_nll = (pos_tok_ce * pos_v).sum(dim=1) / pos_v.sum(dim=1).clamp(min=1.0)

                    # Mismatched opening-span NLL with IDENTICAL `asymmetric_colony=step_asym` (ZERO shortcut!)
                    neg_out = self.organism(
                        images.index_select(0, idx_t),
                        neg_inp_t,
                        loops=step_loops,
                        prompt_lens=neg_pl_t,
                        asymmetric_colony=step_asym,
                    )
                    neg_tok_ce = F.cross_entropy(
                        neg_out.logits.reshape(-1, neg_out.logits.size(-1)),
                        neg_tgt_t.reshape(-1),
                        ignore_index=-100,
                        reduction="none",
                    ).view(neg_out.logits.shape[0], neg_out.logits.shape[1])
                    neg_v = (neg_tgt_t != -100).to(neg_tok_ce.dtype)
                    neg_nll = (neg_tok_ce * neg_v).sum(dim=1) / neg_v.sum(dim=1).clamp(min=1.0)

                    # Bounded SimPO log-sigmoid with clamped ceiling so neg_nll NEVER destroys fluent English!
                    gap = (neg_nll.clamp(max=pos_nll.detach() + 1.5) - pos_nll).clamp(-3.0, 3.0)
                    ctx_contrast = (-F.logsigmoid(1.5 * (gap - 0.30))).mean()
                    total_loss = total_loss + 0.05 * ctx_contrast

            # Biological Synaptic Consolidation (Elastic Homeostatic Anchor on pretrained Mother Cell 0 trunk):
            # Preserves Stage-1 English fluency directionally while allowing Attention to adapt cleanly to SFT prompts!
            if self._synaptic_anchor:
                syn_pen = torch.zeros((), device=self.runtime.device, dtype=total_loss.dtype)
                for p_cur, p_ref in self._synaptic_anchor:
                    syn_pen = syn_pen + (p_cur - p_ref).float().pow(2).mean().to(total_loss.dtype)
                total_loss = total_loss + (0.04 / float(len(self._synaptic_anchor))) * syn_pen

            # Diachronic GOD-Contact Language Evolution via Arcuate Fasciculus (SOMA's OWN pretrained `coda`!):
            # Uses Unbiased Contiguous Surprisal-Salient clauses (0% stopwords, 0% answer leak!) AND detached
            # `coda` + `final_norm` + `token_emb` so SOMA's 6.5B-byte English speech cortex is NEVER corrupted!
            god_lvl = float(getattr(self.organism.fsq_bus, "god_contact_level", torch.tensor(0.0)).item())
            lang_stage = str(getattr(self.organism.fsq_bus, "language_stage", "proto"))
            if (
                samples
                and out.bus_tokens is not None
                and god_lvl >= 0.15
                and hasattr(self.organism.fsq_bus, "compute_god_alignment_loss")
            ):
                salient_a = self._extract_surprisal_salient_targets(
                    samples, out.logits, input_ids, prompt_lens, stage=lang_stage, complementary=False
                )
                c_ids_a = torch.tensor(
                    [self.tokenizer.encode(txt or s.epoch, max_len=38, add_bos=True, add_eos=True) for txt, s in zip(salient_a, samples)],
                    dtype=torch.long,
                    device=self.runtime.device,
                )
                god_loss_a, god_intel_a = self.organism.fsq_bus.compute_god_alignment_loss(
                    out.bus_tokens,
                    c_ids_a,
                    self.organism.token_emb.weight.detach(),
                    coda_fn=self.organism.run_arcuate_coda,
                )
                if getattr(out, "bus_tokens_b", None) is not None:
                    salient_b = self._extract_surprisal_salient_targets(
                        samples, out.logits, input_ids, prompt_lens, stage=lang_stage, complementary=True
                    )
                    c_ids_b = torch.tensor(
                        [self.tokenizer.encode(txt or s.epoch, max_len=38, add_bos=True, add_eos=True) for txt, s in zip(salient_b, samples)],
                        dtype=torch.long,
                        device=self.runtime.device,
                    )
                    god_loss_b, god_intel_b = self.organism.fsq_bus.compute_god_alignment_loss(
                        out.bus_tokens_b,
                        c_ids_b,
                        self.organism.token_emb.weight.detach(),
                        coda_fn=self.organism.run_arcuate_coda,
                    )
                    god_loss = 0.5 * (god_loss_a + god_loss_b)
                    god_intel_val = round(0.5 * (god_intel_a + god_intel_b), 4)
                else:
                    god_loss = god_loss_a
                    god_intel_val = god_intel_a
                total_loss = total_loss + (0.30 * god_lvl) * god_loss

            # Legacy detached Broca head: skipped in NCA mode (unified into Cross-Attended Living Utterance above!)
            if tissue is None and samples and out.bus_tokens is not None and self.broca_loss_weight > 0.0:
                tr_inp_list, tr_tgt_list = [], []
                for s in samples:
                    en_target = f"{s.epoch}: {s.thinking_trace}"
                    full_tr = self.tokenizer.encode("<TRANS>" + en_target, max_len=64, add_bos=True, add_eos=True)
                    tr_inp_list.append(full_tr[:-1])
                    tr_tgt_list.append([-100 if (pos == 0 or tok == self.tokenizer.PAD_ID) else tok for pos, tok in enumerate(full_tr[1:])])
                tr_inp = torch.tensor(tr_inp_list, dtype=torch.long, device=self.runtime.device)
                tr_tgt = torch.tensor(tr_tgt_list, dtype=torch.long, device=self.runtime.device)
                broca_logits = self.organism.forward_broca_translate(out.bus_tokens.detach(), tr_inp, loops=min(3, eff_loops))
                broca_loss = F.cross_entropy(broca_logits.reshape(-1, broca_logits.size(-1)), tr_tgt.reshape(-1), ignore_index=-100)
                total_loss = total_loss + self.broca_loss_weight * broca_loss
                broca_loss_val = float(broca_loss.item())

            # Self-Evolving Neural Voice training (active in `voice` & `language` epochs via Differentiable STFT)
            if samples and epoch in {"voice", "language"} and self.vocal_loss_weight > 0.0:
                vocal_texts = [s.target_expr for s in samples[: min(4, len(samples))]]
                real_waves = [getattr(s, "target_wav", None) for s in samples[: min(4, len(samples))]]
                v_loss = self.organism.compute_vocal_evolution_loss(
                    vocal_texts,
                    self.tokenizer,
                    real_target_waves=real_waves,
                    loops=min(3, loops or self.organism.default_loops),
                )
                w_v = 1.0 if epoch == "voice" else self.vocal_loss_weight
                total_loss = total_loss + w_v * v_loss
                vocal_loss_val = float(v_loss.item())

        self.scaler.scale(total_loss).backward()
        self.scaler.unscale_(self.optimizer)
        nn.utils.clip_grad_norm_(self.organism.parameters(), max_norm=1.0)
        self.scaler.step(self.optimizer)
        self.scaler.update()

        self.organism.update_jepa_target(momentum=0.98)
        self.global_step += 1

        # Complementary Learning Systems — AWAKE-ONLY Hippocampal Encoding:
        # Push ONLY fresh awake episodes (`replay_b is None`); NEVER re-encode replayed consolidation echoes!
        if replay_b is None and tissue is not None and getattr(out, "tissue_streams_out", None) is not None:
            self.tissue_replay_pool.push(
                images, next_images, input_ids, target_ids, prompt_lens, out.tissue_streams_out, max_store=4
            )

        # Unified Learning Progress (Visual Gaussian JEPA LP when eyes open; Linguistic Surprisal-Reduction LP when eyes closed!)
        cur_lm_val = float(losses["lm"].item())
        lp_val = 0.0
        if getattr(out, "learning_progress", None) is not None:
            lp_val = float(out.learning_progress.mean().item())
        elif replay_b is None:
            if self._lm_ema <= 0.0:
                self._lm_ema = cur_lm_val
                lp_val = 0.0
            else:
                lp_val = max(-1.0, min(1.0, self._lm_ema - cur_lm_val))
                self._lm_ema = 0.98 * self._lm_ema + 0.02 * cur_lm_val
        diff = lp_val - self._lp_ema
        self._lp_ema = 0.95 * self._lp_ema + 0.05 * lp_val
        self._lp_var_ema = 0.95 * self._lp_var_ema + 0.05 * (diff * diff)
        emp_mi_val = float(getattr(out, "social_emp_mi", 0.0)) + float(getattr(out, "mem_emp_mi", 0.0))
        self._emp_mi_ema = 0.95 * self._emp_mi_ema + 0.05 * emp_mi_val

        # Biological Intrinsic Plasticity (Adaptive Welford Z-score) Tier-3 Episodic Spore budding on AWAKE steps ONLY!
        if replay_b is None and getattr(out, "spore_candidate", None) is not None and (self.global_step % 15 == 1):
            sp_keys, sp_toks = out.spore_candidate
            norm_emp = min(1.0, max(0.0, float(getattr(out, "mem_emp_mi", 0.0)) / 3.5))
            self.organism.spore_bank.maybe_bud_spore(
                key_vec=sp_keys[0],
                summary_tokens=sp_toks[0],
                lp_score=max(0.0, lp_val),
                emp_score=norm_emp,
                step=self.global_step,
                epoch=epoch,
                cell_idx=out.active_cell_indices[0] if out.active_cell_indices else 0,
                snippet=samples[0].prompt[:72] if samples else "",
                gate_threshold=None,
            )

        step_fitness = float(torch.exp(-losses["lm"].detach()).clamp(0.0, 1.0).item())
        with torch.no_grad():
            for idx in out.active_cell_indices:
                if 0 <= idx < len(self.organism.cells):
                    c = self.organism.cells[idx]
                    c.fitness_ema.mul_(0.95).add_(0.05 * step_fitness)

        jepa_val = float(losses["jepa"].item())
        if out.emergent_symbols is not None:
            sym_rows = out.emergent_symbols.detach().cpu().tolist()
            for row_syms, sample in zip(sym_rows, samples):
                valid_syms = [int(s) for s in row_syms if int(s) >= 0]
                if not valid_syms:
                    continue
                self.translator.observe(
                    fsq_symbols=valid_syms,
                    epoch=epoch,
                    concept_tags=sample.concept_tags,
                    jepa_surprise=jepa_val,
                    context_text=f"{sample.prompt} {sample.thinking_trace}",
                )

            if self.global_step % 5 == 0:
                first_syms = [int(s) for s in sym_rows[0] if int(s) >= 0]
                en_gloss = self.translator.translate_message(first_syms, out.active_cell_indices, self._cell_specialties())
                em_info = (
                    self.organism.fsq_bus.render_utterance(first_syms)
                    if hasattr(self.organism.fsq_bus, "render_utterance")
                    else {}
                )
                with self.lang_log_path.open("a", encoding="utf-8") as f:
                    f.write(
                        json.dumps(
                            {
                                "step": self.global_step,
                                "epoch": epoch,
                                "active_cells": out.active_cell_indices,
                                "fsq_message": first_syms,
                                "emergent_script": em_info.get("script", ""),
                                "emergent_phonetic": em_info.get("phonetic", ""),
                                "active_vocab": em_info.get("active_vocab", 4),
                                "english_translation": en_gloss,
                                "jepa_surprise": round(jepa_val, 4),
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

            # Print organic Lexical Mitosis events whenever cells invent a brand-new symbol!
            birth_ev = getattr(self.organism.fsq_bus, "last_invented_event", None)
            if birth_ev:
                if getattr(sys.stdout, "isatty", lambda: False)():
                    sys.stdout.write("\r\033[K")
                print(f"  >>> [Lexical Mitosis] Cells {birth_ev}!", flush=True)
                self.organism.fsq_bus.last_invented_event = None

        # Biological ATP Energy Metabolism step (drives natural-selection Mitosis & per-cell NCA vitality!)
        if tissue is not None:
            atp_levels = tissue.step_tissue_metabolism(
                alive_weights=getattr(out, "tissue_alive_weights", None),
                lm_loss=cur_lm_val,
                lp_val=lp_val,
                emp_mi=emp_mi_val,
            )
            self.organism.cells[0].atp_energy.fill_(float(atp_levels[0]))
        else:
            valid_cell_acts = [idx for idx in out.active_cell_indices if 0 <= idx < len(self.organism.cells)] or [0]
            atp_levels = self.metabolism.step_metabolism(
                cells=self.organism.cells,
                active_indices=valid_cell_acts,
                lm_loss=cur_lm_val,
                lp_val=lp_val,
                emp_mi=emp_mi_val,
                eff_loops=out.effective_loops,
            )

        # Cultural Iterated Learning Bottleneck (Kirby et al. 2014):
        # Every 500 steps during Proto/Pidgin/Creole, refresh the Listener generation so only compositional
        # syntax survives cultural transmission across generations!
        if (
            self.global_step > 0
            and (self.global_step % 500 == 0)
            and god_lvl < 0.85
            and hasattr(self.organism.fsq_bus, "apply_iterated_learning_bottleneck")
        ):
            c_gen = self.organism.fsq_bus.apply_iterated_learning_bottleneck(reset_frac=0.50)
            self._reset_listener_optimizer_state()
            if getattr(sys.stdout, "isatty", lambda: False)():
                sys.stdout.write("\r\033[K")
            print(f"  >>> [Iterated Learning] Cultural Generation #{c_gen} born (50% Listener renewal -> sharpens compositionality!)", flush=True)

        # Log periodic Diachronic Language Chronicle + Counterfactual Causal Bus KL + TopSim + RefAcc
        causal_kl_val = 0.0
        top_sim_val = float(getattr(self.organism.fsq_bus, "top_sim_ema", torch.tensor(0.0)).item())
        ref_acc_val = float(getattr(out, "ref_acc", 0.0))
        if self.global_step % 25 == 0 and out.bus_tokens is not None and hasattr(self.organism.fsq_bus, "decode_living_utterance"):
            living_utt = self.organism.fsq_bus.decode_living_utterance(
                out.bus_tokens.detach(),
                self.organism.token_emb.weight,
                self.tokenizer,
                coda_fn=self.organism.run_arcuate_coda,
            )
            responder_utt = (
                self.organism.fsq_bus.decode_living_utterance(
                    out.bus_tokens_b.detach(),
                    self.organism.token_emb.weight,
                    self.tokenizer,
                    coda_fn=self.organism.run_arcuate_coda,
                )
                if getattr(out, "bus_tokens_b", None) is not None
                else ""
            )
            if (
                getattr(out, "concept_target", None) is not None
                and out.emergent_symbols is not None
                and hasattr(self.organism.fsq_bus, "compute_topographic_similarity")
            ):
                top_sim_val = self.organism.fsq_bus.compute_topographic_similarity(
                    out.concept_target, out.emergent_symbols
                )
            if has_multi_cells:
                causal_kl_val = self.organism.measure_causal_bus_kl(
                    images[: min(4, images.shape[0])],
                    input_ids[: min(4, input_ids.shape[0])],
                    prompt_lens=prompt_lens[: min(4, prompt_lens.shape[0])],
                    loops=min(6, eff_loops),
                    asymmetric_colony=self.asymmetric_colony,
                )
            if samples:
                chron_prompt = self._strip_prompt_tags(samples[0].prompt)
            elif input_ids.shape[0] > 0:
                p0_len = max(1, min(int(prompt_lens[0].item()), int(input_ids.shape[1])))
                raw_p0 = self.tokenizer.decode(input_ids[0, :p0_len].tolist(), skip_special=False)
                chron_prompt = self._strip_prompt_tags(raw_p0)
            else:
                chron_prompt = ""
            with self.chronicle_log_path.open("a", encoding="utf-8") as cf:
                cf.write(
                    json.dumps(
                        {
                            "step": self.global_step,
                            "epoch": epoch,
                            "stage": getattr(self.organism.fsq_bus, "language_stage", "proto"),
                            "god_contact": round(god_lvl, 3),
                            "intelligibility": round(god_intel_val, 4),
                            "ref_acc": round(ref_acc_val, 4),
                            "top_sim": round(top_sim_val, 4),
                            "cultural_gen": int(getattr(self.organism.fsq_bus, "cultural_generation", torch.tensor(0)).item()),
                            "causal_bus_kl": causal_kl_val,
                            "speaker_cell": int(getattr(out, "speaker_cell_idx", 0)),
                            "responder_cell": int(getattr(out, "responder_cell_idx", 0)),
                            "living_utterance": living_utt,
                            "responder_utterance": responder_utt,
                            "concept_prompt": chron_prompt,
                            "is_replay": bool(replay_b is not None),
                            "active_cells": out.active_cell_indices,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

        row_metrics = {
            "step": self.global_step,
            "epoch": epoch,
            "total_loss": round(float(total_loss.item()), 4),
            "lm_loss": round(float(losses["lm"].item()), 4),
            "mid_lm_loss": round(float(losses["mid_lm"].item()), 4),
            "broca_loss": round(broca_loss_val, 4),
            "vocal_loss": round(vocal_loss_val, 4),
            "jepa_loss": round(jepa_val, 4),
            "learning_progress": round(lp_val, 4),
            "emp_mi": round(emp_mi_val, 4),
            "god_intelligibility": round(god_intel_val, 4),
            "ref_acc": round(ref_acc_val, 4),
            "top_sim": round(top_sim_val, 4),
            "language_stage": getattr(self.organism.fsq_bus, "language_stage", "proto"),
            "causal_bus_kl": causal_kl_val,
            "atp": atp_levels,
            "hnet_ratio": round(float(getattr(out, "compression_ratio", 1.0)), 2),
            "hnet_overflow_pct": round(float(getattr(out, "overflow_pct", 0.0)), 4),
            "colony_share": round(float(getattr(out, "colony_primary_share", 1.0)), 3),
            "spores": len(self.organism.spore_bank),
            "halt_kl": round(float(losses["halt_kl"].item()), 4),
            "fp_residual": round(float(getattr(out, "fixed_point_residual", 0.0)), 4),
            "tissue_cells": int(tissue.num_tissue_cells) if tissue is not None else 0,
            "eff_loops": round(out.effective_loops, 2),
            "num_cells": self.organism.num_cells,
            "active_cells": out.active_cell_indices,
            "hippocampus_size": len(self.hippocampus),
        }
        with self.metrics_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row_metrics) + "\n")

        return row_metrics

    def run_sleep_thought_replay(self, batch_size: int, loops: Optional[int] = None) -> int:
        """
        Sleep Consolidation (STaR + Horizontal Thought Transfer):
        Replays sandbox-verified <THINK> memories from Shared Hippocampus across ALL cells
        so neighboring cells absorb verified reasoning traces without adding parameters.
        """
        if len(self.hippocampus) == 0 or self.sleep_replay_steps <= 0:
            return 0

        self.organism.train()
        completed = 0
        for _ in range(self.sleep_replay_steps):
            batch = self.hippocampus.sample_replay_batch(
                batch_size=min(batch_size, 8),
                tokenizer=self.tokenizer,
                max_seq_len=self.organism.max_seq_len,
                rng=self.rng,
            )
            if batch is None:
                break
            images = batch["images"].to(self.runtime.device)
            next_images = batch["next_images"].to(self.runtime.device)
            input_ids = batch["input_ids"].to(self.runtime.device)
            target_ids = batch["target_ids"].to(self.runtime.device)

            # Rotate replay across legacy cells, or run full NCA Tissue consensus (never bypass nca_tissue!)
            target_cell = None if getattr(self.organism, "nca_tissue", None) is not None else (completed % self.organism.num_cells)
            self.optimizer.zero_grad(set_to_none=True)
            with autocast_context(self.runtime):
                out = self.organism(images, input_ids, next_images=next_images, loops=loops, forced_cell_idx=target_cell)
                losses = self._compute_losses(out, target_ids)
            self.scaler.scale(losses["total"]).backward()
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.organism.parameters(), max_norm=1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            completed += 1
        return completed

    def _encode_prompt_with_latent(self, prompt: str, max_len: int) -> List[int]:
        """Encode prompt with exact causal COCONUT `<LATENT>` slots matching `generate_batch_rollouts` & `sample_batch`."""
        pad_id = self.tokenizer.PAD_ID
        p_ids = [t for t in self.tokenizer.encode(prompt, max_len=max_len, add_bos=True, add_eos=False) if t != pad_id]
        lat_n = int(getattr(self.organism, "train_latent_steps", 0))
        lat_id = getattr(self.tokenizer, "latent_id", None)
        if lat_n > 0 and lat_id is not None:
            p_ids.extend([int(lat_id)] * lat_n)
        return p_ids[:max_len]

    def run_sleep_self_play(self, epoch: str, num_dreams: int = 4, loops: Optional[int] = None) -> Dict[str, int]:
        """
        REM Sleep Self-Play Synthetic Curriculum + Self-Verifier Training (ZERO Teacher Model!):
          1. Organism dreams novel unseen arithmetic / Python challenges scaled to its ZPD.
          2. Generates 4 parallel rollouts per dreamed task and checks them in the REAL Python Sandbox.
          3. Trains each cell's `verifier_head` on real pass/fail outcomes (sharpens P(correct) intuition!).
          4. Stores ONLY 100% sandbox-verified dreamed solutions in Shared Hippocampus for STaR Replay!
        """
        if epoch not in {"math", "cs", "physics"} or num_dreams <= 0:
            return {"dreamed": 0, "verified": 0, "verifier_updates": 0}

        verified_added = 0
        ver_updates = 0
        dream_max_new = 192 if int(getattr(self.organism, "vocab_size", 280)) == BYTE_VOCAB_SIZE else 128
        for _ in range(num_dreams):
            sample = self.universe.sample_one(epoch, self.rng)
            gens = self.organism.generate_batch_rollouts(
                image=sample.image,
                prompt=sample.prompt,
                tokenizer=self.tokenizer,
                num_rollouts=4,
                max_new_tokens=dream_max_new,
                loops=loops,
            )
            labels: List[float] = []
            seqs: List[List[int]] = []
            p_ids = self._encode_prompt_with_latent(sample.prompt, max_len=self.organism.max_seq_len - 32)
            for gen in gens:
                vr = verify_in_sandbox(
                    str(gen["answer"]),
                    sample,
                    use_native_lean=self.use_native_lean,
                    thinking_text=str(gen["thinking"]),
                )
                labels.append(1.0 if vr.passed else 0.0)
                g_ids = list(gen.get("gen_ids") or [])
                seqs.append((p_ids + g_ids + [self.tokenizer.EOS_ID])[: self.organism.max_seq_len])
                if vr.passed:
                    src_cell = int(gen["active_cells"][0]) if gen["active_cells"] else 0  # type: ignore[index]
                    if self.hippocampus.add_verified_thought(
                        epoch=epoch,
                        source_cell=src_cell,
                        prompt=sample.prompt,
                        thinking_trace=str(gen["thinking"]),
                        answer=str(gen["answer"]),
                        fsq_symbols=gen["fsq_symbols"],  # type: ignore[arg-type]
                        jepa_vec=gen["jepa_vec"],  # type: ignore[arg-type]
                        concept_tags=sample.concept_tags,
                        image=sample.image,
                        next_image=sample.next_image,
                    ):
                        verified_added += 1

            # Train Self-Verifier intuition head on real sandbox pass/fail labels (even when all 0 or mixed!)
            if seqs and max(len(s) for s in seqs) > len(p_ids) + 1:
                max_l = max(len(s) for s in seqs)
                padded = [s + [self.tokenizer.PAD_ID] * (max_l - len(s)) for s in seqs]
                inp_t = torch.tensor(padded, dtype=torch.long, device=self.runtime.device)
                imgs_t = sample.image.unsqueeze(0).expand(len(seqs), -1, -1, -1).to(self.runtime.device)
                plens_t = torch.full((len(seqs),), len(p_ids), dtype=torch.long, device=self.runtime.device)
                lbl_t = torch.tensor(labels, dtype=torch.float32, device=self.runtime.device)

                self.organism.train()
                self.optimizer.zero_grad(set_to_none=True)
                with autocast_context(self.runtime):
                    v_out = self.organism(imgs_t, inp_t, loops=loops, prompt_lens=plens_t)
                    if v_out.verifier_logit is not None:
                        v_loss = 0.15 * F.binary_cross_entropy_with_logits(v_out.verifier_logit.float(), lbl_t)
                    else:
                        v_loss = None
                if v_loss is not None:
                    self.scaler.scale(v_loss).backward()
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(self.organism.parameters(), max_norm=1.0)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    ver_updates += 1

        return {"dreamed": num_dreams, "verified": verified_added, "verifier_updates": ver_updates}

    def _spawn_mutated_daughter(self, mother_idx: int, specialty: str, loop_delta: int = 0) -> LoopedCell:
        raw_mother = self.organism.cells[mother_idx]
        mother = getattr(raw_mother, "_orig_mod", raw_mother)
        daughter = copy.deepcopy(mother)
        daughter.specialty = specialty
        daughter.generation = mother.generation + 1
        daughter.default_loops = max(2, min(self.organism.max_loops, mother.default_loops + loop_delta))
        # Multi-Timescale Continuum Memory Mutation (Nested Learning / Gated DeltaNet):
        # Assigns each generation a distinct memory retention timescale (fast -> medium -> long -> ultra-long!)
        timescale_ladder = (-0.9, 0.7, 1.9, 3.2)
        target_decay = timescale_ladder[(daughter.generation - 1) % len(timescale_ladder)]
        with torch.no_grad():
            for name, p in daughter.named_parameters():
                if name == "out_gate":
                    p.add_(torch.randn_like(p) * (self.mutation_std * 0.25))
                elif name == "decay_gene":
                    p.fill_(target_decay).add_(torch.randn_like(p) * 0.20)
                elif name == "cell_persona":
                    # Distinct initial biological persona so Colony Round 1 immediately explores a fresh viewpoint!
                    p.add_(torch.randn_like(p) * 0.12)
                else:
                    p.add_(torch.randn_like(p) * self.mutation_std)
            daughter.fitness_ema.copy_(mother.fitness_ema * 0.85)
            daughter.usage_ema.zero_()
            if hasattr(daughter, "update_jepa_shadow"):
                daughter.update_jepa_shadow(tau=0.0)  # Sync shadow to fresh daughter baseline
        # SOMA v3.0 Darwinian Morphological + Temperament DNA Mutation (+0 trainable params!)
        mutate_cell_genome(daughter, rng_std=0.15, generation=daughter.generation)
        return daughter.to(self.runtime.device)

    def _select_mother_cell(self) -> int:
        best_idx = 0
        best_score = -1.0
        for idx, cell in enumerate(self.organism.cells):
            score = float(cell.fitness_ema.item())
            if score > best_score:
                best_score = score
                best_idx = idx
        return best_idx

    @torch.no_grad()
    def _inherit_router_slot(self, mother_idx: int, child_idx: int, bias_offset: float = -0.15) -> None:
        """Initialize a newborn cell's router logit from its mother (prevents random-weight routing hijacks)."""
        router_out = self.organism.router[-1]
        if isinstance(router_out, nn.Linear) and max(mother_idx, child_idx) < router_out.weight.shape[0]:
            router_out.weight.data[child_idx].copy_(
                router_out.weight.data[mother_idx] + torch.randn_like(router_out.weight.data[mother_idx]) * 0.02
            )
            if router_out.bias is not None:
                router_out.bias.data[child_idx] = router_out.bias.data[mother_idx] + bias_offset

    def _select_apoptosis_victim(self) -> int:
        worst_idx = 1 if self.organism.num_cells > 1 else 0
        worst_score = float("inf")
        for idx in range(1, self.organism.num_cells):
            cell = self.organism.cells[idx]
            score = float(cell.fitness_ema.item()) * 0.7 + float(cell.usage_ema.item()) * 0.3
            if score < worst_score:
                worst_score = score
                worst_idx = idx
        return worst_idx

    def run_mitosis_tournament(self, target_epoch: str, batch_size: int, loops: Optional[int] = None) -> EvolutionEvent:
        mother_idx = self._select_mother_cell()
        candidates: List[LoopedCell] = []
        scores: List[float] = []

        # Darwinian selection pressure: during language mitosis, stress-test daughters on noisy typos + ROM grounding!
        prev_typo_lvl = None
        if target_epoch == "language" and self.universe.real_hub is not None:
            prev_typo_lvl = getattr(self.universe.real_hub, "typo_curriculum_level", 0.35)
            self.universe.real_hub.typo_curriculum_level = 0.85

        # Sample SEPARATE train & held-out validation batches (matching exact train_latent_steps!)
        lat_steps = int(getattr(self.organism, "train_latent_steps", 0))
        train_batch = self.universe.sample_batch(
            epoch=target_epoch,
            batch_size=max(4, min(batch_size, 16)),
            tokenizer=self.tokenizer,
            max_seq_len=self.organism.max_seq_len,
            rng=self.rng,
            latent_steps=lat_steps,
        )
        val_batch = self.universe.sample_batch(
            epoch=target_epoch,
            batch_size=max(8, min(batch_size, 24)),
            tokenizer=self.tokenizer,
            max_seq_len=self.organism.max_seq_len,
            rng=self.rng,
            latent_steps=lat_steps,
        )
        if prev_typo_lvl is not None and self.universe.real_hub is not None:
            self.universe.real_hub.typo_curriculum_level = prev_typo_lvl
        tr_img = train_batch["images"].to(self.runtime.device)
        tr_nxt = train_batch["next_images"].to(self.runtime.device)
        tr_inp = train_batch["input_ids"].to(self.runtime.device)
        tr_tgt = train_batch["target_ids"].to(self.runtime.device)
        tr_plens = train_batch["prompt_lens"].to(self.runtime.device)

        va_img = val_batch["images"].to(self.runtime.device)
        va_nxt = val_batch["next_images"].to(self.runtime.device)
        va_inp = val_batch["input_ids"].to(self.runtime.device)
        va_tgt = val_batch["target_ids"].to(self.runtime.device)
        va_plens = val_batch["prompt_lens"].to(self.runtime.device)

        # Freeze shared weights during tournament so backward computes ONLY candidate cell grads (2x faster & zero stale grads!)
        prev_reqs = [(p, p.requires_grad) for p in self.organism.parameters()]
        for p, _ in prev_reqs:
            p.requires_grad_(False)
        t_bar = _LiveProgressBar(f"MITOSIS {target_epoch.upper()}", total=self.tournament_candidates, width=12, log_every_non_tty=1)
        try:
            for c_idx in range(self.tournament_candidates):
                loop_delta = [-1, 0, 1][c_idx % 3]
                cand = self._spawn_mutated_daughter(
                    mother_idx, specialty=f"{target_epoch}_gen{self.organism.num_cells}", loop_delta=loop_delta
                )
                for p in cand.parameters():
                    p.requires_grad_(True)

                self.organism.cells.append(cand)
                temp_idx = self.organism.num_cells - 1
                cand_opt = torch.optim.AdamW(cand.parameters(), lr=self.base_lr)
                self.organism.train()
                cand_loops = (
                    max(2, min(self.organism.max_loops, loops + loop_delta))
                    if loops is not None
                    else cand.default_loops
                )
                for _ in range(self.tournament_eval_steps):
                    cand_opt.zero_grad(set_to_none=True)
                    with autocast_context(self.runtime):
                        out = self.organism(
                            tr_img, tr_inp, next_images=tr_nxt, loops=cand_loops, forced_cell_idx=temp_idx, prompt_lens=tr_plens
                        )
                        losses = self._compute_losses(out, tr_tgt)
                    self.scaler.scale(losses["total"]).backward()
                    self.scaler.unscale_(cand_opt)
                    nn.utils.clip_grad_norm_(cand.parameters(), max_norm=1.0)
                    self.scaler.step(cand_opt)
                    self.scaler.update()

                self.organism.eval()
                with torch.no_grad():
                    out_eval = self.organism(
                        va_img, va_inp, next_images=va_nxt, loops=cand_loops, forced_cell_idx=temp_idx, prompt_lens=va_plens
                    )
                    val_loss = float(self._compute_losses(out_eval, va_tgt)["lm"].item())
                scores.append(round(float(torch.exp(torch.tensor(-val_loss)).item()), 4))

                self.organism.cells.pop(temp_idx)
                candidates.append(cand)
                t_bar.update(c_idx + 1, info=f"scores={scores}", force=True)
        finally:
            t_bar.close(keep_final=False)
            for p, req in prev_reqs:
                p.requires_grad_(req)

        best_cand_idx = max(range(len(scores)), key=lambda i: scores[i])
        winner = candidates[best_cand_idx]
        self._protect_mother(mother_idx)

        if self.organism.num_cells < self.organism.max_cells:
            self.organism.cells.append(winner)
            child_idx = self.organism.num_cells - 1
            event_type = "mitosis"
        else:
            victim_idx = self._select_apoptosis_victim()
            self.organism.cells[victim_idx] = winner
            self.protected_cells.discard(victim_idx)
            self.protected_until.pop(victim_idx, None)
            child_idx = victim_idx
            event_type = "apoptosis_replace"

        # Inherit mother's learned Router weights (with a gentle negative bias) so newborn cells never hijack Cell 0 randomly!
        self._inherit_router_slot(mother_idx, child_idx, bias_offset=-0.15)
        self._sync_optimizer_preserve_state(lr_mult=1.0)
        total_params = self.organism.parameter_breakdown()["organism_total"]

        event = EvolutionEvent(
            step=self.global_step,
            epoch=target_epoch,
            event_type=event_type,
            mother_cell=mother_idx,
            child_cell=child_idx,
            specialty=winner.specialty,
            tournament_scores=scores,
            total_params=total_params,
        )
        self.history.append(event)
        return event

    def evaluate_sandbox(
        self,
        epoch: str,
        num_trials: int = 4,
        loops: Optional[int] = None,
        use_reflection: bool = True,
        use_memory: bool = False,
    ) -> Dict[str, object]:
        """
        Evaluate standalone organism reasoning in the executable Sandbox.
        `use_memory=False` by default: disables ROM & Hippocampus during evaluation so pass rates are
        100% honest (zero hinted answers leaking into eval or back into Hippocampus!).
        """
        passed = 0
        reflected_fixes = 0
        new_discoveries = 0
        new_memories = 0
        reports: List[str] = []
        specs = self._cell_specialties()

        sb_bar = _LiveProgressBar(f"SANDBOX {epoch.upper()}", total=num_trials, width=12, log_every_non_tty=1)
        for trial_i in range(num_trials):
            sample = self.universe.sample_one(epoch, self.rng)
            mem_hint = ""
            if use_memory:
                if epoch == "language":
                    rag_hint, _ = self.rom_rag.query(sample.prompt + " " + " ".join(sample.concept_tags), domain_hint=epoch)
                    if rag_hint:
                        mem_hint = f"ROM:{rag_hint}"
                    else:
                        query_jepa = self.organism.encode_visual_latent(sample.image)
                        mem_hint, _ = self.hippocampus.retrieve_hint(query_jepa, query_text=sample.prompt, min_score=0.78)
                else:
                    query_jepa = self.organism.encode_visual_latent(sample.image)
                    mem_hint, _ = self.hippocampus.retrieve_hint(query_jepa)
                    if not mem_hint:
                        rag_hint, _ = self.rom_rag.query(sample.prompt + " " + " ".join(sample.concept_tags), domain_hint=epoch)
                        if rag_hint:
                            mem_hint = f"ROM:{rag_hint}"

            def _verify(ans: str):
                vr = verify_in_sandbox(ans, sample, use_native_lean=self.use_native_lean)
                return vr.passed, vr.note

            if use_reflection:
                ref_out = self.organism.generate_with_reflection(
                    image=sample.image,
                    base_prompt=sample.prompt,
                    tokenizer=self.tokenizer,
                    verify_fn=_verify,
                    memory_hint=mem_hint,
                    loops=loops,
                    include_broca=(trial_i == 0 and self.broca_loss_weight > 0.0 and self.organism.nca_tissue is None),
                )
                gen = ref_out["final"]  # type: ignore[assignment]
                was_passed = bool(ref_out["passed"])
                was_reflected = bool(ref_out["reflected"])
                note = str(ref_out["note"])
                if was_passed and was_reflected:
                    reflected_fixes += 1
            else:
                gen = self.organism.generate_with_reasoning(
                    image=sample.image,
                    prompt=(f"<MEM>{mem_hint}</MEM>{sample.prompt}" if mem_hint else sample.prompt),
                    tokenizer=self.tokenizer,
                    loops=loops,
                    include_broca=(self.broca_loss_weight > 0.0 and self.organism.nca_tissue is None),
                )
                was_passed, note = _verify(str(gen["answer"]))
                was_reflected = False

            res = verify_in_sandbox(
                str(gen["answer"]),
                sample,
                use_native_lean=self.use_native_lean,
                thinking_text=str(gen["thinking"]),
            )
            if was_passed:
                passed += 1
                ctx = sample.lean_task.name if sample.lean_task is not None else ""
                if self.library.record(epoch, str(gen["answer"]), res, context_label=ctx):
                    new_discoveries += 1
                # Store verified <THINK> in Shared Hippocampus for neighboring cells & Sleep STaR Replay!
                src_cell = int(gen["active_cells"][0]) if gen["active_cells"] else 0  # type: ignore[index]
                if self.hippocampus.add_verified_thought(
                    epoch=epoch,
                    source_cell=src_cell,
                    prompt=sample.prompt,
                    thinking_trace=str(gen["thinking"]),
                    answer=str(gen["answer"]),
                    fsq_symbols=gen["fsq_symbols"],  # type: ignore[arg-type]
                    jepa_vec=gen["jepa_vec"],  # type: ignore[arg-type]
                    concept_tags=sample.concept_tags,
                    image=sample.image,
                    next_image=sample.next_image,
                ):
                    new_memories += 1

            if trial_i == 0:
                en_msg = self.translator.translate_message(
                    gen["fsq_symbols"], gen["active_cells"], specs  # type: ignore[arg-type]
                )
                reports.append(
                    format_reasoning_report(
                        epoch=epoch,
                        prompt=sample.prompt,
                        target_expr=sample.target_expr,
                        gen=gen,
                        translated_en=en_msg,
                        verification_passed=was_passed,
                        verification_note=note,
                        cell_specialties=specs,
                        memory_hint=mem_hint,
                        reflected=was_reflected,
                    )
                )
            sb_bar.update(
                trial_i + 1,
                info=f"pass={passed}/{trial_i + 1} | reflect_fixes={reflected_fixes}",
                force=True,
            )
        sb_bar.close(keep_final=False)

        return {
            "epoch": epoch,
            "pass_rate": passed / max(num_trials, 1),
            "reflected_fixes": reflected_fixes,
            "new_discoveries": new_discoveries,
            "new_memories": new_memories,
            "reports": reports,
        }

    def run_self_surgery_cycle(
        self,
        epoch: str,
        batch_size: int,
        recent_losses: List[float],
        jepa_surprise: float,
        loops: Optional[int] = None,
        allow_cell_birth: bool = False,
    ) -> SurgeryRecord:
        """
        Level 1 + Level 2 Self-Directed Brain Surgery:
          1. MetaSurgeonPolicy reads internal brain telemetry & chooses a surgical op via Actor-Critic RL.
          2. Snapshots cells & router before cutting.
          3. Executes surgery + micro-adaptation steps, measures held-out val_loss.
          4. AUTOMATIC ROLLBACK if val_loss worsens (>0.2%), while updating MetaSurgeonPolicy via real reward!
        """
        telemetry = build_brain_telemetry(
            self.organism,
            recent_losses=recent_losses,
            jepa_surprise=jepa_surprise,
            hippocampus_fill=len(self.hippocampus) / 256.0,
            device=self.runtime.device,
            learning_progress=self._lp_ema,
            empowerment_mi=self._emp_mi_ema,
        )
        logits, value_est = self.organism.meta_surgeon(telemetry)

        # Mask structurally invalid actions so MetaSurgeon only picks feasible operations.
        # At epoch end (allow_cell_birth=False), block spawning brand-new 3-step-old baby cells right before saving!
        mask = torch.zeros_like(logits)
        if (not allow_cell_birth) or self.organism.num_cells >= self.organism.max_cells or (self.organism.nca_tissue is not None):
            mask[1] = -1e9  # MITOSIS disabled at cap, epoch-end, or when managed by NCA Language Tissue!
        if self.organism.num_cells < 4:
            mask[3] = -1e9  # MERGE_CELLS only merges non-root specialist cells (Cell 0 Broca always protected!)
        if (not allow_cell_birth) or self.organism.num_cells < 2:
            mask[5] = -1e9  # APOPTOSIS_REBIRTH needs training steps after rebirth

        probs = F.softmax(logits + mask, dim=-1)
        dist = torch.distributions.Categorical(probs)
        action_t = dist.sample()
        log_prob = dist.log_prob(action_t)
        action_name = SURGERY_ACTIONS[int(action_t.item())]

        # Larger fixed held-out validation pool (~32 samples current epoch + 16 language anchor samples)
        # so surgical decisions are statistically meaningful rather than 1-batch noise!
        val_bs = max(8, min(batch_size, 16))
        lat_steps = int(getattr(self.organism, "train_latent_steps", 0))
        val_batches = [
            self.universe.sample_batch(
                epoch=epoch,
                batch_size=val_bs,
                tokenizer=self.tokenizer,
                max_seq_len=self.organism.max_seq_len,
                rng=self.rng,
                latent_steps=lat_steps,
            )
            for _ in range(2)
        ]
        if epoch != "language":
            val_batches.append(
                self.universe.sample_batch(
                    epoch="language",
                    batch_size=val_bs,
                    tokenizer=self.tokenizer,
                    max_seq_len=self.organism.max_seq_len,
                    rng=self.rng,
                    latent_steps=lat_steps,
                )
            )

        def _eval_val_lm() -> tuple[float, float]:
            self.organism.eval()
            tot = 0.0
            emp_tot = 0.0
            with torch.no_grad():
                for vb in val_batches:
                    vi = vb["images"].to(self.runtime.device)
                    vn = vb["next_images"].to(self.runtime.device)
                    vx = vb["input_ids"].to(self.runtime.device)
                    vt = vb["target_ids"].to(self.runtime.device)
                    vp = vb["prompt_lens"].to(self.runtime.device)
                    vo = self.organism(vi, vx, next_images=vn, loops=loops, prompt_lens=vp)
                    tot += float(self._compute_losses(vo, vt)["lm"].item())
                    emp_tot += float(getattr(vo, "social_emp_mi", 0.0)) + float(getattr(vo, "mem_emp_mi", 0.0))
            return tot / len(val_batches), emp_tot / len(val_batches)

        val_before, emp_before = _eval_val_lm()

        if action_name == "KEEP":
            # Still train MetaSurgeon value/entropy baseline on KEEP so policy stays well-calibrated!
            self.surgeon_optimizer.zero_grad(set_to_none=True)
            reward_t = torch.tensor(0.0, dtype=torch.float32, device=self.runtime.device)
            adv_k = reward_t - value_est.detach()
            k_loss = -(log_prob * adv_k) + 0.5 * F.smooth_l1_loss(value_est, reward_t) - 0.01 * dist.entropy()
            k_loss.backward()
            self.surgeon_optimizer.step()
            rec = SurgeryRecord(
                step=self.global_step,
                epoch=epoch,
                action="KEEP",
                details="brain stable; no surgery performed",
                val_loss_before=round(val_before, 4),
                val_loss_after=round(val_before, 4),
                reward=0.0,
                committed=True,
                num_cells_after=self.organism.num_cells,
                total_params_after=self.organism.parameter_breakdown()["organism_total"],
            )
            self.surgery_history.append(rec)
            return rec

        # Snapshot entire cell/router state BEFORE cutting (guarantees 100% atomic leak-free rollback!)
        snap = snapshot_organism_cells(self.organism)
        protected_backup = set(self.protected_cells)
        protected_until_backup = dict(self.protected_until)

        adapt_batch = self.universe.sample_batch(
            epoch=epoch,
            batch_size=max(4, min(batch_size, 12)),
            tokenizer=self.tokenizer,
            max_seq_len=self.organism.max_seq_len,
            rng=self.rng,
            latent_steps=lat_steps,
        )
        a_img = adapt_batch["images"].to(self.runtime.device)
        a_nxt = adapt_batch["next_images"].to(self.runtime.device)
        a_inp = adapt_batch["input_ids"].to(self.runtime.device)
        a_tgt = adapt_batch["target_ids"].to(self.runtime.device)
        a_plens = adapt_batch["prompt_lens"].to(self.runtime.device)

        def _run_adapt_steps(n_steps: int = 3) -> None:
            s_params = list(self.organism.cells.parameters()) + list(self.organism.router.parameters())
            if getattr(self.organism, "nca_tissue", None) is not None:
                s_params.extend(list(self.organism.nca_tissue.parameters()))
            s_opt = torch.optim.AdamW(s_params, lr=self.base_lr, weight_decay=1e-4)
            self.organism.train()
            for _ in range(n_steps):
                s_opt.zero_grad(set_to_none=True)
                with autocast_context(self.runtime):
                    out_a = self.organism(a_img, a_inp, next_images=a_nxt, loops=loops, prompt_lens=a_plens)
                    l_a = self._compute_losses(out_a, a_tgt)["total"]
                self.scaler.scale(l_a).backward()
                self.scaler.unscale_(s_opt)
                nn.utils.clip_grad_norm_(s_params, 1.0)
                self.scaler.step(s_opt)
                self.scaler.update()

        # CONTROL ARM: Measure adapt-only improvement WITHOUT surgery from the exact same snapshot!
        _run_adapt_steps(n_steps=3)
        val_control, emp_control = _eval_val_lm()
        restore_organism_snapshot(self.organism, snap, self.runtime.device)

        # TREATMENT ARM: Apply actual surgical op + identical 3 adapt steps on the exact same batch!
        if action_name == "MITOSIS":
            m_idx = self._select_mother_cell()
            child = self._spawn_mutated_daughter(m_idx, specialty=f"{epoch}_surg{self.organism.num_cells}", loop_delta=0)
            self.organism.cells.append(child)
            self._inherit_router_slot(m_idx, self.organism.num_cells - 1, bias_offset=-0.15)
            self._protect_mother(m_idx)
            details = f"self-mitosis Mother Cell {m_idx} -> Child Cell {self.organism.num_cells - 1}"
        elif action_name == "REDO_NEURONS":
            details = apply_redo_neuron_surgery(self.organism, frac=0.12)
        elif action_name == "MERGE_CELLS":
            ok_m, details = apply_merge_cells_surgery(self.organism)
            if not ok_m:
                details = "merge skipped"
        elif action_name == "REWIRE_LOOPS":
            details = apply_rewire_loops_surgery(self.organism, recent_loss=val_before)
        else:  # APOPTOSIS_REBIRTH
            victim = self._select_apoptosis_victim()
            mother = self._select_mother_cell()
            rebirth = self._spawn_mutated_daughter(mother, specialty=f"{epoch}_rebirth", loop_delta=1)
            self.organism.cells[victim] = rebirth
            self._inherit_router_slot(mother, victim, bias_offset=-0.15)
            self.protected_cells.discard(victim)
            self.protected_until.pop(victim, None)
            details = f"apoptosis Cell {victim} -> rebirthed from Cell {mother}"

        _run_adapt_steps(n_steps=3)
        val_after, emp_after = _eval_val_lm()

        # Controlled Gate: Surgery MUST outperform the adapt-only control arm (not just benefit from 3 free steps!)
        delta_vs_ctrl = val_control - val_after
        emp_delta = emp_after - emp_control
        compact_bonus = 0.05 if action_name == "MERGE_CELLS" else 0.0
        tol_mult = 1.002 if action_name == "MERGE_CELLS" else 0.998
        committed = (
            (val_after <= val_control * tol_mult)
            and (val_after <= val_before * 1.002)
            and (emp_after >= emp_control - 0.25)
        )
        details = f"{details} (ctrl={val_control:.4f})"
        if not committed:
            restore_organism_snapshot(self.organism, snap, self.runtime.device)
            self.protected_cells = protected_backup
            self.protected_until = protected_until_backup
            reward = float(max(-1.0, delta_vs_ctrl + 0.05 * emp_delta - 0.05))
        else:
            self._sync_optimizer_preserve_state(lr_mult=1.0)
            reward = float(max(-0.5, min(1.0, delta_vs_ctrl + 0.05 * emp_delta + compact_bonus)))

        # Actor-Critic REINFORCE update on MetaSurgeonPolicy
        self.surgeon_optimizer.zero_grad(set_to_none=True)
        reward_t = torch.tensor(reward, dtype=torch.float32, device=self.runtime.device)
        advantage = (reward_t - value_est.detach())
        surgeon_loss = -(log_prob * advantage) + 0.5 * F.smooth_l1_loss(value_est, reward_t) - 0.01 * dist.entropy()
        surgeon_loss.backward()
        self.surgeon_optimizer.step()

        rec = SurgeryRecord(
            step=self.global_step,
            epoch=epoch,
            action=action_name,
            details=details,
            val_loss_before=round(val_before, 4),
            val_loss_after=round(val_after, 4),
            reward=round(reward, 4),
            committed=committed,
            num_cells_after=self.organism.num_cells,
            total_params_after=self.organism.parameter_breakdown()["organism_total"],
        )
        self.surgery_history.append(rec)
        return rec

    def run_grpo_evolution_phase(
        self,
        epoch: str,
        steps: int,
        group_size: int = 4,
        loops: Optional[int] = None,
        max_new_tokens: Optional[int] = None,
        kl_beta: float = 0.10,
    ) -> Dict[str, float]:
        """
        Darwinian GRPO / RLVR (Group Relative Policy Optimization with Real Sandbox Rewards + DeepSeek-R1 KL Anchor):
          - Runs ONLY on verifiable domains (math, proof, cs, physics, biology) — NEVER hacks open-ended chat!
          - Uses a frozen <=5M reference snapshot (~20 MB VRAM) with exact Schulman k3 per-token KL penalty
            so RLVR sharpens reasoning without ever collapsing grammar or repeating gibberish.
        """
        if steps <= 0:
            return {"updates": 0, "mean_reward": 0.0, "pass_rate": 0.0, "mean_kl": 0.0}
        if epoch == "voice":
            print(
                "  [Darwinian GRPO | VOICE] Skipped on continuous acoustic waveforms (differentiable STFT trains voice directly).",
                flush=True,
            )
            return {"updates": 0, "mean_reward": 0.0, "pass_rate": 0.0, "mean_kl": 0.0}
        if epoch == "proof" and (not self.use_native_lean or shutil.which("lean") is None):
            print(
                "  [Darwinian GRPO | PROOF] Skipped because native Lean 4 compiler is not active "
                "(pass `--native-lean` with `lean` installed to enable real formal-proof RLVR; prevents `simp` reward hacking).",
                flush=True,
            )
            return {"updates": 0, "mean_reward": 0.0, "pass_rate": 0.0, "mean_kl": 0.0}

        # Frozen SFT reference policy for exact DeepSeek-R1 KL regularization (<= 5M params ~= 20 MB!)
        ref_org = copy.deepcopy(self.organism).to(self.runtime.device).eval()
        for p in ref_org.parameters():
            p.requires_grad_(False)

        # RLVR / RLPR uses a gentle differential LR (~1.5% on language / 4% on verifiable domains for specialist
        # daughters/NCA tissue, 0.15x slower on Mother Cell 0 & shared shell!) + KL anchor so RL stays rock-stable!
        is_rlpr_lang = epoch == "language"
        grpo_lr = self.base_lr * (0.015 if is_rlpr_lang else 0.04)
        tissue_g = getattr(self.organism, "nca_tissue", None)
        has_nca_spec = tissue_g is not None and tissue_g.num_tissue_cells > 1

        # Exact Deterministic Policy Alignment for GRPO:
        # Disable stochastic EqR noise / async firing / cell knockout during GRPO policy evaluation so
        # `self.organism.train()` matches `ref_org.eval()` bit-for-bit at Step 0 (`kl == 0.0000`, zero KL blowup!).
        saved_tissue_stoch: Optional[Tuple[float, float, float]] = None
        if tissue_g is not None:
            saved_tissue_stoch = (
                float(tissue_g.eq_noise_std),
                float(tissue_g.async_fire_prob),
                float(tissue_g.knockout_prob),
            )
            tissue_g.eq_noise_std = 0.0
            tissue_g.async_fire_prob = 1.0
            tissue_g.knockout_prob = 0.0
        saved_cell_stoch = [
            (
                float(getattr(c, "eq_noise_std", 0.0)),
                float(getattr(c, "async_fire_prob", 1.0)),
                float(getattr(c, "early_exit_tol", 0.0)),
            )
            for c in self.organism.cells
        ]
        for c in self.organism.cells:
            c.eq_noise_std = 0.0
            c.async_fire_prob = 1.0
            c.early_exit_tol = 0.0
        for rc in ref_org.cells:
            rc.early_exit_tol = 0.0

        try:
            if has_nca_spec:
                fast_params = [p for p in tissue_g.parameters() if p.requires_grad]
                fast_ids = {id(p) for p in fast_params}
                slow_params = [p for p in self.organism.parameters() if p.requires_grad and id(p) not in fast_ids]
                grpo_opt = torch.optim.AdamW(
                    [
                        {"params": fast_params, "lr": grpo_lr},
                        {"params": slow_params, "lr": grpo_lr * 0.15},
                    ],
                    weight_decay=1e-4,
                )
            elif self.organism.num_cells > 1:
                fast_params = []
                slow_params = []
                prot = set(self.protected_cells) | {0}
                cell_param_ids: set[int] = set()
                for idx, cell in enumerate(self.organism.cells):
                    for p in cell.parameters():
                        cell_param_ids.add(id(p))
                        if idx in prot:
                            slow_params.append(p)
                        else:
                            fast_params.append(p)
                for p in self.organism.parameters():
                    if id(p) not in cell_param_ids and p.requires_grad:
                        slow_params.append(p)
                grpo_opt = torch.optim.AdamW(
                    [
                        {"params": fast_params, "lr": grpo_lr},
                        {"params": slow_params, "lr": grpo_lr * 0.15},
                    ],
                    weight_decay=1e-4,
                )
            else:
                grpo_opt = torch.optim.AdamW(self.organism.parameters(), lr=grpo_lr, weight_decay=1e-4)
            updates = 0
            total_rew = 0.0
            total_pass = 0
            total_rollouts = 0
            total_kl = 0.0
            pad_id = self.tokenizer.PAD_ID
            eos_id = self.tokenizer.EOS_ID
            eff_group = max(2, min(int(group_size), 12))
            eff_loops = loops if loops is not None else self.organism.default_loops
            eff_kl_beta = max(float(kl_beta), 0.15) if is_rlpr_lang else float(kl_beta)
            eff_max_new = (
                int(max_new_tokens)
                if max_new_tokens is not None
                else (128 if is_rlpr_lang else (192 if int(getattr(self.organism, "vocab_size", 280)) == BYTE_VOCAB_SIZE else 128))
            )

            mode_tag = "RLPR/VeriFree" if is_rlpr_lang else "RLVR"
            print(
                f"  [Darwinian GRPO | {epoch.upper()} | {mode_tag}] Starting {steps} steps "
                f"(group={eff_group}, loops={eff_loops}, max_new={eff_max_new}, kl_beta={eff_kl_beta:.2f})...",
                flush=True,
            )
            grpo_bar = _LiveProgressBar(
                f"GRPO {epoch.upper()}",
                total=steps,
                width=20,
                min_interval=0.20,
                log_every_non_tty=max(1, min(20, steps // 10 if steps >= 10 else 1)),
            )

            @torch.no_grad()
            def _ref_prelude_vec(text: str) -> torch.Tensor:
                t_ids = [t for t in self.tokenizer.encode(text[:120], max_len=120, add_bos=False, add_eos=False) if t != pad_id]
                if not t_ids:
                    return torch.zeros(ref_org.d_model, device=self.runtime.device, dtype=torch.float32)
                id_t = torch.tensor([t_ids], dtype=torch.long, device=self.runtime.device)
                base_e = ref_org.token_emb(id_t)
                h_e = ref_org._run_shell_blocks(ref_org.prelude, base_e + ref_org.engram_ram(id_t, base_e), attn_mask=None)
                return F.normalize(h_e.float().mean(dim=1).squeeze(0), dim=-1)

            def _uniq_4gram_ratio(text: str) -> float:
                s = text.strip().lower()
                if len(s) < 6:
                    return 1.0 if s else 0.0
                grams = [s[i : i + 4] for i in range(len(s) - 3)]
                return max(0.20, len(set(grams)) / float(max(len(grams), 1)))

            empty_lang_prompt = self._encode_prompt_with_latent("<LANG>|", max_len=16) if is_rlpr_lang else []

            for grpo_step in range(1, steps + 1):
                sample = self.universe.sample_one(epoch, self.rng)
                p_ids = self._encode_prompt_with_latent(sample.prompt, max_len=self.organism.max_seq_len - 16)
                if not p_ids or (is_rlpr_lang and not str(sample.target_expr or "").strip()):
                    grpo_bar.update(
                        grpo_step,
                        info=f"upd={updates} | rew={total_rew / max(total_rollouts, 1):.3f} | pass={100.0 * total_pass / max(total_rollouts, 1):4.1f}%",
                    )
                    continue

                rollout_seqs: List[List[int]] = []
                rewards: List[float] = []
                pass_labels: List[float] = []
                group_passed = 0
                group_max_score = 0.0
                group_max_tool_emp = 0.0
                lp_norm = max(0.0, min(1.0, self._lp_ema / max(math.sqrt(self._lp_var_ema + 1e-4), 0.1)))
                gens = self.organism.generate_batch_rollouts(
                    image=sample.image,
                    prompt=sample.prompt,
                    tokenizer=self.tokenizer,
                    num_rollouts=eff_group,
                    max_new_tokens=eff_max_new,
                    loops=loops,
                )

                if is_rlpr_lang:
                    gold_text = str(sample.target_expr).strip()
                    gold_ans_ids = [
                        t for t in self.tokenizer.encode(f"<ANS>{gold_text}</ANS>", max_len=96, add_bos=False, add_eos=True)
                        if t != pad_id
                    ]
                    g_ids_list = [list(g.get("gen_ids") or []) for g in gens]
                    cond_seqs = [(p_ids + gi + [eos_id])[: self.organism.max_seq_len] for gi in g_ids_list]
                    uncond_seqs = [(empty_lang_prompt + gi + [eos_id])[: self.organism.max_seq_len] for gi in g_ids_list]
                    rollout_seqs = cond_seqs

                    with torch.no_grad():
                        gold_vec = _ref_prelude_vec(gold_text)
                        img_1 = sample.image.unsqueeze(0).to(self.runtime.device)
                        c_max = max(len(s) for s in cond_seqs)
                        u_max = max(len(s) for s in uncond_seqs)
                        imgs_g = sample.image.unsqueeze(0).expand(len(gens), -1, -1, -1).to(self.runtime.device)
                        with autocast_context(self.runtime):
                            if c_max > len(p_ids) + 1:
                                c_t = torch.tensor([s + [pad_id] * (c_max - len(s)) for s in cond_seqs], dtype=torch.long, device=self.runtime.device)
                                lp_cond_b, _ = ref_org.compute_response_log_probs(
                                    imgs_g, c_t, torch.full((len(gens),), len(p_ids), dtype=torch.long, device=self.runtime.device),
                                    pad_id=pad_id, loops=loops,
                                )
                            else:
                                lp_cond_b = torch.full((len(gens),), -4.0, device=self.runtime.device)
                            if u_max > len(empty_lang_prompt) + 1:
                                u_t = torch.tensor([s + [pad_id] * (u_max - len(s)) for s in uncond_seqs], dtype=torch.long, device=self.runtime.device)
                                lp_uncond_b, _ = ref_org.compute_response_log_probs(
                                    imgs_g, u_t, torch.full((len(gens),), len(empty_lang_prompt), dtype=torch.long, device=self.runtime.device),
                                    pad_id=pad_id, loops=loops,
                                )
                            else:
                                lp_uncond_b = torch.full((len(gens),), -4.0, device=self.runtime.device)

                        lp_base_gold: Optional[float] = None
                        if any(len(str(g.get("thinking", "")).strip()) >= 3 for g in gens) and len(p_ids) + len(gold_ans_ids) <= self.organism.max_seq_len:
                            base_seq_g = (p_ids + gold_ans_ids)[: self.organism.max_seq_len]
                            if len(base_seq_g) > len(p_ids) + 1:
                                with autocast_context(self.runtime):
                                    lp_b_t, _ = ref_org.compute_response_log_probs(
                                        img_1,
                                        torch.tensor([base_seq_g], dtype=torch.long, device=self.runtime.device),
                                        torch.tensor([len(p_ids)], dtype=torch.long, device=self.runtime.device),
                                        pad_id=pad_id,
                                        loops=loops,
                                    )
                                lp_base_gold = float(lp_b_t[0].item())

                        for idx_g, gen in enumerate(gens):
                            think_g = str(gen.get("thinking", "")).strip()
                            ans_g = str(gen.get("answer", "")).strip()
                            lp_c_val = float(lp_cond_b[idx_g].item())
                            lp_u_val = float(lp_uncond_b[idx_g].item())
                            pmi_g = max(-2.0, min(2.0, lp_c_val - lp_u_val))
                            uniq_g = _uniq_4gram_ratio(ans_g)
                            sim_g = float((_ref_prelude_vec(ans_g) * gold_vec).sum().item()) if ans_g else -0.5

                            if len(think_g) >= 3 and lp_base_gold is not None:
                                th_ids = [
                                    t for t in self.tokenizer.encode(f"<THINK>{think_g}</THINK>", max_len=80, add_bos=False, add_eos=False)
                                    if t != pad_id
                                ]
                                c_gold = (p_ids + th_ids + gold_ans_ids)[: self.organism.max_seq_len]
                                th_start = len(p_ids) + len(th_ids)
                                if len(c_gold) > th_start + 1:
                                    with autocast_context(self.runtime):
                                        lp_cg_t, _ = ref_org.compute_response_log_probs(
                                            img_1,
                                            torch.tensor([c_gold], dtype=torch.long, device=self.runtime.device),
                                            torch.tensor([th_start], dtype=torch.long, device=self.runtime.device),
                                            pad_id=pad_id,
                                            loops=loops,
                                        )
                                    think_gain = max(-2.0, min(2.0, float(lp_cg_t[0].item()) - lp_base_gold))
                                else:
                                    think_gain = 0.0
                                raw_r = 0.55 * think_gain + 0.30 * pmi_g + 0.35 * sim_g
                            elif ans_g:
                                raw_r = 0.50 * pmi_g + 0.45 * sim_g + 0.12 * max(-3.0, lp_c_val)
                            else:
                                raw_r = -1.0

                            rew = float(raw_r * uniq_g) if raw_r > 0.0 else float(raw_r / max(uniq_g, 0.35))
                            passed_g = bool(ans_g and (pmi_g > 0.05) and (sim_g > 0.30) and (uniq_g >= 0.70))
                            pass_labels.append(1.0 if passed_g else 0.0)
                            if passed_g:
                                total_pass += 1
                                group_passed += 1
                            if rew > group_max_score:
                                group_max_score = rew
                            rewards.append(rew)
                            total_rew += rew
                            total_rollouts += 1

                    has_verifiable_signal = True
                else:
                    for gen in gens:
                        vr = verify_in_sandbox(
                            str(gen["answer"]),
                            sample,
                            use_native_lean=self.use_native_lean,
                            thinking_text=str(gen["thinking"]),
                        )
                        has_fmt = bool(str(gen["thinking"]).strip() and str(gen["answer"]).strip())
                        proc = evaluate_process_steps(str(gen["thinking"]), str(gen["answer"]), epoch=epoch)
                        tool_emp = VariationalEmpowermentOrgan.tool_empowerment_score(
                            str(gen["thinking"]), str(gen["answer"]), vr.note, vr.passed, epoch=epoch
                        )
                        group_max_tool_emp = max(group_max_tool_emp, tool_emp)
                        intrinsic_bonus = min(0.30, 0.70 * float(proc["process_reward"]) + 0.05 * lp_norm) if (not vr.passed) else 0.0
                        rew = float(vr.mdl_score) + (0.04 if has_fmt else 0.0) + intrinsic_bonus
                        if float(vr.mdl_score) > group_max_score:
                            group_max_score = float(vr.mdl_score)
                        pass_labels.append(1.0 if vr.passed else 0.0)
                        if vr.passed:
                            rew += 0.50
                            total_pass += 1
                            group_passed += 1
                            src_cell = int(gen["active_cells"][0]) if gen["active_cells"] else 0  # type: ignore[index]
                            self.hippocampus.add_verified_thought(
                                epoch=epoch,
                                source_cell=src_cell,
                                prompt=sample.prompt,
                                thinking_trace=str(gen["thinking"]),
                                answer=str(gen["answer"]),
                                fsq_symbols=gen["fsq_symbols"],  # type: ignore[arg-type]
                                jepa_vec=gen["jepa_vec"],  # type: ignore[arg-type]
                                concept_tags=sample.concept_tags,
                                image=sample.image,
                                next_image=sample.next_image,
                            )
                        rewards.append(rew)
                        total_rew += rew
                        total_rollouts += 1

                        g_ids = list(gen.get("gen_ids") or [])
                        seq = (p_ids + g_ids + [eos_id])[: self.organism.max_seq_len]
                        rollout_seqs.append(seq)

                    is_strict_exact = (sample.lean_task is not None) or (
                        sample.exact_label_target is not None and not sample.python_tests and sample.epoch in {"math", "proof"}
                    )
                    has_verifiable_signal = (
                        (group_passed > 0 or group_max_tool_emp >= 0.50)
                        if is_strict_exact
                        else (group_passed > 0 or group_max_score >= 0.30)
                    )

                rew_t = torch.tensor(rewards, dtype=torch.float32, device=self.runtime.device)
                std_r = float(rew_t.std(unbiased=False).item())
                if has_verifiable_signal and std_r >= 1e-4:
                    adv = ((rew_t - rew_t.mean()) / (std_r + 1e-4)).clamp(-2.0 if is_rlpr_lang else -3.0, 2.0 if is_rlpr_lang else 3.0)
                    if (not is_rlpr_lang) and group_passed == 0:
                        adv = adv * 0.25
                    max_l = max(len(s) for s in rollout_seqs)
                    if max_l > len(p_ids) + 1:
                        padded = [s + [pad_id] * (max_l - len(s)) for s in rollout_seqs]
                        full_ids = torch.tensor(padded, dtype=torch.long, device=self.runtime.device)
                        imgs_b = sample.image.unsqueeze(0).expand(len(rollout_seqs), -1, -1, -1).to(self.runtime.device)
                        plens_b = torch.full((len(rollout_seqs),), len(p_ids), dtype=torch.long, device=self.runtime.device)

                        with torch.no_grad():
                            with autocast_context(self.runtime):
                                _, _, ref_tok_lp, _ = ref_org.compute_response_log_probs(
                                    images=imgs_b,
                                    full_ids=full_ids,
                                    prompt_lens=plens_b,
                                    pad_id=pad_id,
                                    loops=loops,
                                    return_tokens=True,
                                )

                        self.organism.train()
                        grpo_opt.zero_grad(set_to_none=True)
                        with autocast_context(self.runtime):
                            seq_lp, mean_ent, tok_lp, resp_mask, ver_logit = self.organism.compute_response_log_probs(
                                images=imgs_b,
                                full_ids=full_ids,
                                prompt_lens=plens_b,
                                pad_id=pad_id,
                                loops=loops,
                                return_tokens=True,
                                return_verifier=True,
                            )
                            # Exact DeepSeek-R1 Schulman k3 unbiased per-token KL(pi || pi_ref) >= 0 (clamped safely to [-4, 4]!)
                            log_ratio = (ref_tok_lp.detach() - tok_lp).clamp(-4.0, 4.0)
                            k3_kl_tok = torch.exp(log_ratio) - log_ratio - 1.0
                            kl_loss = (k3_kl_tok * resp_mask).sum() / resp_mask.sum().clamp(min=1.0)
                            grpo_loss = -(adv.detach() * seq_lp).mean() + eff_kl_beta * kl_loss - 0.005 * mean_ent
                            if ver_logit is not None:
                                pl_t = torch.tensor(pass_labels, dtype=torch.float32, device=self.runtime.device)
                                grpo_loss = grpo_loss + 0.05 * F.binary_cross_entropy_with_logits(ver_logit.float(), pl_t)
                        kl_val = float(kl_loss.item())
                        if math.isfinite(kl_val) and kl_val <= 1.5:
                            self.scaler.scale(grpo_loss).backward()
                            self.scaler.unscale_(grpo_opt)
                            nn.utils.clip_grad_norm_(self.organism.parameters(), max_norm=0.5)
                            self.scaler.step(grpo_opt)
                            self.scaler.update()
                            updates += 1
                            total_kl += kl_val

                grpo_bar.update(
                    grpo_step,
                    info=(
                        f"upd={updates} | rew={total_rew / max(total_rollouts, 1):.3f} | "
                        f"pass={100.0 * total_pass / max(total_rollouts, 1):4.1f}% | "
                        f"kl={total_kl / max(updates, 1):.3f} | hip={len(self.hippocampus)}"
                    ),
                )

            grpo_bar.close(keep_final=False)
        finally:
            if tissue_g is not None and saved_tissue_stoch is not None:
                tissue_g.eq_noise_std, tissue_g.async_fire_prob, tissue_g.knockout_prob = saved_tissue_stoch
            for c, (en_s, af_s, ee_s) in zip(self.organism.cells, saved_cell_stoch):
                c.eq_noise_std = en_s
                c.async_fire_prob = af_s
                c.early_exit_tol = ee_s
            del ref_org
            if self.runtime.mode == "cuda":
                torch.cuda.empty_cache()

        return {
            "updates": updates,
            "mean_reward": total_rew / max(total_rollouts, 1),
            "pass_rate": total_pass / max(total_rollouts, 1),
            "mean_kl": total_kl / max(updates, 1),
        }

    def evolve_curriculum(
        self,
        epochs: Sequence[str],
        steps_per_epoch: int,
        batch_size: int,
        loops: Optional[int] = None,
        target_cells: int = 0,
        target_tissue_cells: int = 0,
        grpo_steps: int = 0,
        grpo_group_size: int = 4,
    ) -> None:
        print(f"\n[SOMA v3.3] Starting evolution on {self.runtime.description} | data_mode={self.universe.data_mode.upper()}")
        if self.universe.real_hub is not None and self.universe.real_hub.has_any():
            print(f"[SOMA v3.3] Real datasets loaded: {self.universe.real_hub.summary()}")
        stats = self.organism.parameter_breakdown()
        tissue = getattr(self.organism, "nca_tissue", None)
        goal_cells = 1 if tissue is not None else min(max(int(target_cells), 0), self.organism.max_cells)
        total_planned_steps = max(1, len(epochs) * steps_per_epoch)

        # Progressive Zero-Disruption Morphogenetic Budding for NCA Language Tissue (1 -> K cells!)
        scheduled_tissue_steps: List[int] = []
        tissue_niche_names = (
            "casual_dialogue",
            "empathy_tone",
            "instruction_follow",
            "deep_explanation",
            "science_knowledge",
            "mem_grounding",
            "raft_immunity",
            "verbal_reasoning",
        )
        goal_tissue = (
            min(max(int(target_tissue_cells), tissue.num_tissue_cells), tissue.max_tissue_cells)
            if tissue is not None
            else 0
        )
        if tissue is not None and goal_tissue > tissue.num_tissue_cells:
            needed_t = goal_tissue - tissue.num_tissue_cells
            # Embryonic Morphogenesis: complete proliferation in first 40% while plasticity is high,
            # leaving 60% of development for all K cells to specialize & mature together!
            usable_t = max(needed_t, int(total_planned_steps * 0.40))
            stride_t = usable_t / needed_t
            scheduled_tissue_steps = [max(1, int(round((k + 0.5) * stride_t))) for k in range(needed_t)]

        # Schedule evenly spaced legacy Mitosis Tournaments ONLY when NOT using NCA Tissue
        scheduled_mitosis_steps: List[int] = []
        if tissue is None and goal_cells > self.organism.num_cells:
            needed = goal_cells - self.organism.num_cells
            usable = max(needed, int(total_planned_steps * 0.82))
            stride = usable / needed
            scheduled_mitosis_steps = [max(1, int(round((k + 0.5) * stride))) for k in range(needed)]

        tissue_banner = (
            f" | NCA Tissue: {tissue.num_tissue_cells}->{goal_tissue} cells (max {tissue.max_tissue_cells}, EqR={'ON' if self.organism.equilibrium_mode else 'OFF'})"
            if tissue is not None
            else ""
        )
        print(
            f"[SOMA v3.3] Start state: {stats['num_cells']} cell(s) -> target={goal_cells or self.organism.max_cells} cell(s){tissue_banner} | "
            f"{stats['organism_total']:,} params (projected cap={stats['max_cells_projected_total']:,} <= 5,000,000) | "
            f"Engram RAM={stats['engram_ram']:,} | Mini-RAG ROM={len(self.rom_rag)} facts | "
            f"Hippocampus={len(self.hippocampus)} | EcoSelection={'ON' if self.eco_selection else 'OFF'} | AsymColony={'ON' if self.asymmetric_colony else 'OFF'}\n"
        )

        cum_step = 0
        next_sched_idx = 0
        next_tissue_idx = 0
        seen_epochs: List[str] = []
        if self.resume_dir is not None and epochs and epochs[0] != "language":
            seen_epochs.append("language")

        for ep_idx, epoch in enumerate(epochs):
            if tissue is None and ep_idx > 0 and not scheduled_mitosis_steps:
                ev = self.run_mitosis_tournament(target_epoch=epoch, batch_size=batch_size, loops=loops)
                print(
                    f"  >>> [{ev.event_type.upper()}] Mother Cell {ev.mother_cell} -> "
                    f"Child Cell {ev.child_cell} ({ev.specialty}) | "
                    f"Tournament scores={ev.tournament_scores} | "
                    f"Total Params={ev.total_params:,}"
                )

            print(f"=== Epoch {ep_idx + 1}/{len(epochs)}: {epoch.upper()} ({steps_per_epoch} steps) ===", flush=True)
            recent_losses: List[float] = []
            plateau_triggered = False
            ep_bar = _LiveProgressBar(
                f"EPOCH {epoch.upper()}",
                total=steps_per_epoch,
                width=20,
                min_interval=0.25,
                log_every_non_tty=max(1, steps_per_epoch // 10 if steps_per_epoch >= 10 else 1),
            )

            for step in range(1, steps_per_epoch + 1):
                cum_step += 1
                self._apply_cosine_lr(step, steps_per_epoch)
                # Smooth Equilibrium Conversion Annealing: when upgrading a pretrained checkpoint with `step_emb_scale > 0`,
                # anneal `step_emb_scale -> 0.0` over the first 25% of steps so Mother English fluency is NEVER shocked!
                if self._anneal_step_emb:
                    anneal_frac = min(1.0, cum_step / max(1.0, 0.25 * float(total_planned_steps)))
                    cur_s = round(self._init_step_emb_scale * (1.0 - anneal_frac), 4)
                    self.organism.set_equilibrium_mode(
                        enabled=True,
                        step_emb_scale=cur_s,
                        eq_noise_std=0.04 + 0.10 * anneal_frac,
                        async_fire_prob=0.80,
                    )
                # Diachronic GOD-Contact Ramp: first 15% pure primordial Proto-Language (0.0) -> smoothly ramps to 1.0!
                if hasattr(self.organism.fsq_bus, "set_god_contact"):
                    cur_frac = cum_step / float(total_planned_steps)
                    god_lvl = max(0.0, min(1.0, (cur_frac - 0.15) / 0.75))
                    # Never lower existing GOD contact when resuming a mature organism
                    prev_lvl = float(self.organism.fsq_bus.god_contact_level.item())
                    self.organism.fsq_bus.set_god_contact(max(prev_lvl, god_lvl))
                # Continual Interleaved Replay (33% on previous epochs):
                # Prevents Catastrophic Forgetting of English chat during math/proof/cs epochs AND
                # trains the Sparse Router to truly discriminate (<LANG> -> Cell 0/1 vs <MATH> -> Cell 2)!
                step_epoch = epoch
                if seen_epochs and (step % 3 == 0):
                    if "language" in seen_epochs and (len(seen_epochs) == 1 or self.rng.random() < 0.55):
                        step_epoch = "language"
                    else:
                        step_epoch = self.rng.choice(seen_epochs)
                if self.universe.real_hub is not None:
                    prog = step / max(steps_per_epoch, 1)
                    self.universe.real_hub.curriculum_progress = round(min(1.0, max(0.15, prog)), 3)
                    # WSD final 20% Annealing: smoothly shift toward crisp high-purity dialogues & SQuAD grounding!
                    self.universe.real_hub.anneal_purity = round(min(1.0, max(0.0, (prog - 0.80) / 0.20)), 3)
                    if step_epoch == "language":
                        fit0 = float(self.organism.cells[0].fitness_ema.item())
                        self.universe.real_hub.typo_curriculum_level = round(min(0.85, 0.20 + 0.45 * prog + 0.25 * fit0), 3)
                metrics = self.train_step(epoch=step_epoch, batch_size=batch_size, loops=loops)
                recent_losses.append(float(metrics["total_loss"]))

                # Progressive Zero-Disruption NCA Tissue Budding (1 -> K specialized Language cells!)
                while (
                    tissue is not None
                    and next_tissue_idx < len(scheduled_tissue_steps)
                    and cum_step >= scheduled_tissue_steps[next_tissue_idx]
                    and tissue.num_tissue_cells < goal_tissue
                ):
                    ep_bar.clear()
                    next_tissue_idx += 1
                    niche_lbl = tissue_niche_names[tissue.num_tissue_cells % len(tissue_niche_names)]
                    new_cid = self.organism.bud_nca_cell(specialty=niche_lbl)
                    # Cultural Iterated Learning on TissueCell birth: newborn generation refreshes Listener bottleneck!
                    c_gen_note = ""
                    if hasattr(self.organism.fsq_bus, "apply_iterated_learning_bottleneck"):
                        c_gen_b = self.organism.fsq_bus.apply_iterated_learning_bottleneck(reset_frac=0.45)
                        self._reset_listener_optimizer_state()
                        c_gen_note = f" | CulturalGen={c_gen_b}"
                    self._protect_mother(0)  # Protect pretrained Cell 0 English trunk!
                    self._sync_optimizer_preserve_state(
                        lr_mult=1.0,
                        param_remap=getattr(tissue, "_last_bud_remap", None),
                    )
                    if hasattr(tissue, "_last_bud_remap"):
                        tissue._last_bud_remap = None
                    if self.runtime.mode == "cuda":
                        torch.cuda.empty_cache()
                    tot_p = self.organism.parameter_breakdown()["organism_total"]
                    print(
                        f"  >>> [NCA TISSUE BUDDING {tissue.num_tissue_cells}/{goal_tissue}] "
                        f"Mother Cell 0 budded TissueCell {new_cid} ({niche_lbl}) | "
                        f"Zero-Disruption Coupling ON{c_gen_note} | Total Params={tot_p:,} (<= 5,000,000)",
                        flush=True,
                    )

                # Scheduled Darwinian Mitosis when `--target-cells` is set (legacy multi-cell mode)
                while (
                    next_sched_idx < len(scheduled_mitosis_steps)
                    and cum_step >= scheduled_mitosis_steps[next_sched_idx]
                    and self.organism.num_cells < goal_cells
                ):
                    ep_bar.clear()
                    next_sched_idx += 1
                    ev = self.run_mitosis_tournament(target_epoch=epoch, batch_size=batch_size, loops=loops)
                    print(
                        f"  >>> [EVOLUTION {ev.event_type.upper()} {self.organism.num_cells}/{goal_cells}] "
                        f"Mother Cell {ev.mother_cell} -> Child Cell {ev.child_cell} ({ev.specialty}) | "
                        f"Tournament scores={ev.tournament_scores} | Total Params={ev.total_params:,}",
                        flush=True,
                    )

                # Natural-Selection ATP Economy (`--eco-selection`, legacy multi-cell mode only):
                if tissue is None and self.eco_selection and not scheduled_mitosis_steps:
                    eco_mother = self.metabolism.check_mitosis_candidate(
                        self.organism.cells, self.global_step, self.organism.max_cells
                    )
                    if eco_mother is not None:
                        ep_bar.clear()
                        self.metabolism.last_eco_event_step = self.global_step
                        self.organism.cells[eco_mother].atp_energy.mul_(0.55)  # Division spends mother's ATP reserve!
                        ev = self.run_mitosis_tournament(target_epoch=epoch, batch_size=batch_size, loops=loops)
                        print(
                            f"  >>> [ATP MITOSIS] High-ATP Cell {eco_mother} divided -> Child Cell {ev.child_cell} ({ev.specialty}) | "
                            f"Params={ev.total_params:,}",
                            flush=True,
                        )
                    else:
                        eco_victim = self.metabolism.check_apoptosis_victim(self.organism.cells, self.global_step)
                        if eco_victim is not None and self.organism.num_cells > 1:
                            ep_bar.clear()
                            self.metabolism.last_eco_event_step = self.global_step
                            dead_spec = self.organism.cells[eco_victim].specialty
                            old_n = self.organism.num_cells
                            del self.organism.cells[eco_victim]
                            # Keep router head slots & protection indices aligned after deleting eco_victim!
                            with torch.no_grad():
                                r_out = self.organism.router[-1]
                                if isinstance(r_out, nn.Linear) and eco_victim < old_n - 1:
                                    for j in range(eco_victim, old_n - 1):
                                        r_out.weight.data[j].copy_(r_out.weight.data[j + 1])
                                        if r_out.bias is not None:
                                            r_out.bias.data[j] = r_out.bias.data[j + 1]
                            self.protected_cells = {
                                (cid - 1 if cid > eco_victim else cid)
                                for cid in self.protected_cells
                                if cid != eco_victim
                            }
                            self.protected_until = {
                                (cid - 1 if cid > eco_victim else cid): step_u
                                for cid, step_u in self.protected_until.items()
                                if cid != eco_victim
                            }
                            self._sync_optimizer_preserve_state(lr_mult=1.0)
                            print(
                                f"  >>> [ATP APOPTOSIS] Starved Cell {eco_victim} ({dead_spec}) died naturally | "
                                f"Remaining cells={self.organism.num_cells}",
                                flush=True,
                            )

                if (
                    tissue is None
                    and not scheduled_mitosis_steps
                    and not self.eco_selection
                    and not plateau_triggered
                    and step >= max(20, steps_per_epoch // 2)
                    and len(recent_losses) >= 12
                    and self.organism.num_cells < self.organism.max_cells
                ):
                    prev_avg = sum(recent_losses[-12:-6]) / 6.0
                    curr_avg = sum(recent_losses[-6:]) / 6.0
                    organic_lp_trigger = should_trigger_organic_mitosis(self.organism)
                    if (curr_avg > prev_avg * 0.99 and curr_avg > 0.6) or organic_lp_trigger:
                        ep_bar.clear()
                        ev = self.run_mitosis_tournament(target_epoch=epoch, batch_size=batch_size, loops=loops)
                        plateau_triggered = True
                        reason = "arXiv:1703.01732 Surprisal-High/LP-Plateau" if organic_lp_trigger else f"Loss plateau ({curr_avg:.3f})"
                        print(
                            f"  >>> [ORGANIC {ev.event_type.upper()}] {reason} -> "
                            f"Spawned Cell {ev.child_cell} | Total Params={ev.total_params:,}",
                            flush=True,
                        )

                is_milestone = step == 1 or step % max(1, steps_per_epoch // 4) == 0 or step == steps_per_epoch
                if is_milestone:
                    ep_bar.clear()
                    # Quick held-out val check to detect overfitting immediately during evolution
                    self.organism.eval()
                    with torch.no_grad():
                        with autocast_context(self.runtime):
                            vb = self.universe.sample_batch(
                                epoch=epoch,
                                batch_size=max(4, min(batch_size, 12)),
                                tokenizer=self.tokenizer,
                                max_seq_len=self.organism.max_seq_len,
                                rng=self.rng,
                                latent_steps=int(getattr(self.organism, "train_latent_steps", 0)),
                            )
                            vo = self.organism(
                                vb["images"].to(self.runtime.device),
                                vb["input_ids"].to(self.runtime.device),
                                next_images=vb["next_images"].to(self.runtime.device),
                                loops=loops,
                                prompt_lens=vb["prompt_lens"].to(self.runtime.device),
                            )
                            val_lm_val = float(self._compute_losses(vo, vb["target_ids"].to(self.runtime.device))["lm"].item())
                    self.organism.train()
                    print(
                        f"  step {step:4d}/{steps_per_epoch} | "
                        f"loss={metrics['total_loss']:.4f} (lm={metrics['lm_loss']:.4f}, val_lm={val_lm_val:.4f}, jepa={metrics['jepa_loss']:.4f}, "
                        f"lp={metrics['learning_progress']:+.3f}, emp={metrics['emp_mi']:.2f}, hnet={metrics['hnet_ratio']:.1f}x) | "
                        f"loops={metrics['eff_loops']:.1f} | cells={metrics['active_cells']} (spores={metrics['spores']})",
                        flush=True,
                    )
                    self.telemetry.consume_god_commands(self.organism, self.global_step)
                    self.telemetry.publish(
                        organism=self.organism,
                        step=self.global_step,
                        lm_loss=float(metrics["lm_loss"]),
                        epoch=epoch,
                        val_loss=val_lm_val,
                        extra_diag=f"OK [evolve:{epoch}] val={val_lm_val:.4f} emp={metrics['emp_mi']:.2f} cells={self.organism.num_cells}",
                        force=True,
                    )
                else:
                    self.telemetry.consume_god_commands(self.organism, self.global_step)
                    self.telemetry.publish(
                        organism=self.organism,
                        step=self.global_step,
                        lm_loss=float(metrics["lm_loss"]),
                        epoch=epoch,
                    )
                if ep_bar.is_tty or not is_milestone:
                    ep_bar.update(
                        step,
                        info=(
                            f"loss={metrics['total_loss']:.3f} lm={metrics['lm_loss']:.3f} "
                            f"jepa={metrics['jepa_loss']:.3f} cells={metrics['active_cells']}"
                        ),
                    )
            ep_bar.close(keep_final=False)

            sb = self.evaluate_sandbox(epoch=epoch, num_trials=4, loops=loops, use_reflection=True)
            print(
                f"  [Sandbox {epoch.upper()}] pass_rate={sb['pass_rate']*100:.1f}% | "
                f"reflect_fixes={sb['reflected_fixes']} | new_laws={sb['new_discoveries']} | "
                f"hippocampus={len(self.hippocampus)} (+{sb['new_memories']})",
                flush=True,
            )
            for rep in sb["reports"]:
                print(rep, flush=True)

            # Save an audio sample of the organism's self-evolved voice after `voice` or `language` epoch
            if self.vocal_loss_weight > 0.0 and epoch in {"voice", "language"}:
                demo_wav = self.organism.synthesize_own_voice("hello gravity science", self.tokenizer, loops=loops)
                w_out = save_wav_16k(demo_wav, self.run_dir / "voices" / f"epoch_{epoch}_voice.wav")
                print(f"  [Self-Evolved Voice] Exported organism's own neural voice sample -> {w_out}", flush=True)

            # REM Sleep Self-Play Synthetic Curriculum + Self-Verifier training (0 Teacher Model!)
            sp_res = self.run_sleep_self_play(epoch=epoch, num_dreams=3, loops=loops)
            if sp_res["dreamed"] > 0:
                print(
                    f"  [REM Sleep Self-Play | {epoch.upper()}] dreamed={sp_res['dreamed']} tasks | "
                    f"sandbox_verified=+{sp_res['verified']} | verifier_updates={sp_res['verifier_updates']}",
                    flush=True,
                )

            # Sleep Consolidation: Horizontal STaR replay of verified <THINK> memories across cells
            replayed = self.run_sleep_thought_replay(batch_size=batch_size, loops=loops)
            if replayed > 0:
                print(f"  [Sleep STaR Replay] Distilled verified <THINK> memories across cells ({replayed} steps)", flush=True)

            # Darwinian GRPO / RLVR (Pure Artificial Life survival-of-the-fittest thoughts via Sandbox!)
            if grpo_steps > 0:
                gr = self.run_grpo_evolution_phase(
                    epoch=epoch,
                    steps=grpo_steps,
                    group_size=grpo_group_size,
                    loops=loops,
                )
                if epoch != "voice" and not (epoch == "proof" and (not self.use_native_lean or shutil.which("lean") is None)):
                    print(
                        f"  [Darwinian GRPO | {epoch.upper()}] updates={int(gr['updates'])}/{grpo_steps} | "
                        f"mean_reward={gr['mean_reward']:.3f} | rollout_pass={gr['pass_rate']*100:.1f}% | "
                        f"mean_kl={gr.get('mean_kl', 0.0):.3f} | hippocampus={len(self.hippocampus)}",
                        flush=True,
                    )

            # Level 1 + Level 2 Self-Directed Brain Surgery (MetaSurgeon with automatic rollback!)
            if self.enable_self_surgery:
                s_rec = self.run_self_surgery_cycle(
                    epoch=epoch,
                    batch_size=batch_size,
                    recent_losses=recent_losses,
                    jepa_surprise=float(metrics["jepa_loss"]),
                    loops=loops,
                )
                verdict = "COMMITTED" if s_rec.committed else "ROLLED_BACK"
                print(
                    f"  [Meta-Surgeon | {s_rec.action} -> {verdict}] {s_rec.details} | "
                    f"val_lm: {s_rec.val_loss_before:.4f} -> {s_rec.val_loss_after:.4f} | "
                    f"reward={s_rec.reward:+.4f} | cells={s_rec.num_cells_after} ({s_rec.total_params_after:,} params)",
                    flush=True,
                )
            # Save checkpoint after every completed epoch so progress is never lost on early stop!
            if epoch not in seen_epochs:
                seen_epochs.append(epoch)
            self.save_artifacts()
            print(f"  [Checkpoint] Saved epoch '{epoch}' -> {(self.run_dir / 'organism.pt').resolve()}\n", flush=True)

        self.save_artifacts()

    def save_artifacts(self) -> None:
        if self.resume_dir is not None and self.resume_dir.resolve() != self.run_dir.resolve():
            for fname in ("byte_codec.json", "bpe_tokenizer.json", "bpe_tokenizer.hf.json"):
                src = self.resume_dir / fname
                if src.exists():
                    shutil.copy2(src, self.run_dir / fname)

        tok_fname: Optional[str] = None
        if self.organism.vocab_size == BYTE_VOCAB_SIZE:
            tok_fname = "byte_codec.json"
            if not (self.run_dir / tok_fname).exists() and hasattr(self.tokenizer, "save"):
                self.tokenizer.save(self.run_dir / tok_fname)
        elif (self.run_dir / "bpe_tokenizer.json").exists():
            tok_fname = "bpe_tokenizer.json"

        save_organism_checkpoint(
            self.organism,
            self.run_dir,
            tokenizer=self.tokenizer,
            tokenizer_file=tok_fname,
            backup=False,
        )
        self.organism.spore_bank.save(self.run_dir / "episodic_spores.pt")
        self.library.save(self.run_dir / "symbolic_library.json")
        self.hippocampus.save(self.run_dir / "hippocampus_memories.json")
        self.rom_rag.save(self.run_dir / "truth_rom.jsonl")
        self.translator.save(self.run_dir / "cellular_dictionary.json")
        if hasattr(self.organism.fsq_bus, "export_alphabet_svg"):
            self.organism.fsq_bus.export_alphabet_svg(
                self.run_dir / "emergent_alphabet.svg",
                translator=self.translator,
            )
        hist_path = self.run_dir / "evolution_history.json"
        hist_path.write_text(
            json.dumps([asdict(e) for e in self.history], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        surg_path = self.run_dir / "surgery_history.json"
        surg_path.write_text(
            json.dumps([asdict(s) for s in self.surgery_history], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"[SOMA v2.0] Saved living organism artifacts (spores={len(self.organism.spore_bank)}) -> {self.run_dir.resolve()}")
