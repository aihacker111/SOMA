"""Interactive Multimodal Terminal Mind for SOMA v2.0:
  - Tokenizer-Free UTF-8 + Looped <THINK> Reasoning + Dual PQ Visual Bus Translation
  - 3-Tier Infinite Memory: FlashAttn + Gated DeltaNet + Episodic Spores + Mini-RAG ROM (/addfact, /read)
  - Real Vision (/see <img_path>, /screen, /cam)
  - 100% Self-Evolved Warm Neural Voice (/voice on|off -> 16kHz .wav, ZERO external TTS) + /listen Mic
  - Live Homeostasis / Intrinsic Feeling state (Curiosity, Comfort, Energy)
  - Online Teaching (/teach <think> | <ans>) + Sleep Consolidation (/sleep) with atomic backup
"""

from __future__ import annotations

import difflib
import random
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from soma.core.byte_codec import BYTE_VOCAB_SIZE
from soma.core.checkpoint import save_organism_checkpoint
from soma.core.device import RuntimeDevice, autocast_context
from soma.core.genome import CellMetabolism, describe_temperament
from soma.core.organism import EvoOrganism
from soma.core.preplay import deliberate_with_preplay
from soma.core.surgeon import apply_redo_neuron_surgery, measure_dormant_swiglu_ratio
from soma.core.tokenizer import SymbolTokenizer
from soma.env.sandbox import try_eval_user_math
from soma.memory.evolving_lexicon import HebbianEvolvingLexicon
from soma.memory.hippocampus import SharedHippocampus
from soma.memory.mini_rag import MiniRAGTruthStore
from soma.memory.spores import EpisodicSporeBank
from soma.memory.translator import CellularLanguageTranslator
from soma.modalities.io import (
    capture_screen_tensor,
    capture_webcam_tensor,
    default_text_vision_tensor,
    listen_microphone,
    load_image_tensor,
)
from soma.modalities.vocal_tract import play_wav_file, save_wav_16k


_IS_TTY = sys.stdout.isatty()
_ANSI_RESET = "\033[0m" if _IS_TTY else ""
_ANSI_BOLD = "\033[1m" if _IS_TTY else ""
_ANSI_DIM = "\033[2m" if _IS_TTY else ""
_ANSI_ITALIC = "\033[3m" if _IS_TTY else ""
_ANSI_CYAN = "\033[36m" if _IS_TTY else ""
_ANSI_GREEN = "\033[32m" if _IS_TTY else ""
_ANSI_MAGENTA = "\033[35m" if _IS_TTY else ""
_ANSI_YELLOW = "\033[33m" if _IS_TTY else ""
_SPINNER_FRAMES = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")


class _ThinkingSpinner:
    """Smooth Braille spinner animation while SOMA's looped cells reason on terminal."""

    def __init__(self, label: str = "Thinking inside Looped Cells...") -> None:
        self.label = label
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if not _IS_TTY:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        idx = 0
        while not self._stop.is_set():
            frame = _SPINNER_FRAMES[idx % len(_SPINNER_FRAMES)]
            sys.stdout.write(f"\r\033[K{_ANSI_CYAN}{frame}{_ANSI_RESET} {_ANSI_DIM}{self.label}{_ANSI_RESET}")
            sys.stdout.flush()
            idx += 1
            time.sleep(0.08)

    def stop(self) -> None:
        if not _IS_TTY:
            return
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=0.3)
        sys.stdout.write("\r\033[K")
        sys.stdout.flush()


def _stream_write(text: str, char_delay: float = 0.014, prefix_ansi: str = "", suffix_ansi: str = "") -> None:
    """Smooth typewriter streaming onto terminal (falls back to instant write when piped)."""
    if not text:
        return
    if not _IS_TTY or char_delay <= 0.0:
        sys.stdout.write(f"{prefix_ansi}{text}{suffix_ansi}")
        sys.stdout.flush()
        return
    if prefix_ansi:
        sys.stdout.write(prefix_ansi)
    for ch in text:
        sys.stdout.write(ch)
        sys.stdout.flush()
        time.sleep(char_delay * (1.8 if ch in ".!?,;:" else 1.0))
    if suffix_ansi:
        sys.stdout.write(suffix_ansi)
    sys.stdout.flush()


@dataclass
class HomeostasisState:
    energy: float = 1.0       # Drops slowly as organism thinks; restored by /sleep
    curiosity: float = 0.5    # Driven by JEPA visual prediction surprise
    comfort: float = 0.7      # Rises with positive teaching/interactions
    interactions: int = 0

    def feeling_label(self) -> str:
        if self.energy < 0.25:
            return "tired (needs /sleep)"
        if self.curiosity > 0.65:
            return "curious & exploring"
        if self.comfort > 0.75:
            return "calm & engaged"
        return "alert & learning"


class InteractiveTerminalMind:
    """Live multimodal terminal companion powered by SOMA v0.7."""

    def __init__(
        self,
        organism: EvoOrganism,
        tokenizer: SymbolTokenizer,
        runtime: RuntimeDevice,
        run_dir: Path,
        loops: int = 6,
        voice_enabled: bool = False,
        temperature: Optional[float] = None,
        lr: float = 1.2e-3,
    ) -> None:
        self.organism = organism.to(runtime.device)
        self.tokenizer = tokenizer
        self.runtime = runtime
        self.run_dir = run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.loops = loops
        self.voice_enabled = voice_enabled
        self.voices_dir = run_dir / "voices"

        self.hippocampus = SharedHippocampus.load(run_dir / "hippocampus_memories.json")
        self.rom_rag = MiniRAGTruthStore(rom_path=run_dir / "truth_rom.jsonl")
        self.lexicon = HebbianEvolvingLexicon(path=run_dir / "learned_lexicon.json")
        self.rag_enabled = True

        dict_p = run_dir / "cellular_dictionary.json"
        self.translator = (
            CellularLanguageTranslator.load(dict_p)
            if dict_p.exists()
            else CellularLanguageTranslator(vocab_size=self.organism.fsq_bus.vocab_size)
        )
        self.state = HomeostasisState()
        self.rng = random.Random(42)

        self.optimizer = torch.optim.AdamW(self.organism.parameters(), lr=lr, weight_decay=1e-4)
        self.current_image: Optional[torch.Tensor] = None
        self.current_image_desc: str = "none (eyes closed — Thalamic Visual Gate silent)"
        self.last_jepa_pred: Optional[torch.Tensor] = None

        self.last_prompt: str = ""
        self.last_user_text: str = ""
        self.last_image: Optional[torch.Tensor] = None
        self.last_gen: Optional[Dict[str, object]] = None
        self.temperature: Optional[float] = (
            None if (temperature is None or temperature < 0.0) else max(0.0, min(1.5, float(temperature)))
        )
        self.top_p: float = 0.85
        self.recent_turns: List[Tuple[str, str]] = []  # Short-term conversational working memory
        # SOMA v3.0 GOD-Mode & Biological Deep Deliberation controls
        self.forced_talk_cell: Optional[int] = None
        self.deep_thinking: bool = False
        self.eq_breadth: int = int(getattr(self.organism, "eq_breadth", 1))
        self.metabolism = CellMetabolism()

    def _cell_specialties(self) -> Dict[int, str]:
        tissue = getattr(self.organism, "nca_tissue", None)
        if tissue is not None:
            return {i: sp for i, sp in enumerate(tissue.cell_specialties)}
        return {i: c.specialty for i, c in enumerate(self.organism.cells)}

    def _print_banner(self) -> None:
        stats = self.organism.parameter_breakdown()
        lang_stage = getattr(self.organism.fsq_bus, "language_stage", "proto")
        n_plasmids = len(getattr(self.organism, "plasmids", []))
        print("\n=====================================================================")
        print("  SOMA v3.0 Interactive Terminal Mind (GOD Mode | Colony | Vision | Voice)")
        print("=====================================================================")
        print(f"  Device      : {self.runtime.description}")
        tissue = getattr(self.organism, "nca_tissue", None)
        brain_extra = (
            f" + NCA Tissue({tissue.num_tissue_cells} cells, EqR={'ON' if getattr(self.organism, 'equilibrium_mode', False) else 'OFF'})"
            if tissue is not None
            else (f" [EqR={'ON' if getattr(self.organism, 'equilibrium_mode', False) else 'OFF'}]" if getattr(self.organism, "equilibrium_mode", False) else "")
        )
        print(
            f"  Brain       : {stats['num_cells']} cell(s) + {n_plasmids} plasmid(s){brain_extra} | "
            f"{stats['organism_total']:,} params (Engram RAM={stats['engram_ram']:,}) | loops={self.loops}"
        )
        em_vocab = getattr(self.organism.fsq_bus, "num_active_symbols", self.organism.fsq_bus.vocab_size)
        n_spores = len(getattr(self.organism, "spore_bank", []))
        print(
            f"  Memory      : Spores={n_spores} | Hippocampus={len(self.hippocampus)} | Mini-RAG ROM={len(self.rom_rag)} facts | "
            f"Language Stage={lang_stage.upper()} ({em_vocab:,} glyphs)"
        )
        samp_desc = (
            "AUTO (self-regulated Entropy + Min-P)"
            if self.temperature is None
            else f"temp={self.temperature:.2f}, top_p={self.top_p:.2f} (manual)"
        )
        print(
            f"  Modes       : {samp_desc} | Deep Preplay={'ON' if self.deep_thinking else 'OFF'} | "
            f"EqR Breadth={self.eq_breadth} | Neural Voice={'ON' if self.voice_enabled else 'OFF'}"
        )
        print(f"  Checkpoint  : {self.run_dir.resolve()}")
        print("---------------------------------------------------------------------")
        print("  Commands (GOD Mode & Biology):")
        print("    <message>              Talk directly to SOMA (live thinking + streaming!)")
        print("    /talk <cell_id|all>    Speak directly to 1 specific cell (soul/DNA) or full colony")
        print("    /listen colony         Eavesdrop on internal cell-to-cell debate & Living Utterance")
        print("    /deep on | off         Toggle 0-param Hippocampal Preplay + ACC Backtracking")
        print("    /reward | /penalize    Grant or deduct biological ATP energy (+ boost GOD language)")
        print("    /lang                  Inspect Emergent Alphabet & Diachronic GOD Language stage")
        print("    /loops <N>             Change thinking loops live (e.g. /loops 16 or /loops 32)")
        print("    /breadth <1..8>        Set EqR test-time breadth (parallel random attractors + pruning)")
        print("    /clear                 Reset short-term multi-turn conversation memory")
        print("    /fast <tol|off>        Toggle dynamic early-exit (auto-stops once converged)")
        print("    /temp <auto|0.0..1.2>  Set sampling mode ('auto'=Entropy+Min-P, 0.0=greedy)")
        print("    /read <file_path>      Stream arbitrarily long file via O(1) DeltaNet + Spores")
        print("    /see <img_path>        Show an image (PNG/JPG) to Vision encoder (/screen, /cam)")
        print("    /voice on | off        Toggle self-evolved Neural Vocal Tract (.wav) | /listen (mic)")
        print("    /teach <think> | <ans> Teach correct reasoning & answer live!")
        print("    /addfact <truth fact>  Add a permanent truth fact to Mini-RAG ROM")
        print("    /surgery               Inspect dormant neurons & run Level-2 ReDo plasticity surgery")
        print("    /sleep                 Sleep Consolidation (STaR replay + save)")
        print("    /status                Inspect cells (ATP, DNA Soul, Plasmids), feelings & memory")
        print("    /quit                  Save & exit")
        print("=====================================================================\n")

    def _online_learn_episode(self, image: torch.Tensor, prompt: str, thinking: str, answer: str, steps: int = 3) -> float:
        """Immediate online adaptation when the user teaches/corrects SOMA."""
        self.organism.train()
        img_b = image.unsqueeze(0).to(self.runtime.device)
        full_target = f"<THINK>{thinking}</THINK><ANS>{answer}</ANS>"
        full = self.tokenizer.encode(prompt + full_target, max_len=self.organism.max_seq_len, add_bos=True, add_eos=True)
        p_only = self.tokenizer.encode(prompt, max_len=self.organism.max_seq_len, add_bos=True, add_eos=False)
        p_len = sum(1 for tok in p_only if tok != self.tokenizer.PAD_ID)

        inp = torch.tensor([full[:-1]], dtype=torch.long, device=self.runtime.device)
        tgt = torch.tensor(
            [[-100 if (pos < max(p_len - 1, 0) or tok == self.tokenizer.PAD_ID) else tok for pos, tok in enumerate(full[1:])]],
            dtype=torch.long,
            device=self.runtime.device,
        )

        tr_full = self.tokenizer.encode("<TRANS>language: " + thinking, max_len=64, add_bos=True, add_eos=True)
        tr_inp = torch.tensor([tr_full[:-1]], dtype=torch.long, device=self.runtime.device)
        tr_tgt = torch.tensor(
            [[-100 if (pos == 0 or tok == self.tokenizer.PAD_ID) else tok for pos, tok in enumerate(tr_full[1:])]],
            dtype=torch.long,
            device=self.runtime.device,
        )

        last_loss = 0.0
        for _ in range(steps):
            self.optimizer.zero_grad(set_to_none=True)
            with autocast_context(self.runtime):
                out = self.organism(img_b, inp, next_images=img_b, loops=self.loops)
                lm_loss = F.cross_entropy(out.logits.reshape(-1, out.logits.size(-1)), tgt.reshape(-1), ignore_index=-100)
                mid_loss = F.cross_entropy(out.mid_logits.reshape(-1, out.mid_logits.size(-1)), tgt.reshape(-1), ignore_index=-100)
                loss = lm_loss + 0.25 * mid_loss + 0.05 * out.halt_kl_loss
                if out.bus_commit_loss is not None:
                    loss = loss + out.bus_commit_loss
                if out.bus_tokens is not None:
                    b_logits = self.organism.forward_broca_translate(out.bus_tokens.detach(), tr_inp, loops=min(3, self.loops))
                    b_loss = F.cross_entropy(b_logits.reshape(-1, b_logits.size(-1)), tr_tgt.reshape(-1), ignore_index=-100)
                    loss = loss + 0.25 * b_loss
                v_loss = self.organism.compute_vocal_evolution_loss([answer], self.tokenizer, loops=min(3, self.loops))
                loss = loss + 0.20 * v_loss
            loss.backward()
            nn.utils.clip_grad_norm_(self.organism.parameters(), 1.0)
            self.optimizer.step()
            self.organism.update_jepa_target(0.98)
            last_loss = float(lm_loss.item())
        return last_loss

    def _run_sleep_consolidation(self, replay_steps: int = 6) -> None:
        print("  [Sleep] Entering Sleep Consolidation (replaying verified <THINK> memories)...")
        done = 0
        if len(self.hippocampus) > 0:
            self.organism.train()
            for s_i in range(replay_steps):
                batch = self.hippocampus.sample_replay_batch(
                    batch_size=4, tokenizer=self.tokenizer, max_seq_len=self.organism.max_seq_len, rng=self.rng
                )
                if batch is None:
                    break
                imgs = batch["images"].to(self.runtime.device)
                nxts = batch["next_images"].to(self.runtime.device)
                inps = batch["input_ids"].to(self.runtime.device)
                tgts = batch["target_ids"].to(self.runtime.device)
                target_cell = None if getattr(self.organism, "nca_tissue", None) is not None else (s_i % self.organism.num_cells)
                self.optimizer.zero_grad(set_to_none=True)
                with autocast_context(self.runtime):
                    out = self.organism(imgs, inps, next_images=nxts, loops=self.loops, forced_cell_idx=target_cell)
                    lm = F.cross_entropy(out.logits.reshape(-1, out.logits.size(-1)), tgts.reshape(-1), ignore_index=-100)
                    jepa = F.smooth_l1_loss(out.jepa_pred, out.jepa_target) if out.jepa_target is not None else 0.0
                    loss = lm + 0.35 * jepa + 0.05 * out.halt_kl_loss
                loss.backward()
                nn.utils.clip_grad_norm_(self.organism.parameters(), 1.0)
                self.optimizer.step()
                done += 1

        pruned_lex = self.lexicon.sleep_prune()
        self.state.energy = 1.0
        self.state.comfort = min(1.0, self.state.comfort + 0.15)
        self.save_state()
        print(f"  [Sleep] Consolidated {done} replay step(s), pruned {pruned_lex} weak lexicon synapse(s), restored energy=1.00, saved checkpoint to {self.run_dir}")

    def save_state(self) -> None:
        save_organism_checkpoint(
            self.organism,
            self.run_dir,
            tokenizer=self.tokenizer,
            backup=True,
        )
        if hasattr(self.organism, "spore_bank"):
            self.organism.spore_bank.save(self.run_dir / "episodic_spores.pt")
        self.hippocampus.save(self.run_dir / "hippocampus_memories.json")
        self.rom_rag.save(self.run_dir / "truth_rom.jsonl")
        self.lexicon.save(self.run_dir / "learned_lexicon.json")
        self.translator.save(self.run_dir / "cellular_dictionary.json")
        if hasattr(self.organism.fsq_bus, "export_alphabet_svg"):
            self.organism.fsq_bus.export_alphabet_svg(
                self.run_dir / "emergent_alphabet.svg",
                translator=self.translator,
            )

    @staticmethod
    def _extract_neural_fix(thinking: str) -> str:
        """Extract SOMA's own neural self-correction from `<THINK>fix: <rewritten> | ...</THINK>`."""
        t = thinking.strip()
        if not t.lower().startswith("fix:"):
            return ""
        body = t[4:].strip()
        if "|" in body:
            body = body.split("|", 1)[0].strip()
        return body[:120] if len(body) >= 2 else ""

    @torch.no_grad()
    def _pbwm_working_memory_relevant(self, current_text: str, prev_u: str, prev_a: str) -> bool:
        """
        Biological PBWM (Prefrontal Cortex - Basal Ganglia Working Memory, O'Reilly & Frank 2006) Gate:
        Uses the organism's OWN centered byte-embedding representation (0 hardcoded keyword rules!) to open
        the Working Memory gate ONLY when the current turn exhibits genuine representational continuity with
        the prior turn — preventing unrelated greetings or low-confidence echoes from polluting Turn t!
        """
        cur_ids = [t for t in self.tokenizer.encode(current_text[:96], max_len=96, add_bos=False, add_eos=False) if t != self.tokenizer.PAD_ID]
        prev_ids = [t for t in self.tokenizer.encode(f"{prev_u[:60]} {prev_a[:80]}", max_len=144, add_bos=False, add_eos=False) if t != self.tokenizer.PAD_ID]
        if not cur_ids or not prev_ids:
            return False
        emb_w = self.organism.token_emb.weight.detach().float()
        # Center against mean printable-ASCII embedding so shared spaces/vowels don't inflate cosine similarity!
        base_mu = emb_w[24:152].mean(dim=0, keepdim=True) if emb_w.shape[0] >= 152 else emb_w.mean(dim=0, keepdim=True)
        dev = emb_w.device
        v_cur = (emb_w[torch.tensor(cur_ids, dtype=torch.long, device=dev)] - base_mu).mean(dim=0)
        v_prev = (emb_w[torch.tensor(prev_ids, dtype=torch.long, device=dev)] - base_mu).mean(dim=0)
        sim = float(F.cosine_similarity(v_cur.unsqueeze(0), v_prev.unsqueeze(0)).item())
        return sim >= 0.25

    def handle_user_turn(self, user_text: str) -> None:
        # Pure evolutionary pipeline (ZERO static rule-based spellchecker!):
        # Only recall Hebbian synapses already earned through verified experience.
        active_text, hebbian_hits = self.lexicon.recall_hint(user_text)
        # Biological Dark Retina when eyes are closed (no real image) -> activates exact Thalamic Visual Gating!
        img = (
            self.current_image
            if self.current_image is not None
            else torch.zeros((3, self.organism.image_size, self.organism.image_size), dtype=torch.float32)
        )
        prompt = f"<LANG>{active_text[:120]}|"

        cur_jepa = self.organism.encode_visual_latent(img).detach().cpu()
        if self.current_image is not None and self.last_jepa_pred is not None:
            surprise = float(F.smooth_l1_loss(self.last_jepa_pred, cur_jepa).item())
            self.state.curiosity = round(min(1.0, max(0.1, 0.5 * self.state.curiosity + 0.5 * min(surprise * 4.0, 1.0))), 2)

        mem_hint = ""
        mem_obj = None
        mem_via_self_fix = False
        mem_source_label = ""

        # Stigmergic 0-Parameter External Organs (Priority: Sandbox <CALC> -> Mini-RAG ROM -> Visual/Content Hippocampus -> PBWM Working Memory):
        # Guarantees exact math & curated ROM facts are NEVER hijacked by truncated training snippets!
        if self.current_image is None:
            calc_res = try_eval_user_math(active_text)
            if calc_res is not None:
                c_expr, c_val = calc_res
                mem_hint = f"ROM:{c_expr} = {c_val}"
                mem_source_label = "from Sandbox <CALC> Organ (0 params)"
            if not mem_hint and self.rag_enabled:
                rag_fact_text, _ = self.rom_rag.query(active_text)
                if rag_fact_text:
                    mem_hint = f"ROM:{rag_fact_text}"
                    mem_source_label = "from Mini-RAG ROM"
            if not mem_hint:
                mem_hint, mem_obj = self.hippocampus.retrieve_hint(cur_jepa, query_text=active_text, min_score=0.78)
            if not mem_hint and self.recent_turns:
                # PBWM Relevance-Gated Multi-Turn Working Memory (only opens when embedding continuity is genuine!)
                prev_u, prev_a = self.recent_turns[-1]
                if self._pbwm_working_memory_relevant(active_text, prev_u, prev_a):
                    mem_hint = f"Prev: U:{prev_u[:48]} | A:{prev_a[:64]}"
                    mem_source_label = "from PBWM Working Memory"
        else:
            mem_hint, mem_obj = self.hippocampus.retrieve_hint(cur_jepa, query_text=None, min_score=0.75)
            if not mem_hint and self.rag_enabled:
                rag_fact_text, _ = self.rom_rag.query(active_text)
                if rag_fact_text:
                    mem_hint = f"ROM:{rag_fact_text}"
                    mem_source_label = "from Mini-RAG ROM"
        full_prompt = f"<MEM>{mem_hint}</MEM>{prompt}" if mem_hint else prompt

        # Live animated thinking spinner + real-time token streaming!
        specs = self._cell_specialties()
        tissue = getattr(self.organism, "nca_tissue", None)
        turn_loops = self.loops
        turn_temp_mult = 1.0
        if self.forced_talk_cell is not None and tissue is not None and 0 <= self.forced_talk_cell < tissue.num_tissue_cells:
            _, _, turn_temp_mult, loop_delta = tissue.cell_cognitive_profile(self.forced_talk_cell)
            turn_loops = max(4, min(self.organism.max_loops, self.loops + loop_delta))
        n_living = tissue.num_tissue_cells if tissue is not None else self.organism.num_cells
        spinner = _ThinkingSpinner(f"SOMA thinking ({turn_loops} loops across {n_living} cell(s))...")
        spinner.start()

        stream_state = {"header_shown": False, "in_think": False, "in_ans": False, "think_chars": 0, "ans_chars": 0}
        can_escalate_preplay = self.deep_thinking and (self.forced_talk_cell is None)
        use_live_stream = (not can_escalate_preplay) and (not (not mem_hint and self.rag_enabled))

        def _print_header(meta_gen: Dict[str, object], cur_mem: str, via_fix: bool, n_fix: str) -> None:
            spinner.stop()
            print(
                f"\n{_ANSI_CYAN}┌─ [SOMA | Feeling: {self.state.feeling_label()} | "
                f"Energy={self.state.energy:.2f}, Curiosity={self.state.curiosity:.2f}, Comfort={self.state.comfort:.2f}]{_ANSI_RESET}"
            )
            if self.forced_talk_cell is not None:
                if tissue is not None and 0 <= self.forced_talk_cell < tissue.num_tissue_cells:
                    _, f_arch, f_tm, _ = tissue.cell_cognitive_profile(self.forced_talk_cell)
                    f_spec = tissue.cell_specialties[self.forced_talk_cell]
                    f_atp = float(tissue.cell_atp[self.forced_talk_cell].item())
                    print(
                        f"{_ANSI_CYAN}│{_ANSI_RESET}  {_ANSI_YELLOW}GOD Direct Talk     : TissueCell {self.forced_talk_cell} "
                        f"({f_spec}, ATP={f_atp:.2f}, soul='{f_arch}', temp_x={f_tm:.2f}, loops={turn_loops}){_ANSI_RESET}"
                    )
                elif self.forced_talk_cell < self.organism.num_cells:
                    fc = self.organism.cells[self.forced_talk_cell]
                    f_arch = describe_temperament(fc.temperament_dna)[1] if hasattr(fc, "temperament_dna") else "balanced"
                    print(
                        f"{_ANSI_CYAN}│{_ANSI_RESET}  {_ANSI_YELLOW}GOD Direct Talk     : Cell {self.forced_talk_cell} "
                        f"({fc.specialty}, ATP={float(fc.atp_energy.item()):.2f}, soul='{f_arch}'){_ANSI_RESET}"
                    )
            print(f"{_ANSI_CYAN}│{_ANSI_RESET}  Vision Input        : {self.current_image_desc}")
            if hebbian_hits:
                print(f"{_ANSI_CYAN}│{_ANSI_RESET}  Hebbian Recall      : {', '.join(hebbian_hits)} (earned from experience)")
            if n_fix and n_fix.lower() != active_text.lower():
                print(f"{_ANSI_CYAN}│{_ANSI_RESET}  {_ANSI_YELLOW}Neural Self-Fix     : \"{active_text}\" -> \"{n_fix}\" (by SOMA brain, 0 rules!){_ANSI_RESET}")
            if cur_mem:
                src_info = (
                    f"from Cell {mem_obj.source_cell}"
                    if mem_obj is not None
                    else (
                        "from Mini-RAG ROM via Neural Self-Fix"
                        if via_fix
                        else (mem_source_label or "from Mini-RAG ROM")
                    )
                )
                print(f"{_ANSI_CYAN}│{_ANSI_RESET}  Memory <MEM>        : '{cur_mem}' ({src_info})")
            traces = meta_gen.get("loop_traces", {})
            for c_idx, steps in traces.items():  # type: ignore[union-attr]
                if len(steps) > 8:
                    mid_i = len(steps) // 2
                    shown = [steps[0], steps[1], steps[mid_i], steps[-1]]
                    s_str = (
                        f"L{shown[0].loop_idx}(h={shown[0].halt_prob:.2f}, dH={shown[0].state_delta:.2f}) -> "
                        f"L{shown[1].loop_idx}(h={shown[1].halt_prob:.2f}, dH={shown[1].state_delta:.2f}) -> ... "
                        f"L{shown[2].loop_idx}(h={shown[2].halt_prob:.2f}, dH={shown[2].state_delta:.2f}) -> ... -> "
                        f"L{shown[3].loop_idx}(h={shown[3].halt_prob:.2f}, dH={shown[3].state_delta:.2f}) [{len(steps)} loops]"
                    )
                else:
                    s_str = " -> ".join(f"L{s.loop_idx}(halt={s.halt_prob:.2f}, dH={s.state_delta:.2f})" for s in steps)
                print(f"{_ANSI_CYAN}│{_ANSI_RESET}  Loop [Cell {c_idx}-{specs.get(c_idx, 'cell')}]: {_ANSI_DIM}{s_str}{_ANSI_RESET}")

            em = meta_gen.get("emergent") or {}
            em_script = em.get("script") or meta_gen.get("emergent_script") or ""
            em_phon = em.get("phonetic") or meta_gen.get("emergent_phonetic") or ""
            em_v = em.get("active_vocab") or meta_gen.get("emergent_vocab") or getattr(self.organism.fsq_bus, "num_active_symbols", 4)
            if em_script:
                print(
                    f"{_ANSI_CYAN}│{_ANSI_RESET}  {_ANSI_MAGENTA}Emergent Script     : {em_script}{_ANSI_RESET}  "
                    f"{_ANSI_DIM}[{em_phon}] (vocab={em_v} self-invented glyphs){_ANSI_RESET}"
                )
            else:
                print(f"{_ANSI_CYAN}│{_ANSI_RESET}  Cellular Signal     : {meta_gen.get('fsq_symbols')}")
            liv_utt = str(meta_gen.get("living_utterance") or "").strip()
            lang_st = str(meta_gen.get("language_stage") or getattr(self.organism.fsq_bus, "language_stage", "proto"))
            if liv_utt:
                spk_i = meta_gen.get("speaker_cell_idx")
                rsp_i = meta_gen.get("responder_cell_idx")
                route_tag = (
                    f"C{spk_i}->C{rsp_i} | "
                    if (spk_i is not None and rsp_i is not None and spk_i != rsp_i)
                    else ""
                )
                print(
                    f"{_ANSI_CYAN}│{_ANSI_RESET}  {_ANSI_MAGENTA}Living Utterance    : \"{liv_utt}\" [{route_tag}{lang_st.upper()} -> GOD]{_ANSI_RESET}"
                )
            pp_stats = meta_gen.get("preplay_stats")
            if isinstance(pp_stats, dict):
                print(
                    f"{_ANSI_CYAN}│{_ANSI_RESET}  {_ANSI_YELLOW}Biological Preplay  : branches={pp_stats.get('branches_tested')} | "
                    f"pruned={pp_stats.get('branches_pruned')} | backtracked={'YES' if pp_stats.get('backtracked') else 'NO'}{_ANSI_RESET}"
                )
            t_shares = meta_gen.get("tissue_alive_shares")
            fp_res = float(meta_gen.get("fixed_point_residual") or 0.0)
            if t_shares or fp_res > 0.0:
                sh_str = ", ".join(f"C{i}:{v*100:.0f}%" for i, v in enumerate(t_shares)) if isinstance(t_shares, list) else ""
                print(
                    f"{_ANSI_CYAN}│{_ANSI_RESET}  {_ANSI_CYAN}NCA Tissue & EqR    : residual={fp_res:.4f}"
                    + (f" | Alive=[{sh_str}]" if sh_str else "")
                    + f"{_ANSI_RESET}"
                )
            stream_state["header_shown"] = True

        def _live_cb(kind: str, payload: object) -> None:
            if not use_live_stream:
                return
            if kind == "meta" and not stream_state["header_shown"]:
                _print_header(payload, mem_hint, False, "")  # type: ignore[arg-type]
            elif kind == "phase":
                if payload == "think" and not stream_state["in_think"]:
                    stream_state["in_think"] = True
                    sys.stdout.write(f"{_ANSI_CYAN}│{_ANSI_RESET}  {_ANSI_DIM}{_ANSI_ITALIC}Thinking            : ")
                    sys.stdout.flush()
                elif payload == "end_think" and stream_state["in_think"]:
                    sys.stdout.write(f"{_ANSI_RESET}\n")
                    sys.stdout.flush()
                    stream_state["in_think"] = False
                elif payload == "answer" and not stream_state["in_ans"]:
                    if stream_state["in_think"]:
                        sys.stdout.write(f"{_ANSI_RESET}\n")
                        stream_state["in_think"] = False
                    stream_state["in_ans"] = True
                    sys.stdout.write(f"{_ANSI_GREEN}└─ SOMA Says        : {_ANSI_RESET}{_ANSI_BOLD}")
                    sys.stdout.flush()
                elif payload == "end_answer" and stream_state["in_ans"]:
                    sys.stdout.write(f"{_ANSI_RESET}\n")
                    sys.stdout.flush()
                    stream_state["in_ans"] = False
            elif kind == "think":
                chunk = str(payload)
                stream_state["think_chars"] += len(chunk)
                _stream_write(chunk, char_delay=0.010)
            elif kind == "answer":
                chunk = str(payload)
                stream_state["ans_chars"] += len(chunk)
                _stream_write(chunk, char_delay=0.016)

        # Pass 1 (System 1 — fast biological reflex): run ONE neural forward pass first!
        gen = self.organism.generate_with_reasoning(
            image=img,
            prompt=full_prompt,
            tokenizer=self.tokenizer,
            loops=turn_loops,
            forced_cell_idx=self.forced_talk_cell,
            include_broca=(self.organism.nca_tissue is None),
            temperature=self.temperature,
            top_p=self.top_p,
            stream_callback=_live_cb if use_live_stream else None,
            eq_breadth=self.eq_breadth,
            temp_mult=turn_temp_mult,
        )
        # Biological ACC System-1 -> System-2 Escalation (ZERO hardcoded string/length/symbol rules!):
        # Wake 4-branch Hippocampal Preplay ONLY when SOMA's OWN brain signals uncertainty (`verifier_prob` low,
        # high Shannon logit entropy, empty answer) OR SOMA's OWN Sparse Router selected a non-language reasoning cell.
        if can_escalate_preplay:
            active_c = list(gen.get("active_cells") or [0])
            primary_c = active_c[0] if active_c else 0
            primary_spec = (
                self.organism.cells[primary_c].specialty.lower()
                if 0 <= primary_c < self.organism.num_cells
                else "language"
            )
            primary_is_lang = any(tag in primary_spec for tag in ("language", "dialogue", "science_logic"))
            ver_p = float(gen.get("verifier_prob", 0.5))
            avg_t = gen.get("avg_adaptive_temp")
            high_entropy = (avg_t is not None) and (float(avg_t) > 0.35)
            need_system2 = (
                (ver_p < 0.65)
                or high_entropy
                or (not str(gen.get("answer") or "").strip())
                or (not primary_is_lang)
            )
            if need_system2:
                gen = deliberate_with_preplay(
                    organism=self.organism,
                    image=img,
                    prompt=full_prompt,
                    tokenizer=self.tokenizer,
                    epoch="language" if primary_is_lang else "math",
                    num_branches=4,
                    loops=self.loops,
                    allow_backtrack=True,
                )

        # Pass 2 (Neural Self-RAG): if SOMA's own brain emitted `<THINK>fix: <clean></THINK>`,
        # ONLY accept it when it is a genuine typo rewrite (high char similarity) OR grounds a new ROM fact!
        neural_fix = self._extract_neural_fix(str(gen.get("thinking") or ""))
        if neural_fix and neural_fix.lower() != active_text.lower():
            fix_sim = difflib.SequenceMatcher(None, active_text.lower(), neural_fix.lower()).ratio()
            if not mem_hint and self.rag_enabled:
                rag_fact_2, _ = self.rom_rag.query(neural_fix)
                if rag_fact_2 and fix_sim >= 0.45:
                    mem_hint = f"ROM:{rag_fact_2}"
                    mem_via_self_fix = True
                    img_2 = (
                        self.current_image
                        if self.current_image is not None
                        else torch.zeros((3, self.organism.image_size, self.organism.image_size), dtype=torch.float32)
                    )
                    prompt_2 = f"<MEM>{mem_hint}</MEM><LANG>{neural_fix[:120]}|"
                    gen = self.organism.generate_with_reasoning(
                        image=img_2,
                        prompt=prompt_2,
                        tokenizer=self.tokenizer,
                        loops=turn_loops,
                        forced_cell_idx=self.forced_talk_cell,
                        include_broca=(self.organism.nca_tissue is None),
                        temperature=self.temperature,
                        top_p=self.top_p,
                        eq_breadth=self.eq_breadth,
                        temp_mult=turn_temp_mult,
                    )
                    self.lexicon.observe_pair(user_text, neural_fix, reward=1.0)
                    self.lexicon.save()
                else:
                    neural_fix = ""
            elif fix_sim >= 0.65:
                self.lexicon.observe_pair(user_text, neural_fix, reward=0.65)
            else:
                neural_fix = ""

        spinner.stop()

        if gen.get("jepa_pred") is not None:
            self.last_jepa_pred = gen["jepa_pred"]  # type: ignore[assignment]

        self.state.interactions += 1
        self.state.energy = round(max(0.05, self.state.energy - 0.03), 2)
        self.last_prompt = prompt
        self.last_user_text = user_text
        self.last_image = img
        self.last_gen = gen

        stat_en = self.translator.translate_message(gen["fsq_symbols"], gen["active_cells"], specs)  # type: ignore[arg-type]
        ans = str(gen.get("answer") or "").strip()
        think_txt = str(gen.get("thinking") or "").strip()

        if not stream_state["header_shown"]:
            _print_header(gen, mem_hint, mem_via_self_fix, neural_fix)
            print(f"{_ANSI_CYAN}│{_ANSI_RESET}  Statistical Decoder : {_ANSI_DIM}{stat_en}{_ANSI_RESET}")
            if gen.get("broca_translation"):
                print(f"{_ANSI_CYAN}│{_ANSI_RESET}  Broca Neural Trans. : \"{_ANSI_DIM}{gen.get('broca_translation')}{_ANSI_RESET}\"")
            if think_txt:
                sys.stdout.write(f"{_ANSI_CYAN}│{_ANSI_RESET}  {_ANSI_DIM}{_ANSI_ITALIC}Thinking            : ")
                _stream_write(think_txt, char_delay=0.010, suffix_ansi=f"{_ANSI_RESET}\n")
            sys.stdout.write(f"{_ANSI_GREEN}└─ SOMA Says        : {_ANSI_RESET}")
            _stream_write(
                ans or "(still learning to speak — use /teach <think> | <answer>)",
                char_delay=0.016,
                prefix_ansi=_ANSI_BOLD,
                suffix_ansi=f"{_ANSI_RESET}\n\n",
            )
        else:
            if stream_state["in_think"] or stream_state["in_ans"]:
                sys.stdout.write(f"{_ANSI_RESET}\n")
                sys.stdout.flush()
            if stream_state["ans_chars"] == 0:
                sys.stdout.write(f"{_ANSI_GREEN}└─ SOMA Says        : {_ANSI_RESET}")
                _stream_write(
                    ans or "(still learning to speak — use /teach <think> | <answer>)",
                    char_delay=0.016,
                    prefix_ansi=_ANSI_BOLD,
                    suffix_ansi=f"{_ANSI_RESET}\n",
                )
            avg_t = gen.get("avg_adaptive_temp")
            t_note = f" | Auto-Temp={avg_t:.2f}" if isinstance(avg_t, float) else ""
            b_gloss = str(gen.get("broca_translation") or "").strip()
            b_part = f"Broca Gloss: \"{b_gloss}\" | " if b_gloss else ""
            print(f"   {_ANSI_DIM}[{b_part}{stat_en}{t_note}]{_ANSI_RESET}\n")

        if self.current_image is None:
            # Pure-language intrinsic curiosity driven by model's own Shannon logit uncertainty (`avg_adaptive_temp`)!
            avg_t_cur = gen.get("avg_adaptive_temp")
            if isinstance(avg_t_cur, float):
                self.state.curiosity = round(min(1.0, max(0.1, 0.5 * self.state.curiosity + 0.5 * min(avg_t_cur * 1.6, 1.0))), 2)

        avg_t_mem = gen.get("avg_adaptive_temp")
        high_conf_turn = (not isinstance(avg_t_mem, float)) or (avg_t_mem <= 0.48)
        if ans and high_conf_turn:
            self.recent_turns.append((user_text[:60], ans[:80]))
            self.recent_turns = self.recent_turns[-2:]

        spoken_text = ans if ans else str(gen.get("broca_translation") or user_text[:20])
        if self.voice_enabled and spoken_text:
            pitch_shift = (self.state.curiosity - 0.5) * 0.20
            energy_scale = 0.65 + 0.35 * self.state.energy
            wav = self.organism.synthesize_own_voice(
                spoken_text,
                self.tokenizer,
                emotion_pitch_shift=pitch_shift,
                emotion_energy_scale=energy_scale,
                loops=self.loops,
            )
            wav_path = save_wav_16k(wav, self.voices_dir / f"turn_{self.state.interactions:04d}.wav")
            played = play_wav_file(wav_path)
            print(f"  [Self-Evolved Voice] Synthesized {wav_path.name} ({wav.numel()/16000:.2f}s) | played={'YES' if played else 'saved'}")

    def handle_command(self, line: str) -> bool:
        parts = line.strip().split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd in {"/quit", "/exit"}:
            self.save_state()
            print(f"  [SOMA] Saved mind state to {self.run_dir.resolve()}. Goodbye!")
            return False

        if cmd == "/help":
            self._print_banner()
            return True

        if cmd == "/lang":
            bus = self.organism.fsq_bus
            if hasattr(bus, "symbol_to_glyph_and_phonetic"):
                n_act = bus.num_active_symbols
                rads = getattr(bus, "active_radicals_list", None)
                if rads is not None:
                    ref_ema = float(getattr(bus, "ref_acc_ema", torch.tensor(0.0)).item())
                    ts_ema = float(getattr(bus, "top_sim_ema", torch.tensor(0.0)).item())
                    c_gen = int(getattr(bus, "cultural_generation", torch.tensor(0)).item())
                    l_stage = str(getattr(bus, "language_stage", "proto")).upper()
                    god_c = float(getattr(bus, "god_contact_level", torch.tensor(0.0)).item())
                    print(
                        f"\n  {_ANSI_MAGENTA}[SOMA v3.3.3 Bio-Linguistic Emergent Script — Stage={l_stage} (GOD={god_c:.2f}) | "
                        f"radicals={rads} -> {n_act:,}/{bus.vocab_size:,} glyphs]{_ANSI_RESET}"
                    )
                    print(
                        f"  {_ANSI_CYAN}  Lewis RefAcc={ref_ema*100:.1f}% | TopSim={ts_ema:+.3f} | CulturalGen=#{c_gen}{_ANSI_RESET}"
                    )
                    obs = getattr(bus, "_observed_glyph_counts", {})
                    top_items = obs.most_common(24) if obs else self.translator.symbol_counts.most_common(24)
                    if not top_items:
                        top_items = [(i * 32 * 32, 0) for i in range(min(rads[0], 8))]
                    for sid, cnt in top_items:
                        g, ph = bus.symbol_to_glyph_and_phonetic(sid)
                        gloss = self.translator.get_symbol_gloss(sid)
                        rt = bus.unpack_radicals(sid)
                        print(
                            f"    [{rt[0]:02d}.{rt[1]:02d}.{rt[2]:02d}.{rt[3]:02d}]  {_ANSI_MAGENTA}{g:<3}{_ANSI_RESET}  "
                            f"({ph:<6})  {_ANSI_CYAN}{gloss:<28}{_ANSI_RESET}  seen={cnt}x"
                        )
                else:
                    print(
                        f"\n  {_ANSI_MAGENTA}[SOMA Self-Drawn Emergent Alphabet — {n_act} active glyph(s)]{_ANSI_RESET}"
                    )
                if hasattr(bus, "export_alphabet_svg"):
                    svg_p = bus.export_alphabet_svg(self.run_dir / "emergent_alphabet.svg", translator=self.translator)
                    print(f"  [Rosetta SVG] Exported full calligraphic glyph chart -> {svg_p.resolve()}")
                print()
            else:
                print("  [Lang] Legacy fixed FSQ bus loaded.")
            return True

        if cmd == "/loops":
            if not arg:
                print(f"  [Loops] Current loops={self.loops} (max={self.organism.max_loops}). Usage: /loops 16")
                return True
            try:
                n = max(2, min(self.organism.max_loops, int(arg)))
                self.loops = n
                print(f"  [Loops] Set thinking loops={self.loops} (trained residual scale preserved!)")
            except ValueError:
                print("  Usage: /loops <int>, e.g. /loops 16 or /loops 50")
            return True

        if cmd == "/breadth":
            if not arg:
                print(f"  [EqR Breadth] Current eq_breadth={self.eq_breadth}. Usage: /breadth <1..8>")
                return True
            try:
                b_val = max(1, min(8, int(arg)))
                self.eq_breadth = b_val
                self.organism.set_eq_breadth(b_val)
                print(f"  [EqR Breadth] Set parallel stochastic attractors={b_val} (with NCA diversity pruning!)")
            except ValueError:
                print("  Usage: /breadth <int 1..8>, e.g. /breadth 4")
            return True

        if cmd == "/clear":
            self.recent_turns.clear()
            print("  [Memory] Cleared short-term multi-turn working memory.")
            return True

        if cmd == "/fast":
            if arg.lower() in {"off", "0", "false"}:
                self.organism.set_early_exit(0.0)
                print("  [Early-Exit] Disabled (always runs full loops).")
                return True
            try:
                tol = float(arg) if arg else 2.0
                self.organism.set_early_exit(tol)
                print(f"  [Early-Exit] Enabled! Cells auto-stop once dH < {tol:.2f} (3-5x faster on easy prompts!).")
            except ValueError:
                print("  Usage: /fast <tol|off>, e.g. /fast 2.0 or /fast off")
            return True

        if cmd == "/temp":
            if not arg:
                if self.temperature is None:
                    print("  [Sampling] Current mode=AUTO (self-regulated Entropy + Min-P). Usage: /temp auto | /temp 0.0")
                else:
                    print(f"  [Sampling] Current temperature={self.temperature:.2f}, top_p={self.top_p:.2f} (usage: /temp auto | /temp 0.0)")
                return True
            if arg.lower() in {"auto", "adaptive", "self"}:
                self.temperature = None
                print("  [Sampling] Switched to AUTO (self-regulated Confidence x Entropy + Min-P — 0 hardcoded temp!)")
                return True
            try:
                val = max(0.0, min(1.5, float(arg)))
                self.temperature = val
                mode_lbl = "greedy/deterministic" if val == 0.0 else "manual Top-p sampling"
                print(f"  [Sampling] Set temperature={self.temperature:.2f} ({mode_lbl})")
            except ValueError:
                print("  Usage: /temp <auto|float>, e.g. /temp auto or /temp 0.0")
            return True

        if cmd == "/status":
            stats = self.organism.parameter_breakdown()
            n_sp = len(getattr(self.organism, "spore_bank", []))
            lang_stage = getattr(self.organism.fsq_bus, "language_stage", "proto")
            god_lvl = float(getattr(self.organism.fsq_bus, "god_contact_level", torch.tensor(0.0)).item())
            print(
                f"\n  [Status] Cells={stats['num_cells']} | Plasmids={len(self.organism.plasmids)} | "
                f"Params={stats['organism_total']:,} (Engram RAM={stats['engram_ram']:,}) | "
                f"Spores={n_sp} | Hippocampus={len(self.hippocampus)} | ROM={len(self.rom_rag)}"
            )
            print(
                f"  [GOD & Lang] Stage={lang_stage.upper()} (god_contact={god_lvl:.2f}) | "
                f"Talk Focus={'Cell ' + str(self.forced_talk_cell) if self.forced_talk_cell is not None else 'Colony'} | "
                f"Deep Preplay={'ON' if self.deep_thinking else 'OFF'}"
            )
            print(f"  [Homeostasis] {self.state.feeling_label()} | Energy={self.state.energy:.2f} | Curiosity={self.state.curiosity:.2f} | Comfort={self.state.comfort:.2f}")
            print(f"  [Vision] {self.current_image_desc} | [Neural Voice] {'ON' if self.voice_enabled else 'OFF'}")
            for i, c in enumerate(self.organism.cells):
                dg = [round(float(v), 2) for v in getattr(c, "decay_gene", torch.zeros(1)).detach().cpu().tolist()]
                atp = float(getattr(c, "atp_energy", torch.tensor(1.0)).item())
                dna = getattr(c, "temperament_dna", None)
                arch = describe_temperament(dna)[1] if dna is not None else "balanced"
                act_frac = float((c.swiglu_plasticity_mask > 0.5).float().mean().item()) if hasattr(c, "swiglu_plasticity_mask") else 1.0
                print(
                    f"    Cell {i}: specialty={c.specialty:<16} loops={c.default_loops} "
                    f"ATP={atp:.2f} active={act_frac*100:.0f}% soul='{arch}' "
                    f"decay={dg} fitness={c.fitness_ema.item():.4f}"
                )
            if len(self.organism.plasmids) > 0:
                print(f"  [Epigenetic Mitochondrial Plasmids ({len(self.organism.plasmids)})]")
                for pm in self.organism.plasmids.metadata():
                    print(f"    Plasmid[{pm['source_specialty']:<16}] rank={pm['rank']} params={pm['params']:,}")
            tissue = getattr(self.organism, "nca_tissue", None)
            if tissue is not None:
                usages = tissue.cell_usage_ema.detach().cpu().tolist()
                atps = tissue.cell_atp.detach().cpu().tolist()
                print(
                    f"  [NCA Language Tissue ({tissue.num_tissue_cells}/{tissue.max_tissue_cells} cells | "
                    f"params={tissue.count_parameters():,} | fp_res_ema={float(tissue.last_residual_ema.item()):.4f})]"
                )
                for idx_t, sp_t in enumerate(tissue.cell_specialties):
                    u_t = usages[idx_t] if idx_t < len(usages) else 0.0
                    a_t = atps[idx_t] if idx_t < len(atps) else 1.0
                    t_map, t_arch, t_tm, t_ld = tissue.cell_cognitive_profile(idx_t)
                    dna_s = f"C={t_map['curiosity']:.2f}/E={t_map['empowerment']:.2f}/P={t_map['precision']:.2f}/S={t_map['skepticism']:.2f}"
                    print(
                        f"    TissueCell {idx_t}: specialty={sp_t:<18} alive={u_t*100:5.1f}% "
                        f"ATP={a_t:.2f} soul='{t_arch}' [{dna_s}] (temp_x={t_tm:.2f}, dLoop={t_ld:+d})"
                    )
            print()
            return True

        if cmd == "/talk":
            if not arg or arg.lower() in {"all", "colony", "reset", "none"}:
                self.forced_talk_cell = None
                print("  [GOD Talk] Switched back to full Colony / Tissue consensus (all cells collaborate).")
                return True
            try:
                cid = int(arg)
                tissue = getattr(self.organism, "nca_tissue", None)
                if tissue is not None:
                    if 0 <= cid < tissue.num_tissue_cells:
                        self.forced_talk_cell = cid
                        t_map, t_arch, t_tm, t_ld = tissue.cell_cognitive_profile(cid)
                        sp_t = tissue.cell_specialties[cid]
                        a_t = float(tissue.cell_atp[cid].item())
                        print(
                            f"  [GOD Talk] Direct link to TissueCell {cid} ({sp_t} | ATP={a_t:.2f} | soul='{t_arch}' | "
                            f"temp_x={t_tm:.2f}, dLoop={t_ld:+d}). Type '/talk all' to return to full tissue."
                        )
                    else:
                        print(f"  [GOD Talk] Invalid TissueCell id {cid} (available: 0..{tissue.num_tissue_cells - 1}).")
                elif 0 <= cid < self.organism.num_cells:
                    self.forced_talk_cell = cid
                    c = self.organism.cells[cid]
                    arch = describe_temperament(c.temperament_dna)[1] if hasattr(c, "temperament_dna") else "balanced"
                    print(
                        f"  [GOD Talk] Direct link to Cell {cid} ({c.specialty} | ATP={float(c.atp_energy.item()):.2f} | soul='{arch}'). "
                        f"Type '/talk all' to return to colony."
                    )
                else:
                    print(f"  [GOD Talk] Invalid cell id {cid} (available: 0..{self.organism.num_cells - 1}).")
            except ValueError:
                print("  Usage: /talk <cell_id|all>, e.g. '/talk 0' or '/talk all'")
            return True

        if cmd == "/deep":
            if arg.lower() in {"on", "1", "true"}:
                self.deep_thinking = True
                print("  [Deep Preplay] ON — 0-param Hippocampal Preplay (4 branches) + Thought Apoptosis + ACC Backtracking!")
            elif arg.lower() in {"off", "0", "false"}:
                self.deep_thinking = False
                print("  [Deep Preplay] OFF — standard single-pass cached thinking.")
            else:
                print(f"  [Deep Preplay] Current state: {'ON' if self.deep_thinking else 'OFF'} (use '/deep on' or '/deep off')")
            return True

        if cmd in {"/reward", "/penalize"}:
            sign = 1.0 if cmd == "/reward" else -1.0
            try:
                amt = abs(float(arg)) if arg else 0.25
            except ValueError:
                amt = 0.25
            active = list(self.last_gen.get("active_cells", [0])) if self.last_gen else [0]  # type: ignore[arg-type]
            tissue = getattr(self.organism, "nca_tissue", None)
            if tissue is not None:
                targets = [self.forced_talk_cell] if (self.forced_talk_cell is not None and 0 <= self.forced_talk_cell < tissue.num_tissue_cells) else [c for c in active if 0 <= c < tissue.num_tissue_cells]
                if not targets:
                    targets = [0]
                updated_t: List[float] = []
                with torch.no_grad():
                    for cid in targets:
                        floor = 0.50 if cid == 0 else 0.10
                        val = max(floor, min(2.50, float(tissue.cell_atp[cid].item()) + sign * amt))
                        tissue.cell_atp[cid] = val
                        updated_t.append(val)
                atp_str = ", ".join(f"TissueCell {k}: ATP={v:.2f}" for k, v in zip(targets, updated_t))
            else:
                updated = self.metabolism.apply_god_feedback(self.organism.cells, active, delta_atp=sign * amt)
                atp_str = ", ".join(f"Cell {k}: ATP={v:.2f}" for k, v in zip(active, updated))
            if sign > 0 and hasattr(self.organism.fsq_bus, "set_god_contact"):
                cur_g = float(self.organism.fsq_bus.god_contact_level.item())
                self.organism.fsq_bus.set_god_contact(min(1.0, cur_g + 0.05))
                self.state.comfort = round(min(1.0, self.state.comfort + 0.08), 2)
            else:
                self.state.comfort = round(max(0.1, self.state.comfort - 0.08), 2)
            print(
                f"  [GOD Selection] Applied {sign*amt:+.2f} ATP -> {atp_str} | "
                f"Language Stage={getattr(self.organism.fsq_bus, 'language_stage', 'proto').upper()}"
            )
            return True

        if cmd == "/read":
            if not arg:
                print("  Usage: /read /path/to/long_document.txt   (streams unbounded text via DeltaNet + Spores)")
                return True
            fpath = Path(arg).expanduser()
            if not fpath.exists() or not fpath.is_file():
                print(f"  [Stream] File not found: {fpath}")
                return True
            text = fpath.read_text(encoding="utf-8", errors="ignore")
            stats_s = self.organism.stream_infinite_text(
                text=text,
                tokenizer=self.tokenizer,
                window_bytes=min(self.organism.max_seq_len, 512),
                loops=self.loops,
                record_spores=True,
            )
            print(
                f"  [Stream] Absorbed '{fpath.name}' ({stats_s['total_bytes']:,} bytes across "
                f"{stats_s['windows']} DeltaNet window(s)) | budded={stats_s['spores_budded']} spore(s) | "
                f"total_spores={stats_s['total_spores']}"
            )
            return True

        if cmd == "/see":
            if not arg:
                print("  Usage: /see /path/to/image.png")
                return True
            t, msg = load_image_tensor(Path(arg).expanduser(), self.organism.image_size)
            if t is not None:
                self.current_image = t
                self.current_image_desc = msg
            print(f"  [Vision] {msg}")
            return True

        if cmd == "/screen":
            t, msg = capture_screen_tensor(self.organism.image_size)
            if t is not None:
                self.current_image = t
                self.current_image_desc = msg
            print(f"  [Vision] {msg}")
            return True

        if cmd == "/cam":
            t, msg = capture_webcam_tensor(self.organism.image_size)
            if t is not None:
                self.current_image = t
                self.current_image_desc = msg
            print(f"  [Vision] {msg}")
            return True

        if cmd == "/voice":
            if arg.lower() in {"on", "1", "true"}:
                self.voice_enabled = True
                wav = self.organism.synthesize_own_voice("hello", self.tokenizer, loops=self.loops)
                wav_path = save_wav_16k(wav, self.voices_dir / "voice_check.wav")
                played = play_wav_file(wav_path)
                print(f"  [Neural Voice] Self-Evolved Vocal Tract: ON (synthesized {wav_path.name}, played={'YES' if played else 'saved'})")
            elif arg.lower() in {"off", "0", "false"}:
                self.voice_enabled = False
                print("  [Neural Voice] Self-Evolved Vocal Tract: OFF")
            else:
                print(f"  [Neural Voice] Current state: {'ON' if self.voice_enabled else 'OFF'} (use '/voice on' or '/voice off')")
            return True

        if cmd == "/listen":
            if arg.lower() == "colony":
                if not self.last_gen:
                    print("  [Colony Listen] No turn yet — send a message first, then run '/listen colony'!")
                    return True
                stage = str(self.last_gen.get("language_stage") or getattr(self.organism.fsq_bus, "language_stage", "proto"))
                em_sc = str(self.last_gen.get("emergent_script") or "")
                liv = str(self.last_gen.get("living_utterance") or "")
                debate = list(self.last_gen.get("debate_transcript") or [])  # type: ignore[arg-type]
                active = list(self.last_gen.get("active_cells") or [0])  # type: ignore[arg-type]
                bus = self.organism.fsq_bus
                ref_ema = float(getattr(bus, "ref_acc_ema", torch.tensor(0.0)).item())
                ts_ema = float(getattr(bus, "top_sim_ema", torch.tensor(0.0)).item())
                c_gen = int(getattr(bus, "cultural_generation", torch.tensor(0)).item())
                print(
                    f"\n  {_ANSI_MAGENTA}[GOD Eavesdrop — Colony Debate | Stage: {stage.upper()} | "
                    f"RefAcc={ref_ema*100:.1f}% | TopSim={ts_ema:+.3f} | Gen=#{c_gen}]{_ANSI_RESET}"
                )
                print(f"    Emergent Script  : {em_sc}")
                print(f"    Living Utterance : \"{liv or '(warming up)'}\"")
                if debate:
                    for ln in debate:
                        print(f"    Debate           : {ln}")
                else:
                    print(f"    Debate           : (single-cell turn by Cell {active[0]})")
                tissue = getattr(self.organism, "nca_tissue", None)
                if tissue is not None:
                    spk_i = int(self.last_gen.get("speaker_cell_idx", 0))
                    rsp_i = int(self.last_gen.get("responder_cell_idx", 0))
                    shown_ids = [spk_i] + ([rsp_i] if rsp_i != spk_i else [])
                    for cid in shown_ids:
                        if 0 <= cid < tissue.num_tissue_cells:
                            _, arch, tm, ld = tissue.cell_cognitive_profile(cid)
                            role = "Speaker" if cid == spk_i else "Responder"
                            print(
                                f"    {role:<9} Cell {cid} : {tissue.cell_specialties[cid]} | "
                                f"ATP={float(tissue.cell_atp[cid].item()):.2f} | soul='{arch}' (temp_x={tm:.2f}, dLoop={ld:+d})"
                            )
                else:
                    for cid in active:
                        if 0 <= cid < self.organism.num_cells:
                            c = self.organism.cells[cid]
                            arch = describe_temperament(c.temperament_dna)[1] if hasattr(c, "temperament_dna") else "balanced"
                            print(f"    Speaker Cell {cid}   : {c.specialty} | ATP={float(c.atp_energy.item()):.2f} | soul='{arch}'")
                print()
                return True
            heard, msg = listen_microphone()
            print(f"  [Mic] {msg}")
            if heard:
                print(f"  You (spoken)> {heard}")
                self.handle_user_turn(heard)
            return True

        if cmd == "/teach":
            if not self.last_prompt or self.last_image is None:
                print("  Talk to SOMA first, then use '/teach <reasoning> | <answer>' to teach it!")
                return True
            if not arg:
                print("  Usage: /teach <thinking steps> | <expected answer>   (or simply: /teach <expected answer>)")
                return True
            if "|" in arg:
                think_str, ans_str = [x.strip() for x in arg.split("|", 1)]
            else:
                think_str, ans_str = f"learned from human: {arg[:32]}", arg.strip()

            loss = self._online_learn_episode(self.last_image, self.last_prompt, think_str, ans_str, steps=4)
            taught_fix = self._extract_neural_fix(think_str)
            if taught_fix:
                self.lexicon.observe_pair(self.last_user_text, taught_fix, reward=1.0)
                self.lexicon.save()
            jepa_vec = self.organism.encode_visual_latent(self.last_image)
            syms = self.last_gen.get("fsq_symbols") if self.last_gen else None
            src_c = int(self.last_gen["active_cells"][0]) if (self.last_gen and self.last_gen.get("active_cells")) else 0  # type: ignore[index]
            self.hippocampus.add_verified_thought(
                epoch="language",
                source_cell=src_c,
                prompt=self.last_prompt,
                thinking_trace=think_str,
                answer=ans_str,
                fsq_symbols=syms,  # type: ignore[arg-type]
                jepa_vec=jepa_vec,
                concept_tags=("language", "science_explanation"),
                image=self.last_image,
                next_image=self.last_image,
            )
            if syms:
                self.translator.observe(syms, "language", ("language", "science_explanation"), jepa_surprise=0.1)  # type: ignore[arg-type]
            self.state.comfort = round(min(1.0, self.state.comfort + 0.10), 2)
            print(
                f"  [Taught!] Adapted online (lm_loss={loss:.3f}) & stored in Shared Hippocampus "
                f"(total={len(self.hippocampus)} memories). Tip: run '/sleep' to consolidate."
            )
            return True

        if cmd == "/addfact":
            if not arg:
                print("  Usage: /addfact <verified truth statement>")
                return True
            key = arg.split()[0][:16]
            self.rom_rag.add_fact("user", key, arg, source="human_rom", persist=True)
            print(f"  [Mini-RAG ROM] Saved permanent truth fact (total={len(self.rom_rag)} facts in truth_rom.jsonl)")
            return True

        if cmd == "/surgery":
            dormant_before = measure_dormant_swiglu_ratio(self.organism)
            msg = apply_redo_neuron_surgery(self.organism, frac=0.12)
            self.save_state()
            print(f"  [Self-Surgery] Dormant SwiGLU ratio={dormant_before*100:.1f}% -> {msg} (saved).")
            return True

        if cmd == "/sleep":
            self._run_sleep_consolidation(replay_steps=6)
            return True

        print(f"  Unknown command '{cmd}'. Type /help for available commands.")
        return True

    def run_repl(self) -> None:
        self._print_banner()
        while True:
            try:
                raw = input("You> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                self.save_state()
                print(f"  [SOMA] Saved mind state to {self.run_dir.resolve()}. Goodbye!")
                break
            if not raw:
                continue
            if raw.startswith("/"):
                if not self.handle_command(raw):
                    break
            else:
                self.handle_user_turn(raw)
