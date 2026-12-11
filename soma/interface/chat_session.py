"""Interactive Multimodal Terminal Mind for SOMA v0.7:
  - Language + Looped <THINK> Reasoning + Dual FSQ Translation (Statistical + Broca Neural)
  - 3-Tier Memory: CPU (Looped Cells) + RAM (Engram O(1)) + ROM (Mini-RAG BM25 + /addfact)
  - Real Vision (/see <img_path>, /screen, /cam)
  - 100% Self-Evolved Warm Neural Voice (/voice on|off -> 16kHz .wav, ZERO external TTS) + /listen Mic
  - Live Homeostasis / Intrinsic Feeling state (Curiosity, Comfort, Energy)
  - Online Teaching (/teach <think> | <ans>) + Sleep Consolidation (/sleep)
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
from soma.core.device import RuntimeDevice, autocast_context
from soma.core.organism import EvoOrganism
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
        self.current_image_desc: str = "none (using text-derived vision)"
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

    def _cell_specialties(self) -> Dict[int, str]:
        return {i: c.specialty for i, c in enumerate(self.organism.cells)}

    def _print_banner(self) -> None:
        stats = self.organism.parameter_breakdown()
        print("\n=====================================================================")
        print("  SOMA Interactive Terminal Mind (Language | Vision | Voice)")
        print("=====================================================================")
        print(f"  Device      : {self.runtime.description}")
        print(f"  Brain       : {stats['num_cells']} cell(s) | {stats['organism_total']:,} params (Engram RAM={stats['engram_ram']:,}) | loops={self.loops}")
        em_vocab = getattr(self.organism.fsq_bus, "num_active_symbols", self.organism.fsq_bus.vocab_size)
        n_spores = len(getattr(self.organism, "spore_bank", []))
        print(
            f"  Memory      : Spores={n_spores} | Hippocampus={len(self.hippocampus)} | Mini-RAG ROM={len(self.rom_rag)} facts | "
            f"Lexicon={len(self.lexicon)} | Emergent Script={em_vocab:,} glyphs"
        )
        samp_desc = (
            "AUTO (self-regulated Entropy + Min-P — adapts to brain confidence!)"
            if self.temperature is None
            else f"temp={self.temperature:.2f}, top_p={self.top_p:.2f} (manual)"
        )
        print(f"  Sampling    : {samp_desc} | Neural Voice={'ON' if self.voice_enabled else 'OFF'}")
        print(f"  Checkpoint  : {self.run_dir.resolve()}")
        print("---------------------------------------------------------------------")
        print("  Commands:")
        print("    <message>              Talk directly to SOMA (live thinking + streaming!)")
        print("    /lang                  Inspect SOMA's self-invented Emergent Alphabet & glyphs")
        print("    /loops <N>             Change thinking loops live (e.g. /loops 16 for 3x faster chat!)")
        print("    /fast <tol|off>        Toggle dynamic early-exit (e.g. /fast 2.0 auto-stops once converged)")
        print("    /temp <auto|0.0..1.2>  Set sampling mode ('auto'=self-regulated brain confidence, 0.0=greedy)")
        print("    /see <image_path>      Show an image (PNG/JPG) to Vision encoder")
        print("    /screen                Let SOMA look at your desktop screen")
        print("    /cam                   Capture 1 live frame from your webcam")
        print("    /voice on | off        Toggle self-evolved Neural Vocal Tract (.wav)")
        print("    /listen                Speak to SOMA via microphone (STT)")
        print("    /teach <think> | <ans> Teach correct reasoning & answer live!")
        print("    /addfact <truth fact>  Add a permanent truth fact to Mini-RAG ROM")
        print("    /surgery               Inspect dormant neurons & run Level-2 ReDo plasticity surgery")
        print("    /sleep                 Sleep Consolidation (STaR replay + save)")
        print("    /status                Inspect cells, feelings & memory")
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
                target_cell = s_i % self.organism.num_cells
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
        ckpt_path = self.run_dir / "organism.pt"
        tok_file = None
        if self.organism.vocab_size == BYTE_VOCAB_SIZE:
            tok_file = "byte_codec.json"
            if not (self.run_dir / tok_file).exists() and hasattr(self.tokenizer, "save"):
                self.tokenizer.save(self.run_dir / tok_file)
        elif (self.run_dir / "bpe_tokenizer.json").exists():
            tok_file = "bpe_tokenizer.json"

        torch.save(
            {
                "config": {
                    "version": "2.0",
                    "d_model": self.organism.d_model,
                    "n_heads": self.organism.n_heads,
                    "n_kv_heads": self.organism.n_kv_heads,
                    "mlp_hidden": self.organism.mlp_hidden,
                    "n_blocks_per_cell": self.organism.n_blocks_per_cell,
                    "prelude_layers": self.organism.prelude_layers,
                    "coda_layers": self.organism.coda_layers,
                    "engram_buckets": self.organism.engram_buckets,
                    "engram_dim": self.organism.engram_dim,
                    "jepa_hidden": self.organism.jepa_hidden,
                    "vocab_size": self.organism.vocab_size,
                    "max_seq_len": self.organism.max_seq_len,
                    "image_size": self.organism.image_size,
                    "image_channels": self.organism.image_channels,
                    "default_loops": self.organism.default_loops,
                    "max_loops": self.organism.max_loops,
                    "max_cells": self.organism.max_cells,
                    "top_k_cells": self.organism.top_k_cells,
                    "num_cells": self.organism.num_cells,
                    "use_hnet": self.organism.use_hnet,
                    "use_deltanet": self.organism.use_deltanet,
                    "tokenizer_file": tok_file,
                },
                "cell_metadata": [
                    {
                        "index": i,
                        "specialty": c.specialty,
                        "generation": c.generation,
                        "default_loops": c.default_loops,
                        "decay_gene": [round(float(v), 3) for v in c.decay_gene.detach().cpu().tolist()],
                        "fitness_ema": round(float(c.fitness_ema.item()), 4),
                        "usage_ema": round(float(c.usage_ema.item()), 4),
                    }
                    for i, c in enumerate(self.organism.cells)
                ],
                "parameter_breakdown": self.organism.parameter_breakdown(),
                "state_dict": {
                    k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): v
                    for k, v in self.organism.state_dict().items()
                },
            },
            ckpt_path,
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

    def handle_user_turn(self, user_text: str) -> None:
        # Pure evolutionary pipeline (ZERO static rule-based spellchecker!):
        # Only recall Hebbian synapses already earned through verified experience.
        active_text, hebbian_hits = self.lexicon.recall_hint(user_text)
        img = self.current_image if self.current_image is not None else default_text_vision_tensor(active_text, self.organism.image_size)
        prompt = f"<LANG>{active_text[:120]}|"

        cur_jepa = self.organism.encode_visual_latent(img).detach().cpu()
        if self.last_jepa_pred is not None:
            surprise = float(F.smooth_l1_loss(self.last_jepa_pred, cur_jepa).item())
            self.state.curiosity = round(min(1.0, max(0.1, 0.5 * self.state.curiosity + 0.5 * min(surprise * 4.0, 1.0))), 2)

        mem_hint = ""
        mem_obj = None
        mem_via_self_fix = False
        mem_source_label = ""

        # Stigmergic 0-Parameter External Organs (Priority: Sandbox <CALC> -> Mini-RAG ROM -> Visual/Content Hippocampus):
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
        spinner = _ThinkingSpinner(f"SOMA thinking ({self.loops} loops across {self.organism.num_cells} cell(s))...")
        spinner.start()

        stream_state = {"header_shown": False, "in_think": False, "in_ans": False, "think_chars": 0, "ans_chars": 0}
        use_live_stream = not (not mem_hint and self.rag_enabled)  # Wait for potential Pass-2 ROM fix only if no ROM yet

        def _print_header(meta_gen: Dict[str, object], cur_mem: str, via_fix: bool, n_fix: str) -> None:
            spinner.stop()
            print(
                f"\n{_ANSI_CYAN}┌─ [SOMA | Feeling: {self.state.feeling_label()} | "
                f"Energy={self.state.energy:.2f}, Curiosity={self.state.curiosity:.2f}, Comfort={self.state.comfort:.2f}]{_ANSI_RESET}"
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

        # Pass 1: Raw neural perception & self-denoising inside SOMA's Looped Cells
        gen = self.organism.generate_with_reasoning(
            image=img,
            prompt=full_prompt,
            tokenizer=self.tokenizer,
            loops=self.loops,
            temperature=self.temperature,
            top_p=self.top_p,
            stream_callback=_live_cb if use_live_stream else None,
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
                    img_2 = self.current_image if self.current_image is not None else default_text_vision_tensor(neural_fix, self.organism.image_size)
                    prompt_2 = f"<MEM>{mem_hint}</MEM><LANG>{neural_fix[:120]}|"
                    gen = self.organism.generate_with_reasoning(
                        image=img_2,
                        prompt=prompt_2,
                        tokenizer=self.tokenizer,
                        loops=self.loops,
                        temperature=self.temperature,
                        top_p=self.top_p,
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
            print(f"{_ANSI_CYAN}│{_ANSI_RESET}  Broca Neural Trans. : \"{_ANSI_DIM}{gen.get('broca_translation') or '(warming up)'}{_ANSI_RESET}\"")
            sys.stdout.write(f"{_ANSI_CYAN}│{_ANSI_RESET}  {_ANSI_DIM}{_ANSI_ITALIC}Thinking            : ")
            _stream_write(think_txt or "(warming up)", char_delay=0.010, suffix_ansi=f"{_ANSI_RESET}\n")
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
            print(f"   {_ANSI_DIM}[Broca Gloss: \"{gen.get('broca_translation') or '(warming up)'}\" | {stat_en}{t_note}]{_ANSI_RESET}\n")

        if ans:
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
                    print(
                        f"\n  {_ANSI_MAGENTA}[SOMA v2.0 Compositional Visual Emergent Script — "
                        f"radicals={rads} -> {n_act:,} active compositional glyphs / max {bus.vocab_size:,}]{_ANSI_RESET}"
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
            print(
                f"\n  [Status] Cells={stats['num_cells']} | Params={stats['organism_total']:,} (Engram RAM={stats['engram_ram']:,}) | "
                f"Spores={n_sp} | Hippocampus={len(self.hippocampus)} | ROM={len(self.rom_rag)}"
            )
            print(f"  [Homeostasis] {self.state.feeling_label()} | Energy={self.state.energy:.2f} | Curiosity={self.state.curiosity:.2f} | Comfort={self.state.comfort:.2f}")
            print(f"  [Vision] {self.current_image_desc} | [Neural Voice] {'ON' if self.voice_enabled else 'OFF'}")
            for i, c in enumerate(self.organism.cells):
                dg = [round(float(v), 2) for v in getattr(c, "decay_gene", torch.zeros(1)).detach().cpu().tolist()]
                print(
                    f"    Cell {i}: specialty={c.specialty:<16} loops={c.default_loops} "
                    f"decay_gene={dg} fitness={c.fitness_ema.item():.4f}"
                )
            print()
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
