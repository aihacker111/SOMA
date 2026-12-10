"""Interactive Multimodal Terminal Mind for SOMA v0.7:
  - Language + Looped <THINK> Reasoning + Dual FSQ Translation (Statistical + Broca Neural)
  - 3-Tier Memory: CPU (Looped Cells) + RAM (Engram O(1)) + ROM (Mini-RAG BM25 + /addfact)
  - Real Vision (/see <img_path>, /screen, /cam)
  - 100% Self-Evolved Warm Neural Voice (/voice on|off -> 16kHz .wav, ZERO external TTS) + /listen Mic
  - Live Homeostasis / Intrinsic Feeling state (Curiosity, Comfort, Energy)
  - Online Teaching (/teach <think> | <ans>) + Sleep Consolidation (/sleep)
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from soma.core.device import RuntimeDevice, autocast_context
from soma.core.organism import EvoOrganism
from soma.core.surgeon import apply_redo_neuron_surgery, measure_dormant_swiglu_ratio
from soma.core.tokenizer import SymbolTokenizer
from soma.memory.evolving_lexicon import HebbianEvolvingLexicon
from soma.memory.hippocampus import SharedHippocampus
from soma.memory.mini_rag import MiniRAGTruthStore
from soma.memory.translator import CellularLanguageTranslator
from soma.modalities.io import (
    capture_screen_tensor,
    capture_webcam_tensor,
    default_text_vision_tensor,
    listen_microphone,
    load_image_tensor,
)
from soma.modalities.vocal_tract import play_wav_file, save_wav_16k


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

    def _cell_specialties(self) -> Dict[int, str]:
        return {i: c.specialty for i, c in enumerate(self.organism.cells)}

    def _print_banner(self) -> None:
        stats = self.organism.parameter_breakdown()
        print("\n=====================================================================")
        print("  SOMA Interactive Terminal Mind (Language | Vision | Voice)")
        print("=====================================================================")
        print(f"  Device      : {self.runtime.description}")
        print(f"  Brain       : {stats['num_cells']} cell(s) | {stats['organism_total']:,} params (Engram RAM={stats['engram_ram']:,}) | loops={self.loops}")
        print(f"  Memory      : Hippocampus={len(self.hippocampus)} | Mini-RAG ROM={len(self.rom_rag)} truth facts | Learned Lexicon={len(self.lexicon)} | Neural Voice={'ON' if self.voice_enabled else 'OFF'}")
        print(f"  Checkpoint  : {self.run_dir.resolve()}")
        print("---------------------------------------------------------------------")
        print("  Commands:")
        print("    <message>              Talk directly to SOMA")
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
        torch.save(
            {
                "config": {
                    "d_model": self.organism.d_model,
                    "n_heads": self.organism.n_heads,
                    "mlp_hidden": self.organism.mlp_hidden,
                    "n_blocks_per_cell": self.organism.n_blocks_per_cell,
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
                },
                "cell_metadata": [
                    {
                        "index": i,
                        "specialty": c.specialty,
                        "generation": c.generation,
                        "default_loops": c.default_loops,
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
        self.hippocampus.save(self.run_dir / "hippocampus_memories.json")
        self.rom_rag.save(self.run_dir / "truth_rom.jsonl")
        self.lexicon.save(self.run_dir / "learned_lexicon.json")
        self.translator.save(self.run_dir / "cellular_dictionary.json")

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

        mem_hint, mem_obj = self.hippocampus.retrieve_hint(
            cur_jepa,
            query_text=(None if self.current_image is not None else active_text),
            min_score=0.75,
        )
        mem_via_self_fix = False
        if not mem_hint and self.rag_enabled:
            rag_fact_text, _ = self.rom_rag.query(active_text)
            if rag_fact_text:
                mem_hint = f"ROM:{rag_fact_text}"
        full_prompt = f"<MEM>{mem_hint}</MEM>{prompt}" if mem_hint else prompt

        # Pass 1: Raw neural perception & self-denoising inside SOMA's Looped Cells
        gen = self.organism.generate_with_reasoning(
            image=img,
            prompt=full_prompt,
            tokenizer=self.tokenizer,
            loops=self.loops,
        )

        # Pass 2 (Neural Self-RAG): if SOMA's own brain emitted `<THINK>fix: <clean></THINK>`,
        # re-query Mini-RAG ROM using SOMA's OWN neural rewrite and reinforce Hebbian lexicon if grounded!
        neural_fix = self._extract_neural_fix(str(gen.get("thinking") or ""))
        if neural_fix and neural_fix.lower() != active_text.lower():
            if not mem_hint and self.rag_enabled:
                rag_fact_2, _ = self.rom_rag.query(neural_fix)
                if rag_fact_2:
                    mem_hint = f"ROM:{rag_fact_2}"
                    mem_via_self_fix = True
                    img_2 = self.current_image if self.current_image is not None else default_text_vision_tensor(neural_fix, self.organism.image_size)
                    prompt_2 = f"<MEM>{mem_hint}</MEM><LANG>{neural_fix[:120]}|"
                    gen = self.organism.generate_with_reasoning(
                        image=img_2,
                        prompt=prompt_2,
                        tokenizer=self.tokenizer,
                        loops=self.loops,
                    )
                    self.lexicon.observe_pair(user_text, neural_fix, reward=1.0)
                    self.lexicon.save()
            else:
                # Mild Hebbian trace when neural rewrite stayed consistent with existing memory
                self.lexicon.observe_pair(user_text, neural_fix, reward=0.65)

        with torch.no_grad():
            inp_1 = torch.tensor(
                [[tok for tok in self.tokenizer.encode(prompt, max_len=self.organism.max_seq_len, add_bos=True, add_eos=False) if tok != self.tokenizer.PAD_ID]],
                dtype=torch.long,
                device=self.runtime.device,
            )
            f_out = self.organism(img.unsqueeze(0).to(self.runtime.device), inp_1, loops=self.loops)
            self.last_jepa_pred = f_out.jepa_pred[0].detach().cpu()

        self.state.interactions += 1
        self.state.energy = round(max(0.05, self.state.energy - 0.03), 2)
        self.last_prompt = prompt
        self.last_user_text = user_text
        self.last_image = img
        self.last_gen = gen

        specs = self._cell_specialties()
        stat_en = self.translator.translate_message(gen["fsq_symbols"], gen["active_cells"], specs)  # type: ignore[arg-type]

        print(
            f"\n┌─ [SOMA | Feeling: {self.state.feeling_label()} | "
            f"Energy={self.state.energy:.2f}, Curiosity={self.state.curiosity:.2f}, Comfort={self.state.comfort:.2f}]"
        )
        print(f"│  Vision Input        : {self.current_image_desc}")
        if hebbian_hits:
            print(f"│  Hebbian Recall      : {', '.join(hebbian_hits)} (earned from experience)")
        if neural_fix and neural_fix.lower() != active_text.lower():
            print(f"│  Neural Self-Fix     : \"{active_text}\" -> \"{neural_fix}\" (by SOMA brain, 0 rules!)")
        if mem_hint:
            src_info = (
                f"from Cell {mem_obj.source_cell}"
                if mem_obj is not None
                else ("from Mini-RAG ROM via Neural Self-Fix" if mem_via_self_fix else "from Mini-RAG ROM")
            )
            print(f"│  Memory <MEM>        : '{mem_hint}' ({src_info})")
        traces = gen.get("loop_traces", {})
        for c_idx, steps in traces.items():  # type: ignore[union-attr]
            s_str = " -> ".join(f"L{s.loop_idx}(halt={s.halt_prob:.2f}, dH={s.state_delta:.2f})" for s in steps)
            print(f"│  Loop [Cell {c_idx}-{specs.get(c_idx, 'cell')}]: {s_str}")
        print(f"│  Cellular FSQ Signal : {gen.get('fsq_symbols')}")
        print(f"│  Statistical Decoder : {stat_en}")
        print(f"│  Broca Neural Trans. : \"{gen.get('broca_translation') or '(warming up)'}\"")
        print(f"│  <THINK>             : {gen.get('thinking') or '(warming up)'}")
        ans = str(gen.get("answer") or "").strip()
        print(f"└─ SOMA Says        : {ans or '(still learning to speak — use /teach <think> | <answer>)'}\n")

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

        if cmd == "/status":
            stats = self.organism.parameter_breakdown()
            print(f"\n  [Status] Cells={stats['num_cells']} | Params={stats['organism_total']:,} (Engram RAM={stats['engram_ram']:,}) | Hippocampus={len(self.hippocampus)} | ROM={len(self.rom_rag)}")
            print(f"  [Homeostasis] {self.state.feeling_label()} | Energy={self.state.energy:.2f} | Curiosity={self.state.curiosity:.2f} | Comfort={self.state.comfort:.2f}")
            print(f"  [Vision] {self.current_image_desc} | [Neural Voice] {'ON' if self.voice_enabled else 'OFF'}")
            for i, c in enumerate(self.organism.cells):
                print(f"    Cell {i}: specialty={c.specialty:<16} loops={c.default_loops} fitness={c.fitness_ema.item():.4f}")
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
