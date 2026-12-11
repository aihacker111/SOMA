"""Emergent-to-English Compiler v0.3: grounds discrete FSQ symbols & formats Reflection/Hippocampus traces."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from soma.core.cell import LoopStepTrace


_TRANS_STOPWORDS = frozenset({
    "the", "and", "for", "are", "but", "not", "you", "all", "can", "had", "her", "was", "one",
    "our", "out", "has", "his", "how", "its", "may", "new", "now", "old", "see", "two", "way",
    "who", "did", "get", "let", "put", "say", "she", "too", "use", "with", "that", "this", "from",
    "they", "have", "been", "were", "will", "what", "when", "where", "which", "while", "there",
    "their", "about", "would", "could", "should", "into", "more", "some", "them", "then", "than",
    "also", "just", "very", "your", "does", "each", "make", "like", "time", "only", "over", "such",
    "here", "give", "take", "well", "many", "most", "much", "need", "know", "want", "find", "show",
    "tell", "explain", "answer", "question", "please", "step", "clearly", "respond", "warmly",
    "verified", "truth", "fact", "read", "recall", "rom", "mem", "err", "think", "ans", "lang",
    "math", "code", "phys", "bio", "proof", "trans", "user", "soma", "compute", "solve", "write",
    "def", "return", "print", "true", "false", "none", "let", "given", "using", "based", "idea",
    "key", "simply", "sure", "okay", "great", "good", "help", "fix", "ask", "asks",
})


def _extract_content_keywords(text: str, max_words: int = 8) -> List[str]:
    """Extract clean, distinctive content words from prompt/thinking text for bilingual symbol grounding."""
    if not text:
        return []
    clean = re.sub(r"<[^>]+>", " ", text).lower()
    seen: List[str] = []
    seen_set = set()
    for tok in re.findall(r"[a-z]{3,16}", clean):
        if tok in _TRANS_STOPWORDS or tok in seen_set:
            continue
        seen_set.add(tok)
        seen.append(tok)
        if len(seen) >= max_words:
            break
    return seen


_CONCEPT_PHRASES: Dict[str, str] = {
    "math": "algebraic function structure",
    "linear": "linear relationship",
    "positive_slope": "steady positive slope",
    "steep_slope": "steep linear slope",
    "quadratic": "quadratic curvature",
    "parabola": "parabolic symmetry",
    "inverted_peak": "inverted parabolic peak",
    "periodic": "periodic repetition",
    "oscillation": "harmonic oscillation",
    "piecewise": "piecewise sharp corner",
    "symmetry": "mirror symmetry",
    "proof": "formal Lean 4 proof goal",
    "identity": "algebraic identity reduction",
    "base_rfl": "definitional reflexivity (rfl)",
    "induction_simp": "inductive/simplification reduction",
    "algebra_simp": "algebraic simplification",
    "commutativity": "commutative term symmetry",
    "associativity": "associative regrouping",
    "distributivity": "distributive expansion",
    "ring_tactic": "ring normal-form closure",
    "implication": "implication hypothesis introduction",
    "intro_exact": "direct hypothesis discharge",
    "conjunction": "conjunction split & swap",
    "physics": "dynamical physics trajectory",
    "uniform_velocity": "constant-velocity motion",
    "gravity": "gravitational acceleration",
    "parabolic_arc": "projectile parabolic arc",
    "harmonic": "harmonic oscillator dynamics",
    "wave": "traveling wave phase",
    "damped_wave": "exponentially damped oscillation",
    "acceleration": "constant acceleration",
    "biology": "biological population/field dynamics",
    "logistic_growth": "saturating logistic colony growth",
    "colony": "radial cellular colony expansion",
    "turing_pattern": "reaction-diffusion Turing stripes",
    "predator_prey": "coupled predator-prey cycle",
    "exponential_growth": "early exponential mitosis",
    "mitosis": "cellular proliferation phase",
    "cs": "discrete algorithmic pattern",
    "linear_scan": "linear-time progression",
    "doubling": "scaling rule",
    "offset": "constant offset shift",
    "prefix_sum": "triangular prefix-sum recurrence",
    "modular_cycle": "cyclic modular ring pattern",
    "nested_loop": "quadratic complexity growth",
    "dna_motif": "real genomic DNA promoter motif",
    "arc_grid": "ARC-AGI 2D grid transformation",
    "python_code": "MBPP executable Python synthesis",
    "language": "natural English science language",
    "science_explanation": "scientific English explanation",
    "conversation": "human conversation",
    "arithmetic": "step-by-step arithmetic",
    "reasoning": "multi-step logical reasoning",
    "code": "Python programming logic",
    "voice": "neural vocal prosody",
}


class CellularLanguageTranslator:
    """Compiles internal emergent discrete messages into human-readable bilingual Rosetta Stone explanations."""

    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = vocab_size
        self.total_observations = 0
        self.symbol_counts: Counter[int] = Counter()
        self.concept_counts: Counter[str] = Counter()
        self.symbol_concept_counts: Dict[int, Counter[str]] = defaultdict(Counter)
        self.symbol_epoch_counts: Dict[int, Counter[str]] = defaultdict(Counter)
        self.symbol_surprise_sum: Dict[int, float] = defaultdict(float)
        self.symbol_keywords: Dict[int, Counter[str]] = defaultdict(Counter)
        self.global_keywords: Counter[str] = Counter()

    def observe(
        self,
        fsq_symbols: Sequence[int],
        epoch: str,
        concept_tags: Sequence[str],
        jepa_surprise: float = 0.0,
        context_text: str = "",
    ) -> None:
        self.total_observations += 1
        for tag in concept_tags:
            self.concept_counts[tag] += 1
        kws = _extract_content_keywords(context_text)
        for kw in kws:
            self.global_keywords[kw] += 1
        for sym in fsq_symbols:
            s = int(sym)
            self.symbol_counts[s] += 1
            self.symbol_epoch_counts[s][epoch] += 1
            self.symbol_surprise_sum[s] += float(jepa_surprise)
            for tag in concept_tags:
                self.symbol_concept_counts[s][tag] += 1
            for kw in kws:
                self.symbol_keywords[s][kw] += 1

    def top_keywords_for_symbol(self, sym: int, k: int = 2) -> List[str]:
        """Return the top-k most distinctive English content keywords co-occurring with this symbol."""
        kw_counter = self.symbol_keywords.get(sym)
        if not kw_counter:
            return []
        sym_cnt = max(self.symbol_counts.get(sym, 1), 1)
        total_obs = max(self.total_observations, 1)
        scored: List[Tuple[float, str]] = []
        for kw, co in kw_counter.items():
            p_kw_given_sym = co / sym_cnt
            p_kw = max(self.global_keywords.get(kw, co) / total_obs, 1e-4)
            lift = min(p_kw_given_sym / p_kw, 4.0)
            scored.append((p_kw_given_sym * lift * (1.0 + 0.1 * min(co, 5)), kw))
        scored.sort(reverse=True)
        return [kw for _, kw in scored[:k]]

    def get_symbol_gloss(self, sym: int) -> str:
        """Compact bilingual Rosetta Stone meaning for a single emergent glyph (used in /lang & SVG)."""
        if self.symbol_counts.get(sym, 0) == 0:
            return "emerging concept"
        tag, _, _ = self.decode_symbol(sym)
        base = tag.replace("_", " ")
        kws = self.top_keywords_for_symbol(sym, k=2)
        if kws:
            return f"{base} ({', '.join(kws)})"
        return base

    def decode_symbol(self, sym: int) -> Tuple[str, float, str]:
        count = self.symbol_counts.get(sym, 0)
        if count == 0 or self.total_observations == 0:
            return ("ungrounded_signal", 0.0, "unknown")

        dom_epoch = self.symbol_epoch_counts[sym].most_common(1)[0][0]
        best_tag = dom_epoch
        best_score = -1.0
        for tag, co_count in self.symbol_concept_counts[sym].items():
            p_tag_given_sym = co_count / count
            p_tag = max(self.concept_counts[tag] / max(self.total_observations, 1), 1e-4)
            lift = p_tag_given_sym / p_tag
            specificity_bonus = 1.0 if tag not in {"math", "proof", "physics", "biology", "cs"} else 0.55
            score = p_tag_given_sym * min(lift, 5.0) * specificity_bonus
            if score > best_score:
                best_score = score
                best_tag = tag

        conf = min(0.99, self.symbol_concept_counts[sym][best_tag] / count)
        return (best_tag, round(conf, 2), dom_epoch)

    def translate_message(
        self,
        fsq_symbols: Optional[Sequence[int]],
        active_cells: Sequence[int],
        cell_specialties: Optional[Dict[int, str]] = None,
    ) -> str:
        if not fsq_symbols:
            return "Single-cell internal thought (no inter-cellular FSQ bus message yet)."

        cell_specialties = cell_specialties or {}
        sender = active_cells[0] if active_cells else 0
        sender_lbl = f"Cell {sender} ({cell_specialties.get(sender, 'cell')})"
        if len(active_cells) >= 2:
            receiver = active_cells[1]
            header = f"{sender_lbl} -> Cell {receiver} ({cell_specialties.get(receiver, 'cell')})"
        else:
            header = f"{sender_lbl} [self-broadcast]"

        decoded_phrases: List[str] = []
        seen_tags = set()
        avg_surprise_vals: List[float] = []

        for sym in fsq_symbols:
            s = int(sym)
            tag, conf, _ = self.decode_symbol(s)
            if self.symbol_counts.get(s, 0) > 0:
                avg_surprise_vals.append(self.symbol_surprise_sum[s] / self.symbol_counts[s])
            if tag not in seen_tags:
                seen_tags.add(tag)
                phrase = _CONCEPT_PHRASES.get(tag, tag.replace("_", " "))
                kws = self.top_keywords_for_symbol(s, k=2)
                kw_hint = f" [{', '.join(kws)}]" if kws else ""
                decoded_phrases.append(f"{phrase}{kw_hint} (sym#{s}, p={conf:.2f})")

        mean_surp = sum(avg_surprise_vals) / max(len(avg_surprise_vals), 1) if avg_surprise_vals else 0.0
        stance = "high-curiosity hypothesis search" if mean_surp > 0.15 else "confident pattern refinement"
        body = "; ".join(decoded_phrases[:3]) if decoded_phrases else "emerging proto-signal"
        return f"{header}: detected {body} -> {stance}."

    def export_dictionary(self) -> Dict[str, object]:
        entries = []
        for sym, cnt in self.symbol_counts.most_common():
            tag, conf, dom_epoch = self.decode_symbol(sym)
            top_kws = self.top_keywords_for_symbol(sym, k=4)
            entries.append(
                {
                    "symbol_id": sym,
                    "count": cnt,
                    "dominant_epoch": dom_epoch,
                    "grounded_concept": tag,
                    "english_gloss": _CONCEPT_PHRASES.get(tag, tag.replace("_", " ")),
                    "short_gloss": self.get_symbol_gloss(sym),
                    "top_keywords": top_kws,
                    "confidence": conf,
                    "avg_jepa_surprise": round(self.symbol_surprise_sum[sym] / cnt, 4),
                }
            )
        return {
            "vocab_size": self.vocab_size,
            "active_symbols": len(entries),
            "total_observations": self.total_observations,
            "entries": entries,
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.export_dictionary(), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "CellularLanguageTranslator":
        raw = json.loads(path.read_text(encoding="utf-8"))
        tr = cls(vocab_size=int(raw.get("vocab_size", 64)))
        tr.total_observations = int(raw.get("total_observations", 0))
        for ent in raw.get("entries", []):
            s = int(ent["symbol_id"])
            cnt = int(ent["count"])
            tag = str(ent["grounded_concept"])
            dom_epoch = str(ent["dominant_epoch"])
            tr.symbol_counts[s] = cnt
            tr.symbol_epoch_counts[s][dom_epoch] = cnt
            tr.symbol_concept_counts[s][tag] = max(1, int(round(cnt * float(ent["confidence"]))))
            tr.concept_counts[tag] += cnt
            tr.symbol_surprise_sum[s] = float(ent["avg_jepa_surprise"]) * cnt
            for idx_kw, kw in enumerate(ent.get("top_keywords", [])):
                w = max(1, 4 - idx_kw)
                tr.symbol_keywords[s][str(kw)] += w
                tr.global_keywords[str(kw)] += w
        return tr


def format_reasoning_report(
    epoch: str,
    prompt: str,
    target_expr: str,
    gen: Dict[str, object],
    translated_en: str,
    verification_passed: bool,
    verification_note: str,
    cell_specialties: Optional[Dict[int, str]] = None,
    memory_hint: str = "",
    reflected: bool = False,
) -> str:
    cell_specialties = cell_specialties or {}
    mode_tag = "2-PASS REFLECTED" if reflected else "1-PASS"
    lines = [
        f"┌─ [Reasoning Trace | Epoch={epoch.upper()} | {mode_tag}] prompt='{prompt}' (target='{target_expr}')",
    ]
    if memory_hint:
        lines.append(f"│  Hippocampus <MEM>   : '{memory_hint}'")
    traces: Dict[int, List[LoopStepTrace]] = gen.get("loop_traces", {})  # type: ignore[assignment]
    for c_idx, steps in traces.items():
        spec = cell_specialties.get(c_idx, "cell")
        step_str = " -> ".join(f"L{s.loop_idx}(halt={s.halt_prob:.2f}, dH={s.state_delta:.2f})" for s in steps)
        lines.append(f"│  Loop Trace [Cell {c_idx} - {spec}]: {step_str}")
    em_script = str(gen.get("emergent_script") or "")
    em_phon = str(gen.get("emergent_phonetic") or "")
    em_vocab = gen.get("emergent_vocab")
    if em_script:
        lines.append(f"│  Emergent Script     : {em_script}  [{em_phon}] (vocab={em_vocab} invented glyphs)")
    lines.append(f"│  Cellular FSQ Signal : {gen.get('fsq_symbols')}")
    lines.append(f"│  Statistical Decoder : {translated_en}")
    broca_tr = str(gen.get("broca_translation") or "").strip()
    lines.append(f"│  Broca Neural Trans. : \"{broca_tr or '(warming up)'}\"")
    lines.append(f"│  <THINK> Steps       : {gen.get('thinking') or '(none yet)'}")
    verdict = "PASS" if verification_passed else "FAIL"
    lines.append(f"└─ <ANS> Output        : '{gen.get('answer')}'  [{verdict} — {verification_note}]")
    return "\n".join(lines)
