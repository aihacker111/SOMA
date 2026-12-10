"""Hebbian Self-Evolving Lexicon (ZERO Hardcoded Dictionaries or Static Aliases!).

Starts completely empty (`{}`) at birth. As SOMA interacts with humans and runs neural `<THINK>fix: ...`
self-correction or receives `/teach` feedback, it organically strengthens observed `(raw_form -> clean_form)`
synapses via Hebbian reinforcement (`confidence_ema`) and prunes weak/false synapses during `/sleep` apoptosis.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple


_ALPHA_RE = re.compile(r"[a-zA-Z]+")


@dataclass
class LexiconSynapse:
    raw_token: str
    target_token: str
    confidence: float = 0.55
    hits: int = 1


class HebbianEvolvingLexicon:
    """Experience-driven, zero-hardcode word adaptation memory (0 neural params, persisted on disk)."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = path
        self.synapses: Dict[str, LexiconSynapse] = {}
        if path is not None and path.exists():
            self.load(path)

    def __len__(self) -> int:
        return len(self.synapses)

    def observe_pair(self, raw_text: str, clean_text: str, reward: float = 1.0) -> int:
        """Learn word-level adaptations directly from `(raw_user_input -> verified_clean_text)` pairs."""
        raw_words = [w.lower() for w in _ALPHA_RE.findall(raw_text)]
        clean_words = [w.lower() for w in _ALPHA_RE.findall(clean_text)]
        if not raw_words or len(raw_words) != len(clean_words):
            return 0

        updated = 0
        for rw, cw in zip(raw_words, clean_words):
            if rw == cw or len(rw) < 2 or len(cw) < 2:
                continue
            existing = self.synapses.get(rw)
            if existing is not None and existing.target_token == cw:
                existing.hits += 1
                existing.confidence = round(min(0.99, 0.75 * existing.confidence + 0.25 * reward), 4)
            elif existing is not None:
                # Competing target: decay old synapse; replace if old confidence falls low
                existing.confidence = round(existing.confidence * 0.7, 4)
                if existing.confidence < 0.35:
                    self.synapses[rw] = LexiconSynapse(raw_token=rw, target_token=cw, confidence=0.55, hits=1)
            else:
                self.synapses[rw] = LexiconSynapse(raw_token=rw, target_token=cw, confidence=round(0.45 + 0.20 * reward, 4), hits=1)
            updated += 1
        return updated

    def recall_hint(self, raw_text: str, min_confidence: float = 0.72, min_hits: int = 2) -> Tuple[str, List[str]]:
        """Recall strongly consolidated Hebbian mappings ONLY after repeated verified experience."""
        if not self.synapses:
            return raw_text, []
        applied: List[str] = []

        def _repl(match: re.Match[str]) -> str:
            tok = match.group(0)
            syn = self.synapses.get(tok.lower())
            if syn is not None and syn.confidence >= min_confidence and syn.hits >= min_hits:
                applied.append(f"{tok}->{syn.target_token}")
                return syn.target_token.capitalize() if tok[0].isupper() else syn.target_token
            return tok

        recalled = _ALPHA_RE.sub(_repl, raw_text)
        return recalled, applied

    def sleep_prune(self, decay: float = 0.96, min_confidence: float = 0.30) -> int:
        """Synaptic homeostasis during /sleep: gently decay unused mappings and prune weak noise."""
        to_remove: List[str] = []
        for k, syn in self.synapses.items():
            syn.confidence = round(syn.confidence * decay, 4)
            if syn.confidence < min_confidence:
                to_remove.append(k)
        for k in to_remove:
            del self.synapses[k]
        if self.path is not None:
            self.save(self.path)
        return len(to_remove)

    def save(self, path: Optional[Path] = None) -> None:
        target = path or self.path
        if target is None:
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {k: asdict(v) for k, v in self.synapses.items()}
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load(self, path: Path) -> None:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(raw, dict):
            return
        for k, v in raw.items():
            if isinstance(v, dict) and "target_token" in v:
                self.synapses[k] = LexiconSynapse(
                    raw_token=str(v.get("raw_token", k)),
                    target_token=str(v["target_token"]),
                    confidence=float(v.get("confidence", 0.55)),
                    hits=int(v.get("hits", 1)),
                )
