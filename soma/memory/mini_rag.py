"""Mini-RAG Truth Store (ROM Tier — External Disk Knowledge Base with Hybrid Word + Char N-Gram BM25).

Stores verified ground-truth facts outside the neural weights (0 extra neural parameters!),
preventing the ultra-tiny 500K-5M brain from overflowing with static memorized facts.
Combines stopword-filtered Word BM25 + Character 3-Gram BM25 so misspelled/phonetic queries
still retrieve the right fact without false positives on common English stopwords.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple


_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_STOPWORDS = {
    "a", "about", "an", "and", "are", "as", "at", "be", "by", "can", "could",
    "day", "days", "did", "do", "does", "doing", "explain", "feel", "fine",
    "for", "from", "get", "give", "going", "good", "great", "had", "has",
    "have", "hello", "help", "hey", "hi", "how", "i", "if", "in", "into", "is",
    "it", "its", "just", "know", "like", "make", "me", "more", "much", "my",
    "need", "nice", "no", "not", "now", "of", "ok", "on", "or", "please",
    "really", "say", "show", "so", "some", "tell", "than", "thank", "thanks",
    "that", "the", "their", "them", "then", "there", "these", "they", "think",
    "this", "time", "to", "today", "tomorrow", "us", "very", "want", "was",
    "we", "well", "were", "what", "when", "where", "which", "who", "why",
    "will", "with", "would", "yes", "yesterday", "you", "your",
}


def _tokenize_query(text: str) -> List[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if len(t) >= 2 and t not in _STOPWORDS]


def _char_ngrams(tokens: List[str], n: int = 3) -> List[str]:
    """Generate boundary-aware character n-grams for typo-tolerant sparse retrieval (Elasticsearch/Vespa style)."""
    grams: List[str] = []
    for tok in tokens:
        if len(tok) < 4:
            continue
        padded = f"^{tok}$"
        for i in range(len(padded) - n + 1):
            grams.append(padded[i : i + n])
    return grams


@dataclass
class TruthFact:
    domain: str
    key: str
    fact: str
    source: str = "builtin"


class MiniRAGTruthStore:
    """
    Lightweight Hybrid BM25 (Word + Character 3-Gram) external ROM storing ground-truth scientific facts
    on disk (`truth_rom.jsonl`). Zero neural parameters, < 1ms lookup latency, typo-resilient.
    """

    def __init__(self, rom_path: Optional[Path] = None) -> None:
        self.rom_path = rom_path
        self.facts: List[TruthFact] = []
        self._doc_tokens: List[Counter[str]] = []
        self._doc_ngrams: List[Counter[str]] = []
        self._df: Counter[str] = Counter()
        self._df_ng: Counter[str] = Counter()
        self._avg_len: float = 1.0
        self._avg_len_ng: float = 1.0
        self._total_tok_len: int = 0
        self._total_ng_len: int = 0
        self._seen_keys: set[str] = set()

        self._seed_core_truths()
        if rom_path is not None and rom_path.exists():
            self.load_jsonl(rom_path)

    def __len__(self) -> int:
        return len(self.facts)

    def vocabulary(self) -> Set[str]:
        """Return all indexed domain content words (feeds QueryNormalizer automatically)."""
        return {w for w in self._df.keys() if w.isalpha() and len(w) >= 3}

    def _seed_core_truths(self) -> None:
        core = [
            TruthFact("physics", "gravity", "gravity accelerates mass downward: y = -0.5*g*t^2 + v0*t (g=9.8 m/s^2)", "physics_rom"),
            TruthFact("physics", "newton", "Newton's second law states force equals mass times acceleration: F = m*a", "physics_rom"),
            TruthFact("physics", "harmonic", "harmonic spring follows cosine oscillation: x = A*cos(w*t)", "physics_rom"),
            TruthFact("physics", "relativity", "Einstein relativity relates energy and mass via E = m*c^2 and Lorentz factor 1/sqrt(1-v^2/c^2)", "physics_rom"),
            TruthFact("physics", "coulomb", "electric force scales inversely with distance squared 1/r^2", "physics_rom"),
            TruthFact("physics", "thermodynamics", "entropy in an isolated system never decreases (second law of thermodynamics)", "physics_rom"),
            TruthFact("math", "pythagorean", "Pythagorean theorem: in a right triangle, a^2 + b^2 = c^2 where c is the hypotenuse", "math_rom"),
            TruthFact("math", "parabola", "quadratic parabola has form a*x^2 + b with symmetric u-shape", "math_rom"),
            TruthFact("math", "linear", "straight line has constant slope a and intercept b: a*x + b", "math_rom"),
            TruthFact("math", "fibonacci", "Fibonacci sequence defines each number as the sum of the two preceding ones: F(n)=F(n-1)+F(n-2)", "math_rom"),
            TruthFact("proof", "rfl", "definitional identities like a+0=a and a*0=0 close with rfl", "lean_rom"),
            TruthFact("proof", "ring", "polynomial commutativity/associativity/distributivity close with ring", "lean_rom"),
            TruthFact("proof", "omega", "linear integer/natural arithmetic goals close with omega", "lean_rom"),
            TruthFact("biology", "photosynthesis", "photosynthesis converts sunlight, water, and CO2 into glucose and oxygen inside plant chloroplasts", "bio_rom"),
            TruthFact("biology", "mitochondria", "mitochondria generate ATP chemical energy for the cell through cellular respiration", "bio_rom"),
            TruthFact("biology", "dna", "DNA is a double-helix molecule of A, T, C, G nucleotides storing genetic instructions", "bio_rom"),
            TruthFact("biology", "promoter", "E. coli promoters often contain TATA-like boxes upstream of genes to start transcription", "bio_rom"),
            TruthFact("biology", "mitosis", "mitosis divides a mother cell into two genetically identical daughter cells carrying DNA", "bio_rom"),
            TruthFact("biology", "logistic", "logistic growth saturates at carrying capacity: r*x*(1-x/K)", "bio_rom"),
            TruthFact("cs", "algorithm", "an algorithm is a finite step-by-step procedure for solving a computation problem", "cs_rom"),
            TruthFact("cs", "binary_search", "binary search finds a target in a sorted array in O(log n) time by halving the search interval", "cs_rom"),
            TruthFact("cs", "dijkstra", "Dijkstra's algorithm finds the shortest path from a source node in a graph with non-negative edge weights", "cs_rom"),
            TruthFact("cs", "prefix_sum", "sum of 1..n equals triangular formula 0.5*n*(n+1)", "cs_rom"),
            TruthFact("cs", "arc_grid", "ARC-AGI transforms 2D color grids via symmetry, crop, or color mapping rules", "cs_rom"),
        ]
        for item in core:
            self.add_fact(item.domain, item.key, item.fact, item.source, persist=False)

    def add_fact(self, domain: str, key: str, fact: str, source: str = "user", persist: bool = True) -> bool:
        dedup = f"{domain}:{key}:{fact[:40]}".lower()
        if dedup in self._seen_keys:
            return False
        self._seen_keys.add(dedup)
        entry = TruthFact(domain=domain, key=key, fact=fact.strip(), source=source)
        self.facts.append(entry)

        toks = _tokenize_query(f"{domain} {key} {fact}")
        counts = Counter(toks)
        self._doc_tokens.append(counts)
        for t in counts:
            self._df[t] += 1
        self._total_tok_len += sum(counts.values())
        self._avg_len = max(1.0, self._total_tok_len / len(self._doc_tokens))

        ngrams = _char_ngrams(toks, n=3)
        ng_counts = Counter(ngrams)
        self._doc_ngrams.append(ng_counts)
        for g in ng_counts:
            self._df_ng[g] += 1
        self._total_ng_len += sum(ng_counts.values())
        self._avg_len_ng = max(1.0, self._total_ng_len / len(self._doc_ngrams))

        if persist and self.rom_path is not None:
            self.rom_path.parent.mkdir(parents=True, exist_ok=True)
            with self.rom_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(asdict(entry), ensure_ascii=False) + "\n")
        return True

    def load_jsonl(self, path: Path) -> int:
        added = 0
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if self.add_fact(row.get("domain", "general"), row.get("key", ""), row["fact"], row.get("source", "rom"), persist=False):
                    added += 1
            except Exception:
                continue
        return added

    def index_from_real_hub(self, real_hub, max_per_dataset: int = 1500) -> int:
        """Populate external ROM truth table directly from downloaded real datasets."""
        if real_hub is None:
            return 0
        added = 0
        for rec in getattr(real_hub, "feynman", [])[:max_per_dataset]:
            if self.add_fact("physics", rec.eq_id, f"{rec.eq_id}: {rec.expr_1d} (var {rec.var_name})", "AI-Feynman", persist=False):
                added += 1
        for rec in getattr(real_hub, "sciq", [])[:max_per_dataset]:
            if self.add_fact("language", rec.answer, f"{rec.question} -> {rec.explanation} [{rec.answer}]", "SciQ", persist=False):
                added += 1
        for task in getattr(real_hub, "minif2f", [])[:max_per_dataset]:
            if self.add_fact("proof", task.name, f"{task.statement} closes via {task.reference_tactic}", "MiniF2F", persist=False):
                added += 1
        return added

    def query(self, query_text: str, domain_hint: Optional[str] = None, max_chars: int = 110) -> Tuple[str, Optional[TruthFact]]:
        """Hybrid Word BM25 + Character 3-Gram BM25 retrieval (typo-tolerant & stopword-safe)."""
        q_toks = _tokenize_query(query_text)
        if not q_toks or not self.facts:
            return "", None

        q_ngrams = _char_ngrams(q_toks, n=3)
        q_ng_set = set(q_ngrams)
        n_docs = len(self.facts)
        k1, b = 1.2, 0.75

        best_combined = 0.0
        best_word = 0.0
        best_overlap = 0.0
        best_exact_hits = 0
        best_idx = -1

        for idx, doc_counts in enumerate(self._doc_tokens):
            # 1. Exact content-word BM25
            doc_len = sum(doc_counts.values())
            w_score = 0.0
            exact_hits = 0
            for qt in q_toks:
                tf = doc_counts.get(qt, 0)
                if tf == 0:
                    continue
                exact_hits += 1
                df = self._df.get(qt, 1)
                idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
                denom = tf + k1 * (1.0 - b + b * (doc_len / self._avg_len))
                w_score += idf * (tf * (k1 + 1.0) / max(denom, 1e-6))

            # 2. Character 3-gram BM25 (catches misspellings like 'mitocondria', 'pytago', 'gravty')
            ng_score = 0.0
            ng_overlap = 0.0
            if q_ng_set:
                doc_ng = self._doc_ngrams[idx]
                doc_ng_len = sum(doc_ng.values())
                matched_ng = 0
                for g in q_ng_set:
                    tf_g = doc_ng.get(g, 0)
                    if tf_g == 0:
                        continue
                    matched_ng += 1
                    df_g = self._df_ng.get(g, 1)
                    idf_g = math.log((n_docs - df_g + 0.5) / (df_g + 0.5) + 1.0)
                    denom_g = tf_g + k1 * (1.0 - b + b * (doc_ng_len / self._avg_len_ng))
                    ng_score += idf_g * (tf_g * (k1 + 1.0) / max(denom_g, 1e-6))
                ng_overlap = matched_ng / max(len(q_ng_set), 1)
                # Normalize char n-gram BM25 by query length so long words don't inflate noisy hits
                ng_score = ng_score / max(math.sqrt(len(q_ng_set)), 1.0)

            fact_obj = self.facts[idx]
            is_bulk_quiz = (fact_obj.source == "SciQ") or ("?" in fact_obj.fact)
            # Bulk SciQ quiz rows must NOT fire on pure fuzzy prefix collisions (e.g. "weather" vs rock "weathering")
            if is_bulk_quiz and exact_hits == 0:
                continue

            combined = w_score + (0.45 * ng_score if ng_overlap >= 0.30 else 0.0)
            if domain_hint and fact_obj.domain == domain_hint:
                combined *= 1.15

            if combined > best_combined:
                best_combined = combined
                best_word = w_score
                best_overlap = ng_overlap
                best_exact_hits = exact_hits
                best_idx = idx

        # Strict acceptance gate: require strong exact word match OR high char-ngram overlap on curated core/user facts
        if best_idx < 0:
            return "", None
        chosen = self.facts[best_idx]
        is_bulk_quiz = (chosen.source == "SciQ") or ("?" in chosen.fact)
        if is_bulk_quiz:
            accepted = (best_word >= 2.6) and (best_exact_hits >= 1)
        else:
            accepted = (best_word >= 2.0) or (best_overlap >= 0.45 and best_combined >= 2.4)
        if not accepted:
            return "", None
        return chosen.fact[:max_chars], chosen

    def save(self, path: Optional[Path] = None) -> None:
        target = path or self.rom_path
        if target is None:
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as f:
            for item in self.facts:
                f.write(json.dumps(asdict(item), ensure_ascii=False) + "\n")
