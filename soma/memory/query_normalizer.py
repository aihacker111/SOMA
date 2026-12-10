"""Production-Style Query Normalizer, Spell/Phonetic Corrector & Synthetic Typo Augmenter.

Mirrors how modern LLM + RAG pipelines handle noisy human input with ZERO extra neural parameters:
  1. Deterministic cleanup (collapse elongated letters like 'hiii'/'heeeello', preserve math/code tokens)
  2. Cross-lingual & scientific phonetic canonicalization (e.g. 'pytago' -> 'pythagorean', 'alogrithm' -> 'algorithm')
  3. Fast Damerau-Levenshtein (handles swaps/insertions/deletions/substitutions) + Phonetic Skeleton fuzzy matching
     against an auto-expanding vocabulary (Core English + STEM + Mini-RAG ROM + BPE tokenizer vocab)
  4. Synthetic typo perturbation generator for SFT training augmentation (QWERTY swaps, drops, phonetic noise)
"""

from __future__ import annotations

import random
import re
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Set, Tuple


_WORD_SPLIT_RE = re.compile(r"([A-Za-z]+|[^A-Za-z]+)")
_REPEAT_CHAR_RE = re.compile(r"(.)\1{2,}")

# Common English + STEM high-frequency vocabulary so everyday words & science terms correct reliably
_CORE_VOCAB: Tuple[str, ...] = (
    # Everyday conversation & question words
    "about", "after", "again", "against", "agree", "almost", "alone", "already", "also", "always",
    "amazing", "and", "another", "answer", "anything", "apple", "are", "around", "ask", "awesome",
    "baby", "back", "bad", "basic", "beautiful", "because", "become", "before", "begin", "believe",
    "best", "better", "between", "big", "book", "both", "brain", "build", "but", "bye",
    "call", "calm", "can", "change", "chat", "check", "child", "class", "clear", "close",
    "code", "coding", "color", "come", "common", "compare", "complex", "computer", "concept", "cool",
    "correct", "could", "count", "create", "curious", "data", "day", "deep", "define", "describe",
    "detail", "develop", "different", "difficult", "discover", "discuss", "divide", "does", "dog", "doing",
    "done", "down", "earth", "easy", "eat", "education", "effect", "element", "else", "end",
    "energy", "english", "enough", "equal", "equation", "error", "evening", "every", "everything", "example",
    "excited", "exist", "explain", "fact", "fall", "family", "fast", "feel", "feeling", "few",
    "file", "find", "fine", "first", "fix", "flower", "follow", "food", "force", "form",
    "formula", "found", "free", "friend", "friendly", "from", "full", "fun", "function", "future",
    "game", "general", "give", "glad", "good", "goodbye", "great", "greeting", "group", "grow",
    "growth", "guide", "happy", "hard", "have", "head", "health", "hear", "heart", "heat",
    "hello", "help", "helpful", "here", "hey", "high", "history", "home", "hope", "house",
    "how", "human", "idea", "image", "important", "improve", "include", "information", "input", "inside",
    "instead", "intelligence", "interesting", "internet", "into", "introduce", "just", "keep", "kind", "know",
    "knowledge", "language", "large", "last", "late", "later", "law", "learn", "learning", "less",
    "let", "letter", "level", "life", "light", "like", "line", "list", "listen", "little",
    "live", "living", "logic", "logical", "long", "look", "loop", "love", "machine", "main",
    "make", "many", "matter", "may", "mean", "meaning", "measure", "meet", "memory", "message",
    "method", "might", "mind", "minute", "model", "modern", "moment", "money", "moon", "more",
    "morning", "most", "mother", "motion", "move", "much", "music", "must", "name", "natural",
    "nature", "near", "need", "network", "never", "new", "next", "nice", "night", "nothing",
    "now", "number", "object", "observe", "ocean", "often", "okay", "old", "once", "one",
    "only", "open", "operation", "order", "organism", "other", "our", "out", "output", "over",
    "own", "paper", "part", "pass", "past", "path", "pattern", "people", "perfect", "person",
    "picture", "place", "plan", "planet", "plant", "play", "please", "point", "possible", "power",
    "practice", "predict", "present", "pretty", "price", "print", "problem", "process", "program", "project",
    "proof", "prove", "provide", "public", "pull", "push", "put", "quality", "question", "quick",
    "quiet", "quite", "rain", "random", "rate", "read", "ready", "real", "really", "reason",
    "reasoning", "receive", "remember", "repeat", "reply", "research", "rest", "result", "return", "right",
    "river", "robot", "room", "root", "rule", "run", "sad", "safe", "same", "sample",
    "save", "say", "scale", "school", "science", "scientific", "screen", "search", "second", "see",
    "seem", "self", "send", "sense", "sentence", "sequence", "server", "service", "set", "several",
    "shape", "share", "she", "short", "should", "show", "side", "signal", "similar", "simple",
    "since", "sing", "single", "sister", "sit", "size", "sky", "sleep", "slow", "small",
    "smart", "smile", "snow", "social", "software", "solar", "solid", "solution", "solve", "soma",
    "some", "someone", "something", "sometimes", "song", "soon", "sorry", "sort", "sound", "source",
    "space", "speak", "special", "speed", "spell", "spend", "spring", "square", "star", "start",
    "state", "statement", "stay", "step", "still", "stop", "store", "story", "straight", "strong",
    "structure", "student", "study", "style", "subject", "success", "such", "suddenly", "sugar", "suggest",
    "sum", "summer", "sun", "sunlight", "support", "sure", "surface", "surprise", "sweet", "symbol",
    "symmetry", "system", "table", "take", "talk", "tall", "task", "taste", "teach", "teacher",
    "team", "technology", "tell", "temperature", "ten", "term", "test", "text", "than", "thank",
    "thanks", "that", "their", "them", "then", "theory", "there", "these", "they", "thing",
    "think", "thinking", "third", "this", "those", "though", "thought", "thousand", "three", "through",
    "time", "tiny", "tired", "today", "together", "token", "tomorrow", "too", "tool", "top",
    "topic", "total", "touch", "toward", "train", "training", "transform", "translate", "tree", "triangle",
    "true", "truth", "try", "turn", "two", "type", "under", "understand", "unit", "universe",
    "until", "use", "useful", "user", "usually", "value", "variable", "vector", "very", "video",
    "view", "vision", "visit", "voice", "wait", "walk", "want", "warm", "watch", "water",
    "wave", "way", "weak", "weather", "web", "week", "weight", "welcome", "well", "what",
    "when", "where", "whether", "which", "while", "white", "who", "whole", "why", "wide",
    "will", "wind", "window", "winter", "wish", "with", "without", "woman", "wonder", "wonderful",
    "word", "work", "world", "worry", "worth", "would", "write", "wrong", "year", "yellow",
    "yes", "yesterday", "yet", "you", "young", "your", "yourself", "zero",
    # Core STEM: Math, Physics, Biology, CS & Formal Proof
    "acceleration", "acid", "algebra", "algorithm", "amino", "angle", "animal", "area", "arithmetic", "array",
    "artificial", "atom", "atomic", "attention", "bacteria", "base", "binary", "biology", "blood", "boiling",
    "bond", "boolean", "calculus", "carbon", "catalyst", "cell", "cellular", "chemical", "chemistry", "chromosome",
    "circle", "circuit", "climate", "compiler", "complexity", "compound", "conduction", "conservation", "constant", "cosine",
    "coulomb", "covalent", "crystal", "current", "curve", "cycle", "cylinder", "database", "decimal", "density",
    "derivative", "diameter", "diffusion", "digestion", "dijkstra", "dimension", "distance", "distribution", "dna", "dynamic",
    "ecosystem", "electric", "electricity", "electron", "electrostatic", "engram", "entropy", "enzyme", "equilibrium", "euclid",
    "euclidean", "evolution", "exponent", "exponential", "factorial", "feynman", "fibonacci", "field", "fluid", "fossil",
    "fraction", "frequency", "friction", "fusion", "galaxy", "gas", "gene", "genetic", "genetics", "genome",
    "geometry", "glucose", "gradient", "graph", "gravitation", "gravity", "harmonic", "hash", "helium", "heredity",
    "hippocampus", "homeostasis", "hydrogen", "hypotenuse", "hypothesis", "immune", "induction", "inertia", "infinity", "integer",
    "integral", "ion", "ionic", "iron", "isotope", "iteration", "jepa", "joule", "kelvin", "kinetic",
    "laser", "lean", "length", "limit", "linear", "liquid", "logarithm", "logistic", "lorentz", "magnet",
    "magnetic", "magnetism", "mass", "math", "mathematics", "matrix", "mechanics", "meiosis", "membrane", "metabolism",
    "metal", "microbe", "mitochondria", "mitosis", "modulo", "molecule", "momentum", "mutation", "natural", "nervous",
    "neural", "neuron", "neutron", "newton", "nitrogen", "node", "nuclear", "nucleic", "nucleotide", "nucleus",
    "ohm", "optics", "orbit", "organ", "organic", "oscillation", "osmosis", "oxidation", "oxygen", "parabola",
    "parallel", "particle", "pendulum", "periodic", "photosynthesis", "physics", "pi", "plasma", "pointer", "polar",
    "polymer", "polynomial", "population", "potential", "prefix", "pressure", "prime", "probability", "promoter", "protein",
    "proton", "pythagoras", "pythagorean", "quadratic", "quantum", "quicksort", "radiation", "radioactive", "radius", "reaction",
    "recursion", "recursive", "reflection", "refraction", "relativity", "respiration", "ribosome", "ring", "rna", "salinity",
    "scalar", "selection", "sine", "slope", "sodium", "solar", "solid", "sorting", "species", "spectrum",
    "sphere", "stack", "statistics", "substraction", "subtraction", "superconductor", "synapse", "synthesis", "tactic", "tangent",
    "temperature", "tensor", "theorem", "thermal", "thermodynamics", "tissue", "transformer", "tree", "trigonometry", "turing",
    "vacuum", "velocity", "virus", "voltage", "volume", "wavelength", "work",
)

# High-value phonetic / cross-lingual / common scientific spelling aliases (handles e.g. Vietnamese-English 'pytago')
_PHONETIC_ALIASES: Dict[str, str] = {
    "pytago": "pythagorean",
    "pitago": "pythagorean",
    "pytagoras": "pythagoras",
    "pitagoras": "pythagoras",
    "pythagore": "pythagorean",
    "alogrithm": "algorithm",
    "algoritm": "algorithm",
    "algorythm": "algorithm",
    "algorithim": "algorithm",
    "algorithem": "algorithm",
    "algrithm": "algorithm",
    "fotosynthesis": "photosynthesis",
    "photosinthesis": "photosynthesis",
    "mitocondria": "mitochondria",
    "mitocondrion": "mitochondria",
    "fisics": "physics",
    "phisics": "physics",
    "phyics": "physics",
    "biologi": "biology",
    "biolgy": "biology",
    "chemestry": "chemistry",
    "kemistry": "chemistry",
    "mathematic": "mathematics",
    "mathmatics": "mathematics",
    "quantom": "quantum",
    "qantum": "quantum",
    "gravty": "gravity",
    "gravitiy": "gravity",
    "relativty": "relativity",
    "evolusion": "evolution",
    "evoluton": "evolution",
    "mitosys": "mitosis",
    "therem": "theorem",
    "theorm": "theorem",
    "eqaution": "equation",
    "equasion": "equation",
    "fomula": "formula",
    "formular": "formula",
    "triangel": "triangle",
    "hypotenus": "hypotenuse",
    "dijktra": "dijkstra",
    "fibonaci": "fibonacci",
    "newtons": "newton",
    "einstien": "einstein",
    "einsten": "einstein",
    "helo": "hello",
    "hllo": "hello",
    "helow": "hello",
    "wht": "what",
    "waht": "what",
    "hw": "how",
    "yu": "you",
    "u": "you",
    "ur": "your",
    "r": "are",
    "pls": "please",
    "plz": "please",
    "thx": "thanks",
    "thks": "thanks",
    "tnx": "thanks",
    "abt": "about",
    "abotu": "about",
    "bcoz": "because",
    "bcuz": "because",
    "explian": "explain",
    "explan": "explain",
    "undestand": "understand",
    "langauge": "language",
    "knwo": "know",
    "konw": "know",
    "scince": "science",
    "sceince": "science",
    "computr": "computer",
    "progrm": "program",
    "pyhton": "python",
    "pyton": "python",
}

_PROTECTED_SHORT = {"a", "i", "x", "y", "z", "t", "n", "k", "c", "g", "v", "m", "f", "e", "hi", "ok", "no", "go", "do", "is", "in", "on", "to", "of", "or", "by", "at", "as", "an", "be", "we", "me", "my", "he", "it", "so", "up", "us", "if", "pi", "ai", "cs", "ml", "qa"}


def _phonetic_skeleton(word: str) -> str:
    """Lightweight phonetic key mapping sound-alike spellings (e.g. ph->f, th->t, c/q->k, y->i)."""
    w = word.lower()
    w = w.replace("ph", "f").replace("th", "t").replace("ck", "k").replace("qu", "k").replace("tion", "sn")
    w = w.replace("c", "k").replace("q", "k").replace("z", "s").replace("y", "i").replace("w", "v")
    # Collapse consecutive identical letters
    out: List[str] = []
    for ch in w:
        if not out or out[-1] != ch:
            out.append(ch)
    if len(out) <= 2:
        return "".join(out)
    # Keep first char + strip inner vowels to catch vowel swaps/omissions
    first = out[0]
    consonants = [ch for ch in out[1:] if ch not in "aeiou"]
    return first + "".join(consonants)


def damerau_levenshtein(a: str, b: str, max_dist: int = 2) -> int:
    """Optimal String Alignment (Damerau-Levenshtein) with fast early exit when distance > max_dist."""
    la, lb = len(a), len(b)
    if abs(la - lb) > max_dist:
        return max_dist + 1
    if a == b:
        return 0

    prev2 = list(range(lb + 1))
    prev1 = list(range(lb + 1))
    curr = [0] * (lb + 1)

    for i in range(1, la + 1):
        curr[0] = i
        row_min = i
        ai = a[i - 1]
        for j in range(1, lb + 1):
            cost = 0 if ai == b[j - 1] else 1
            val = min(prev1[j] + 1, curr[j - 1] + 1, prev1[j - 1] + cost)
            if i > 1 and j > 1 and ai == b[j - 2] and a[i - 2] == b[j - 1]:
                val = min(val, prev2[j - 2] + 1)
            curr[j] = val
            if val < row_min:
                row_min = val
        if row_min > max_dist:
            return max_dist + 1
        prev2, prev1, curr = prev1, curr, prev2
    return prev1[lb]


class QueryNormalizer:
    """Zero-parameter production query normalizer combining aliases, phonetic skeletons & Damerau-Levenshtein."""

    def __init__(self, extra_vocab: Optional[Iterable[str]] = None) -> None:
        self.vocab: Set[str] = set(_CORE_VOCAB)
        self.aliases: Dict[str, str] = dict(_PHONETIC_ALIASES)
        self._by_len: Dict[int, List[str]] = defaultdict(list)
        self._by_phonetic: Dict[str, List[str]] = defaultdict(list)
        self._rebuild_indices()
        if extra_vocab:
            self.add_vocabulary(extra_vocab)

    def _rebuild_indices(self) -> None:
        self._by_len.clear()
        self._by_phonetic.clear()
        for w in sorted(self.vocab):
            self._by_len[len(w)].append(w)
            sk = _phonetic_skeleton(w)
            if len(sk) >= 2:
                self._by_phonetic[sk].append(w)

    def add_vocabulary(self, words: Iterable[str]) -> None:
        added = False
        for raw in words:
            w = raw.strip().lower()
            if len(w) >= 3 and w.isalpha() and w not in self.vocab:
                self.vocab.add(w)
                added = True
        if added:
            self._rebuild_indices()

    def _match_case(self, orig: str, repl: str) -> str:
        if orig.isupper() and len(orig) > 1:
            return repl.upper()
        if orig and orig[0].isupper():
            return repl.capitalize()
        return repl

    def correct_word(self, word: str) -> str:
        low = word.lower()
        if not low.isalpha():
            return word
        # 1. Collapse elongated letters first (e.g. "hiiii" -> "hi", "heeeello" -> "hello")
        collapsed = _REPEAT_CHAR_RE.sub(r"\1\1", low)
        collapsed_single = _REPEAT_CHAR_RE.sub(r"\1", low)
        if low in self.vocab or low in _PROTECTED_SHORT:
            return word
        if low in self.aliases:
            return self._match_case(word, self.aliases[low])
        if collapsed in self.vocab or collapsed in _PROTECTED_SHORT:
            return self._match_case(word, collapsed)
        if collapsed_single in self.vocab or collapsed_single in _PROTECTED_SHORT:
            return self._match_case(word, collapsed_single)
        if collapsed in self.aliases:
            return self._match_case(word, self.aliases[collapsed])
        if collapsed_single in self.aliases:
            return self._match_case(word, self.aliases[collapsed_single])

        # Skip very short unknown words (likely acronyms, variables, or names)
        if len(low) <= 3:
            return word

        # 2. Fast Damerau-Levenshtein candidate search (edit dist <= 1 for len 4-5, <= 2 for len >= 6)
        max_d = 1 if len(low) <= 5 else 2
        best_cand: Optional[str] = None
        best_score: Tuple[int, int, int] = (max_d + 1, 99, 99)

        cand_pool: Set[str] = set()
        for l_idx in range(max(3, len(low) - max_d), len(low) + max_d + 1):
            for w in self._by_len.get(l_idx, ()):
                # Fast first-letter or second-letter filter for speed
                if w[0] == low[0] or (len(w) > 1 and len(low) > 1 and (w[0] == low[1] or w[1] == low[0])):
                    cand_pool.add(w)

        sk = _phonetic_skeleton(low)
        for pw in self._by_phonetic.get(sk, ()):
            cand_pool.add(pw)

        for cand in cand_pool:
            d = damerau_levenshtein(low, cand, max_dist=max_d)
            if d <= max_d:
                phon_pen = 0 if _phonetic_skeleton(cand) == sk else 1
                first_pen = 0 if cand[0] == low[0] else 1
                rank = (d, phon_pen, first_pen)
                if rank < best_score:
                    best_score = rank
                    best_cand = cand

        if best_cand is not None:
            return self._match_case(word, best_cand)

        # 3. Phonetic fallback for sound-alike scientific words (e.g. 'fotosyntesis', 'pytagorean')
        phon_cands = self._by_phonetic.get(sk, ())
        if len(sk) >= 4 and phon_cands:
            best_p = min(phon_cands, key=lambda c: abs(len(c) - len(low)))
            if abs(len(best_p) - len(low)) <= 3:
                return self._match_case(word, best_p)

        # 4. Dynamic Phonetic-Prefix fallback for truncated/cross-lingual terms (e.g. 'fotosyn' -> 'photosynthesis')
        if len(low) >= 5 and len(sk) >= 3:
            prefix_hits: List[str] = []
            for v_sk, v_words in self._by_phonetic.items():
                if len(v_sk) > len(sk) and v_sk.startswith(sk):
                    for vw in v_words:
                        if vw[0] == low[0] or (low.startswith("f") and vw.startswith("ph")):
                            prefix_hits.append(vw)
            if 1 <= len(prefix_hits) <= 3:
                best_pref = min(prefix_hits, key=lambda c: len(c))
                if len(best_pref) - len(low) <= 7:
                    return self._match_case(word, best_pref)

        return word

    def normalize(self, text: str) -> Tuple[str, bool]:
        """Normalize user query, returning `(cleaned_text, was_modified)` without touching code/math operators."""
        stripped = " ".join(text.strip().split())
        if not stripped:
            return "", False

        # Preserve code/math expressions verbatim if they contain explicit assignment/function/math syntax
        if any(sym in stripped for sym in ("def ", "==", "**", "->", ":= ", "lambda ", "import ")):
            return stripped, False

        parts = _WORD_SPLIT_RE.findall(stripped)
        out_parts: List[str] = []
        changed = False
        for i, tok in enumerate(parts):
            # Do not touch words attached to digits/underscores (e.g. 'x2', 'v0', 'arc_agi')
            prev_ch = parts[i - 1][-1] if i > 0 and parts[i - 1] else ""
            next_ch = parts[i + 1][0] if i + 1 < len(parts) and parts[i + 1] else ""
            if tok.isalpha() and prev_ch not in ("_", "/", "\\") and not prev_ch.isdigit() and not next_ch.isdigit() and next_ch != "_":
                fixed = self.correct_word(tok)
                if fixed != tok:
                    changed = True
                out_parts.append(fixed)
            else:
                out_parts.append(tok)

        result = "".join(out_parts)
        return result, changed


# ---------------------------------------------------------------------------
# Layer 3: Synthetic Typo Augmentation for Robust SFT Training
# ---------------------------------------------------------------------------

_PHONETIC_NOISE_SWAPS: Tuple[Tuple[str, str], ...] = (
    ("ph", "f"),
    ("th", "t"),
    ("ck", "k"),
    ("qu", "k"),
    ("tion", "shun"),
    ("ea", "ee"),
    ("ie", "ei"),
    ("pythagorean", "pytago"),
    ("algorithm", "alogrithm"),
)


def inject_synthetic_typos(text: str, rng: random.Random, prob: float = 0.22) -> str:
    """Perturb ~22% of SFT user prompts with realistic typos (swaps, drops, doubles, phonetic slips)
    while targets remain 100% clean English — teaches the neural weights native typo robustness!
    """
    if not text or rng.random() > prob:
        return text

    words = text.split()
    if not words:
        return text

    # Pick 1-2 eligible alphabetic words (len >= 4) to perturb realistically
    eligible = [i for i, w in enumerate(words) if len(w) >= 4 and w.strip("?!.,").isalpha()]
    if not eligible:
        # Allow elongated greeting typo (e.g. 'hi' -> 'hiii')
        if len(words) == 1 and words[0].isalpha():
            w = words[0]
            return w + w[-1] * rng.randint(1, 2)
        return text

    n_mut = 1 if len(eligible) <= 3 else rng.choice([1, 2])
    chosen = rng.sample(eligible, k=min(n_mut, len(eligible)))

    for idx in chosen:
        raw = words[idx]
        trail = ""
        core = raw
        while core and not core[-1].isalpha():
            trail = core[-1] + trail
            core = core[:-1]
        if len(core) < 4:
            continue

        mode = rng.choice(["swap", "drop", "double", "phonetic", "lower"])
        low = core.lower()
        mut = core
        if mode == "swap":
            pos = rng.randint(1, len(core) - 2)
            mut = core[:pos] + core[pos + 1] + core[pos] + core[pos + 2 :]
        elif mode == "drop":
            pos = rng.randint(1, len(core) - 2)
            mut = core[:pos] + core[pos + 1 :]
        elif mode == "double":
            pos = rng.randint(1, len(core) - 1)
            mut = core[:pos] + core[pos] + core[pos:]
        elif mode == "phonetic":
            applied = False
            for src, dst in _PHONETIC_NOISE_SWAPS:
                if src in low:
                    mut = low.replace(src, dst, 1)
                    applied = True
                    break
            if not applied:
                pos = rng.randint(1, len(core) - 2)
                mut = core[:pos] + core[pos + 1] + core[pos] + core[pos + 2 :]
        else:
            mut = low

        words[idx] = mut + trail

    return " ".join(words)
