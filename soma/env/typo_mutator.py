"""Curriculum Adversarial Typo Mutator for Evolutionary Self-Correction Training.

Applies realistic human typing perturbations to SFT prompts with adaptive difficulty (`intensity` in [0.0, 1.0])
driven by the organism's own cellular fitness — forcing Looped Transformer cells to evolve genuine internal
denoising and `<THINK>fix: ...` self-correction without any static external spellchecker!
"""

from __future__ import annotations

import random
from typing import Dict, List, Tuple


# Physical QWERTY keyboard neighbor map (simulates real adjacent-key slips)
_QWERTY_NEIGHBORS: Dict[str, str] = {
    "a": "qwsz", "b": "vghn", "c": "xdfv", "d": "serfcx", "e": "wsdr",
    "f": "drtgvc", "g": "ftyhbv", "h": "gyujnb", "i": "ujko", "j": "huikmn",
    "k": "jiolm", "l": "kop", "m": "njk", "n": "bhjm", "o": "iklp",
    "p": "ol", "q": "wa", "r": "edft", "s": "awedxz", "t": "rfgy",
    "u": "yhji", "v": "cfgb", "w": "qase", "x": "zsdc", "y": "tghu", "z": "asx",
}

# Realistic phonetic / non-native English spelling & casual shorthand patterns
_PHONETIC_MUTATIONS: Tuple[Tuple[str, str], ...] = (
    ("ph", "f"),
    ("th", "t"),
    ("ck", "k"),
    ("qu", "k"),
    ("tion", "shun"),
    ("ght", "t"),
    ("ea", "e"),
    ("ie", "ei"),
    ("ei", "ie"),
    ("oo", "u"),
    ("ch", "c"),
    ("y", "i"),
)

_CASUAL_SHORTHAND: Dict[str, str] = {
    "you": "u",
    "your": "ur",
    "are": "r",
    "please": "pls",
    "thanks": "thx",
    "about": "abt",
    "what": "wht",
    "because": "cuz",
    "people": "ppl",
    "before": "b4",
    "algorithm": "alogrithm",
    "pythagorean": "pytago",
    "photosynthesis": "fotosyn",
    "mitochondria": "mitocondria",
    "mathematics": "math",
    "information": "info",
    "temperature": "temp",
}


def mutate_word_typo(word: str, rng: random.Random) -> str:
    """Mutate a single alphabetic word with a realistic human typing/phonetic error."""
    if not word:
        return word
    trail = ""
    core = word
    while core and not core[-1].isalpha():
        trail = core[-1] + trail
        core = core[:-1]
    if len(core) < 2 or not core.isalpha():
        return word

    low = core.lower()
    # Short words: elongated letter (hi -> hiii) or casual shorthand (you -> u, are -> r)
    if len(core) <= 3:
        if low in _CASUAL_SHORTHAND and rng.random() < 0.7:
            return _CASUAL_SHORTHAND[low] + trail
        return core + core[-1] * rng.randint(1, 3) + trail

    # Shorthand / non-native truncation
    if low in _CASUAL_SHORTHAND and rng.random() < 0.45:
        return _CASUAL_SHORTHAND[low] + trail

    mode = rng.choices(
        ["swap", "drop", "qwerty", "double", "phonetic", "truncate"],
        weights=[0.26, 0.22, 0.18, 0.12, 0.14, 0.08],
        k=1,
    )[0]

    mut = core
    if mode == "swap":
        pos = rng.randint(1, len(core) - 2)
        mut = core[:pos] + core[pos + 1] + core[pos] + core[pos + 2 :]
    elif mode == "drop":
        pos = rng.randint(1, len(core) - 2)
        mut = core[:pos] + core[pos + 1 :]
    elif mode == "qwerty":
        pos = rng.randint(1, len(core) - 1)
        ch = core[pos].lower()
        neighbors = _QWERTY_NEIGHBORS.get(ch, "")
        if neighbors:
            rep = rng.choice(neighbors)
            mut = core[:pos] + (rep.upper() if core[pos].isupper() else rep) + core[pos + 1 :]
    elif mode == "double":
        pos = rng.randint(0, len(core) - 1)
        mut = core[:pos] + core[pos] + core[pos:]
    elif mode == "phonetic":
        applied = False
        for src, dst in _PHONETIC_MUTATIONS:
            if src in low:
                mut = low.replace(src, dst, 1)
                applied = True
                break
        if not applied:
            pos = rng.randint(1, len(core) - 2)
            mut = core[:pos] + core[pos + 1] + core[pos] + core[pos + 2 :]
    elif mode == "truncate" and len(core) >= 8:
        # Realistic prefix/phonetic truncation of long scientific words
        cut = rng.randint(5, len(core) - 2)
        mut = low[:cut]

    return mut + trail


def mutate_human_typos(
    text: str,
    rng: random.Random,
    prob: float = 0.35,
    intensity: float = 0.5,
) -> Tuple[str, bool]:
    """Perturb a user prompt with realistic curriculum-scaled typos.

    Args:
        text: Clean input prompt.
        rng: Random generator.
        prob: Probability of applying mutation at all.
        intensity: Curriculum difficulty in [0.0, 1.0] (scales number of errors per sentence & casing/punct drops).
    Returns:
        `(mutated_text, was_mutated)`
    """
    if not text or rng.random() > prob:
        return text, False

    words = text.split()
    if not words:
        return text, False

    eligible = [i for i, w in enumerate(words) if len(w.strip("?!.,")) >= 2 and w.strip("?!.,").isalpha()]
    if not eligible:
        return text, False

    max_errs = 1 if intensity < 0.35 else (2 if intensity < 0.70 else 3)
    n_mut = rng.randint(1, min(max_errs, len(eligible)))
    chosen = rng.sample(eligible, k=n_mut)

    mutated = list(words)
    for idx in chosen:
        mutated[idx] = mutate_word_typo(mutated[idx], rng)

    out = " ".join(mutated)
    # At higher curriculum intensity, also drop capitalization or trailing '?' like fast mobile typing
    if intensity >= 0.45 and rng.random() < 0.35:
        out = out.lower()
    if intensity >= 0.55 and out.endswith("?") and rng.random() < 0.30:
        out = out[:-1]

    return out, (out != text)
