"""Parametric 5-Epoch Scientific Universe (v0.3):
  - Procedurally randomized coefficients across thousands of distinct Math, Physics, Biology & CS tasks
    (prevents rote memorization and forces genuine visual-to-symbolic reasoning!)
  - Mini-Mathlib Lean 4 formal proof epoch with visual Goal-State AST graphs
  - Explicit <THINK>...</THINK><ANS>...</ANS> targets + fast pure-NumPy 32x32 RAM rendering
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

from .datasets import RealDatasetHub
from .prover import MINI_MATHLIB_THEOREMS, LeanTheoremTask, render_goal_graph_32
from soma.core.tokenizer import SymbolTokenizer


@dataclass
class ScientificSample:
    epoch: str
    prompt: str
    thinking_trace: str
    target_expr: str
    image: torch.Tensor
    next_image: torch.Tensor
    ood_x: List[float]
    ood_y: List[float]
    concept_tags: Tuple[str, ...] = field(default_factory=tuple)
    lean_task: Optional[LeanTheoremTask] = None
    exact_label_target: Optional[str] = None
    python_tests: List[str] = field(default_factory=list)
    target_wav: Optional[torch.Tensor] = None
    source_dataset: str = "Procedural"

    @property
    def full_target(self) -> str:
        if not (self.thinking_trace or "").strip():
            return f"<ANS>{self.target_expr}</ANS>"
        return f"<THINK>{self.thinking_trace}</THINK><ANS>{self.target_expr}</ANS>"


def _fmt_signed(val: float) -> str:
    if val == 0:
        return ""
    s = f"{abs(val):g}"
    return f"+{s}" if val > 0 else f"-{s}"


def _render_curve_32(xs: np.ndarray, ys: np.ndarray, size: int = 32, color_mode: int = 0) -> np.ndarray:
    img = np.zeros((3, size, size), dtype=np.float32)
    mid = size // 2
    img[2, mid, :] = 0.15
    img[2, :, mid] = 0.15

    y_clip = np.clip(ys, -4.0, 4.0)
    y_norm = (y_clip + 4.0) / 8.0
    x_norm = (xs - xs[0]) / max(float(xs[-1] - xs[0]), 1e-6)

    px = np.clip((x_norm * (size - 1)).astype(np.int32), 0, size - 1)
    py = np.clip(((1.0 - y_norm) * (size - 1)).astype(np.int32), 0, size - 1)

    ch = color_mode % 3
    ch_alt = (color_mode + 1) % 3
    for i in range(len(px)):
        r, c = py[i], px[i]
        img[ch, r, c] = 1.0
        if r > 0:
            img[ch_alt, r - 1, c] = max(img[ch_alt, r - 1, c], 0.4)
        if r + 1 < size:
            img[ch_alt, r + 1, c] = max(img[ch_alt, r + 1, c], 0.4)
    return img


def _render_physics_3frame(fn: Callable[[np.ndarray], np.ndarray], t_offset: float, size: int = 32) -> np.ndarray:
    img = np.zeros((3, size, size), dtype=np.float32)
    t_base = np.linspace(0.0, 2.0, size) + t_offset
    for ch, shift in enumerate((0.0, 0.4, 0.8)):
        ts = t_base + shift
        ys = np.clip(fn(ts), -4.0, 4.0)
        py = np.clip(((1.0 - (ys + 4.0) / 8.0) * (size - 1)).astype(np.int32), 0, size - 1)
        for c in range(size):
            r = py[c]
            img[ch, r, c] = 1.0
            if r > 0:
                img[ch, r - 1, c] = max(img[ch, r - 1, c], 0.35)
    return img


def _render_bio_grid(rule_type: int, phase: float, rate: float, size: int = 32) -> np.ndarray:
    grid = np.linspace(0.0, 1.0, size, dtype=np.float32)
    xx, yy = np.meshgrid(grid, grid)
    img = np.zeros((3, size, size), dtype=np.float32)

    if rule_type == 0:
        r = np.sqrt((xx - 0.5) ** 2 + (yy - 0.5) ** 2)
        colony = 1.0 / (1.0 + np.exp(10.0 * (r - (0.14 + 0.10 * rate * phase))))
        img[1] = colony
        img[0] = colony * (1.0 - colony) * 3.0
    elif rule_type == 1:
        freq = 6.0 + 3.0 * rate
        u = 0.5 + 0.5 * np.sin(freq * xx + 2.0 * phase) * np.cos(freq * yy)
        v = 0.5 + 0.5 * np.cos(freq * xx - 2.0 * phase)
        img[1] = u
        img[2] = v
    else:
        freq = 4.0 + 2.0 * rate
        prey = 0.5 + 0.5 * np.sin(freq * (xx + yy) + 1.5 * phase)
        pred = 0.5 + 0.5 * np.cos(freq * (xx + yy) + 1.5 * phase)
        img[1] = prey
        img[0] = pred
    return np.clip(img, 0.0, 1.0)


def _render_cs_bars(fn: Callable[[float], float], shift: int, size: int = 32) -> np.ndarray:
    img = np.zeros((3, size, size), dtype=np.float32)
    n_bars = 8
    bar_w = size // n_bars
    for i in range(n_bars):
        val = float(fn(i + 1 + shift))
        h = int(np.clip(val / 20.0, 0.0, 1.0) * (size - 2)) + 1
        c0 = i * bar_w
        c1 = min(size, c0 + bar_w - 1)
        img[2, size - h :, c0:c1] = 0.9
        img[0, size - h, c0:c1] = 1.0
    return img


class ScientificUniverse:
    """Unified Universe serving Real Open Datasets (AI Feynman, MiniF2F, ARC-AGI, MBPP, E. coli DNA)
    and/or Parametric Procedural Generators across 5 scientific epochs.
    """

    def __init__(
        self,
        image_size: int = 32,
        data_mode: str = "hybrid",
        data_dir: Optional[Path] = None,
    ) -> None:
        self.image_size = image_size
        self.data_mode = data_mode.strip().lower()
        if self.data_mode not in {"real", "hybrid", "synthetic"}:
            raise ValueError("data_mode must be one of: real, hybrid, synthetic")
        self.data_dir = data_dir if data_dir is not None else Path("data")
        self.real_hub: Optional[RealDatasetHub] = None
        if self.data_mode in {"real", "hybrid"}:
            self.real_hub = RealDatasetHub(self.data_dir, image_size=image_size)
            if self.data_mode == "real" and not self.real_hub.has_any():
                raise RuntimeError(
                    f"Requested '--data-mode real', but no downloaded datasets found in '{self.data_dir}'. "
                    "Run 'python main.py download-data' first!"
                )

    def _sample_math(self, rng: random.Random) -> ScientificSample:
        family = rng.choice(["linear", "quadratic", "sine", "cosine", "abs"])
        xs_now = np.linspace(-2.0, 2.0, self.image_size * 2)
        xs_next = np.linspace(-1.0, 3.0, self.image_size * 2)

        if family == "linear":
            a = rng.choice([-2, -1, -0.5, 0.5, 1, 2])
            b = rng.choice([-2, -1, 0, 1, 2])
            expr = f"{a:g}*x{_fmt_signed(b)}"
            think = f"linear slope={a:g} y0={b:g}"
            tags = ("math", "linear", "positive_slope" if a > 0 else "steep_slope")
            fn = lambda x, a=a, b=b: a * x + b
        elif family == "quadratic":
            a = rng.choice([-1, -0.5, 0.5, 1])
            b = rng.choice([-2, -1, 0, 1, 2])
            expr = f"{a:g}*x**2{_fmt_signed(b)}"
            think = f"parabola a={a:g} vertex={b:g}"
            tags = ("math", "quadratic", "parabola" if a > 0 else "inverted_peak")
            fn = lambda x, a=a, b=b: a * (x**2) + b
        elif family == "sine":
            a = rng.choice([1, 2, 3])
            w = rng.choice([1, 2, 3])
            expr = f"{a}*sin({w}*x)"
            think = f"odd wave amp={a} freq={w}"
            tags = ("math", "periodic", "oscillation")
            fn = lambda x, a=a, w=w: a * np.sin(w * x)
        elif family == "cosine":
            a = rng.choice([1, 2, 3])
            w = rng.choice([1, 2])
            expr = f"{a}*cos({w}*x)"
            think = f"even wave peak={a} w={w}"
            tags = ("math", "periodic", "oscillation")
            fn = lambda x, a=a, w=w: a * np.cos(w * x)
        else:
            a = rng.choice([0.5, 1, 2])
            b = rng.choice([-2, -1, 0, 1])
            expr = f"{a:g}*abs(x){_fmt_signed(b)}"
            think = f"v-shape slope={a:g} y0={b:g}"
            tags = ("math", "piecewise", "symmetry")
            fn = lambda x, a=a, b=b: a * np.abs(x) + b

        img = _render_curve_32(xs_now, fn(xs_now), self.image_size, color_mode=0)
        nxt = _render_curve_32(xs_next, fn(xs_next), self.image_size, color_mode=0)
        ood_x = [2.2, 2.6, 3.0, 3.4]
        ood_y = [float(fn(np.array([v]))[0]) for v in ood_x]
        return ScientificSample(
            epoch="math",
            prompt="<MATH><EQ>",
            thinking_trace=think,
            target_expr=expr,
            image=torch.from_numpy(img),
            next_image=torch.from_numpy(nxt),
            ood_x=ood_x,
            ood_y=ood_y,
            concept_tags=tags,
        )

    def _sample_physics(self, rng: random.Random) -> ScientificSample:
        family = rng.choice(["velocity", "gravity", "harmonic", "damped", "accel"])
        if family == "velocity":
            v = rng.choice([-2, -1, 1, 2])
            x0 = rng.choice([-1, 0, 1])
            expr = f"{v}*t{_fmt_signed(x0)}"
            think = f"const vel={v} x0={x0}"
            tags = ("physics", "uniform_velocity", "linear")
            fn = lambda t, v=v, x0=x0: v * t + x0
        elif family == "gravity":
            g = rng.choice([0.5, 1.0, 1.5])
            v0 = rng.choice([1, 2, 3])
            expr = f"-{g:g}*t**2+{v0}*t"
            think = f"gravity g={2*g:g} v0={v0}"
            tags = ("physics", "gravity", "parabolic_arc")
            fn = lambda t, g=g, v0=v0: -g * (t**2) + v0 * t
        elif family == "harmonic":
            a = rng.choice([1, 2, 3])
            w = rng.choice([1, 2, 3])
            expr = f"{a}*cos({w}*t)"
            think = f"spring amp={a} w={w}"
            tags = ("physics", "oscillation", "harmonic")
            fn = lambda t, a=a, w=w: a * np.cos(w * t)
        elif family == "damped":
            d = rng.choice([0.3, 0.5, 0.8])
            w = rng.choice([2, 3])
            expr = f"exp(-{d:g}*t)*cos({w}*t)"
            think = f"damped wave d={d:g} w={w}"
            tags = ("physics", "damped_wave", "oscillation")
            fn = lambda t, d=d, w=w: np.exp(-d * t) * np.cos(w * t)
        else:
            a = rng.choice([0.25, 0.5, 1.0])
            expr = f"{a:g}*t**2"
            think = f"const accel a={2*a:g}"
            tags = ("physics", "acceleration", "quadratic")
            fn = lambda t, a=a: a * (t**2)

        img = _render_physics_3frame(fn, t_offset=0.0, size=self.image_size)
        nxt = _render_physics_3frame(fn, t_offset=0.5, size=self.image_size)
        ood_x = [2.2, 2.5, 2.8, 3.1]
        ood_y = [float(fn(np.array([v]))[0]) for v in ood_x]
        return ScientificSample(
            epoch="physics",
            prompt="<PHYS><EQ>",
            thinking_trace=think,
            target_expr=expr,
            image=torch.from_numpy(img),
            next_image=torch.from_numpy(nxt),
            ood_x=ood_x,
            ood_y=ood_y,
            concept_tags=tags,
        )

    def _sample_biology(self, rng: random.Random) -> ScientificSample:
        family = rng.choice(["logistic", "turing", "predator_prey", "mitosis"])
        phase = rng.uniform(0.0, 1.0)
        if family == "logistic":
            r = rng.choice([1, 2, 3])
            expr = f"{r}*x*(1-0.25*x)"
            think = f"logistic colony rate={r}"
            tags = ("biology", "logistic_growth", "colony")
            rule_type, rate = 0, float(r) * 0.5
            fn = lambda x, r=r: r * x * (1.0 - 0.25 * x)
        elif family == "turing":
            k = rng.choice([1, 2, 3])
            expr = f"sin({k}*x)+1"
            think = f"turing stripes freq={k}"
            tags = ("biology", "turing_pattern", "periodic")
            rule_type, rate = 1, float(k)
            fn = lambda x, k=k: math.sin(k * x) + 1.0
        elif family == "predator_prey":
            k = rng.choice([1, 2])
            b = rng.choice([1, 2])
            expr = f"cos({k}*x)+{b}"
            think = f"predator-prey cycle k={k}"
            tags = ("biology", "predator_prey", "oscillation")
            rule_type, rate = 2, float(k)
            fn = lambda x, k=k, b=b: math.cos(k * x) + b
        else:
            r = rng.choice([0.2, 0.3, 0.5])
            expr = f"exp({r:g}*x)"
            think = f"exponential mitosis r={r:g}"
            tags = ("biology", "exponential_growth", "mitosis")
            rule_type, rate = 0, r * 3.0
            fn = lambda x, r=r: math.exp(r * x)

        img = _render_bio_grid(rule_type, phase=phase, rate=rate, size=self.image_size)
        nxt = _render_bio_grid(rule_type, phase=phase + 0.35, rate=rate, size=self.image_size)
        ood_x = [0.5, 1.0, 1.5, 2.0]
        ood_y = [float(fn(v)) for v in ood_x]
        return ScientificSample(
            epoch="biology",
            prompt="<BIO><EQ>",
            thinking_trace=think,
            target_expr=expr,
            image=torch.from_numpy(img),
            next_image=torch.from_numpy(nxt),
            ood_x=ood_x,
            ood_y=ood_y,
            concept_tags=tags,
        )

    def _sample_cs(self, rng: random.Random) -> ScientificSample:
        family = rng.choice(["scale", "offset", "prefix", "modulo", "quadratic"])
        if family == "scale":
            k = rng.choice([2, 3])
            expr = f"{k}*x"
            think = f"linear scaling k={k}"
            tags = ("cs", "linear_scan", "doubling")
            fn = lambda x, k=k: k * x
        elif family == "offset":
            b = rng.choice([1, 2, 3, 4])
            expr = f"x+{b}"
            think = f"const shift +{b}"
            tags = ("cs", "linear_scan", "offset")
            fn = lambda x, b=b: x + b
        elif family == "prefix":
            expr = "0.5*x*(x+1)"
            think = "triangular prefix sum"
            tags = ("cs", "prefix_sum", "quadratic")
            fn = lambda x: 0.5 * x * (x + 1.0)
        elif family == "modulo":
            m = rng.choice([3, 4, 5])
            expr = f"x%{m}+1"
            think = f"cyclic mod-{m} buffer"
            tags = ("cs", "modular_cycle", "periodic")
            fn = lambda x, m=m: (x % float(m)) + 1.0
        else:
            c = rng.choice([0, 1, 2])
            expr = f"x**2{_fmt_signed(c)}"
            think = f"nested loop O(n^2) c={c}"
            tags = ("cs", "nested_loop", "quadratic")
            fn = lambda x, c=c: (x**2) + c

        img = _render_cs_bars(fn, shift=0, size=self.image_size)
        nxt = _render_cs_bars(fn, shift=1, size=self.image_size)
        ood_x = [5.0, 6.0, 7.0, 8.0]
        ood_y = [float(fn(v)) for v in ood_x]
        return ScientificSample(
            epoch="cs",
            prompt="<CS><CODE>",
            thinking_trace=think,
            target_expr=expr,
            image=torch.from_numpy(img),
            next_image=torch.from_numpy(nxt),
            ood_x=ood_x,
            ood_y=ood_y,
            concept_tags=tags,
        )

    def _sample_language_fallback(self, rng: random.Random) -> ScientificSample:
        from .datasets import render_text_structure_32

        items = [
            ("why do objects fall?", "gravity pulls mass downward toward earth", "gravity"),
            ("what stores genetic code?", "dna carries hereditary instructions in cells", "dna"),
            ("what is a parabola?", "quadratic curve with symmetric u-shape", "quadratic"),
            ("what does rfl prove?", "reflexivity closes identical sides directly", "equality"),
            ("what is mitosis?", "cell divides to create a daughter cell", "cell division"),
            ("why use loops?", "repeated steps refine an algorithm state", "iteration"),
        ]
        q, exp, ans = rng.choice(items)
        return ScientificSample(
            epoch="language",
            prompt=f"<LANG>{q}|",
            thinking_trace=exp,
            target_expr=ans,
            image=torch.from_numpy(render_text_structure_32(q, accent_channel=1, size=self.image_size)),
            next_image=torch.from_numpy(render_text_structure_32(exp, accent_channel=2, size=self.image_size)),
            ood_x=[],
            ood_y=[],
            concept_tags=("language", "science_explanation"),
            exact_label_target=ans,
            source_dataset="Procedural-Lang",
        )

    def _sample_voice_babble(self, rng: random.Random) -> ScientificSample:
        from .datasets import render_text_structure_32

        utterances = [
            ("say greeting", "open mouth smooth vowel contour", "hello"),
            ("say curiosity", "rising pitch vocal fold vibration", "what is this"),
            ("say science", "fricative s into open vowel", "science"),
            ("say gravity", "voiced stop into liquid r vowel", "gravity"),
            ("say yes", "palatal glide into sibilant", "yes"),
            ("say no", "nasal n into rounded o", "no"),
            ("say light", "lateral l into diphthong", "light"),
            ("say cell", "sibilant into mid vowel l", "cell"),
        ]
        prompt_txt, think, word = rng.choice(utterances)
        return ScientificSample(
            epoch="voice",
            prompt=f"<LANG>{prompt_txt}|",
            thinking_trace=think,
            target_expr=word,
            image=torch.from_numpy(render_text_structure_32(prompt_txt, accent_channel=0, size=self.image_size)),
            next_image=torch.from_numpy(render_text_structure_32(word, accent_channel=1, size=self.image_size)),
            ood_x=[],
            ood_y=[],
            concept_tags=("voice", "language"),
            exact_label_target=word,
            source_dataset="Articulatory-VocalTract",
        )

    def _sample_real_for_epoch(
        self,
        ep: str,
        rng: random.Random,
        niche: Optional[str] = None,
    ) -> Optional[ScientificSample]:
        if self.real_hub is None:
            return None
        if ep == "voice":
            return self.real_hub.sample_real_voice(rng)
        if ep == "language":
            return self.real_hub.sample_real_language(rng, niche=niche)
        if ep in {"math", "physics"}:
            return self.real_hub.sample_real_physics_or_math(ep, rng)
        if ep == "proof":
            return self.real_hub.sample_real_proof(rng)
        if ep == "biology":
            return self.real_hub.sample_real_biology(rng)
        if ep == "cs":
            return self.real_hub.sample_real_cs(rng)
        return None

    def sample_one(self, epoch: str, rng: random.Random, niche: Optional[str] = None) -> ScientificSample:
        ep = epoch.lower()
        if self.data_mode == "real":
            real_s = self._sample_real_for_epoch(ep, rng, niche=niche)
            if real_s is not None:
                return real_s
        elif self.data_mode == "hybrid" and self.real_hub is not None and rng.random() < 0.70:
            real_s = self._sample_real_for_epoch(ep, rng, niche=niche)
            if real_s is not None:
                return real_s

        if ep == "voice":
            return self._sample_voice_babble(rng)
        if ep == "language":
            return self._sample_language_fallback(rng)
        if ep == "math":
            return self._sample_math(rng)
        if ep == "proof":
            task = rng.choice(MINI_MATHLIB_THEOREMS)
            img = render_goal_graph_32(task.statement, task.goal_complexity, solved=False, size=self.image_size)
            nxt = render_goal_graph_32(task.statement, task.goal_complexity, solved=True, size=self.image_size)
            return ScientificSample(
                epoch="proof",
                prompt=f"<PROOF><LEAN>{task.statement}|",
                thinking_trace=task.thinking_trace,
                target_expr=task.reference_tactic,
                image=torch.from_numpy(img),
                next_image=torch.from_numpy(nxt),
                ood_x=[],
                ood_y=[],
                concept_tags=task.concept_tags,
                lean_task=task,
            )
        if ep == "physics":
            return self._sample_physics(rng)
        if ep == "biology":
            return self._sample_biology(rng)
        if ep == "cs":
            return self._sample_cs(rng)
        raise ValueError(f"Unknown epoch '{epoch}'. Expected one of: language, voice, math, proof, physics, biology, cs.")

    def sample_batch(
        self,
        epoch: str,
        batch_size: int,
        tokenizer: SymbolTokenizer,
        max_seq_len: int,
        rng: random.Random,
        latent_steps: int = 0,
        niche: Optional[str] = None,
    ) -> Dict[str, object]:
        samples = [self.sample_one(epoch, rng, niche=niche) for _ in range(batch_size)]
        images = torch.stack([s.image for s in samples], dim=0)
        next_images = torch.stack([s.next_image for s in samples], dim=0)

        # Dynamic batch padding + optional strictly-causal COCONUT <LATENT> slots right after prompt (+0 params!)
        lat_prefix = "<LATENT>" * max(0, min(int(latent_steps), 4))
        raw_fulls: List[List[int]] = []
        raw_prompt_lens: List[int] = []
        max_real_len = 16
        pad_id = tokenizer.PAD_ID
        for s in samples:
            eff_prompt = s.prompt + lat_prefix
            full_all = tokenizer.encode(eff_prompt + s.full_target, max_len=max_seq_len, add_bos=True, add_eos=True)
            real_len = len(full_all)
            while real_len > 2 and full_all[real_len - 1] == pad_id:
                real_len -= 1
            prompt_only = tokenizer.encode(eff_prompt, max_len=max_seq_len, add_bos=True, add_eos=False)
            prompt_len = sum(1 for tok in prompt_only if tok != pad_id)
            raw_fulls.append(full_all)
            raw_prompt_lens.append(prompt_len)
            if real_len > max_real_len:
                max_real_len = real_len

        batch_seq_len = min(max_seq_len, max(16, ((max_real_len + 7) // 8) * 8))

        input_ids_list: List[List[int]] = []
        target_ids_list: List[List[int]] = []
        prompt_lens_list: List[int] = []
        for full_all, prompt_len in zip(raw_fulls, raw_prompt_lens):
            full = full_all[:batch_seq_len]
            inp = full[:-1]
            tgt = full[1:]
            masked_tgt = [(-100 if (pos < max(prompt_len - 1, 0) or tok == pad_id) else tok) for pos, tok in enumerate(tgt)]
            input_ids_list.append(inp)
            target_ids_list.append(masked_tgt)
            prompt_lens_list.append(max(1, min(prompt_len, len(inp))))

        return {
            "images": images,
            "next_images": next_images,
            "input_ids": torch.tensor(input_ids_list, dtype=torch.long),
            "target_ids": torch.tensor(target_ids_list, dtype=torch.long),
            "prompt_lens": torch.tensor(prompt_lens_list, dtype=torch.long),
            "samples": samples,
        }
