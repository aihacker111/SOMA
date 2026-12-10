"""Real Open Scientific Datasets Downloader & Multimodal Loaders for SOMA v0.4:
  - AI Feynman (MIT): 100 classical & modern physics equations
  - MiniF2F Lean 4: Real Math Olympiad formal Lean 4 theorems (IMO, AMC, AIME, MATHD)
  - ARC-AGI: Real 2D visual-algorithmic reasoning grid tasks
  - MBPP: ~974 real Python coding problems with unit tests
  - UCI E. coli DNA Promoters: Real biological nucleotide sequences
"""

from __future__ import annotations

import csv
import io
import json
import math
import random
import re
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from .prover import LeanTheoremTask, render_goal_graph_32
from soma.modalities.vocal_tract import load_wav_16k


DATASET_URLS: Dict[str, str] = {
    "sciq": "https://s3-us-west-2.amazonaws.com/ai2-website/data/SciQ.zip",
    "aifeynman": "https://space.mit.edu/home/tegmark/aifeynman/FeynmanEquations.csv",
    "minif2f": "https://github.com/yangky11/miniF2F-lean4/archive/refs/heads/main.zip",
    "arc_agi": "https://github.com/fchollet/ARC-AGI/archive/refs/heads/master.zip",
    "mbpp": "https://raw.githubusercontent.com/google-research/google-research/master/mbpp/mbpp.jsonl",
    "dna_promoters": "https://archive.ics.uci.edu/ml/machine-learning-databases/molecular-biology/promoter-gene-sequences/promoters.data",
}

DATASET_FALLBACK_URLS: Dict[str, str] = {
    "aifeynman": "https://raw.githubusercontent.com/florianBachinger/FeynmanEquations-Python-JDIQ/main/generate/src/FeynmanEquations.csv",
}

# ARC-AGI standard 10-color RGB palette in [0, 1]
_ARC_PALETTE = np.array(
    [
        [0.05, 0.05, 0.05],  # 0: black
        [0.00, 0.45, 0.85],  # 1: blue
        [0.95, 0.25, 0.20],  # 2: red
        [0.18, 0.80, 0.25],  # 3: green
        [0.98, 0.86, 0.05],  # 4: yellow
        [0.65, 0.65, 0.65],  # 5: gray
        [0.94, 0.07, 0.75],  # 6: magenta
        [1.00, 0.52, 0.11],  # 7: orange
        [0.50, 0.85, 1.00],  # 8: sky
        [0.53, 0.05, 0.15],  # 9: maroon
    ],
    dtype=np.float32,
)

# DNA 4-base one-hot RGB color encoding (A, C, G, T)
_DNA_COLORS = {
    "a": np.array([0.95, 0.20, 0.20], dtype=np.float32),
    "c": np.array([0.20, 0.45, 0.95], dtype=np.float32),
    "g": np.array([0.95, 0.82, 0.15], dtype=np.float32),
    "t": np.array([0.20, 0.85, 0.30], dtype=np.float32),
}


def _http_download(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "SOMA/0.4"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def download_real_datasets(data_dir: Path, which: Optional[List[str]] = None) -> Dict[str, str]:
    """Download real open scientific datasets into `data_dir` (total ~5-10 MB)."""
    data_dir.mkdir(parents=True, exist_ok=True)
    selected = which if which and "all" not in which else list(DATASET_URLS.keys())
    status: Dict[str, str] = {}

    for name in selected:
        if name not in DATASET_URLS:
            status[name] = f"unknown dataset '{name}'"
            continue
        url = DATASET_URLS[name]
        print(f"  [Downloading] {name} <- {url}")
        try:
            try:
                raw = _http_download(url)
            except Exception:
                if name in DATASET_FALLBACK_URLS:
                    raw = _http_download(DATASET_FALLBACK_URLS[name])
                else:
                    raise
            if name == "sciq":
                extracted = 0
                with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                    for member in zf.namelist():
                        if member.endswith("train.json") and "__MACOSX" not in member:
                            out = data_dir / "sciq_train.json"
                            out.write_bytes(zf.read(member))
                            extracted = len(json.loads(out.read_text(encoding="utf-8")))
                            break
                status[name] = f"OK ({extracted} real SciQ science explanations -> sciq_train.json)"
            elif name == "aifeynman":
                out = data_dir / "FeynmanEquations.csv"
                out.write_bytes(raw)
                status[name] = f"OK ({len(raw) / 1024:.1f} KB -> {out.name})"
            elif name == "minif2f":
                lean_dir = data_dir / "minif2f_lean4"
                lean_dir.mkdir(parents=True, exist_ok=True)
                count = 0
                with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                    for member in zf.namelist():
                        if ("/MiniF2F/Valid/" in member or "/MiniF2F/Test/" in member) and member.endswith(".lean"):
                            fname = Path(member).name
                            (lean_dir / fname).write_bytes(zf.read(member))
                            count += 1
                status[name] = f"OK ({count} real Lean 4 Olympiad theorems -> minif2f_lean4/)"
            elif name == "arc_agi":
                arc_dir = data_dir / "arc_agi"
                arc_dir.mkdir(parents=True, exist_ok=True)
                count = 0
                with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                    for member in zf.namelist():
                        if "/data/training/" in member and member.endswith(".json"):
                            fname = Path(member).name
                            (arc_dir / fname).write_bytes(zf.read(member))
                            count += 1
                status[name] = f"OK ({count} real ARC-AGI tasks -> arc_agi/)"
            elif name == "mbpp":
                out = data_dir / "mbpp.jsonl"
                out.write_bytes(raw)
                status[name] = f"OK ({len(raw) / 1024:.1f} KB -> {out.name})"
            elif name == "dna_promoters":
                out = data_dir / "ecoli_promoters.data"
                out.write_bytes(raw)
                status[name] = f"OK ({len(raw) / 1024:.1f} KB -> {out.name})"
        except Exception as exc:
            status[name] = f"FAILED ({exc})"
    return status


# ---------------------------------------------------------------------------
# Visual Renderers for Real Datasets (32x32x3 pure-NumPy in RAM)
# ---------------------------------------------------------------------------

def render_arc_grid_32(grid: List[List[int]], size: int = 32) -> np.ndarray:
    """Nearest-neighbor upscale any ARC-AGI 2D integer grid into a 32x32x3 RGB tensor."""
    arr = np.asarray(grid, dtype=np.int32)
    h, w = arr.shape
    arr = np.clip(arr, 0, len(_ARC_PALETTE) - 1)
    rgb = _ARC_PALETTE[arr]  # (h, w, 3)

    row_idx = np.clip((np.arange(size) * h) // size, 0, h - 1)
    col_idx = np.clip((np.arange(size) * w) // size, 0, w - 1)
    resized = rgb[row_idx][:, col_idx]  # (size, size, 3)
    return np.transpose(resized, (2, 0, 1)).astype(np.float32)


def render_dna_sequence_32(seq: str, size: int = 32) -> np.ndarray:
    """Render a real E. coli DNA nucleotide sequence as a 2D genomic stripe/k-mer image (32x32x3)."""
    clean = [ch for ch in seq.lower() if ch in _DNA_COLORS]
    img = np.zeros((3, size, size), dtype=np.float32)
    if not clean:
        return img
    n = len(clean)
    # Top half: linear base-by-base color barcode; Bottom half: 2D self-recurrence contact map
    for c in range(size):
        base = clean[(c * n) // size]
        img[:, : size // 2, c] = _DNA_COLORS[base][:, None]
    for r in range(size // 2):
        b1 = clean[(r * n) // (size // 2)]
        for c in range(size):
            b2 = clean[(c * n) // size]
            if b1 == b2:
                img[:, size // 2 + r, c] = 0.85 * _DNA_COLORS[b1]
    return np.clip(img, 0.0, 1.0)


def render_text_structure_32(text: str, accent_channel: int = 2, size: int = 32) -> np.ndarray:
    """Render real code/problem token structure into a deterministic 2D visual matrix for VLM input."""
    img = np.zeros((3, size, size), dtype=np.float32)
    if not text:
        return img
    bs = [ord(ch) % 128 for ch in text[: size * 2]]
    for i, val in enumerate(bs):
        c = i % size
        r = min(size - 1, (val * (size - 1)) // 127)
        img[accent_channel, r, c] = 1.0
        img[(accent_channel + 1) % 3, max(0, r - 1) : min(size, r + 2), c] = np.maximum(
            img[(accent_channel + 1) % 3, max(0, r - 1) : min(size, r + 2), c], 0.35
        )
    return img


def _render_1d_slice_32(xs: np.ndarray, ys: np.ndarray, size: int = 32, ch: int = 0) -> np.ndarray:
    img = np.zeros((3, size, size), dtype=np.float32)
    mid = size // 2
    img[2, mid, :] = 0.15
    img[2, :, mid] = 0.15
    y_min, y_max = float(np.nanmin(ys)), float(np.nanmax(ys))
    span = max(y_max - y_min, 1e-4)
    y_norm = np.clip((ys - y_min) / span, 0.0, 1.0)
    x_norm = (xs - xs[0]) / max(float(xs[-1] - xs[0]), 1e-6)
    px = np.clip((x_norm * (size - 1)).astype(np.int32), 0, size - 1)
    py = np.clip(((1.0 - y_norm) * (size - 1)).astype(np.int32), 0, size - 1)
    for r, c in zip(py, px):
        img[ch, r, c] = 1.0
        if r > 0:
            img[(ch + 1) % 3, r - 1, c] = max(img[(ch + 1) % 3, r - 1, c], 0.4)
    return img


# ---------------------------------------------------------------------------
# Structured Records Parsed from Downloaded Real Datasets
# ---------------------------------------------------------------------------

@dataclass
class FeynmanRecord:
    eq_id: str
    raw_formula: str
    expr_1d: str
    var_name: str
    low: float
    high: float


@dataclass
class ArcRecord:
    task_id: str
    train_in: List[List[int]]
    train_out: List[List[int]]
    test_in: List[List[int]]
    test_out: List[List[int]]
    rule_summary: str
    target_signature: str


@dataclass
class MbppRecord:
    task_id: int
    prompt_text: str
    code: str
    short_expr: str
    tests: List[str]


@dataclass
class DnaRecord:
    name: str
    label: str       # "promoter" or "non_promoter"
    sequence: str
    gc_ratio: float


@dataclass
class SciqRecord:
    question: str
    explanation: str
    answer: str


@dataclass
class VoiceWavRecord:
    word: str
    wav_path: Path


class RealDatasetHub:
    """Loads & serves real downloaded datasets (SciQ, Speech WAVs, AI Feynman, MiniF2F, ARC-AGI, MBPP, E. coli DNA)."""

    def __init__(self, data_dir: Path, image_size: int = 32) -> None:
        self.data_dir = data_dir
        self.image_size = image_size
        self.sciq: List[SciqRecord] = []
        self.speech_wavs: List[VoiceWavRecord] = []
        self.feynman: List[FeynmanRecord] = []
        self.minif2f: List[LeanTheoremTask] = []
        self.arc: List[ArcRecord] = []
        self.mbpp: List[MbppRecord] = []
        self.dna: List[DnaRecord] = []
        self._load_all()

    def summary(self) -> Dict[str, int]:
        return {
            "sciq_language": len(self.sciq),
            "speech_wavs": len(self.speech_wavs),
            "aifeynman_physics": len(self.feynman),
            "minif2f_lean4": len(self.minif2f),
            "arc_agi_visual_cs": len(self.arc),
            "mbpp_python": len(self.mbpp),
            "ecoli_dna_bio": len(self.dna),
        }

    def has_any(self) -> bool:
        return sum(self.summary().values()) > 0

    def _load_all(self) -> None:
        self._load_sciq()
        self._load_speech_wavs()
        self._load_feynman()
        self._load_minif2f()
        self._load_arc()
        self._load_mbpp()
        self._load_dna()

    def _load_speech_wavs(self) -> None:
        """Scan optional `data/speech_wavs/<word>/*.wav` (e.g. Google Speech Commands or LJSpeech clips)."""
        wav_root = self.data_dir / "speech_wavs"
        if not wav_root.exists():
            return
        for p in sorted(wav_root.rglob("*.wav")):
            label = p.parent.name if p.parent != wav_root else p.stem
            if label.startswith("_"):
                continue
            self.speech_wavs.append(VoiceWavRecord(word=label.lower()[:24], wav_path=p))

    def _load_sciq(self) -> None:
        path = self.data_dir / "sciq_train.json"
        if not path.exists():
            return
        try:
            rows = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            return
        for r in rows:
            q = " ".join(str(r.get("question", "")).split()).strip()
            sup = " ".join(str(r.get("support", "")).split()).strip()
            ans = " ".join(str(r.get("correct_answer", "")).split()).strip()
            if not q or not ans:
                continue
            # Keep compact first sentence of scientific explanation to fit ultra-tiny 128-token context
            first_sent = sup.split(".")[0].strip() if sup else f"scientific answer is {ans}"
            if len(first_sent) < 8:
                first_sent = f"scientific concept related to {ans}"
            self.sciq.append(
                SciqRecord(
                    question=q[:44],
                    explanation=first_sent[:48],
                    answer=ans[:24],
                )
            )

    def _load_feynman(self) -> None:
        path = self.data_dir / "FeynmanEquations.csv"
        if not path.exists():
            return
        with path.open("r", encoding="utf-8-sig", errors="ignore") as f:
            reader = csv.DictReader(f)
            for row in reader:
                formula = (row.get("Formula") or "").strip()
                eq_id = (row.get("Filename") or "").strip()
                if not formula or not eq_id:
                    continue
                v1 = (row.get("v1_name") or "").strip()
                if not v1:
                    continue
                try:
                    low = float(row.get("v1_low") or 1.0)
                    high = float(row.get("v1_high") or 5.0)
                except ValueError:
                    low, high = 1.0, 5.0

                expr = formula.replace("^", "**").replace("pi", "3.14")
                # Substitute secondary variables v2..v10 with their valid physical midpoints (avoids div-by-0 & sqrt(<0))
                other_subs: List[Tuple[str, str]] = []
                for k in range(2, 11):
                    vk = (row.get(f"v{k}_name") or "").strip()
                    if vk and vk != v1:
                        try:
                            lo_k = float(row.get(f"v{k}_low") or 1.0)
                            hi_k = float(row.get(f"v{k}_high") or 3.0)
                            val_k = round(0.5 * (lo_k + hi_k), 2)
                        except ValueError:
                            val_k = 2.0
                        other_subs.append((vk, f"{val_k:g}"))

                for vk, val_str in sorted(other_subs, key=lambda kv: len(kv[0]), reverse=True):
                    expr = re.sub(rf"\b{re.escape(vk)}\b", val_str, expr)
                expr = re.sub(rf"\b{re.escape(v1)}\b", "x", expr)

                if len(expr) <= 68 and self._check_slice_eval(expr, low, high):
                    self.feynman.append(FeynmanRecord(eq_id=eq_id, raw_formula=formula, expr_1d=expr, var_name=v1, low=low, high=high))

    @staticmethod
    def _check_slice_eval(expr: str, low: float, high: float) -> bool:
        from .sandbox import safe_eval_expression

        mid = 0.5 * (low + high)
        for v in (low, mid, high):
            val = safe_eval_expression(expr, v)
            if val is None or abs(val) > 1e5:
                return False
        return True

    def _load_minif2f(self) -> None:
        lean_dir = self.data_dir / "minif2f_lean4"
        if not lean_dir.exists():
            return
        # Match Lean 4 theorem headers ending in `:= by` or `:= sorry`
        pattern = re.compile(r"theorem\s+([A-Za-z0-9_']+)\s*(.*?):=\s*(?:by|sorry)", re.DOTALL)
        for p in sorted(lean_dir.glob("*.lean")):
            text = p.read_text(encoding="utf-8", errors="ignore")
            m = pattern.search(text)
            if not m:
                continue
            name = m.group(1).strip()
            body = " ".join(m.group(2).split())
            if ":" not in body:
                continue
            # Extract the concluding goal after the last top-level `:` outside parentheses/braces
            goal = body.split(":")[-1].strip()
            if not goal:
                continue
            goal_compact = goal[:48].strip()
            low_name = name.lower()
            if "algebra" in low_name or "poly" in low_name or "+" in goal_compact or "*" in goal_compact:
                ref_tac = "ring"
                accepted = ("ring", "linarith", "nlinarith", "omega", "simp", "norm_num")
                tags = ("proof", "algebra_simp", "ring_tactic")
            elif "numbertheory" in low_name or "mod" in goal_compact or "∣" in goal_compact:
                ref_tac = "omega"
                accepted = ("omega", "norm_num", "simp", "ring")
                tags = ("proof", "modular_cycle", "ring_tactic")
            else:
                ref_tac = "norm_num"
                accepted = ("norm_num", "simp", "linarith", "omega", "ring")
                tags = ("proof", "identity", "algebra_simp")

            self.minif2f.append(
                LeanTheoremTask(
                    name=name,
                    statement=goal_compact,
                    thinking_trace=f"minif2f {name[:18]}; try {ref_tac}",
                    reference_tactic=ref_tac,
                    accepted_tactics=accepted,
                    concept_tags=tags,
                    goal_complexity=min(4, max(1, len(goal_compact) // 10)),
                )
            )

    def _load_arc(self) -> None:
        arc_dir = self.data_dir / "arc_agi"
        if not arc_dir.exists():
            return
        for p in sorted(arc_dir.glob("*.json")):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                train = data.get("train", [])
                test = data.get("test", [])
                if not train or not test:
                    continue
                tin, tout = train[0]["input"], train[0]["output"]
                xin, xout = test[0]["input"], test[0]["output"]
                h_in, w_in = len(tin), len(tin[0])
                h_out, w_out = len(tout), len(tout[0])
                in_colors = sorted({c for row in xin for c in row if c != 0})
                out_colors = sorted({c for row in xout for c in row if c != 0})
                if (h_out, w_out) == (h_in, w_in):
                    rule = f"same_dim {h_out}x{w_out} colors={len(out_colors)}"
                elif h_out > h_in or w_out > w_in:
                    rule = f"expand {h_in}x{w_in}->{h_out}x{w_out}"
                else:
                    rule = f"crop {h_in}x{w_in}->{h_out}x{w_out}"
                # Compact verifiable structural signature of the real ARC output grid:
                # `H,W,dominant_nonzero_color`
                flat_nz = [c for row in xout for c in row if c != 0]
                dom_color = max(set(flat_nz), key=flat_nz.count) if flat_nz else 0
                sig = f"{len(xout)}x{len(xout[0])}:c{dom_color}"
                self.arc.append(
                    ArcRecord(
                        task_id=p.stem,
                        train_in=tin,
                        train_out=tout,
                        test_in=xin,
                        test_out=xout,
                        rule_summary=f"arc {rule} in_c={len(in_colors)}",
                        target_signature=sig,
                    )
                )
            except Exception:
                continue

    def _load_mbpp(self) -> None:
        path = self.data_dir / "mbpp.jsonl"
        if not path.exists():
            return
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                code = str(row.get("code", "")).strip()
                text = str(row.get("text", "")).strip()
                tests = [str(t).strip() for t in row.get("test_list", [])]
                # Extract clean single-return expression when possible for compact 500K-5M synthesis
                m_def = re.search(r"def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)\s*:", code)
                m_ret = re.search(r"return\s+([^\n#]+)", code)
                if not m_def or not m_ret or not tests:
                    continue
                fn_name = m_def.group(1)
                args_str = m_def.group(2).strip()
                ret_expr = m_ret.group(1).strip()
                if len(ret_expr) > 40 or "\n" in ret_expr:
                    continue
                short_fn = f"def {fn_name}({args_str}): return {ret_expr}"
                if len(short_fn) <= 68:
                    self.mbpp.append(
                        MbppRecord(
                            task_id=int(row.get("task_id", 0)),
                            prompt_text=text[:48],
                            code=code,
                            short_expr=short_fn,
                            tests=tests[:3],
                        )
                    )
            except Exception:
                continue

    def _load_dna(self) -> None:
        path = self.data_dir / "ecoli_promoters.data"
        if not path.exists():
            return
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) != 3:
                continue
            raw_lbl, name, seq = parts
            seq_clean = re.sub(r"[^acgt]", "", seq.lower())
            if len(seq_clean) < 20:
                continue
            gc = (seq_clean.count("g") + seq_clean.count("c")) / len(seq_clean)
            label = "promoter" if raw_lbl == "+" else "non_promoter"
            self.dna.append(DnaRecord(name=name, label=label, sequence=seq_clean, gc_ratio=round(gc, 2)))

    # -----------------------------------------------------------------------
    # Real Dataset Samplers -> ScientificSample
    # -----------------------------------------------------------------------

    def sample_real_voice(self, rng: random.Random):
        from .universe import ScientificSample

        if not self.speech_wavs:
            return None
        rec = rng.choice(self.speech_wavs)
        wav_t = load_wav_16k(rec.wav_path)
        return ScientificSample(
            epoch="voice",
            prompt=f"<LANG>speak:{rec.word}|",
            thinking_trace=f"imitate real human voice for {rec.word}",
            target_expr=rec.word,
            image=torch.from_numpy(render_text_structure_32(rec.word, accent_channel=0, size=self.image_size)),
            next_image=torch.from_numpy(render_text_structure_32(rec.word, accent_channel=1, size=self.image_size)),
            ood_x=[],
            ood_y=[],
            concept_tags=("voice", "language"),
            exact_label_target=rec.word,
            target_wav=wav_t,
            source_dataset="Real-Speech-WAV",
        )

    def sample_real_language(self, rng: random.Random):
        from .universe import ScientificSample

        if not self.sciq:
            return None
        rec = rng.choice(self.sciq)
        img = render_text_structure_32(rec.question, accent_channel=1, size=self.image_size)
        nxt = render_text_structure_32(rec.explanation, accent_channel=2, size=self.image_size)
        return ScientificSample(
            epoch="language",
            prompt=f"<LANG>{rec.question}|",
            thinking_trace=rec.explanation,
            target_expr=rec.answer,
            image=torch.from_numpy(img),
            next_image=torch.from_numpy(nxt),
            ood_x=[],
            ood_y=[],
            concept_tags=("language", "science_explanation"),
            exact_label_target=rec.answer,
            source_dataset="SciQ-AllenAI",
        )

    def sample_real_physics_or_math(self, epoch: str, rng: random.Random):
        from .sandbox import safe_eval_expression
        from .universe import ScientificSample

        if not self.feynman:
            return None
        rec = rng.choice(self.feynman)
        xs_now = np.linspace(rec.low, rec.high, self.image_size * 2)
        xs_next = np.linspace(rec.low + 0.25 * (rec.high - rec.low), rec.high + 0.25 * (rec.high - rec.low), self.image_size * 2)

        ys_now = np.array([safe_eval_expression(rec.expr_1d, float(v)) or 0.0 for v in xs_now], dtype=np.float32)
        ys_next = np.array([safe_eval_expression(rec.expr_1d, float(v)) or 0.0 for v in xs_next], dtype=np.float32)
        ch = 0 if epoch == "math" else 1
        img = _render_1d_slice_32(xs_now, ys_now, self.image_size, ch=ch)
        nxt = _render_1d_slice_32(xs_next, ys_next, self.image_size, ch=ch)

        ood_x = [rec.high + k * 0.25 * max(rec.high - rec.low, 1.0) for k in (1, 2, 3)]
        ood_y = [safe_eval_expression(rec.expr_1d, v) or 0.0 for v in ood_x]
        tag = "<MATH><EQ>" if epoch == "math" else "<PHYS><EQ>"
        return ScientificSample(
            epoch=epoch,
            prompt=f"{tag}{rec.eq_id}|",
            thinking_trace=f"feynman {rec.eq_id} var={rec.var_name}",
            target_expr=rec.expr_1d,
            image=torch.from_numpy(img),
            next_image=torch.from_numpy(nxt),
            ood_x=ood_x,
            ood_y=ood_y,
            concept_tags=(epoch, "physics" if epoch == "physics" else "math", "algebra_simp"),
            source_dataset="AI-Feynman",
        )

    def sample_real_proof(self, rng: random.Random):
        from .universe import ScientificSample

        if not self.minif2f:
            return None
        task = rng.choice(self.minif2f)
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
            source_dataset="MiniF2F-Lean4",
        )

    def sample_real_biology(self, rng: random.Random):
        from .universe import ScientificSample

        if not self.dna:
            return None
        rec = rng.choice(self.dna)
        # Split real DNA sequence into upstream (image) and downstream (next_image for JEPA!)
        half = len(rec.sequence) // 2
        img = render_dna_sequence_32(rec.sequence[: half + 8], size=self.image_size)
        nxt = render_dna_sequence_32(rec.sequence[half - 8 :], size=self.image_size)
        tata_hint = "tata-like" if ("tata" in rec.sequence or "taa" in rec.sequence) else "no-tata"
        return ScientificSample(
            epoch="biology",
            prompt=f"<BIO>dna:{rec.name[:10]}|",
            thinking_trace=f"gc={rec.gc_ratio} {tata_hint} motif",
            target_expr=rec.label,
            image=torch.from_numpy(img),
            next_image=torch.from_numpy(nxt),
            ood_x=[],
            ood_y=[],
            concept_tags=("biology", "mitosis" if rec.label == "promoter" else "colony", "dna_motif"),
            exact_label_target=rec.label,
            source_dataset="UCI-Ecoli-DNA",
        )

    def sample_real_cs(self, rng: random.Random):
        from .universe import ScientificSample

        choices = []
        if self.arc:
            choices.append("arc")
        if self.mbpp:
            choices.append("mbpp")
        if not choices:
            return None

        pick = rng.choice(choices)
        if pick == "arc":
            rec = rng.choice(self.arc)
            # JEPA World Model directly predicts the ARC-AGI output 2D grid from the input 2D grid!
            img = render_arc_grid_32(rec.test_in, size=self.image_size)
            nxt = render_arc_grid_32(rec.test_out, size=self.image_size)
            return ScientificSample(
                epoch="cs",
                prompt=f"<CS>arc:{rec.task_id[:8]}|",
                thinking_trace=rec.rule_summary,
                target_expr=rec.target_signature,
                image=torch.from_numpy(img),
                next_image=torch.from_numpy(nxt),
                ood_x=[],
                ood_y=[],
                concept_tags=("cs", "symmetry", "arc_grid"),
                exact_label_target=rec.target_signature,
                source_dataset="ARC-AGI",
            )

        rec_m = rng.choice(self.mbpp)
        img = render_text_structure_32(rec_m.prompt_text, accent_channel=2, size=self.image_size)
        nxt = render_text_structure_32(rec_m.short_expr, accent_channel=1, size=self.image_size)
        return ScientificSample(
            epoch="cs",
            prompt=f"<CS><CODE>mbpp#{rec_m.task_id}|",
            thinking_trace=rec_m.prompt_text[:34],
            target_expr=rec_m.short_expr,
            image=torch.from_numpy(img),
            next_image=torch.from_numpy(nxt),
            ood_x=[],
            ood_y=[],
            concept_tags=("cs", "linear_scan", "python_code"),
            python_tests=rec_m.tests,
            source_dataset="MBPP-Python",
        )
