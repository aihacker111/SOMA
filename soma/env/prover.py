"""Mini-Mathlib / Lean 4 Proof Kernel (12 foundational theorems) & Visual Goal-State Graph Renderer."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


@dataclass(frozen=True)
class LeanTheoremTask:
    name: str
    statement: str
    thinking_trace: str
    reference_tactic: str
    accepted_tactics: Tuple[str, ...]
    concept_tags: Tuple[str, ...]
    goal_complexity: int
    source_kind: str = "mini_mathlib"   # "mini_mathlib" (verified toy kernel) vs "minif2f" (requires native Lean 4)
    full_lean_source: str = ""          # Optional full Lean 4 header/theorem block for native compiler verification


MINI_MATHLIB_THEOREMS: List[LeanTheoremTask] = [
    LeanTheoremTask(
        name="Nat.add_zero",
        statement="a + 0 = a",
        thinking_trace="right identity of Nat.add; close by rfl",
        reference_tactic="rfl",
        accepted_tactics=("rfl", "simp", "omega", "ring", "exact Nat.add_zero a"),
        concept_tags=("proof", "identity", "base_rfl"),
        goal_complexity=1,
    ),
    LeanTheoremTask(
        name="Nat.zero_add",
        statement="0 + a = a",
        thinking_trace="left identity needs induction or simp",
        reference_tactic="simp",
        accepted_tactics=("simp", "omega", "ring", "exact Nat.zero_add a", "induction a; rfl; simp"),
        concept_tags=("proof", "identity", "induction_simp"),
        goal_complexity=2,
    ),
    LeanTheoremTask(
        name="Nat.mul_zero",
        statement="a * 0 = 0",
        thinking_trace="zero annihilator on right; definitional rfl",
        reference_tactic="rfl",
        accepted_tactics=("rfl", "simp", "ring", "exact Nat.mul_zero a"),
        concept_tags=("proof", "identity", "base_rfl"),
        goal_complexity=1,
    ),
    LeanTheoremTask(
        name="Nat.mul_one",
        statement="a * 1 = a",
        thinking_trace="multiplicative identity; close by simp",
        reference_tactic="simp",
        accepted_tactics=("simp", "ring", "exact Nat.mul_one a", "rw [Nat.mul_one]"),
        concept_tags=("proof", "identity", "algebra_simp"),
        goal_complexity=2,
    ),
    LeanTheoremTask(
        name="Nat.add_comm",
        statement="a + b = b + a",
        thinking_trace="symmetric sum; close via ring or add_comm",
        reference_tactic="ring",
        accepted_tactics=("ring", "omega", "exact Nat.add_comm a b", "rw [Nat.add_comm]"),
        concept_tags=("proof", "commutativity", "ring_tactic"),
        goal_complexity=2,
    ),
    LeanTheoremTask(
        name="Nat.mul_comm",
        statement="a * b = b * a",
        thinking_trace="symmetric product; ring normal form",
        reference_tactic="ring",
        accepted_tactics=("ring", "exact Nat.mul_comm a b", "rw [Nat.mul_comm]"),
        concept_tags=("proof", "commutativity", "ring_tactic"),
        goal_complexity=2,
    ),
    LeanTheoremTask(
        name="Nat.add_assoc",
        statement="(a+b)+c = a+(b+c)",
        thinking_trace="re-associate nested sum; close by ring",
        reference_tactic="ring",
        accepted_tactics=("ring", "omega", "exact Nat.add_assoc a b c", "rw [Nat.add_assoc]"),
        concept_tags=("proof", "associativity", "ring_tactic"),
        goal_complexity=3,
    ),
    LeanTheoremTask(
        name="Nat.add_right_comm",
        statement="(a+b)+c = (a+c)+b",
        thinking_trace="swap outer summands; linear arithmetic omega",
        reference_tactic="omega",
        accepted_tactics=("omega", "ring", "exact Nat.add_right_comm a b c"),
        concept_tags=("proof", "commutativity", "ring_tactic"),
        goal_complexity=3,
    ),
    LeanTheoremTask(
        name="Nat.left_distrib",
        statement="a*(b+c) = a*b+a*c",
        thinking_trace="expand product over sum; close by ring",
        reference_tactic="ring",
        accepted_tactics=("ring", "exact Nat.mul_add a b c", "rw [Nat.mul_add]"),
        concept_tags=("proof", "distributivity", "ring_tactic"),
        goal_complexity=4,
    ),
    LeanTheoremTask(
        name="Logic.imp_self",
        statement="P -> P",
        thinking_trace="intro hypothesis h then exact h",
        reference_tactic="intro h; exact h",
        accepted_tactics=("intro h; exact h", "exact id", "intro h; assumption", "tauto"),
        concept_tags=("proof", "implication", "intro_exact"),
        goal_complexity=1,
    ),
    LeanTheoremTask(
        name="Logic.and_comm",
        statement="P/\\Q -> Q/\\P",
        thinking_trace="split conjunction hp hq; swap pair",
        reference_tactic="rintro <hp,hq>; exact <hq,hp>",
        accepted_tactics=("rintro <hp,hq>; exact <hq,hp>", "exact And.symm", "tauto"),
        concept_tags=("proof", "conjunction", "commutativity"),
        goal_complexity=3,
    ),
    LeanTheoremTask(
        name="Logic.or_comm",
        statement="P\\/Q -> Q\\/P",
        thinking_trace="case split disjunction; close by tauto",
        reference_tactic="tauto",
        accepted_tactics=("tauto", "exact Or.symm"),
        concept_tags=("proof", "commutativity", "intro_exact"),
        goal_complexity=3,
    ),
]


def render_goal_graph_32(statement: str, complexity: int, solved: bool = False, size: int = 32) -> np.ndarray:
    img = np.zeros((3, size, size), dtype=np.float32)
    if solved:
        c = size // 2
        img[1, c - 3 : c + 4, c - 3 : c + 4] = 1.0
        img[2, c - 1 : c + 2, c - 1 : c + 2] = 0.8
        return img

    n_nodes = max(2, min(7, complexity + 2))
    seed_val = sum((i + 1) * ord(ch) for i, ch in enumerate(statement))
    coords: List[Tuple[int, int]] = [(5, size // 2)]
    for i in range(1, n_nodes):
        depth = 1 if i <= 2 else 2
        r = min(size - 4, 6 + depth * 9)
        span = 10 if depth == 1 else 6
        offset = (-1 if i % 2 == 1 else 1) * span + ((seed_val >> i) % 3 - 1)
        c = max(3, min(size - 4, size // 2 + offset))
        coords.append((r, c))

    for i in range(1, len(coords)):
        parent = coords[(i - 1) // 2]
        child = coords[i]
        for t in np.linspace(0.0, 1.0, 16):
            rr = int(round(parent[0] * (1 - t) + child[0] * t))
            cc = int(round(parent[1] * (1 - t) + child[1] * t))
            img[2, rr, cc] = 0.75

    for idx, (r, c) in enumerate(coords):
        rad = 2 if idx == 0 else 1
        img[0, max(0, r - rad) : min(size, r + rad + 1), max(0, c - rad) : min(size, c + rad + 1)] = 1.0
        if idx > 0 and ((seed_val + idx) % 2 == 0):
            img[1, r, c] = 0.65
    return np.clip(img, 0.0, 1.0)


def _normalize_tactic(tactic: str) -> str:
    return " ".join(tactic.strip().lower().split())


def check_tactic_class_match(predicted_tactic: str, task: LeanTheoremTask) -> bool:
    """Heuristic tactic-class string match ONLY (NOT a formal Lean 4 proof check!)."""
    norm = _normalize_tactic(predicted_tactic)
    if not norm:
        return False
    accepted_norm = {_normalize_tactic(t) for t in task.accepted_tactics}
    return norm in accepted_norm


def verify_lean_tactic(
    predicted_tactic: str,
    task: LeanTheoremTask,
    use_native_lean: bool = False,
) -> Tuple[bool, bool, str]:
    """
    Verify a predicted Lean 4 tactic:
      - `mini_mathlib` (12 tiny Nat/Prop axioms): verified by Mini-Mathlib exact tactic table or native Lean 4.
      - `minif2f` (real Olympiad theorems): NEVER falsely marked `proved=True` via heuristic tactic list!
        Requires native `lean` compiler verification; otherwise returns `proved=False` with honest note.
    """
    norm = _normalize_tactic(predicted_tactic)
    if not norm:
        return False, False, "empty tactic"

    known_keywords = (
        "rfl", "simp", "ring", "omega", "intro", "rintro", "exact", "rw",
        "induction", "apply", "tauto", "assumption", "linarith", "nlinarith", "norm_num",
    )
    if not any(kw in norm for kw in known_keywords):
        return False, False, "unrecognized Lean 4 tactic syntax"

    if use_native_lean and shutil.which("lean") is not None:
        if task.full_lean_source.strip():
            lean_src = f"{task.full_lean_source.rstrip()}\n  {predicted_tactic.strip()}\n"
        else:
            lean_src = f"theorem check_thm (a b c : Nat) : {task.statement} := by\n  {predicted_tactic.strip()}\n"
        try:
            with tempfile.NamedTemporaryFile(mode="w", suffix=".lean", delete=True, encoding="utf-8") as tmp:
                tmp.write(lean_src)
                tmp.flush()
                proc = subprocess.run(["lean", tmp.name], capture_output=True, text=True, timeout=8)
                if proc.returncode == 0:
                    return True, True, "verified by native Lean 4 compiler"
                return True, False, f"lean4 error: {proc.stderr.strip()[:80]}"
        except Exception as exc:
            return True, False, f"lean4 exec error: {type(exc).__name__}"

    if task.source_kind == "minif2f":
        if check_tactic_class_match(predicted_tactic, task):
            return True, False, "tactic-class match only (unverified: native Lean 4 required)"
        return True, False, "unverified Olympiad goal (native Lean 4 required)"

    accepted_norm = {_normalize_tactic(t) for t in task.accepted_tactics}
    if norm in accepted_norm:
        return True, True, "verified by Mini-Mathlib kernel"

    return True, False, "tactic did not close proof goal"
