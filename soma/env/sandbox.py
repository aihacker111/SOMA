"""Safe Executable Sandbox Verifier (OOD Math/Physics + Mini-Mathlib Lean 4 + MBPP Python + ARC/DNA) & Symbolic Library."""

from __future__ import annotations

import ast
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

from .prover import verify_lean_tactic
from .universe import ScientificSample


_ALLOWED_FUNCS = {
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "exp": lambda v: math.exp(max(min(v, 20.0), -20.0)),
    "log": lambda v: math.log(max(v, 1e-6)),
    "ln": lambda v: math.log(max(v, 1e-6)),
    "abs": abs,
    "sqrt": lambda v: math.sqrt(max(v, 0.0)),
}

_ALLOWED_BINOPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b if abs(b) > 1e-8 else float("nan"),
    ast.Mod: lambda a, b: a % b if abs(b) > 1e-8 else float("nan"),
    ast.Pow: lambda a, b: a ** max(min(b, 6.0), -6.0),
}

_ALLOWED_UNARYOPS = {
    ast.UAdd: lambda a: +a,
    ast.USub: lambda a: -a,
}

_SAFE_PY_BUILTINS = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "int": int,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "range": range,
    "reversed": reversed,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
}


def safe_eval_expression(expr: str, var_value: float) -> Optional[float]:
    expr = expr.strip()
    if not expr or len(expr) > 72:
        return None
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return None

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id in {"x", "t"}:
            return float(var_value)
        if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
            return float(_ALLOWED_BINOPS[type(node.op)](_eval(node.left), _eval(node.right)))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARYOPS:
            return float(_ALLOWED_UNARYOPS[type(node.op)](_eval(node.operand)))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _ALLOWED_FUNCS:
            if len(node.args) != 1 or node.keywords:
                raise ValueError("Only 1-arg whitelisted math functions allowed.")
            return float(_ALLOWED_FUNCS[node.func.id](_eval(node.args[0])))
        raise ValueError(f"Disallowed AST node: {type(node).__name__}")

    try:
        val = _eval(tree)
        if math.isnan(val) or math.isinf(val):
            return None
        return val
    except Exception:
        return None


_MATH_EXPR_RE = re.compile(
    r"(?:(?:sqrt|sin|cos|tan|exp|log|ln|abs)\s*\([^()]+\)|\([\d.\s\+\-\*\/\^\%]+\)|[\d.]+)(?:\s*[\+\-\*\/\^\%]\s*(?:(?:sqrt|sin|cos|tan|exp|log|ln|abs)\s*\([^()]+\)|\([\d.\s\+\-\*\/\^\%]+\)|[\d.]+))+|(?:sqrt|sin|cos|tan|exp|log|ln|abs)\s*\(\s*-?[\d.]+(?:\s*[\+\-\*\/\^\%]\s*-?[\d.]+)*\s*\)"
)


def try_eval_user_math(user_text: str) -> Optional[tuple[str, str]]:
    """
    Zero-parameter Artificial Life Sandbox Reflex Organ (<CALC>):
    Safely evaluates concrete arithmetic/math expressions in a user's message via AST sandbox
    (0 neural params, <1ms latency) so the tiny 5M brain can explain verified exact answers!
    """
    m = _MATH_EXPR_RE.search(user_text.replace("×", "*").replace("÷", "/"))
    if not m:
        return None
    raw_expr = m.group(0).strip()
    py_expr = raw_expr.replace("^", "**")
    # Reject expressions containing free symbolic variables (x, t) so we only auto-calc concrete numbers
    if re.search(r"\b[xt]\b", py_expr):
        return None
    val = safe_eval_expression(py_expr, var_value=0.0)
    if val is None:
        return None
    if abs(val - round(val)) < 1e-9:
        fmt = str(int(round(val)))
    else:
        fmt = f"{val:.6g}"
    return raw_expr, fmt


def _is_safe_python_snippet(code: str) -> bool:
    """Strictly block imports, dunder attribute access, and dangerous calls before sandboxed MBPP execution."""
    if not code or len(code) > 256 or "__" in code:
        return False
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.While)):
            return False
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            return False
    return True


def verify_python_mbpp(code_str: str, tests: List[str]) -> tuple[bool, bool, str]:
    """Verify a synthesized MBPP Python function against real assert unit tests in a restricted namespace."""
    if not _is_safe_python_snippet(code_str):
        return False, False, "invalid/unsafe python syntax"
    env: Dict[str, object] = {"__builtins__": _SAFE_PY_BUILTINS, "math": math}
    try:
        exec(compile(code_str, "<mbpp_sandbox>", "exec"), env, env)
    except Exception as exc:
        return True, False, f"runtime err: {type(exc).__name__}"

    passed_count = 0
    for t in tests:
        if not _is_safe_python_snippet(t):
            continue
        try:
            exec(compile(t, "<mbpp_test>", "exec"), env, env)
            passed_count += 1
        except Exception:
            return True, False, f"passed {passed_count}/{len(tests)} MBPP unit tests"
    return True, passed_count == len(tests) and passed_count > 0, f"passed all {passed_count}/{len(tests)} MBPP unit tests"


@dataclass
class VerificationResult:
    valid_syntax: bool
    ood_mae: float
    mdl_score: float
    passed: bool
    note: str = ""


def verify_in_sandbox(
    expr: str,
    sample: ScientificSample,
    pass_tol: float = 0.15,
    use_native_lean: bool = False,
) -> VerificationResult:
    """Verify Lean 4 proof tactics, MBPP Python unit tests, ARC/DNA exact targets, or OOD math/physics laws."""
    # 1. Lean 4 / MiniF2F / Mini-Mathlib formal proof verification
    if sample.lean_task is not None:
        valid, proved, note = verify_lean_tactic(expr, sample.lean_task, use_native_lean=use_native_lean)
        mdl = max(0.0, (1.0 if proved else 0.0) - 0.005 * len(expr))
        return VerificationResult(valid_syntax=valid, ood_mae=0.0 if proved else 1.0, mdl_score=mdl, passed=proved, note=note)

    # 2. MBPP real Python unit-test verification
    if sample.python_tests:
        valid, ok, note = verify_python_mbpp(expr, sample.python_tests)
        mdl = max(0.0, (1.0 if ok else 0.0) - 0.003 * len(expr))
        return VerificationResult(valid_syntax=valid, ood_mae=0.0 if ok else 1.0, mdl_score=mdl, passed=ok, note=note)

    # 3. Exact / numeric / conversational-F1 structured label verification (GSM8K / ARC / DNA / SciQ / Chat SFT)
    if sample.exact_label_target is not None:
        pred_clean = expr.strip().lower()
        tgt_clean = sample.exact_label_target.strip().lower()
        ok = pred_clean == tgt_clean
        score = 1.0 if ok else 0.0
        # Numeric extraction for GSM8K math answers (matches final number even inside full prose explanations!)
        if not ok and re.fullmatch(r"-?\d+(?:\.\d+)?", tgt_clean):
            nums = re.findall(r"-?\d+(?:,\d+)*(?:\.\d+)?", pred_clean)
            if nums and nums[-1].replace(",", "") == tgt_clean:
                ok = True
                score = 1.0
        if not ok and sample.epoch == "language":
            p_words = set(w.strip(".,!?;:\"'()") for w in pred_clean.split() if w.strip(".,!?;:\"'()"))
            t_words = set(w.strip(".,!?;:\"'()") for w in tgt_clean.split() if w.strip(".,!?;:\"'()"))
            if len(t_words) >= 3 and p_words:
                overlap = len(p_words & t_words)
                prec = overlap / len(p_words)
                rec = overlap / len(t_words)
                f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
                score = round(f1, 3)
                ok = f1 >= 0.45
        return VerificationResult(
            valid_syntax=bool(pred_clean),
            ood_mae=round(1.0 - score, 3),
            mdl_score=score,
            passed=ok,
            note=f"verified ({sample.source_dataset}, score={score:.2f})" if ok else f"expected '{tgt_clean[:48]}'",
        )

    # 4. Numerical OOD Extrapolation (AI Feynman physics slices / parametric math/physics/bio/CS)
    preds: List[float] = []
    for xv in sample.ood_x:
        yv = safe_eval_expression(expr, xv)
        if yv is None:
            return VerificationResult(valid_syntax=False, ood_mae=1e3, mdl_score=0.0, passed=False, note="syntax/eval error")
        preds.append(yv)

    mae = sum(abs(p - g) for p, g in zip(preds, sample.ood_y)) / max(len(sample.ood_y), 1)
    acc_term = math.exp(-min(mae, 50.0))
    occam_penalty = 0.005 * len(expr)
    mdl_score = max(0.0, acc_term - occam_penalty)
    return VerificationResult(
        valid_syntax=True,
        ood_mae=mae,
        mdl_score=mdl_score,
        passed=(mae <= pass_tol),
        note=f"verified OOD ({sample.source_dataset})" if mae <= pass_tol else "OOD error above tolerance",
    )


@dataclass
class LibraryEntry:
    epoch: str
    expression: str
    best_ood_mae: float
    discoveries: int
    note: str = ""


class SymbolicLibrary:
    """External long-term scientific notebook storing verified laws, Lean 4 proofs & MBPP functions."""

    def __init__(self) -> None:
        self.entries: Dict[str, LibraryEntry] = {}

    def record(self, epoch: str, expr: str, result: VerificationResult, context_label: str = "") -> bool:
        if not result.passed:
            return False
        label = f"{context_label} := {expr.strip()}" if context_label else expr.strip()
        key = f"{epoch}:{label}"
        if key in self.entries:
            ent = self.entries[key]
            ent.discoveries += 1
            ent.best_ood_mae = min(ent.best_ood_mae, result.ood_mae)
            return False
        self.entries[key] = LibraryEntry(
            epoch=epoch,
            expression=label,
            best_ood_mae=round(result.ood_mae, 6),
            discoveries=1,
            note=result.note,
        )
        return True

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = [asdict(v) for v in self.entries.values()]
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "SymbolicLibrary":
        lib = cls()
        if not path.exists():
            return lib
        for row in json.loads(path.read_text(encoding="utf-8")):
            ent = LibraryEntry(
                epoch=str(row["epoch"]),
                expression=str(row["expression"]),
                best_ood_mae=float(row.get("best_ood_mae", 0.0)),
                discoveries=int(row.get("discoveries", 1)),
                note=str(row.get("note", "")),
            )
            lib.entries[f"{ent.epoch}:{ent.expression}"] = ent
        return lib
