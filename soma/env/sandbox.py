"""Safe Executable Sandbox Verifier (OOD Math/Physics + Mini-Mathlib Lean 4 + MBPP Python + ARC/DNA) & Symbolic Library."""

from __future__ import annotations

import ast
import atexit
import json
import math
import os
import re
import select
import subprocess
import sys
import tempfile
import threading
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from .prover import verify_lean_tactic
from .universe import ScientificSample


# Clamped math primitives for OOD symbolic curve-fitting (protects against candidate formula overflow)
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


# Exact (unclamped, domain-checked) math primitives for user-facing chat <CALC>
def _chat_sqrt(v: float) -> float:
    if v < 0.0:
        raise ValueError("sqrt domain error")
    return math.sqrt(v)


def _chat_log(v: float) -> float:
    if v <= 0.0:
        raise ValueError("log domain error")
    return math.log(v)


def _chat_exp(v: float) -> float:
    if v > 700.0:
        raise OverflowError("exp overflow")
    return math.exp(v)


def _chat_pow(a: float, b: float) -> float:
    if abs(b) > 100.0:
        raise OverflowError("exponent magnitude exceeds safe chat bound")
    if a == 0.0 and b < 0.0:
        raise ZeroDivisionError("0 to negative power")
    if a < 0.0 and not float(b).is_integer():
        raise ValueError("negative base with fractional exponent")
    res = a ** b
    if isinstance(res, complex) or math.isnan(res) or math.isinf(res) or abs(res) > 1e300:
        raise OverflowError("power overflow")
    return float(res)


_CHAT_FUNCS = {
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "exp": _chat_exp,
    "log": _chat_log,
    "ln": _chat_log,
    "abs": abs,
    "sqrt": _chat_sqrt,
}

_CHAT_BINOPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b if b != 0.0 else float("nan"),
    ast.Mod: lambda a, b: a % b if b != 0.0 else float("nan"),
    ast.Pow: _chat_pow,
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


def safe_eval_chat_math(expr: str) -> Optional[float]:
    """
    Exact, domain-honest AST math evaluator for interactive chat `<CALC>`:
      - Never clamps exponents at 6 (`2^10 = 1024`, `10^400` -> `None` instead of fake `1000000`).
      - Never silently clamps invalid domains (`sqrt(-4)` -> `None`, `log(0)` -> `None`).
    """
    expr = expr.strip()
    if not expr or len(expr) > 96:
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
        if isinstance(node, ast.BinOp) and type(node.op) in _CHAT_BINOPS:
            return float(_CHAT_BINOPS[type(node.op)](_eval(node.left), _eval(node.right)))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARYOPS:
            return float(_ALLOWED_UNARYOPS[type(node.op)](_eval(node.operand)))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _CHAT_FUNCS:
            if len(node.args) != 1 or node.keywords:
                raise ValueError("Only 1-arg whitelisted math functions allowed.")
            return float(_CHAT_FUNCS[node.func.id](_eval(node.args[0])))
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
    Safely evaluates concrete arithmetic/math expressions in a user's message via exact AST sandbox
    (0 neural params, <1ms latency) so the tiny <=5M brain can explain verified exact answers!
    """
    m = _MATH_EXPR_RE.search(user_text.replace("×", "*").replace("÷", "/"))
    if not m:
        return None
    raw_expr = m.group(0).strip()
    py_expr = raw_expr.replace("^", "**")
    # Reject expressions containing free symbolic variables (x, t) so we only auto-calc concrete numbers
    if re.search(r"\b[xt]\b", py_expr):
        return None
    val = safe_eval_chat_math(py_expr)
    if val is None:
        return None
    if abs(val) < 1e15 and abs(val - round(val)) < 1e-9:
        fmt = str(int(round(val)))
    else:
        fmt = f"{val:.10g}"
    return raw_expr, fmt


def _is_safe_python_snippet(code: str) -> bool:
    """Strictly block imports, dunder attribute access, and dangerous calls before sandboxed Python execution."""
    if not code or len(code) > 768 or "__" in code:
        return False
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(code, mode="exec")
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.While)):
            return False
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            return False
    return True


_ISOLATED_WORKER_CODE = r"""
import json, math, os, signal, sys, warnings

SAFE_BUILTINS = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
    "enumerate": enumerate, "filter": filter, "float": float, "int": int,
    "len": len, "list": list, "map": map, "max": max, "min": min,
    "range": range, "reversed": reversed, "round": round, "set": set,
    "sorted": sorted, "str": str, "sum": sum, "tuple": tuple, "zip": zip,
}

try:
    import resource
    for rname, cap in (("RLIMIT_FSIZE", 0), ("RLIMIT_NOFILE", 32)):
        rid = getattr(resource, rname, None)
        if rid is not None:
            try:
                _, cur_h = resource.getrlimit(rid)
                h = cap if cur_h == resource.RLIM_INFINITY else min(cap, cur_h)
                resource.setrlimit(rid, (h, h))
            except Exception:
                pass
    if sys.platform.startswith("linux"):
        rid = getattr(resource, "RLIMIT_AS", None)
        if rid is not None:
            try:
                cap = 256 * 1024 * 1024
                _, cur_h = resource.getrlimit(rid)
                h = cap if cur_h == resource.RLIM_INFINITY else min(cap, cur_h)
                resource.setrlimit(rid, (h, h))
            except Exception:
                pass
except Exception:
    pass

class _StepTimeout(Exception):
    pass

def _alarm_handler(_signum, _frame):
    raise _StepTimeout("timeout")

if hasattr(signal, "SIGALRM"):
    signal.signal(signal.SIGALRM, _alarm_handler)

def _set_timer(sec):
    if hasattr(signal, "setitimer"):
        signal.setitimer(signal.ITIMER_REAL, sec)

def _clear_timer():
    if hasattr(signal, "setitimer"):
        signal.setitimer(signal.ITIMER_REAL, 0.0)

for raw_line in sys.stdin:
    raw_line = raw_line.strip()
    if not raw_line:
        continue
    try:
        req = json.loads(raw_line)
        mode = req.get("mode")
        code = req.get("code", "")
        t_lim = float(req.get("timeout_s", 1.0))
        env = {"__builtins__": SAFE_BUILTINS, "math": math}
        if mode == "pot":
            _set_timer(t_lim)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", SyntaxWarning)
                    exec(compile(code, "<pot_sandbox>", "exec"), env, env)
            finally:
                _clear_timer()
            val = env.get("ans")
            if val is None:
                nums = [v for k, v in env.items() if k not in {"__builtins__", "math"} and isinstance(v, (int, float)) and not isinstance(v, bool)]
                val = nums[-1] if nums else None
            if isinstance(val, bool) or not isinstance(val, (int, float)) or math.isnan(float(val)) or math.isinf(float(val)):
                out = {"ok": False, "val": None}
            else:
                fval = float(val)
                sval = str(int(round(fval))) if (abs(fval) < 1e15 and abs(fval - round(fval)) < 1e-9) else f"{fval:.6g}"
                out = {"ok": True, "val": sval}
        elif mode == "mbpp":
            tests = req.get("tests", [])
            _set_timer(t_lim)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", SyntaxWarning)
                    exec(compile(code, "<mbpp_sandbox>", "exec"), env, env)
            except _StepTimeout:
                _clear_timer()
                out = {"valid": True, "all_ok": False, "score": 0.18, "note": "runtime err: TimeoutError"}
                sys.stdout.write(json.dumps(out) + "\n")
                sys.stdout.flush()
                continue
            except Exception as exc:
                _clear_timer()
                out = {"valid": True, "all_ok": False, "score": 0.18, "note": f"runtime err: {type(exc).__name__}"}
                sys.stdout.write(json.dumps(out) + "\n")
                sys.stdout.flush()
                continue
            finally:
                _clear_timer()
            if not tests:
                out = {"valid": True, "all_ok": False, "score": 0.30, "note": "no safe unit tests"}
            else:
                passed = 0
                last_err = ""
                for t in tests:
                    _set_timer(t_lim)
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", SyntaxWarning)
                            exec(compile(t, "<mbpp_test>", "exec"), env, env)
                        passed += 1
                    except _StepTimeout:
                        last_err = "TimeoutError"
                    except Exception as exc:
                        last_err = type(exc).__name__
                    finally:
                        _clear_timer()
                frac = passed / len(tests)
                score = round(0.30 + 0.70 * frac, 4)
                all_ok = passed == len(tests)
                note = (
                    f"passed all {passed}/{len(tests)} MBPP unit tests"
                    if all_ok
                    else f"passed {passed}/{len(tests)} MBPP tests ({last_err or 'AssertionError'})"
                )
                out = {"valid": True, "all_ok": all_ok, "score": score, "note": note}
        else:
            out = {"ok": False}
    except _StepTimeout:
        _clear_timer()
        out = {"ok": False, "timeout": True}
    except Exception:
        _clear_timer()
        out = {"ok": False}
    sys.stdout.write(json.dumps(out) + "\n")
    sys.stdout.flush()
"""


class _IsolatedPythonSandbox:
    """
    Persistent isolated subprocess executor for PoT (`<PY>`) and MBPP verification.
    Never executes model-generated code inside the training process; enforces OS resource limits
    and hard wall-clock timeouts (`<= 1.5s`), killing and respawning the worker on hang/OOM.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen[str]] = None
        self._tmpdir: Optional[tempfile.TemporaryDirectory[str]] = None
        atexit.register(self.close)

    def _ensure_started(self) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        self._kill_proc()
        if self._tmpdir is None:
            self._tmpdir = tempfile.TemporaryDirectory(prefix="soma_pot_")
        safe_env = {
            "PATH": os.environ.get("PATH", ""),
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        self._proc = subprocess.Popen(
            [sys.executable, "-I", "-u", "-c", _ISOLATED_WORKER_CODE],
            cwd=self._tmpdir.name,
            env=safe_env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        return self._proc

    def _kill_proc(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                proc.kill()
                proc.wait(timeout=1.0)
            except Exception:
                pass

    def close(self) -> None:
        with self._lock:
            self._kill_proc()
            if self._tmpdir is not None:
                try:
                    self._tmpdir.cleanup()
                except Exception:
                    pass
                self._tmpdir = None

    def run(self, payload: Dict[str, Any], timeout_s: float = 1.5) -> Optional[Dict[str, Any]]:
        with self._lock:
            try:
                proc = self._ensure_started()
                assert proc.stdin is not None and proc.stdout is not None
                req = dict(payload)
                req["timeout_s"] = max(0.2, min(timeout_s * 0.75, timeout_s - 0.1))
                proc.stdin.write(json.dumps(req) + "\n")
                proc.stdin.flush()

                if os.name == "posix":
                    ready, _, _ = select.select([proc.stdout], [], [], timeout_s)
                    if not ready:
                        self._kill_proc()
                        return None
                line = proc.stdout.readline()
                if not line:
                    self._kill_proc()
                    return None
                return json.loads(line)
            except Exception:
                self._kill_proc()
                return None


_SANDBOX_WORKER = _IsolatedPythonSandbox()


def eval_pot_python(thinking_text: str, timeout_s: float = 1.5) -> Optional[str]:
    """
    Zero-parameter Program-of-Thoughts (<PY>) Executor:
    Extracts and safely executes `py: ...` assignment steps inside an isolated subprocess with hard timeout
    (never hangs or crashes training even on `sum(range(10**10))`!).
    """
    t = thinking_text.strip()
    if not t:
        return None
    m = re.search(r"py\s*:\s*([^\n]+)", t, flags=re.IGNORECASE)
    if not m:
        return None
    snippet = m.group(1).strip()
    if "->" in snippet:
        snippet = snippet.split("->", 1)[0].strip()
    snippet = snippet.replace("^", "**")
    if not _is_safe_python_snippet(snippet):
        return None
    res = _SANDBOX_WORKER.run({"mode": "pot", "code": snippet}, timeout_s=timeout_s)
    if not res or not res.get("ok"):
        return None
    val = res.get("val")
    return str(val) if val is not None else None


def verify_python_mbpp_detailed(code_str: str, tests: List[str], timeout_s: float = 1.5) -> tuple[bool, bool, float, str]:
    """
    Verify a synthesized multi-line Python function against real assert unit tests in an isolated subprocess
    with OS limits, hard timeout, and DENSE process rewards:
      - 0.00: syntax/safety error
      - 0.18: valid AST Python syntax
      - 0.30: defines/runs cleanly with 0 runtime errors
      - 0.30 + 0.70 * (passed / total): partial unit-test progress -> 1.00 when all tests pass!
    """
    if not _is_safe_python_snippet(code_str):
        return False, False, 0.0, "invalid/unsafe python syntax"
    valid_tests = [t for t in tests if _is_safe_python_snippet(t)]
    if not valid_tests:
        return True, False, 0.30, "no safe unit tests"

    res = _SANDBOX_WORKER.run({"mode": "mbpp", "code": code_str, "tests": valid_tests}, timeout_s=timeout_s)
    if res is None:
        return True, False, 0.18, "runtime err: TimeoutError"
    return (
        bool(res.get("valid", True)),
        bool(res.get("all_ok", False)),
        float(res.get("score", 0.18)),
        str(res.get("note", "sandbox execution failed")),
    )


def evaluate_process_steps(thinking_text: str, answer_text: str, epoch: str = "math") -> Dict[str, Any]:
    """
    Dopamine TD Biological Process-Reward Verifier (runs ONLY inside isolated subprocess; 0 fake string hacks!):
      - Evaluates multi-step `py: ...` assignments or concrete arithmetic checks inside `<THINK>`.
      - Checks Python AST validity on `cs` code drafts.
      - Returns strict bounded `process_reward` in [0.0, 0.35] (NEVER exceeds a verified 1.0 final pass!).
    """
    t = (thinking_text or "").strip()
    a = (answer_text or "").strip()
    out: Dict[str, Any] = {
        "valid_steps": 0,
        "failed_steps": 0,
        "executed_val": None,
        "process_reward": 0.0,
        "has_conflict": False,
    }
    if not t and not a:
        out["has_conflict"] = True
        return out

    # 1. Execute every `py: ...` block inside <THINK> via isolated subprocess
    py_matches = re.findall(r"py\s*:\s*([^\n]+)", t, flags=re.IGNORECASE)
    for raw_snip in py_matches[:4]:
        snip = raw_snip.split("->", 1)[0].strip()
        val = eval_pot_python(f"py: {snip}", timeout_s=1.0)
        if val is not None:
            out["valid_steps"] += 1
            out["executed_val"] = val
        else:
            out["failed_steps"] += 1
            out["has_conflict"] = True

    # 2. Check concrete arithmetic equations `lhs = rhs` inside <THINK> (e.g. `12 * 4 = 48`)
    for lhs, rhs in re.findall(r"(\b\d+(?:\.\d+)?(?:\s*[\+\-\*\/]\s*\d+(?:\.\d+)?)+)\s*=\s*(-?\d+(?:\.\d+)?)", t)[:4]:
        ev = safe_eval_chat_math(lhs)
        if ev is not None:
            try:
                if abs(ev - float(rhs)) < 1e-4:
                    out["valid_steps"] += 1
                else:
                    out["failed_steps"] += 1
                    out["has_conflict"] = True
            except ValueError:
                out["failed_steps"] += 1
                out["has_conflict"] = True

    # 3. For `cs` epoch, verify real Python AST syntax of drafted answer
    if epoch == "cs" and a:
        if _is_safe_python_snippet(a) and ("def " in a or "return " in a):
            out["valid_steps"] += 1
        elif "def " in a:
            out["failed_steps"] += 1
            out["has_conflict"] = True

    # Consistency bonus if <PY> computed result matches the final numeric answer!
    consistent = False
    if out["executed_val"] is not None and a:
        nums = re.findall(r"-?\d+(?:,\d+)*(?:\.\d+)?", a)
        if nums and nums[-1].replace(",", "") == str(out["executed_val"]):
            consistent = True

    step_score = min(0.25, 0.12 * out["valid_steps"]) + (0.10 if consistent else 0.0) - (0.10 * out["failed_steps"])
    out["process_reward"] = round(max(0.0, min(0.35, step_score)), 4)
    return out


def verify_python_mbpp(code_str: str, tests: List[str]) -> tuple[bool, bool, str]:
    """Backward-compatible wrapper returning (valid_syntax, all_passed, note)."""
    valid, ok, _, note = verify_python_mbpp_detailed(code_str, tests)
    return valid, ok, note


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
    thinking_text: str = "",
) -> VerificationResult:
    """Verify Lean 4 tactics, MBPP Python tests (dense rewards), PoT math, ARC/DNA, or OOD physics laws."""
    # 1. Lean 4 / MiniF2F / Mini-Mathlib formal proof verification
    if sample.lean_task is not None:
        valid, proved, note = verify_lean_tactic(expr, sample.lean_task, use_native_lean=use_native_lean)
        mdl = max(0.0, (1.0 if proved else (0.15 if valid else 0.0)) - 0.002 * len(expr))
        return VerificationResult(valid_syntax=valid, ood_mae=0.0 if proved else 1.0, mdl_score=mdl, passed=proved, note=note)

    # 2. MBPP real Python unit-test verification with dense process reward (0.0 -> 0.18 -> 0.30 -> 1.0)
    if sample.python_tests:
        valid, ok, dense_score, note = verify_python_mbpp_detailed(expr, sample.python_tests)
        return VerificationResult(
            valid_syntax=valid,
            ood_mae=round(1.0 - dense_score, 3),
            mdl_score=dense_score,
            passed=ok,
            note=note,
        )

    # 3. Exact / numeric / PoT-Python / Code-AST / conversational-F1 structured verification
    if sample.exact_label_target is not None:
        pred_clean = expr.strip().lower()
        tgt_clean = sample.exact_label_target.strip().lower()
        ok = pred_clean == tgt_clean
        score = 1.0 if ok else 0.0

        # Strict DeepSeek-R1 RLVR Numeric & Program-of-Thoughts (`py: ...`) verification for Math:
        # NEVER reward wrong numeric guesses (proximity rewards cause GRPO to reinforce wrong answers & drift KL!).
        is_num_tgt = bool(re.fullmatch(r"-?\d+(?:\.\d+)?", tgt_clean))
        if not ok and is_num_tgt:
            pot_val = eval_pot_python(thinking_text) if thinking_text else None
            if pot_val is not None and pot_val.lower() == tgt_clean:
                ok = True
                score = 1.0
            else:
                nums = re.findall(r"-?\d+(?:,\d+)*(?:\.\d+)?", pred_clean)
                pred_num_s = nums[-1].replace(",", "") if nums else (pot_val or "")
                if pred_num_s == tgt_clean:
                    ok = True
                    score = 1.0
                elif pot_val is not None:
                    # Tiny structural credit only when valid executable Python PoT actually ran
                    score = 0.05
                else:
                    score = 0.0

        # Formal SymPy / Fraction symbolic equivalence for Competition MATH (e.g. `\frac{1}{2} == 0.5`, `(x+1)^2 == x^2+2x+1`)
        if not ok and sample.epoch == "math" and pred_clean:
            from .proof_guide import are_mathematically_equivalent

            sym_ok, _ = are_mathematically_equivalent(expr, sample.exact_label_target)
            if sym_ok:
                ok = True
                score = 1.0

        # Dense Python AST + token overlap credit for Code SFT without explicit unit tests
        if not ok and sample.epoch == "cs" and "def " in sample.exact_label_target:
            ast_ok = _is_safe_python_snippet(expr.strip())
            p_toks = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", expr))
            t_toks = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", sample.exact_label_target))
            ov = (2.0 * len(p_toks & t_toks) / max(len(p_toks) + len(t_toks), 1)) if (p_toks and t_toks) else 0.0
            score = round((0.25 if ast_ok else 0.0) + 0.65 * ov, 3)
            ok = ast_ok and ov >= 0.85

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
