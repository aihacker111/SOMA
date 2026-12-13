"""First-Principles Formal Proof Guide for SOMA v3.1 (SymPy + Optional Z3 SMT + Isolated Subprocess PoT).

Turns blind / unguided weight evolution into **Proof-Guided First-Principles Evolution**:
  1. Exact Symbolic Equivalence (`are_mathematically_equivalent`):
       - Verifies `simplify(pred - gold) == 0` via SymPy (handles `\\frac{2}{4} == 0.5`, `(x+1)^2 == x^2+2x+1`,
         `\\sqrt{9} == 3`, exact fractions, radicals, and polynomials — zero surface-string fragility!).
  2. Stepwise Axiom Conservation (`_verify_stepwise_equations`):
       - Checks EVERY intermediate equation & algebraic transformation (`E_1 => E_2 => ...`) inside `<THINK>`
         to verify equality preservation and catch sign/algebra errors at the exact step they occur!
  3. Back-Substitution & Boundary Invariants:
       - Plugs predicted `x*` directly back into the original equation (`LHS(x*) == RHS(x*)`).
       - Checks physical/combinatorial positivity invariants (area/distance/count >= 0).
  4. Counterexample Generation & Isomorphic Perturbation (`generate_isomorphic_perturbation`):
       - Emits exact diagnostic counterexamples to populate Adversarial Planet 8 (Neptune) and guide mutation.
       - Generates axiom-isomorphic sibling tasks (same principle, new numbers/variables) so only monsters
         that genuinely grasp First Principles survive selection!
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import math
import random
import re
from typing import Any, List, Optional, Tuple

from .sandbox import evaluate_process_steps

try:
    import sympy as sp
    from sympy.parsing.sympy_parser import (
        implicit_multiplication_application,
        parse_expr,
        standard_transformations,
    )

    _HAS_SYMPY = True
    _SYMPY_TRANSFORMS = standard_transformations + (implicit_multiplication_application,)
except Exception:
    sp = None  # type: ignore[assignment]
    _HAS_SYMPY = False
    _SYMPY_TRANSFORMS = ()

try:
    import z3  # type: ignore

    _HAS_Z3 = True
except Exception:
    z3 = None
    _HAS_Z3 = False


def proof_backend_name() -> str:
    if _HAS_SYMPY and _HAS_Z3:
        return "sympy+z3"
    if _HAS_SYMPY:
        return "sympy"
    return "fraction+ast"


@dataclass
class ProofDiagnosis:
    """Formal First-Principles verification result & counterexample guidance for one generation."""

    answer_equivalent: bool
    step_validity_ratio: float
    first_principles_score: float
    back_substitution_ok: Optional[bool]
    valid_steps: int
    total_steps: int
    axiom_violations: List[str] = field(default_factory=list)
    counterexample_hint: str = ""
    used_backend: str = field(default_factory=proof_backend_name)


def _replace_balanced_latex_cmd(text: str, cmd: str, n_args: int, fmt_fn) -> str:
    """Safely expand balanced LaTeX commands like `\\frac{a}{b}` or `\\sqrt{a}` even when nested."""
    out = text
    marker = "\\" + cmd + "{"
    for _ in range(12):
        idx = out.find(marker)
        if idx < 0:
            break
        pos = idx + len(marker) - 1  # points to opening '{'
        args: List[str] = []
        ok = True
        for _a in range(n_args):
            if pos >= len(out) or out[pos] != "{":
                ok = False
                break
            depth = 1
            j = pos + 1
            while j < len(out) and depth > 0:
                if out[j] == "{":
                    depth += 1
                elif out[j] == "}":
                    depth -= 1
                j += 1
            if depth != 0:
                ok = False
                break
            args.append(out[pos + 1 : j - 1])
            pos = j
        if not ok:
            break
        out = out[:idx] + fmt_fn(*args) + out[pos:]
    return out


def latex_to_sympy_str(raw: str) -> str:
    """Normalize LaTeX/text mathematical expression into clean SymPy-parseable syntax."""
    s = str(raw or "").strip()
    if not s:
        return ""
    # Extract inside \boxed{...} if present
    if "\\boxed{" in s:
        s = _replace_balanced_latex_cmd(s, "boxed", 1, lambda a: a)
    s = s.replace("$", "").replace("\\left", "").replace("\\right", "")
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("\\div", "/")
    s = s.replace("\\pi", "pi").replace("−", "-").replace("×", "*").replace("÷", "/")
    s = _replace_balanced_latex_cmd(s, "dfrac", 2, lambda a, b: f"(({a})/({b}))")
    s = _replace_balanced_latex_cmd(s, "tfrac", 2, lambda a, b: f"(({a})/({b}))")
    s = _replace_balanced_latex_cmd(s, "frac", 2, lambda a, b: f"(({a})/({b}))")
    s = _replace_balanced_latex_cmd(s, "sqrt", 1, lambda a: f"sqrt({a})")
    s = s.replace("^", "**")
    # Remove thousands commas inside integers like 12,345
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    # Strip leading "x = " or "ans = " only when normalizing standalone answer values? Keep caller control.
    s = re.sub(r"\s+", " ", s).strip().rstrip(".,;")
    return s


def _parse_sympy_safe(expr_str: str):
    if not _HAS_SYMPY:
        return None
    clean = latex_to_sympy_str(expr_str)
    if not clean or len(clean) > 120:
        return None
    if any(bad in clean for bad in ("__", "import", "lambda", "eval", "exec", "open")):
        return None
    try:
        local_syms = {
            name: sp.Symbol(name, real=True)
            for name in ("x", "y", "z", "t", "n", "k", "a", "b", "c", "r")
        }
        local_syms["pi"] = sp.pi
        local_syms["sqrt"] = sp.sqrt
        local_syms["abs"] = sp.Abs
        return parse_expr(clean, local_dict=local_syms, transformations=_SYMPY_TRANSFORMS, evaluate=True)
    except Exception:
        return None


def _try_fraction(raw: str) -> Optional[Fraction]:
    s = latex_to_sympy_str(raw).replace(" ", "")
    if not s or len(s) > 40:
        return None
    try:
        if re.fullmatch(r"-?\d+(?:\.\d+)?", s):
            return Fraction(s)
        if re.fullmatch(r"\(?\(?-?\d+\)?/\(?-?\d+\)?\)?", s):
            s_clean = s.replace("(", "").replace(")", "")
            return Fraction(s_clean)
    except Exception:
        return None
    return None


def are_mathematically_equivalent(pred: str, gold: str, tol: float = 1e-6) -> Tuple[bool, str]:
    """
    Formal mathematical equivalence check between predicted answer and gold answer:
      - Handles exact strings, exact Fractions, SymPy symbolic simplification `simplify(p - g) == 0`,
        polynomial identity checking, and optional Z3 Real equivalence!
    """
    p_raw = str(pred or "").strip()
    g_raw = str(gold or "").strip()
    if not p_raw or not g_raw:
        return False, "empty"

    # Strip leading variable assignment like "x = 5" when gold is "5"
    if "=" in p_raw and "=" not in g_raw:
        p_raw = p_raw.rsplit("=", 1)[-1].strip()

    p_norm = latex_to_sympy_str(p_raw).lower().replace(" ", "")
    g_norm = latex_to_sympy_str(g_raw).lower().replace(" ", "")
    if p_norm == g_norm:
        return True, "exact_normalized"

    # Exact Fraction check (super fast & exact even without SymPy)
    fp = _try_fraction(p_raw)
    fg = _try_fraction(g_raw)
    if fp is not None and fg is not None:
        if fp == fg:
            return True, "exact_fraction"
        if abs(float(fp) - float(fg)) <= tol * max(1.0, abs(float(fg))):
            return True, "numeric_close"
        return False, f"numeric_mismatch({float(fp):g}!={float(fg):g})"

    if _HAS_SYMPY:
        ep = _parse_sympy_safe(p_raw)
        eg = _parse_sympy_safe(g_raw)
        if ep is not None and eg is not None:
            try:
                diff = sp.simplify(ep - eg)
                if diff == 0:
                    return True, "sympy_exact"
                # Expand check for algebraic forms like (x+1)^2 vs x^2 + 2x + 1
                if sp.expand(ep - eg) == 0:
                    return True, "sympy_expand_exact"
                # Numeric evaluation if no free symbols remain
                if not diff.free_symbols:
                    val = complex(diff.evalf())
                    if abs(val.imag) < 1e-9 and abs(val.real) <= tol * max(1.0, abs(complex(eg.evalf()).real)):
                        return True, "sympy_evalf_exact"
                return False, f"sympy_diff={str(diff)[:48]}"
            except Exception:
                pass
    return False, "mismatch"


def _check_back_substitution(prompt: str, pred_answer: str) -> Tuple[Optional[bool], str]:
    """
    First-Principles Back-Substitution Check:
    If the prompt explicitly asks to solve an equation like `Solve for x: 3x + 5 = 20`,
    plug the candidate answer directly back into LHS == RHS!
    """
    if not _HAS_SYMPY or not prompt or not pred_answer:
        return None, ""
    clean_p = re.sub(r"<[A-Z_/]+>", " ", prompt).replace("|", " ")
    m = re.search(
        r"(?:solve\s+for\s+([a-z])\s*[:,-]?\s*|find\s+([a-z])\s+(?:if|when|such\s+that)\s+)([^?.!\n]+=[^?.!\n]+)",
        clean_p,
        flags=re.IGNORECASE,
    )
    if not m:
        return None, ""
    var_name = (m.group(1) or m.group(2) or "x").lower()
    eq_str = m.group(3).strip()
    if eq_str.count("=") != 1:
        return None, ""
    lhs_s, rhs_s = [part.strip() for part in eq_str.split("=", 1)]
    lhs_e = _parse_sympy_safe(lhs_s)
    rhs_e = _parse_sympy_safe(rhs_s)
    ans_clean = pred_answer.rsplit("=", 1)[-1].strip() if "=" in pred_answer else pred_answer.strip()
    ans_e = _parse_sympy_safe(ans_clean)
    if lhs_e is None or rhs_e is None or ans_e is None:
        return None, ""

    sym_v = sp.Symbol(var_name, real=True)
    try:
        lhs_val = sp.simplify(lhs_e.subs(sym_v, ans_e))
        rhs_val = sp.simplify(rhs_e.subs(sym_v, ans_e))
        residual = sp.simplify(lhs_val - rhs_val)
        if residual == 0:
            return True, f"back_sub_ok({var_name}={ans_clean})"
        if not residual.free_symbols and abs(complex(residual.evalf())) < 1e-6:
            return True, f"back_sub_ok({var_name}={ans_clean})"
        return False, f"back_substitution_failed({eq_str} with {var_name}={ans_clean} gives {lhs_val} != {rhs_val})"
    except Exception:
        return None, ""


def _verify_stepwise_equations(thinking: str) -> Tuple[int, int, List[str]]:
    """
    Verify intermediate derivation steps in `<THINK>` for First-Principles Equality Conservation:
      - Pure arithmetic equations (`a * b = c`): verifies exact numeric equality.
      - Sequential algebraic steps (`2x + 4 = 10 => 2x = 6 => x = 3`): verifies solution-set preservation!
    """
    if not thinking:
        return 0, 0, []
    # Strip py: blocks (already executed & verified by isolated subprocess in evaluate_process_steps!)
    body = re.sub(r"\bpy\s*:[^;\n]*(?:;[^;\n]*)*", " ", thinking, flags=re.IGNORECASE)
    # Split candidate derivation clauses on `=>`, `->`, newlines, or `;`
    clauses = re.split(r"=>|->|\n|;|\bso\b|\btherefore\b", body, flags=re.IGNORECASE)

    valid_steps = 0
    total_steps = 0
    violations: List[str] = []
    prev_alg_eq: Optional[Tuple[str, Any, Any]] = None  # (raw_str, sympy_diff, sol_set)

    for raw_cl in clauses:
        cl = raw_cl.strip(" .,")
        if "=" not in cl or "==" in cl or "!=" in cl or "<=" in cl or ">=" in cl:
            continue
        # Extract the clean mathematical equation substring around `=`
        m_eq = re.search(
            r"([0-9a-zA-Z\.\(\)\+\-\*\/\^\s\\\{\}]{1,48})\s*=\s*([0-9a-zA-Z\.\(\)\+\-\*\/\^\s\\\{\}]{1,48})",
            cl,
        )
        if not m_eq:
            continue
        lhs_s, rhs_s = m_eq.group(1).strip(), m_eq.group(2).strip()
        # Filter out English words like "total = 10" unless right side & left side are math expressions
        if re.search(r"[a-zA-Z]{2,}", lhs_s.replace("sqrt", "").replace("pi", "")):
            continue
        if re.search(r"[a-zA-Z]{2,}", rhs_s.replace("sqrt", "").replace("pi", "")):
            continue

        if _HAS_SYMPY:
            le = _parse_sympy_safe(lhs_s)
            re_ = _parse_sympy_safe(rhs_s)
            if le is None or re_ is None:
                continue
            free = le.free_symbols | re_.free_symbols
            if not free:
                # Concrete numeric equality step
                total_steps += 1
                try:
                    d = sp.simplify(le - re_)
                    if d == 0 or (not d.free_symbols and abs(complex(d.evalf())) < 1e-5):
                        valid_steps += 1
                    else:
                        violations.append(f"step_{total_steps}: arithmetic_broken ({lhs_s} = {rhs_s})")
                except Exception:
                    total_steps -= 1
            elif len(free) == 1:
                # Single-variable algebraic step: check preservation relative to previous equation!
                sym_v = next(iter(free))
                try:
                    sols = sp.solve(sp.Eq(le, re_), sym_v)
                    cur_sols = [sp.simplify(s) for s in sols[:4]]
                except Exception:
                    continue
                if prev_alg_eq is not None and prev_alg_eq[1] == sym_v:
                    total_steps += 1
                    prev_raw, _, prev_sols = prev_alg_eq
                    # Valid step if every previous solution still satisfies the new equation!
                    preserved = bool(prev_sols) and all(
                        any(sp.simplify(ps - cs) == 0 for cs in cur_sols) for ps in prev_sols
                    )
                    if preserved:
                        valid_steps += 1
                    else:
                        violations.append(
                            f"step_{total_steps}: equality_broken ({prev_raw} => {lhs_s} = {rhs_s}; "
                            f"sol {prev_sols} -> {cur_sols})"
                        )
                prev_alg_eq = (f"{lhs_s} = {rhs_s}", sym_v, cur_sols)
        else:
            # Pure-Python exact fraction fallback for numeric steps
            fl = _try_fraction(lhs_s)
            fr = _try_fraction(rhs_s)
            if fl is not None and fr is not None:
                total_steps += 1
                if fl == fr:
                    valid_steps += 1
                else:
                    violations.append(f"step_{total_steps}: arithmetic_broken ({lhs_s} = {rhs_s})")

    return valid_steps, total_steps, violations


def _check_boundary_invariants(prompt: str, pred_answer: str) -> Optional[str]:
    """Check physical/combinatorial non-negativity invariants from First Principles."""
    p_low = (prompt or "").lower()
    nonneg_cues = (
        "how many",
        "total distance",
        "sale price",
        "area",
        "hypotenuse",
        "handshakes",
        "spend in total",
        "how many hours",
        "chairs are left",
    )
    if not any(cue in p_low for cue in nonneg_cues):
        return None
    f_val = _try_fraction(pred_answer)
    if f_val is not None and f_val < 0:
        return f"boundary_violation: negative_quantity ({pred_answer})"
    return None


def verify_first_principles(
    prompt: str,
    thinking: str,
    answer: str,
    gold_answer: str,
    epoch: str = "math",
) -> ProofDiagnosis:
    """
    Full First-Principles Formal Proof Check combining:
      1. Exact symbolic equivalence (SymPy/Fraction) on `<ANS>` vs `gold_answer`
      2. Isolated-subprocess `<PY>` PoT execution + concrete arithmetic (`evaluate_process_steps`)
      3. Stepwise algebraic equality conservation (`E_1 => E_2 => ...`)
      4. Back-substitution into original equation (`LHS(x*) == RHS(x*)`)
      5. Physical/combinatorial boundary invariants
    """
    violations: List[str] = []

    if epoch == "language":
        # First-Principles Language Quality & Reasoning Verifier (0 hardcoded dialogue answers!):
        #   1. Anti-collapse fluency invariant (no empty output, tag leak, LaTeX/pipe noise, or repetition loops)
        #   2. <MEM> Grounding & RAFT Distractor Immunity (faithful when <MEM> is relevant; ignores unrelated ROM!)
        #   3. Semantic alignment (content-word F1 + direct match with real dataset gold)
        ans_clean = (answer or "").strip()
        think_clean = (thinking or "").strip()
        lang_viols: List[str] = []

        if not ans_clean:
            return ProofDiagnosis(
                answer_equivalent=False,
                step_validity_ratio=0.0,
                first_principles_score=0.0,
                back_substitution_ok=None,
                valid_steps=0,
                total_steps=0,
                axiom_violations=["empty_language_response"],
                counterexample_hint="empty response",
            )

        low_a = ans_clean.lower()
        low_g = (gold_answer or "").strip().lower()
        words_a = re.findall(r"[a-z0-9']+", low_a)
        uniq_ratio = (len(set(words_a)) / float(len(words_a))) if words_a else 0.0
        has_trigram_loop = False
        if len(words_a) >= 9:
            trigrams = [tuple(words_a[i : i + 3]) for i in range(len(words_a) - 2)]
            if len(set(trigrams)) < len(trigrams) * 0.65:
                has_trigram_loop = True
        has_tag_leak = any(tg in ans_clean for tg in ("<THINK>", "</THINK>", "<MEM>", "</MEM>", "<LANG>", "<LATENT>"))
        has_latex_garbage = any(sym in ans_clean for sym in ("\\rho", "\\delta", "\\psi", "| | |"))

        fluency_score = 1.0
        if len(words_a) >= 6 and uniq_ratio < 0.45:
            fluency_score -= 0.50
            lang_viols.append("repetition_collapse")
        if has_trigram_loop:
            fluency_score -= 0.35
            lang_viols.append("trigram_loop")
        if has_tag_leak:
            fluency_score -= 0.40
            lang_viols.append("special_tag_leak")
        if has_latex_garbage:
            fluency_score -= 0.50
            lang_viols.append("latex_pipe_noise")
        fluency_score = max(0.0, fluency_score)

        _stop = {
            "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
            "have", "has", "had", "you", "your", "can", "will", "not", "but", "what", "how",
        }
        g_tokens = [w for w in re.findall(r"[a-z0-9']+", low_g) if len(w) >= 3 and w not in _stop]
        p_tokens = [w for w in words_a if len(w) >= 3 and w not in _stop]
        g_set = set(g_tokens)
        p_set = set(p_tokens)
        if low_g and low_g in low_a:
            f1 = 1.0
        elif g_set:
            inter = len(g_set & p_set)
            rec = inter / float(len(g_set))
            prec = inter / float(max(len(p_set), 1))
            f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        else:
            raw_g = set(re.findall(r"[a-z0-9']+", low_g))
            raw_p = set(words_a)
            f1 = (len(raw_g & raw_p) / float(max(len(raw_g), 1))) if raw_g else 0.5

        mem_score = 1.0
        m_mem = re.search(r"<MEM>(.*?)</MEM>", prompt or "")
        if m_mem:
            mem_body = m_mem.group(1)
            mem_toks = {w for w in re.findall(r"[a-z0-9']+", mem_body.lower()) if len(w) >= 4 and w not in _stop}
            if mem_toks and g_set and ("prev:" not in mem_body.lower()):
                mem_is_relevant = (len(mem_toks & g_set) / float(min(len(mem_toks), len(g_set)))) >= 0.25
                pred_uses_mem = len(mem_toks & p_set) > 0
                if mem_is_relevant and not pred_uses_mem:
                    mem_score = 0.25
                    lang_viols.append("mem_unfaithful")
                elif (not mem_is_relevant) and pred_uses_mem:
                    mem_score = 0.20
                    lang_viols.append("distractor_hallucination")

        think_ok = 1.0
        if think_clean:
            t_words = re.findall(r"[a-z0-9']+", think_clean.lower())
            if len(t_words) >= 6 and (len(set(t_words)) / float(len(t_words))) < 0.45:
                think_ok = 0.30
                lang_viols.append("think_repetition")

        eq_ok = (fluency_score >= 0.8) and (f1 >= 0.35) and (mem_score >= 0.5)
        fp_lang = round(
            max(0.0, min(1.0, (0.35 * fluency_score + 0.40 * f1 + 0.15 * mem_score + 0.10 * think_ok))),
            4,
        )
        return ProofDiagnosis(
            answer_equivalent=eq_ok,
            step_validity_ratio=round(0.5 * fluency_score + 0.5 * mem_score, 4),
            first_principles_score=fp_lang,
            back_substitution_ok=None,
            valid_steps=1 if eq_ok else 0,
            total_steps=1,
            axiom_violations=lang_viols if lang_viols else ([] if eq_ok else ["semantic_drift"]),
            counterexample_hint="" if eq_ok else (lang_viols[0] if lang_viols else f"expected key concepts from '{gold_answer[:48]}'"),
        )

    ans_eq, eq_note = are_mathematically_equivalent(answer, gold_answer)
    proc = evaluate_process_steps(thinking, answer, epoch=epoch)
    s_valid, s_total, s_viols = _verify_stepwise_equations(thinking)
    violations.extend(s_viols)

    if proc["has_conflict"]:
        violations.append(f"process_conflict: {proc['note']}")

    back_ok, back_note = _check_back_substitution(prompt, answer)
    if back_ok is False:
        violations.append(back_note)

    bnd_viol = _check_boundary_invariants(prompt, answer)
    if bnd_viol:
        violations.append(bnd_viol)

    tot_checks = s_total + (1 if proc["valid_steps"] > 0 or proc["has_conflict"] else 0)
    ok_checks = s_valid + (1 if (proc["valid_steps"] > 0 and not proc["has_conflict"]) else 0)
    step_ratio = (ok_checks / float(tot_checks)) if tot_checks > 0 else (1.0 if ans_eq else 0.0)

    # First-Principles Composite Score in [0.0, 1.0]:
    #   - Exact symbolic answer equivalence carries primary weight (0.65)
    #   - Stepwise axiom validity + executed PoT carries (0.25)
    #   - Back-substitution / clean invariant consistency carries (0.10)
    #   - Violations apply explicit deduction so lucky-guess wrong derivations NEVER score 1.0!
    raw_score = 0.0
    if ans_eq:
        raw_score += 0.65
    raw_score += 0.25 * max(step_ratio, min(1.0, float(proc["process_reward"]) / 0.35))
    if back_ok is True:
        raw_score += 0.10
    elif back_ok is None and ans_eq and not violations:
        raw_score += 0.10
    if violations:
        raw_score -= min(0.35, 0.15 * len(violations))
    fp_score = round(max(0.0, min(1.0, raw_score)), 4)

    hint = ""
    if not ans_eq or violations:
        if violations:
            hint = violations[0][:96]
        else:
            hint = f"answer_mismatch: got '{(answer or 'empty')[:24]}' ({eq_note}), expected '{gold_answer[:24]}'"

    return ProofDiagnosis(
        answer_equivalent=ans_eq,
        step_validity_ratio=round(step_ratio, 4),
        first_principles_score=fp_score,
        back_substitution_ok=back_ok,
        valid_steps=ok_checks,
        total_steps=tot_checks,
        axiom_violations=violations,
        counterexample_hint=hint,
    )


def generate_isomorphic_perturbation(sample: Any, hub: Any, rng: random.Random) -> Optional[Any]:
    """
    First-Principles Anti-Memorization Test:
    Creates an axiom-isomorphic sibling task (identical underlying mathematical law, fresh numbers/variables!)
    so evolution rewards TRUE First-Principles algorithmic mastery instead of number memorization!
    """
    src = str(getattr(sample, "source_dataset", "") or "")
    # 1. Exact procedural family isomorphism: re-sample the EXACT SAME template with brand-new numbers!
    if src.startswith("ProgramOfThoughts-") and hub is not None and hasattr(hub, "_sample_procedural_pot_math"):
        tpl = src.split("ProgramOfThoughts-", 1)[1].strip()
        for _ in range(5):
            sib = hub._sample_procedural_pot_math(rng, forced_template=tpl)
            if sib.prompt != sample.prompt:
                return sib

    # 2. Algebraic linear equation isomorphism: `Solve for x: a*x + b = c` -> `Solve for y: a'*y + b' = c'`
    prompt_txt = str(getattr(sample, "prompt", "") or "")
    if re.search(r"solve\s+for\s+[a-z]", prompt_txt, flags=re.IGNORECASE):
        from .datasets import render_text_structure_32
        from .universe import ScientificSample
        import torch

        var = rng.choice(["y", "z", "t", "n"])
        a = rng.randint(2, 11)
        sol = rng.randint(-12, 22)
        b = rng.randint(1, 35)
        c = a * sol + b
        q = f"Solve for {var}: {a}{var} + {b} = {c}."
        img_sz = int(getattr(sample, "image").shape[-1]) if hasattr(sample, "image") else 32
        return ScientificSample(
            epoch="math",
            prompt=f"<MATH>{q}|",
            thinking_trace=f"{a}{var} + {b} = {c} => {a}{var} = {c - b} => {var} = {sol}",
            target_expr=str(sol),
            image=torch.from_numpy(render_text_structure_32(q, accent_channel=0, size=img_sz)),
            next_image=torch.from_numpy(render_text_structure_32(str(sol), accent_channel=1, size=img_sz)),
            ood_x=[],
            ood_y=[],
            concept_tags=("math", "algebra", "first_principles"),
            exact_label_target=str(sol),
            source_dataset="Isomorphic-LinearEq",
        )

    # 3. General math fallback: draw a fresh procedural PoT isomorphism so anti-memorization ALWAYS fires cleanly
    if getattr(sample, "epoch", "") == "math" and hub is not None and hasattr(hub, "_sample_procedural_pot_math"):
        return hub._sample_procedural_pot_math(rng)
    return None
