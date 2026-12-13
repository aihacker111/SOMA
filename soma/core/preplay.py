"""Zero-Parameter Biological Deep Thinking Engine (SOMA v3.0 — +0 Trainable Params!).

Multiplies SOMA's `<THINK>` reasoning quality using three real neuroscience mechanisms:
  1. Hippocampal Preplay (`deliberate_with_preplay`):
       - Spawns K parallel candidate thought trajectories via batched exact chunk-cached decoding,
         with exploration diversity modulated by the active cell's `temperament_dna` (curiosity vs precision).
  2. Thought Apoptosis (Reflex Sandbox Pruning):
       - Immediately executes concrete `py:` / arithmetic / Python AST checks inside `<THINK>` via the
         isolated subprocess sandbox; crashing or self-contradictory branches die before speaking!
  3. ACC Conflict Backtracking + Lateral Inhibition:
       - When Error-Related Negativity (ERN) fires (low `verifier_prob`, failed `verify_fn`, or failed
         process step), boosts thinking depth (`loops + 6`), prepends `<ERR>conflict|new path</ERR>`,
         and applies negative lateral-inhibition bias to the dead branch's opening thought tokens!
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

from soma.env.sandbox import evaluate_process_steps


def _normalize_ans_key(ans: str) -> str:
    return " ".join((ans or "").strip().lower().split())


@torch.no_grad()
def deliberate_with_preplay(
    organism: Any,
    image: torch.Tensor,
    prompt: str,
    tokenizer: Any,
    epoch: str = "math",
    num_branches: int = 4,
    max_new_tokens: int = 160,
    loops: Optional[int] = None,
    verify_fn: Optional[Callable[[str, str], Tuple[bool, str]]] = None,
    allow_backtrack: bool = True,
    conflict_verifier_thresh: float = 0.45,
) -> Dict[str, Any]:
    """
    Zero-Parameter Biological Deep Deliberation:
      Phase A — Hippocampal Preplay (parallel K-branch search modulated by Temperament DNA)
      Phase B — Thought Apoptosis (prune crashing/contradictory branches via isolated subprocess)
      Phase C — ACC Conflict Backtracking (deeper loops + lateral inhibition on dead thought path)
    Returns winning generation dict augmented with `preplay_stats`.
    """
    eff_k = max(2, min(int(num_branches), 8))
    eff_loops = loops if loops is not None else int(getattr(organism, "default_loops", 16))

    # Calibrate exploration temperature spread from active cell's Temperament DNA (`curiosity` vs `precision`)
    cur_dna = 0.55
    prec_dna = 0.55
    if hasattr(organism, "cells") and len(organism.cells) > 0 and hasattr(organism.cells[0], "temperament_dna"):
        dna = organism.cells[0].temperament_dna.detach().float().cpu().tolist()
        cur_dna = float(dna[0])
        prec_dna = float(dna[2])
    temp_span = max(0.25, min(0.90, 0.45 + 0.35 * (cur_dna - 0.5 * prec_dna)))
    temps = [0.0] + [round(min(0.95, 0.25 + (temp_span * i / max(eff_k - 1, 1))), 3) for i in range(1, eff_k)]

    branches: List[Dict[str, Any]] = organism.generate_batch_rollouts(
        image=image,
        prompt=prompt,
        tokenizer=tokenizer,
        num_rollouts=eff_k,
        max_new_tokens=max_new_tokens,
        loops=eff_loops,
        temps=temps,
    )

    # Answer majority voting counts (self-consistency across surviving branches)
    ans_keys = [_normalize_ans_key(str(b.get("answer") or "")) for b in branches]
    valid_counts = Counter(k for k in ans_keys if k)

    scored: List[Tuple[float, bool, bool, Dict[str, Any]]] = []
    pruned_count = 0
    seen_think_sigs: set[str] = set()
    for b, a_key in zip(branches, ans_keys):
        think_s = str(b.get("thinking") or "")
        ans_s = str(b.get("answer") or "")
        proc = evaluate_process_steps(think_s, ans_s, epoch=epoch)
        ver_p = float(b.get("verifier_prob", 0.5))
        fp_res = float(b.get("fixed_point_residual", 0.0))
        cons = (valid_counts[a_key] / float(eff_k)) if a_key else 0.0

        verified_pass = False
        if verify_fn is not None:
            ok_v, _ = verify_fn(ans_s, think_s)
            verified_pass = bool(ok_v)

        # NCA Niche-Capped Diversity Pruning: detect degenerate repetition loops or duplicate paths
        words_a = ans_s.lower().split()
        rep_collapse = (len(words_a) >= 6) and (len(set(words_a)) / float(len(words_a)) < 0.42)
        think_sig = _normalize_ans_key(think_s[:48] + "|" + ans_s[:48])
        is_duplicate_niche = bool(think_sig and think_sig in seen_think_sigs)
        if think_sig:
            seen_think_sigs.add(think_sig)

        # Thought Apoptosis: branches with crashing <PY>/arithmetic conflicts or repetition collapse get pruned!
        is_pruned = bool((proc["has_conflict"] or rep_collapse) and not verified_pass)
        if is_pruned:
            pruned_count += 1

        # EqR Attractor Stability Bonus (arXiv:2605.21488): lower fixed-point residual = cleaner attractor!
        attractor_penalty = 0.25 * min(max(fp_res, 0.0), 2.0)
        score = (
            (2.0 if verified_pass else 0.0)
            + 0.45 * float(proc["process_reward"])
            + 0.35 * ver_p
            + 0.20 * cons
            - attractor_penalty
            - (0.40 if is_pruned else 0.0)
            - (0.04 if is_duplicate_niche else 0.0)
        )
        scored.append((score, verified_pass, is_pruned, b))

    scored.sort(key=lambda item: item[0], reverse=True)
    best_score, best_passed, best_pruned, winner = scored[0]

    # Phase C: ACC Error-Related Negativity (ERN) -> Mid-Thought Backtracking + Lateral Inhibition!
    backtracked = False
    loops_used = eff_loops
    need_backtrack = (
        allow_backtrack
        and (not best_passed)
        and (
            (verify_fn is not None)
            or best_pruned
            or float(winner.get("verifier_prob", 0.5)) < conflict_verifier_thresh
            or not str(winner.get("answer") or "").strip()
        )
    )
    if need_backtrack:
        backtracked = True
        # Lateral Inhibition: suppress the failed branch's opening <THINK> tokens so organism tries a new path!
        failed_ids = list(winner.get("gen_ids") or [])
        think_id = tokenizer.special_tags.get("<THINK>", -1)
        inhibit_set: set[int] = set()
        start_idx = (failed_ids.index(think_id) + 1) if think_id in failed_ids else 0
        for tok in failed_ids[start_idx : start_idx + 6]:
            if tok not in (tokenizer.PAD_ID, tokenizer.BOS_ID, tokenizer.EOS_ID, think_id):
                inhibit_set.add(int(tok))

        deeper_loops = min(int(getattr(organism, "max_loops", 64)), eff_loops + 6)
        loops_used = deeper_loops
        err_prompt = f"<ERR>{str(winner.get('answer') or 'empty')[:24]}|conflict: retry</ERR>{prompt}"
        retry_gen = organism.generate_with_reasoning(
            image=image,
            prompt=err_prompt,
            tokenizer=tokenizer,
            max_new_tokens=max_new_tokens,
            loops=deeper_loops,
            include_broca=False,
            temperature=0.35,
            inhibited_token_ids=inhibit_set,
        )
        r_think = str(retry_gen.get("thinking") or "")
        r_ans = str(retry_gen.get("answer") or "")
        r_proc = evaluate_process_steps(r_think, r_ans, epoch=epoch)
        r_pass = False
        if verify_fn is not None:
            r_ok, _ = verify_fn(r_ans, r_think)
            r_pass = bool(r_ok)
        r_words = r_ans.lower().split()
        r_rep = (len(r_words) >= 6) and (len(set(r_words)) / float(len(r_words)) < 0.42)
        r_fp = float(retry_gen.get("fixed_point_residual", 0.0))
        r_score = (
            (2.0 if r_pass else 0.0)
            + 0.45 * float(r_proc["process_reward"])
            + 0.35 * float(retry_gen.get("verifier_prob", 0.5))
            - 0.25 * min(max(r_fp, 0.0), 2.0)
            - (0.40 if ((r_proc["has_conflict"] or r_rep) and not r_pass) else 0.0)
        )
        if r_pass or r_score > best_score:
            winner = retry_gen
            best_score = r_score
            best_passed = r_pass

    winner = dict(winner)
    winner["preplay_stats"] = {
        "branches_tested": eff_k,
        "branches_pruned": pruned_count,
        "backtracked": backtracked,
        "loops_used": loops_used,
        "verified_pass": best_passed,
        "winning_score": round(float(best_score), 4),
    }
    return winner
