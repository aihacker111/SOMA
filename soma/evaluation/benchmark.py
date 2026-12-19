"""Benchmark suite: depth and breadth scaling, harder tasks, lesions, specialization and memory recall."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from ..core import SOMAOrganism
from ..core.generation import generate
from ..corpus.loaders import pad_rows
from ..corpus.sources import synthetic_conversation
from ..corpus.tasks import generate_recall_dialogue, generate_verifiable_task, verify_reasoning_answer
from ..corpus.tokenizer import IGNORE_INDEX, SingleDigitBPETokenizer
from ..training.common import mean
from ..utils import RuntimeDevice, autocast_context

_ANSWER_TOKENS = 96

_PROBES: Dict[str, List[Tuple[str, str]]] = {  # domain -> (context, question)
    "casual_chat": [
        ("", "Hey! How is your weekend going so far?"),
        ("", "What kind of music do you usually enjoy listening to?"),
        ("", "Do you prefer coffee in the morning or tea?"),
        ("", "I just got back from a long walk in the park."),
        ("", "Any fun plans for tonight?"),
    ],
    "empathy_emotion": [
        ("", "I failed my exam today and feel really discouraged."),
        ("", "I am super nervous about my job interview tomorrow."),
        ("", "My close friend moved away and the house feels so quiet."),
        ("", "I finally finished a huge project after months of stress!"),
        ("", "Sometimes I worry that I am falling behind everyone else."),
    ],
    "grounded_ctx": [
        ("Dr. Chen is assigned to Team-A. Team-A uses project code AX-42.", "What is Dr. Chen's project code?"),
        ("Water boils at 100 degrees Celsius at standard sea level.", "At what temperature does water boil?"),
        ("Ms. Novak works at Lab-3. Lab-3 is in Prague.", "Which city is Ms. Novak's lab in?"),
        ("The Orion shuttle launches on Friday at 08:30 UTC.", "When does the Orion shuttle launch?"),
        ("Prof. Patel manages Vault-X. Vault-X stores sample MZ-19.", "Which sample is in Prof. Patel's vault?"),
    ],
    "math_tracking": [
        ("", "Track carefully: a = 4; b = a + 3; c = b * 2. What is c?"),
        ("", "Compute step by step: 17 + 25 - 8 + 14"),
        ("", "Track carefully: a = 9; b = a - 4; c = b * 3; d = c + 5. What is d?"),
        ("", "Compute step by step: 34 - 19 + 28 - 7"),
        ("", "A baker makes 12 loaves each hour for 4 hours and sells 19. How many remain?"),
    ],
    "logic_deduction": [
        ("Alex is tall. Everyone who is tall is fast. Everyone who is fast is brave.", "Is Alex brave? Answer Yes or No."),
        ("Alex is tall. Maya is kind. Everyone who is kind is calm.", "Is Alex calm? Answer Yes or No."),
        ("Nora is bright. Everyone who is bright is wise.", "Is Nora wise? Answer Yes or No."),
        ("Owen is bold. Zara is keen. Everyone who is keen is sharp.", "Is Owen sharp? Answer Yes or No."),
        ("Liam is quick. Everyone who is quick is bold.", "Is Liam bold? Answer Yes or No."),
    ],
}


class Benchmark:
    def __init__(self, model: SOMAOrganism, tokenizer: SingleDigitBPETokenizer, runtime: RuntimeDevice) -> None:
        self.model = model.to(runtime.device).eval()
        self.tokenizer = tokenizer
        self.runtime = runtime

    def _answer(self, prompt: List[int], **kwargs: Any):
        with autocast_context(self.runtime):
            gen = generate(self.model, prompt, max_new_tokens=_ANSWER_TOKENS, temperature=0.0, **kwargs)
        return gen, self.tokenizer.decode(gen.gen_ids, skip_special=False)

    def reasoning_accuracy(
        self, loops: int, num_tasks: int, depth: Tuple[int, int] = (2, 4), breadth: int = 1, seed: int = 123
    ) -> Dict[str, Any]:
        rng = random.Random(seed)
        per_category: Dict[str, List[float]] = {}
        residuals = []
        for _ in range(num_tasks):
            task = generate_verifiable_task(rng, min_depth=depth[0], max_depth=depth[1])
            prompt = self.tokenizer.encode_prompt(task.messages, task.context)
            correct = False  # a task that does not fit the window counts as failed
            if len(prompt) + _ANSWER_TOKENS <= self.model.cfg.max_seq_len:
                gen, text = self._answer(prompt, loops=loops, breadth=breadth)
                correct, _ = verify_reasoning_answer(text, task)
                residuals.append(gen.fp_residual)
            per_category.setdefault(task.category, []).append(float(correct))
        return {
            "loops": loops,
            "breadth": breadth,
            "depth": list(depth),
            "accuracy": round(mean(v for vs in per_category.values() for v in vs), 4),
            "fp_residual": round(mean(residuals), 4),
            "per_category": {k: round(mean(v), 3) for k, v in sorted(per_category.items())},
        }

    def memory_recall(self, num_tasks: int, seed: int = 321) -> Dict[str, float]:
        """Ask about facts stated in an earlier window, with the memory state and, as a control, without it."""
        rng = random.Random(seed)
        hits: Dict[str, List[float]] = {"with_memory": [], "without_memory": []}
        for _ in range(num_tasks):
            dialogue = generate_recall_dialogue(rng)
            past = torch.tensor([self.tokenizer.encode_history(dialogue.past)], device=self.runtime.device)
            with torch.no_grad(), autocast_context(self.runtime):
                state = self.model.encode_memory(past)
            prompt = self.tokenizer.encode_prompt([dialogue.question])
            patterns = [re.compile(rf"\b{re.escape(ans.lower())}\b") for ans in dialogue.answers]
            for name, mem_state in (("with_memory", state), ("without_memory", None)):
                _, text = self._answer(prompt, mem_state=mem_state)
                reply = self.tokenizer.strip_think_tags(text).lower()
                hits[name].append(float(all(p.search(reply) is not None for p in patterns)))
        return {name: round(mean(values), 4) for name, values in hits.items()}

    def temporal_memory(self, num_tasks: int, seed: int = 654) -> Dict[str, float]:
        """Probe Temporal Asymmetric DAM on (1) State Overwrite (`x=old -> x=new`) and (2) Order Recall (`A->B->C`)."""
        rng = random.Random(seed)
        keys = ["alpha", "beta", "gamma", "delta", "omega"]
        events = ["opened the gate", "lit the lantern", "crossed the bridge", "locked the vault", "sent the signal"]
        ow_hits: List[float] = []
        ord_hits: List[float] = []
        for _ in range(num_tasks):
            # 1. State Overwrite across separate encoded past turns
            k_name = rng.choice(keys)
            v_old = rng.randint(10, 49)
            v_new = rng.randint(50, 99)
            t1 = [{"role": "user", "content": f"Remember that {k_name} is currently set to {v_old}."},
                  {"role": "assistant", "content": f"Got it, {k_name} = {v_old}."}]
            t2 = [{"role": "user", "content": "Tell me something unrelated about clouds and trees."},
                  {"role": "assistant", "content": "Clouds drift across the sky over green trees."}]
            t3 = [{"role": "user", "content": f"Update: {k_name} has now been changed to {v_new}."},
                  {"role": "assistant", "content": f"Updated, {k_name} is now {v_new}."}]
            state = None
            for turn in (t1, t2, t3):
                ids = torch.tensor([self.tokenizer.encode_history(turn)], device=self.runtime.device)
                with torch.no_grad(), autocast_context(self.runtime):
                    state = self.model.encode_memory(ids, state)
            q_ow = self.tokenizer.encode_prompt([{"role": "user", "content": f"What is {k_name} now?"}])
            _, text_ow = self._answer(q_ow, mem_state=state)
            reply_ow = self.tokenizer.strip_think_tags(text_ow)
            ow_hits.append(float(re.search(rf"\b{v_new}\b", reply_ow) is not None and re.search(rf"\b{v_old}\b", reply_ow) is None))

            # 2. Temporal Order Recall (A -> B -> C, query successor of B)
            seq = rng.sample(events, 3)
            state_ord = None
            for idx, ev in enumerate(seq):
                turn = [{"role": "user", "content": f"Step {idx + 1}: Mina {ev}."},
                        {"role": "assistant", "content": f"Noted step {idx + 1}."}]
                ids = torch.tensor([self.tokenizer.encode_history(turn)], device=self.runtime.device)
                with torch.no_grad(), autocast_context(self.runtime):
                    state_ord = self.model.encode_memory(ids, state_ord)
            q_ord = self.tokenizer.encode_prompt(
                [{"role": "user", "content": f"What did Mina do right after she {seq[1]}?"}]
            )
            _, text_ord = self._answer(q_ord, mem_state=state_ord)
            reply_ord = self.tokenizer.strip_think_tags(text_ord).lower()
            ord_hits.append(float(seq[2].lower() in reply_ord))
        return {
            "state_overwrite": round(mean(ow_hits), 4),
            "temporal_order": round(mean(ord_hits), 4),
        }

    @torch.no_grad()
    def self_healing(self, seed: int = 77) -> Dict[str, Any]:
        """Loss on generated tasks when one daughter is removed halfway through the loops."""
        rng = random.Random(seed)
        samples = []
        while len(samples) < 16:
            sample = synthetic_conversation(rng, self.tokenizer, self.model.cfg.max_seq_len)
            if sample is not None:
                samples.append(sample)
        inputs = pad_rows([x for x, _ in samples], self.tokenizer.PAD_ID, self.runtime.device)
        targets = pad_rows([y for _, y in samples], IGNORE_INDEX, self.runtime.device)

        def loss(ablate: Sequence[int] = ()) -> float:
            with autocast_context(self.runtime):
                return float(self.model(inputs, target_ids=targets, ablate_cells=ablate).final_lm_loss)

        intact = loss()
        lesions = {f"C{i}": round(loss([i]), 4) for i in range(1, self.model.num_cells)}
        deltas = [v - intact for v in lesions.values()] or [0.0]
        return {
            "intact_loss": round(intact, 4),
            "lesion_loss": lesions,
            "mean_delta": round(mean(deltas), 4),
            "worst_delta": round(max(deltas), 4),
        }

    @torch.no_grad()
    def specialization(self) -> Dict[str, List[float]]:
        """Average vote of each cell per domain. Nothing routes domains to cells explicitly."""
        table = {}
        for domain, probes in _PROBES.items():
            shares = torch.zeros(self.model.num_cells)
            for context, question in probes:
                prompt = self.tokenizer.encode_prompt([{"role": "user", "content": question}], context)
                with autocast_context(self.runtime):
                    out = self.model(torch.tensor([prompt], device=self.runtime.device))
                shares += out.alive_weights[0].float().mean(dim=-1).cpu()
            table[domain] = [round(v, 3) for v in (shares / len(probes)).tolist()]
        return table


def run_benchmark(
    model: SOMAOrganism,
    tokenizer: SingleDigitBPETokenizer,
    runtime: RuntimeDevice,
    num_tasks: int = 40,
    loop_schedule: Sequence[int] = (2, 4, 8, 16),
    out_path: Optional[Path] = None,
) -> Dict[str, Any]:
    bench = Benchmark(model, tokenizer, runtime)
    print(f"\n=== SOMA v8.1 benchmark: {model.count_parameters():,} params, K={model.num_cells} ===", flush=True)
    noise = min(1.0, 1.96 * (0.5 / max(num_tasks, 1)) ** 0.5)  # 95% interval for the difference of two accuracies
    print(f"  {num_tasks} tasks per row: differences below about {noise:.0%} can be chance", flush=True)

    depth = []
    for loops in loop_schedule:
        row = bench.reasoning_accuracy(loops, num_tasks)
        depth.append(row)
        print(f"  [depth]       loops={loops:2d} acc={row['accuracy']:.1%} fp={row['fp_residual']:.4f} {row['per_category']}", flush=True)

    default = model.cfg.default_loops
    breadth = bench.reasoning_accuracy(default, num_tasks, breadth=4)
    print(f"  [breadth]     loops={default} breadth=4 acc={breadth['accuracy']:.1%}", flush=True)

    harder = [bench.reasoning_accuracy(n, num_tasks, depth=(5, 7), seed=456) for n in (min(loop_schedule), max(loop_schedule))]
    print("  [5-7 steps]   " + " | ".join(f"loops={r['loops']} acc={r['accuracy']:.1%}" for r in harder), flush=True)

    recall = bench.memory_recall(num_tasks)
    print(f"  [memory]      recall={recall['with_memory']:.1%} | control without memory={recall['without_memory']:.1%}", flush=True)

    temporal = bench.temporal_memory(num_tasks)
    print(f"  [temporal]    overwrite={temporal['state_overwrite']:.1%} | order={temporal['temporal_order']:.1%}", flush=True)

    healing = bench.self_healing()
    print(f"  [lesion]      intact={healing['intact_loss']:.4f} mean delta={healing['mean_delta']:+.4f} {healing['lesion_loss']}", flush=True)

    table = bench.specialization()
    for domain, shares in table.items():
        print(f"  [cells]       {domain:16s} " + " ".join(f"C{i}:{v:.1%}" for i, v in enumerate(shares)), flush=True)

    report = {
        "parameters": model.parameter_breakdown(),
        "depth_scaling": depth,
        "breadth_scaling": breadth,
        "harder_tasks": harder,
        "memory_recall": recall,
        "temporal_memory": temporal,
        "self_healing": healing,
        "specialization": table,
    }
    if out_path is not None:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"  Saved {out_path}", flush=True)
    return report
