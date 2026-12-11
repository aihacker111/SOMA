"""Shared Hippocampus Thought Pool:
  - Stores sandbox-verified <THINK> reasoning traces from any cell
  - Enables Cross-Cell Thought Retrieval (<MEM>...</MEM>) via JEPA latent + FSQ similarity
  - Supplies Sleep STaR / Horizontal Thought Replay batches to distill verified thinking across cells
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from soma.core.tokenizer import SymbolTokenizer

_HIPPO_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_HIPPO_STOPWORDS = {
    "a", "about", "an", "and", "are", "as", "at", "be", "by", "can", "could",
    "day", "did", "do", "does", "explain", "for", "from", "get", "give", "had",
    "has", "have", "hello", "help", "hey", "hi", "how", "i", "if", "in", "into",
    "is", "it", "its", "just", "know", "like", "make", "me", "more", "my", "no",
    "not", "of", "ok", "on", "or", "please", "say", "show", "so", "some", "tell",
    "than", "that", "the", "their", "them", "then", "there", "these", "they",
    "this", "to", "today", "us", "was", "we", "were", "what", "when", "where",
    "which", "who", "why", "will", "with", "would", "yes", "you", "your",
}


def _hippo_content_words(text: str) -> set[str]:
    return {t for t in _HIPPO_TOKEN_RE.findall(text.lower()) if len(t) >= 3 and t not in _HIPPO_STOPWORDS}


@dataclass
class ThoughtMemory:
    epoch: str
    source_cell: int
    prompt: str
    thinking_trace: str
    answer: str
    fsq_symbols: List[int]
    jepa_vec: List[float]
    concept_tags: List[str] = field(default_factory=list)
    times_reused: int = 0
    # In-RAM tensors kept only during live training for Sleep STaR / Horizontal Replay
    image: Optional[torch.Tensor] = field(default=None, repr=False)
    next_image: Optional[torch.Tensor] = field(default=None, repr=False)

    def compact_hint(self, max_chars: int = 28) -> str:
        """Compact thought hint injected into <MEM>...</MEM> for neighboring cells."""
        body = f"{self.thinking_trace[:16]}=>{self.answer[:10]}" if self.thinking_trace else self.answer[:24]
        return body[:max_chars]


class SharedHippocampus:
    """
    Collective reasoning memory shared by all cells in an EvoOrganism.
    Strictly admits ONLY sandbox/Lean-4 verified thoughts to prevent self-reinforcing hallucination.
    """

    def __init__(self, max_memories: int = 256) -> None:
        self.max_memories = max_memories
        self.memories: List[ThoughtMemory] = []

    def __len__(self) -> int:
        return len(self.memories)

    def add_verified_thought(
        self,
        epoch: str,
        source_cell: int,
        prompt: str,
        thinking_trace: str,
        answer: str,
        fsq_symbols: Optional[Sequence[int]],
        jepa_vec: torch.Tensor,
        concept_tags: Sequence[str] = (),
        image: Optional[torch.Tensor] = None,
        next_image: Optional[torch.Tensor] = None,
    ) -> bool:
        """Record a verified <THINK> + <ANS> episode; deduplicates by (epoch, prompt, answer)."""
        clean_ans = answer.strip()
        if not clean_ans:
            return False
        vec_list = jepa_vec.detach().cpu().float().tolist()
        syms = [int(s) for s in fsq_symbols] if fsq_symbols else []

        for mem in self.memories:
            if mem.epoch == epoch and mem.prompt == prompt and mem.answer == clean_ans:
                # Refresh with richer thinking trace if available
                if len(thinking_trace) > len(mem.thinking_trace):
                    mem.thinking_trace = thinking_trace
                if image is not None:
                    mem.image = image.detach().cpu()
                    mem.next_image = next_image.detach().cpu() if next_image is not None else None
                return False

        self.memories.append(
            ThoughtMemory(
                epoch=epoch,
                source_cell=source_cell,
                prompt=prompt,
                thinking_trace=thinking_trace.strip(),
                answer=clean_ans,
                fsq_symbols=syms,
                jepa_vec=vec_list,
                concept_tags=list(concept_tags),
                image=image.detach().cpu() if image is not None else None,
                next_image=next_image.detach().cpu() if next_image is not None else None,
            )
        )
        if len(self.memories) > self.max_memories:
            # Evict least-reused oldest entry
            evict_idx = min(range(len(self.memories) - 1), key=lambda i: self.memories[i].times_reused)
            self.memories.pop(evict_idx)
        return True

    def retrieve_hint(
        self,
        query_jepa: torch.Tensor,
        query_fsq: Optional[Sequence[int]] = None,
        prefer_other_cell: Optional[int] = None,
        query_text: Optional[str] = None,
        min_score: float = 0.65,
    ) -> Tuple[str, Optional[ThoughtMemory]]:
        """
        Retrieve the most relevant verified <THINK> memory from surrounding cells (or self)
        using cosine similarity on JEPA visual intuition + FSQ symbol overlap (+ lexical check for text chat).
        """
        if not self.memories:
            return "", None

        q = query_jepa.detach().cpu().float()
        q_norm = F.normalize(q.unsqueeze(0), dim=-1)
        q_set = set(int(s) for s in query_fsq) if query_fsq else set()
        q_words = _hippo_content_words(query_text) if query_text else set()
        # If a text query has NO content words (e.g. "hi", "how are you"), never inject arbitrary old task memories!
        if query_text is not None and not q_words:
            return "", None

        best_mem: Optional[ThoughtMemory] = None
        best_score = -1e9

        for mem in self.memories:
            # Require genuine content-word overlap (stopwords stripped so "explain about cosine" NEVER matches "explain parabola"!)
            if q_words:
                mem_clean = mem.prompt.replace("<LANG>", " ").replace("<MATH>", " ").replace("<CS>", " ").replace("|", " ")
                mem_words = _hippo_content_words(mem_clean)
                if not (q_words & mem_words):
                    continue

            m_vec = torch.tensor(mem.jepa_vec, dtype=torch.float32).unsqueeze(0)
            cos_sim = float(F.cosine_similarity(q_norm, F.normalize(m_vec, dim=-1)).item())

            if q_set and mem.fsq_symbols:
                m_set = set(mem.fsq_symbols)
                jaccard = len(q_set & m_set) / max(len(q_set | m_set), 1)
            else:
                jaccard = 0.0

            # Small bonus for cross-cell knowledge transfer (horizontal thought sharing)
            cross_bonus = 0.05 if (prefer_other_cell is not None and mem.source_cell != prefer_other_cell) else 0.0
            score = (0.70 * cos_sim + 0.30 * jaccard + cross_bonus) if q_set else (cos_sim + cross_bonus)
            if score > best_score:
                best_score = score
                best_mem = mem

        if best_mem is None or best_score < min_score:
            return "", None
        best_mem.times_reused += 1
        return best_mem.compact_hint(), best_mem

    def sample_replay_batch(
        self,
        batch_size: int,
        tokenizer: SymbolTokenizer,
        max_seq_len: int,
        rng: random.Random,
    ) -> Optional[Dict[str, torch.Tensor]]:
        """Sample verified <THINK> episodes with stored images for Sleep STaR / Horizontal Thought Replay."""
        trainable = [m for m in self.memories if m.image is not None and m.next_image is not None]
        if not trainable:
            return None

        chosen = [rng.choice(trainable) for _ in range(min(batch_size, max(len(trainable), 4)))]
        images = torch.stack([m.image for m in chosen], dim=0)  # type: ignore[arg-type]
        next_images = torch.stack([m.next_image for m in chosen], dim=0)  # type: ignore[arg-type]

        input_ids_list: List[List[int]] = []
        target_ids_list: List[List[int]] = []
        for m in chosen:
            think = m.thinking_trace if m.thinking_trace else "verified pattern"
            target_str = f"<THINK>{think}</THINK><ANS>{m.answer}</ANS>"
            full = tokenizer.encode(m.prompt + target_str, max_len=max_seq_len, add_bos=True, add_eos=True)
            prompt_only = tokenizer.encode(m.prompt, max_len=max_seq_len, add_bos=True, add_eos=False)
            prompt_len = sum(1 for tok in prompt_only if tok != tokenizer.PAD_ID)

            inp = full[:-1]
            tgt = full[1:]
            masked = [(-100 if (pos < max(prompt_len - 1, 0) or tok == tokenizer.PAD_ID) else tok) for pos, tok in enumerate(tgt)]
            input_ids_list.append(inp)
            target_ids_list.append(masked)

        return {
            "images": images,
            "next_images": next_images,
            "input_ids": torch.tensor(input_ids_list, dtype=torch.long),
            "target_ids": torch.tensor(target_ids_list, dtype=torch.long),
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = [
            {
                "epoch": m.epoch,
                "source_cell": m.source_cell,
                "prompt": m.prompt,
                "thinking_trace": m.thinking_trace,
                "answer": m.answer,
                "fsq_symbols": m.fsq_symbols,
                "jepa_vec": [round(v, 5) for v in m.jepa_vec],
                "concept_tags": m.concept_tags,
                "times_reused": m.times_reused,
            }
            for m in self.memories
        ]
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "SharedHippocampus":
        hippo = cls()
        if not path.exists():
            return hippo
        rows = json.loads(path.read_text(encoding="utf-8"))
        for r in rows:
            hippo.memories.append(
                ThoughtMemory(
                    epoch=str(r["epoch"]),
                    source_cell=int(r["source_cell"]),
                    prompt=str(r["prompt"]),
                    thinking_trace=str(r.get("thinking_trace", "")),
                    answer=str(r["answer"]),
                    fsq_symbols=[int(s) for s in r.get("fsq_symbols", [])],
                    jepa_vec=[float(v) for v in r.get("jepa_vec", [])],
                    concept_tags=[str(t) for t in r.get("concept_tags", [])],
                    times_reused=int(r.get("times_reused", 0)),
                )
            )
        return hippo
