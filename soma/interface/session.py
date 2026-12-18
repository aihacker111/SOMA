"""Multi-turn chat state, independent of any user interface.

Recent turns stay in the attention window. When they no longer fit, the oldest ones are written to the plastic
memory and leave the window. Every turn is therefore in exactly one place: in the window or in memory.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch

from ..core import SOMAOrganism, SOMAState
from ..core.generation import Generation, TokenCallback, generate
from ..corpus.tokenizer import SingleDigitBPETokenizer


@dataclass
class ChatSettings:
    loops: int = 4
    breadth: int = 1
    temperature: float = 0.65
    top_p: float = 0.90
    max_new_tokens: int = 192
    think_mode: str = "auto"
    forced_cell: Optional[int] = None
    langevin_temp: float = 0.0


@dataclass
class Reply:
    thought: str
    answer: str
    generation: Generation


class MessageTooLong(ValueError):
    """A single message (plus context) does not fit the window."""


class ChatSession:
    def __init__(
        self, model: SOMAOrganism, tokenizer: SingleDigitBPETokenizer, settings: Optional[ChatSettings] = None
    ) -> None:
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.settings = settings or ChatSettings(loops=model.cfg.default_loops)
        self.context = ""
        self.clear()

    def clear(self) -> None:
        self.window: List[Dict[str, str]] = []
        self.state: Optional[SOMAState] = None
        self.memorized_turns = 0

    @property
    def prompt_budget(self) -> int:
        return max(16, self.model.cfg.max_seq_len - self.settings.max_new_tokens)

    def _prompt_for(self, message: Dict[str, str]) -> List[int]:
        """Build the prompt, first moving the oldest exchanges to memory if the window is full."""
        budget = self.prompt_budget

        def prompt() -> List[int]:
            return self.tokenizer.encode_prompt([*self.window, message], self.context)

        if len(prompt()) > budget:
            evicted: List[Dict[str, str]] = []
            # Free half of the window at once: memory then sees whole stretches of dialogue, as in training
            while self.window and len(prompt()) > budget // 2:
                evicted += self.window[:2]
                del self.window[:2]
            self._memorize(evicted)
        ids = prompt()
        if len(ids) > budget:
            raise MessageTooLong(f"This message needs {len(ids)} tokens, but only {budget} fit. Please shorten it.")
        return ids

    @torch.no_grad()
    def _memorize(self, messages: List[Dict[str, str]]) -> None:
        ids = self.tokenizer.encode_history(messages)
        device = next(self.model.parameters()).device
        for start in range(0, len(ids), self.model.cfg.max_seq_len):
            piece = torch.tensor([ids[start : start + self.model.cfg.max_seq_len]], device=device)
            self.state = self.model.encode_memory(piece, self.state)
        self.memorized_turns += len(messages) // 2

    def reply(self, text: str, on_token: Optional[TokenCallback] = None) -> Reply:
        """Answer one message. If generation is interrupted, the unanswered message is not kept."""
        message = {"role": "user", "content": text}
        s = self.settings
        gen = generate(
            self.model, self._prompt_for(message), mem_state=self.state, max_new_tokens=s.max_new_tokens,
            loops=s.loops, breadth=s.breadth, temperature=s.temperature, top_p=s.top_p,
            forced_cell=s.forced_cell, think_mode=s.think_mode, on_token=on_token,
            langevin_temp=s.langevin_temp if s.langevin_temp > 0.0 else None,
        )
        raw = self.tokenizer.decode(gen.gen_ids, skip_special=False)
        thought = re.search(r"<THINK>(.*?)(?:</THINK>|$)", raw, flags=re.DOTALL)
        answer = self.tokenizer.strip_think_tags(raw) if "</THINK>" in raw or thought is None else ""
        if answer:
            # Strip U+FFFD replacement chars from broken byte-level UTF-8 tokens so re-encoding does not bloat history 3x
            clean = answer.replace("\ufffd", "").strip()
            answer = clean or "..."
            self.window += [message, {"role": "assistant", "content": answer}]
        return Reply(thought.group(1).strip() if thought else "", answer, gen)
