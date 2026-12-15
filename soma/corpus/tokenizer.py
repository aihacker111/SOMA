"""Single-digit BPE tokenizer with ChatML formatting.

Digits are never merged, so every number is spelled out and arithmetic stays learnable. Hugging Face
`tokenizers` does the work when installed; a small pure-Python fallback keeps tests and offline runs possible.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

Message = Mapping[str, str]

SPECIAL_TOKENS: Tuple[str, ...] = (
    "<PAD>", "<BOS>", "<EOS>", "<UNK>", "<SYS>", "<USER>", "<ASST>", "<END>",
    "<THINK>", "</THINK>", "<CTX>", "</CTX>",
)
IGNORE_INDEX = -100

_SPECIAL_RE = re.compile("|".join(re.escape(t) for t in SPECIAL_TOKENS))
_THINK_RE = re.compile(r"<THINK>.*?</THINK>", flags=re.DOTALL)
_ROLES = {
    "system": "system",
    "user": "user", "human": "user",
    "assistant": "assistant", "gpt": "assistant", "model": "assistant",
}


class SingleDigitBPETokenizer:
    PAD_ID, BOS_ID, EOS_ID, UNK_ID, SYS_ID, USER_ID, ASST_ID, END_ID = range(8)
    THINK_ID, END_THINK_ID, CTX_ID, END_CTX_ID = range(8, 12)

    def __init__(self, vocab_size: int = 3072) -> None:
        self.vocab_size = int(vocab_size)
        self.special_ids = set(range(len(SPECIAL_TOKENS)))
        self._hf_tok = None
        self._set_vocab([*SPECIAL_TOKENS, "\n", "\t", *(chr(c) for c in range(32, 127))])

    @property
    def backend(self) -> str:
        return "py_subword" if self._hf_tok is None else "hf_bpe"

    def _set_vocab(self, tokens: Sequence[str]) -> None:
        self._token_to_id = {t: i for i, t in enumerate(dict.fromkeys(tokens))}
        self._id_to_token = {i: t for t, i in self._token_to_id.items()}
        self._max_tok_len = max(map(len, self._token_to_id))

    # ------------------------------------------------------------------ training and persistence

    def train_from_iterator(
        self, texts: Iterable[str], vocab_size: Optional[int] = None, min_frequency: int = 2
    ) -> None:
        target = int(vocab_size or self.vocab_size)
        try:
            from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
        except ImportError:
            self._train_fallback(texts, target)
            return

        tok = Tokenizer(models.BPE(unk_token="<UNK>"))
        tok.pre_tokenizer = pre_tokenizers.Sequence(
            [pre_tokenizers.Digits(individual_digits=True), pre_tokenizers.ByteLevel(add_prefix_space=False)]
        )
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=target,
            min_frequency=min_frequency,
            special_tokens=list(SPECIAL_TOKENS),
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        )
        tok.train_from_iterator(texts, trainer=trainer)
        self._use_hf(tok)

    def _use_hf(self, tok) -> None:
        for idx, name in enumerate(SPECIAL_TOKENS):
            if tok.token_to_id(name) != idx:
                raise ValueError(f"Special token {name} has id {tok.token_to_id(name)}, expected {idx}.")
        self._hf_tok = tok
        self.vocab_size = int(tok.get_vocab_size())

    def _train_fallback(self, texts: Iterable[str], target: int) -> None:
        counts: Counter[str] = Counter()
        for text in texts:
            counts.update(re.findall(r"\s?[A-Za-z]{2,16}", text))
        base = list(self._token_to_id)
        self._set_vocab(base + [w for w, _ in counts.most_common(max(0, target - len(base)))])
        self.vocab_size = len(self._token_to_id)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta: Dict[str, object] = {"backend": self.backend, "vocab_size": self.vocab_size}
        if self._hf_tok is not None:
            hf_path = path.with_suffix(".hf.json")
            self._hf_tok.save(str(hf_path))
            meta["hf_file"] = hf_path.name
        else:
            meta["token_to_id"] = self._token_to_id
        path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "SingleDigitBPETokenizer":
        path = Path(path)
        meta = json.loads(path.read_text(encoding="utf-8"))
        tok = cls(vocab_size=meta["vocab_size"])
        if meta["backend"] == "hf_bpe":
            from tokenizers import Tokenizer

            tok._use_hf(Tokenizer.from_file(str(path.parent / meta["hf_file"])))
        else:
            tok._set_vocab(sorted(meta["token_to_id"], key=meta["token_to_id"].get))
        return tok

    # ------------------------------------------------------------------ plain text

    def encode_raw(self, text: str) -> List[int]:
        """Encode text as is. Tags such as `<THINK>` become their special token."""
        if not text:
            return []
        if self._hf_tok is not None:
            return self._hf_tok.encode(text).ids
        ids: List[int] = []
        cursor = 0
        for match in _SPECIAL_RE.finditer(text):
            ids += self._encode_greedy(text[cursor : match.start()])
            ids.append(self._token_to_id[match.group()])
            cursor = match.end()
        return ids + self._encode_greedy(text[cursor:])

    def _encode_greedy(self, text: str) -> List[int]:
        ids: List[int] = []
        i = 0
        while i < len(text):
            for j in range(min(len(text), i + self._max_tok_len), i, -1):
                token_id = self._token_to_id.get(text[i:j])
                if token_id is not None:
                    ids.append(token_id)
                    i = j
                    break
            else:
                ids.append(self.UNK_ID)
                i += 1
        return ids

    def encode_batch_raw(self, texts: Sequence[str]) -> List[List[int]]:
        if self._hf_tok is not None:
            return [enc.ids for enc in self._hf_tok.encode_batch(list(texts))]
        return [self.encode_raw(t) for t in texts]

    def decode(self, ids: Sequence[int], skip_special: bool = True) -> str:
        """Decode up to `<EOS>`. With `skip_special` the text also ends at `<END>` and tags are dropped."""
        kept: List[int] = []
        for i in map(int, ids):
            if i == self.EOS_ID or (skip_special and i == self.END_ID):
                break
            if i in (self.PAD_ID, self.BOS_ID) or (skip_special and i in self.special_ids):
                continue
            kept.append(i)
        if not kept:
            return ""
        if self._hf_tok is not None:
            return self._hf_tok.decode(kept, skip_special_tokens=skip_special)
        return "".join(self._id_to_token.get(i, "") for i in kept)

    @staticmethod
    def strip_think_tags(text: str) -> str:
        """Remove complete thoughts and any stray think tag."""
        return _THINK_RE.sub("", text).replace("<THINK>", "").replace("</THINK>", "").strip()

    # ------------------------------------------------------------------ ChatML

    def _turn(self, msg: Message, keep_think: bool) -> Tuple[str, List[int]]:
        """Return `(role, content_ids)`. Only assistants may use control tags inside their text."""
        role = _ROLES.get(str(msg.get("role", "")).strip().lower())
        if role is None:
            raise ValueError(f"Unknown chat role: {msg.get('role')!r}")
        content = str(msg.get("content", "")).strip()
        if role != "assistant":
            content = _SPECIAL_RE.sub("", content).strip()
        elif not keep_think:
            content = self.strip_think_tags(content) or content
        return role, self.encode_raw(content)

    def _tag(self, role: str) -> int:
        return {"system": self.SYS_ID, "user": self.USER_ID, "assistant": self.ASST_ID}[role]

    def _prefix(self, context: str) -> List[int]:
        context = _SPECIAL_RE.sub("", context).strip()
        return [self.BOS_ID] + ([self.CTX_ID, *self.encode_raw(context), self.END_CTX_ID] if context else [])

    def encode_history(self, messages: Sequence[Message], context: str = "") -> List[int]:
        """`<BOS>` plus finished turns, without thoughts: the form in which past turns are read or memorized."""
        ids = self._prefix(context)
        for msg in messages:
            role, content = self._turn(msg, keep_think=False)
            if content:
                ids += [self._tag(role), *content, self.END_ID]
        return ids

    def encode_prompt(self, history: Sequence[Message], context: str = "") -> List[int]:
        """History followed by an open assistant turn. Never truncates: the caller decides what to evict."""
        return [*self.encode_history(history, context), self.ASST_ID]

    def encode_conversation(
        self, messages: Sequence[Message], max_len: int = 512, context: str = ""
    ) -> Optional[Tuple[List[int], List[int]]]:
        """Return shifted `(inputs, targets)` with loss on assistant text only.

        Thoughts are kept in the last reply only, as in live chat. Returns None, rather than cutting a
        sentence, when the conversation has no assistant turn or is longer than `max_len`.
        """
        roles = [_ROLES.get(str(m.get("role", "")).strip().lower()) for m in messages]
        if "assistant" not in roles:
            return None
        last_reply = len(roles) - 1 - roles[::-1].index("assistant")

        ids = self._prefix(context)
        learn = [False] * len(ids)
        for i, msg in enumerate(messages):
            role, content = self._turn(msg, keep_think=i == last_reply)
            if not content:
                continue
            ids += [self._tag(role), *content, self.END_ID]
            learn += [False] + [role == "assistant"] * (len(content) + 1)
        ids.append(self.EOS_ID)
        learn.append(True)
        if len(ids) > max_len + 1:
            return None
        return ids[:-1], [t if keep else IGNORE_INDEX for t, keep in zip(ids[1:], learn[1:])]
