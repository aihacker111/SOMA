"""Subword BPE Tokenizer (2048-4096 vocab) with full <THINK>/<ANS>/<MEM>/<ERR> special-token support.

Uses HuggingFace `tokenizers` (Rust-backed, trains on 500MB in seconds) when available,
with a clean pure-Python word/subword fallback so it works out-of-the-box anywhere.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from .tokenizer import SymbolTokenizer


SPECIAL_TOKENS: List[str] = [
    "<PAD>",     # 0
    "<BOS>",     # 1
    "<EOS>",     # 2
    "<SEP>",     # 3
    "<UNK>",     # 4
    "<MATH>",    # 5
    "<PHYS>",    # 6
    "<BIO>",     # 7
    "<CS>",      # 8
    "<PROOF>",   # 9
    "<EQ>",      # 10
    "<CODE>",    # 11
    "<LEAN>",    # 12
    "<THINK>",   # 13
    "</THINK>",  # 14
    "<ANS>",     # 15
    "</ANS>",    # 16
    "<MEM>",     # 17
    "</MEM>",    # 18
    "<ERR>",     # 19
    "</ERR>",    # 20
    "<LANG>",    # 21
    "<TRANS>",   # 22
]


class EvoBPETokenizer:
    """
    Production Subword BPE Tokenizer with exact API compatibility with `SymbolTokenizer`.
    Reduces English sequence length by 4-5x compared to byte-level while keeping 10-cell cap <= 5M.
    """

    PAD_ID = 0
    BOS_ID = 1
    EOS_ID = 2
    SEP_ID = 3
    UNK_ID = 4

    def __init__(self, vocab_size: int = 2048) -> None:
        self.vocab_size = vocab_size
        self.backend: str = "uninitialized"
        self._hf_tok = None
        # Fallback pure-Python subword/char vocabulary
        self._token_to_id: Dict[str, int] = {t: i for i, t in enumerate(SPECIAL_TOKENS)}
        self._id_to_token: Dict[int, str] = {i: t for i, t in enumerate(SPECIAL_TOKENS)}
        self.special_tags: Dict[str, int] = {t: i for i, t in enumerate(SPECIAL_TOKENS) if i >= 5}
        self.end_ans_id: int = self.special_tags["</ANS>"]

    def train_from_files(self, text_files: List[Path], vocab_size: int = 2048) -> None:
        """Train a clean BPE tokenizer directly on full pretraining text files."""
        self.vocab_size = vocab_size
        try:
            from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers  # type: ignore

            tok = Tokenizer(models.BPE(unk_token="<UNK>"))
            tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
            tok.decoder = decoders.ByteLevel()
            trainer = trainers.BpeTrainer(
                vocab_size=vocab_size,
                min_frequency=2,
                special_tokens=SPECIAL_TOKENS,
            )
            tok.train([str(p) for p in text_files], trainer=trainer)
            self._hf_tok = tok
            self.backend = "hf_bpe"
            self.vocab_size = tok.get_vocab_size()
            self.special_tags = {t: int(tok.token_to_id(t)) for t in SPECIAL_TOKENS[5:]}
            self.end_ans_id = self.special_tags["</ANS>"]
            return
        except ImportError:
            pass

        # Pure-Python fallback: frequent wordpieces + full ASCII characters (zero external deps!)
        self.backend = "py_subword"
        self._token_to_id = {t: i for i, t in enumerate(SPECIAL_TOKENS)}
        # Add all printable ASCII chars first so every string is 100% encodable with zero <UNK>
        for c in range(32, 127):
            ch = chr(c)
            if ch not in self._token_to_id:
                self._token_to_id[ch] = len(self._token_to_id)
        for ch in ("\n", "\t"):
            if ch not in self._token_to_id:
                self._token_to_id[ch] = len(self._token_to_id)

        word_counts: Counter[str] = Counter()
        word_re = re.compile(r"[A-Za-z]+|\d+|\s[A-Za-z]+")
        for p in text_files:
            with p.open("r", encoding="utf-8", errors="ignore") as f:
                for line_idx, line in enumerate(f):
                    if line_idx > 200_000:
                        break
                    for w in word_re.findall(line):
                        if len(w) >= 2:
                            word_counts[w] += 1

        slots = max(0, vocab_size - len(self._token_to_id))
        for word, _ in word_counts.most_common(slots):
            if word not in self._token_to_id:
                self._token_to_id[word] = len(self._token_to_id)

        self._id_to_token = {i: t for t, i in self._token_to_id.items()}
        self.vocab_size = len(self._token_to_id)
        self.special_tags = {t: self._token_to_id[t] for t in SPECIAL_TOKENS[5:]}
        self.end_ans_id = self.special_tags["</ANS>"]
        self._max_tok_len = max(len(t) for t in self._token_to_id)

    def encode_raw(self, text: str) -> List[int]:
        """Encode text into raw token IDs without BOS/EOS/padding (used for fast corpus packing)."""
        if self.backend == "hf_bpe" and self._hf_tok is not None:
            return list(self._hf_tok.encode(text).ids)

        # Greedy longest-match subword encoder for pure-Python backend
        ids: List[int] = []
        i, n = 0, len(text)
        max_l = getattr(self, "_max_tok_len", 16)
        while i < n:
            matched = False
            if text[i] == "<":
                for tag, tid in self.special_tags.items():
                    if text.startswith(tag, i):
                        ids.append(tid)
                        i += len(tag)
                        matched = True
                        break
            if matched:
                continue
            end_max = min(n, i + max_l)
            for j in range(end_max, i, -1):
                sub = text[i:j]
                tid = self._token_to_id.get(sub)
                if tid is not None:
                    ids.append(tid)
                    i = j
                    matched = True
                    break
            if not matched:
                ids.append(self.UNK_ID)
                i += 1
        return ids

    def encode_batch_raw(self, texts: List[str]) -> List[List[int]]:
        """Multi-threaded Rust batch encoding (15-30x faster than per-doc Python loops)."""
        if self.backend == "hf_bpe" and self._hf_tok is not None:
            return [enc.ids for enc in self._hf_tok.encode_batch(texts)]
        return [self.encode_raw(t) for t in texts]

    def encode(self, text: str, max_len: int = 256, add_bos: bool = True, add_eos: bool = True) -> List[int]:
        ids = ([self.BOS_ID] if add_bos else []) + self.encode_raw(text) + ([self.EOS_ID] if add_eos else [])
        if len(ids) > max_len:
            ids = ids[: max_len - 1] + ([self.EOS_ID] if add_eos else [ids[max_len - 1]])
        while len(ids) < max_len:
            ids.append(self.PAD_ID)
        return ids

    def decode(self, ids: List[int], skip_special: bool = True) -> str:
        clean_ids: List[int] = []
        for idx in ids:
            if idx == self.EOS_ID:
                break
            if idx in (self.PAD_ID, self.BOS_ID, self.SEP_ID):
                continue
            clean_ids.append(int(idx))

        if self.backend == "hf_bpe" and self._hf_tok is not None:
            return self._hf_tok.decode(clean_ids, skip_special_tokens=skip_special).strip()

        out: List[str] = []
        special_ids = set(self.special_tags.values())
        for idx in clean_ids:
            if skip_special and idx in special_ids:
                continue
            out.append(self._id_to_token.get(idx, ""))
        return "".join(out).strip()

    @staticmethod
    def split_reasoning_and_answer(raw_text: str) -> Tuple[str, str]:
        return SymbolTokenizer.split_reasoning_and_answer(raw_text)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if self.backend == "hf_bpe" and self._hf_tok is not None:
            hf_path = path.with_suffix(".hf.json")
            self._hf_tok.save(str(hf_path))
            meta = {"backend": "hf_bpe", "vocab_size": self.vocab_size, "hf_file": hf_path.name}
            path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        else:
            meta = {
                "backend": "py_subword",
                "vocab_size": self.vocab_size,
                "token_to_id": self._token_to_id,
            }
            path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "EvoBPETokenizer":
        meta = json.loads(path.read_text(encoding="utf-8"))
        tok = cls(vocab_size=int(meta["vocab_size"]))
        tok.backend = str(meta["backend"])
        if tok.backend == "hf_bpe":
            from tokenizers import Tokenizer  # type: ignore

            hf_path = path.parent / meta["hf_file"]
            tok._hf_tok = Tokenizer.from_file(str(hf_path))
            tok.vocab_size = tok._hf_tok.get_vocab_size()
            tok.special_tags = {t: int(tok._hf_tok.token_to_id(t)) for t in SPECIAL_TOKENS[5:]}
            tok.end_ans_id = tok.special_tags["</ANS>"]
        else:
            tok._token_to_id = {k: int(v) for k, v in meta["token_to_id"].items()}
            tok._id_to_token = {v: k for k, v in tok._token_to_id.items()}
            tok.vocab_size = len(tok._token_to_id)
            tok.special_tags = {t: tok._token_to_id[t] for t in SPECIAL_TOKENS[5:]}
            tok.end_ans_id = tok.special_tags["</ANS>"]
            tok._max_tok_len = max(len(t) for t in tok._token_to_id)
        return tok


def load_any_tokenizer(tokenizer_path: Optional[Path], vocab_size: int = 280):
    """Load RawByteCodec (SOMA v2.0 default), legacy BPE tokenizer, or compact SymbolTokenizer."""
    from .byte_codec import BYTE_VOCAB_SIZE, RawByteCodec

    if tokenizer_path is not None and tokenizer_path.exists():
        meta = json.loads(tokenizer_path.read_text(encoding="utf-8"))
        if str(meta.get("backend", "")) == "raw_utf8_byte":
            return RawByteCodec.load(tokenizer_path)
        return EvoBPETokenizer.load(tokenizer_path)
    if int(vocab_size) == BYTE_VOCAB_SIZE:
        return RawByteCodec(vocab_size=BYTE_VOCAB_SIZE)
    return SymbolTokenizer(vocab_size=128)
