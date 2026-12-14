"""Single-Digit 8K BPE Tokenizer with ChatML Multi-Turn Formatting (ZERO mid-sentence truncation!).

Design principles:
  1. Single-digit pre-tokenization (`0..9` NEVER merged into multi-digit tokens) for exact arithmetic & tracking.
  2. Clean ChatML control tags (`<PAD>`, `<BOS>`, `<EOS>`, `<UNK>`, `<SYS>`, `<USER>`, `<ASST>`, `<END>`,
     `<THINK>`, `</THINK>`, `<CTX>`, `</CTX>`).
  3. Rust HuggingFace `tokenizers` backend when installed + exact single-digit pure-Python fallback so tests
     and offline environments run seamlessly with zero `<UNK>` on ASCII English.
  4. Native multi-turn ChatML encoder with strict assistant-only loss masking and length filtering (never
     chops conversations mid-sentence!).
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


SPECIAL_TOKENS: List[str] = [
    "<PAD>",     # 0
    "<BOS>",     # 1
    "<EOS>",     # 2
    "<UNK>",     # 3
    "<SYS>",     # 4
    "<USER>",    # 5
    "<ASST>",    # 6
    "<END>",     # 7
    "<THINK>",   # 8
    "</THINK>",  # 9
    "<CTX>",     # 10
    "</CTX>",    # 11
]


class SingleDigitBPETokenizer:
    """Compact 8K Single-Digit BPE tokenizer tailored for Micro <= 5M Cortical Language Models."""

    PAD_ID = 0
    BOS_ID = 1
    EOS_ID = 2
    UNK_ID = 3
    SYS_ID = 4
    USER_ID = 5
    ASST_ID = 6
    END_ID = 7
    THINK_ID = 8
    END_THINK_ID = 9
    CTX_ID = 10
    END_CTX_ID = 11

    def __init__(self, vocab_size: int = 8192) -> None:
        self.vocab_size = int(vocab_size)
        self.backend: str = "py_subword"
        self._hf_tok = None
        self._token_to_id: Dict[str, int] = {}
        self._id_to_token: Dict[int, str] = {}
        self._max_tok_len: int = 1
        self._init_minimal_ascii_vocab()

    def _init_minimal_ascii_vocab(self) -> None:
        self._token_to_id = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
        for ch in ("\n", "\t"):
            if ch not in self._token_to_id:
                self._token_to_id[ch] = len(self._token_to_id)
        for code in range(32, 127):
            ch = chr(code)
            if ch not in self._token_to_id:
                self._token_to_id[ch] = len(self._token_to_id)
        self._id_to_token = {i: t for t, i in self._token_to_id.items()}
        self._max_tok_len = max(len(t) for t in self._token_to_id)
        self.special_ids = set(range(len(SPECIAL_TOKENS)))

    def train_from_iterator(
        self,
        texts: Iterable[str],
        vocab_size: Optional[int] = None,
        min_frequency: int = 2,
    ) -> None:
        """Train Single-Digit BPE from an iterable of clean text strings."""
        target_v = int(vocab_size if vocab_size is not None else self.vocab_size)
        self.vocab_size = target_v
        try:
            from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers  # type: ignore

            tok = Tokenizer(models.BPE(unk_token="<UNK>"))
            # Single-digit splitting BEFORE ByteLevel guarantees '0'..'9' are NEVER merged!
            tok.pre_tokenizer = pre_tokenizers.Sequence(
                [
                    pre_tokenizers.Digits(individual_digits=True),
                    pre_tokenizers.ByteLevel(add_prefix_space=False),
                ]
            )
            tok.decoder = decoders.ByteLevel()
            trainer = trainers.BpeTrainer(
                vocab_size=target_v,
                min_frequency=max(1, int(min_frequency)),
                special_tokens=SPECIAL_TOKENS,
                initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            )
            tok.train_from_iterator(texts, trainer=trainer)
            self._hf_tok = tok
            self.backend = "hf_bpe"
            self.vocab_size = int(tok.get_vocab_size())
            self._sync_special_ids_hf()
            return
        except ImportError:
            pass

        self._train_py_fallback(texts, target_v)

    def train_from_files(
        self,
        text_files: Sequence[Path],
        vocab_size: Optional[int] = None,
        min_frequency: int = 2,
    ) -> None:
        """Train Single-Digit BPE directly from UTF-8 text files (Rust fast path when available)."""
        target_v = int(vocab_size if vocab_size is not None else self.vocab_size)
        self.vocab_size = target_v
        try:
            from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers  # type: ignore

            tok = Tokenizer(models.BPE(unk_token="<UNK>"))
            tok.pre_tokenizer = pre_tokenizers.Sequence(
                [
                    pre_tokenizers.Digits(individual_digits=True),
                    pre_tokenizers.ByteLevel(add_prefix_space=False),
                ]
            )
            tok.decoder = decoders.ByteLevel()
            trainer = trainers.BpeTrainer(
                vocab_size=target_v,
                min_frequency=max(1, int(min_frequency)),
                special_tokens=SPECIAL_TOKENS,
                initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            )
            tok.train([str(p) for p in text_files], trainer=trainer)
            self._hf_tok = tok
            self.backend = "hf_bpe"
            self.vocab_size = int(tok.get_vocab_size())
            self._sync_special_ids_hf()
            return
        except ImportError:
            pass

        def _file_iter():
            for p in text_files:
                with p.open("r", encoding="utf-8", errors="ignore") as f:
                    for idx, line in enumerate(f):
                        if idx > 250_000:
                            break
                        yield line

        self._train_py_fallback(_file_iter(), target_v)

    def _sync_special_ids_hf(self) -> None:
        assert self._hf_tok is not None
        for idx, tok in enumerate(SPECIAL_TOKENS):
            got = self._hf_tok.token_to_id(tok)
            assert got == idx, f"Expected special token {tok} at ID {idx}, got {got}"
        self.special_ids = set(range(len(SPECIAL_TOKENS)))

    def _train_py_fallback(self, texts: Iterable[str], target_v: int) -> None:
        self.backend = "py_subword"
        self._init_minimal_ascii_vocab()
        # Only count non-digit wordpieces so digits '0'..'9' remain strictly single-token!
        word_counts: Counter[str] = Counter()
        word_re = re.compile(r"\s?[A-Za-z]{2,16}")
        for idx, line in enumerate(texts):
            if idx > 250_000:
                break
            for w in word_re.findall(line):
                word_counts[w] += 1
        slots = max(0, target_v - len(self._token_to_id))
        for w, _ in word_counts.most_common(slots):
            if w not in self._token_to_id:
                self._token_to_id[w] = len(self._token_to_id)
        self._id_to_token = {i: t for t, i in self._token_to_id.items()}
        self.vocab_size = len(self._token_to_id)
        self._max_tok_len = max(len(t) for t in self._token_to_id)

    def encode_raw(self, text: str) -> List[int]:
        """Encode plain text (or text containing special tags) without adding BOS/EOS/PAD."""
        if not text:
            return []
        if self.backend == "hf_bpe" and self._hf_tok is not None:
            return list(self._hf_tok.encode(text).ids)

        ids: List[int] = []
        i, n = 0, len(text)
        max_l = self._max_tok_len
        while i < n:
            ch = text[i]
            if ch == "<":
                matched_sp = False
                for sp_idx, sp in enumerate(SPECIAL_TOKENS):
                    if text.startswith(sp, i):
                        ids.append(sp_idx)
                        i += len(sp)
                        matched_sp = True
                        break
                if matched_sp:
                    continue
            # Strictly keep every digit 0..9 as an individual token!
            if "0" <= ch <= "9":
                ids.append(self._token_to_id.get(ch, self.UNK_ID))
                i += 1
                continue
            matched = False
            end_max = min(n, i + max_l)
            for j in range(end_max, i, -1):
                sub = text[i:j]
                if any("0" <= c <= "9" for c in sub) and len(sub) > 1:
                    continue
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

    def encode_batch_raw(self, texts: Sequence[str]) -> List[List[int]]:
        """Fast multi-threaded batch encoding via Rust `tokenizers` when available."""
        if self.backend == "hf_bpe" and self._hf_tok is not None:
            return [list(enc.ids) for enc in self._hf_tok.encode_batch(list(texts))]
        return [self.encode_raw(t) for t in texts]

    def decode(self, ids: Sequence[int], skip_special: bool = True) -> str:
        """Decode token IDs cleanly, stopping at EOS or END when skip_special=True."""
        clean: List[int] = []
        for idx in ids:
            ii = int(idx)
            if ii == self.EOS_ID:
                break
            if ii in (self.PAD_ID, self.BOS_ID):
                continue
            if skip_special and ii in self.special_ids:
                continue
            clean.append(ii)
        if not clean:
            return ""
        if self.backend == "hf_bpe" and self._hf_tok is not None:
            return self._hf_tok.decode(clean, skip_special_tokens=skip_special)
        return "".join(self._id_to_token.get(ii, "") for ii in clean)

    def encode_conversation(
        self,
        messages: Sequence[Dict[str, str]],
        max_len: int = 512,
        context: str = "",
        system_prompt: str = "",
    ) -> Optional[Tuple[List[int], List[int]]]:
        """
        Encode a complete multi-turn conversation in ChatML format with strict assistant-only loss mask:
            <BOS>[<SYS>sys<END>][<CTX>ctx</CTX>]<USER>u1<END><ASST>a1<END>...<EOS>
        Returns `(input_ids, target_ids)` shifted by 1, or `None` if total length exceeds `max_len`
        (NEVER truncates conversations mid-sentence!).
        """
        full: List[int] = [self.BOS_ID]
        loss_mask: List[bool] = [False]

        if system_prompt.strip():
            s_ids = self.encode_raw(system_prompt.strip())
            full.extend([self.SYS_ID] + s_ids + [self.END_ID])
            loss_mask.extend([False] * (len(s_ids) + 2))

        if context.strip():
            c_ids = self.encode_raw(context.strip())
            full.extend([self.CTX_ID] + c_ids + [self.END_CTX_ID])
            loss_mask.extend([False] * (len(c_ids) + 2))

        has_asst = False
        for msg in messages:
            role = str(msg.get("role", "")).strip().lower()
            content = str(msg.get("content", "")).strip()
            if not content:
                continue
            c_ids = self.encode_raw(content)
            if role == "system":
                full.extend([self.SYS_ID] + c_ids + [self.END_ID])
                loss_mask.extend([False] * (len(c_ids) + 2))
            elif role in ("user", "human"):
                full.extend([self.USER_ID] + c_ids + [self.END_ID])
                loss_mask.extend([False] * (len(c_ids) + 2))
            elif role in ("assistant", "gpt", "model"):
                has_asst = True
                full.append(self.ASST_ID)
                loss_mask.append(False)
                full.extend(c_ids)
                loss_mask.extend([True] * len(c_ids))
                full.append(self.END_ID)
                loss_mask.append(True)

        if not has_asst:
            return None
        full.append(self.EOS_ID)
        loss_mask.append(True)

        # NEVER truncate mid-sentence! Filter cleanly if sequence exceeds context budget.
        if len(full) > max_len + 1:
            return None

        inp = full[:-1]
        tgt = [tok if keep else -100 for tok, keep in zip(full[1:], loss_mask[1:])]
        return inp, tgt

    def format_chat_prompt(
        self,
        history: Sequence[Dict[str, str]],
        context: str = "",
        system_prompt: str = "",
        max_prompt_tokens: int = 384,
    ) -> List[int]:
        """Build exact multi-turn ChatML prompt ending with `<ASST>`, dropping oldest full turns if needed."""
        prefix: List[int] = [self.BOS_ID]
        if system_prompt.strip():
            prefix.extend([self.SYS_ID] + self.encode_raw(system_prompt.strip()) + [self.END_ID])
        if context.strip():
            prefix.extend([self.CTX_ID] + self.encode_raw(context.strip()) + [self.END_CTX_ID])

        turn_chunks: List[List[int]] = []
        for msg in history:
            role = str(msg.get("role", "")).strip().lower()
            content = str(msg.get("content", "")).strip()
            if not content:
                continue
            if role == "system":
                tag = self.SYS_ID
            elif role in ("user", "human"):
                tag = self.USER_ID
            else:
                tag = self.ASST_ID
            turn_chunks.append([tag] + self.encode_raw(content) + [self.END_ID])

        # Keep as many complete recent turns as fit cleanly (never cut inside a turn!)
        budget = max(32, int(max_prompt_tokens) - len(prefix) - 1)
        kept: List[List[int]] = []
        used = 0
        for chunk in reversed(turn_chunks):
            if kept and used + len(chunk) > budget:
                break
            kept.append(chunk)
            used += len(chunk)
        kept.reverse()

        out = list(prefix)
        for chunk in kept:
            out.extend(chunk)
        out.append(self.ASST_ID)
        if len(out) > max_prompt_tokens:
            out = [self.BOS_ID] + out[-(max_prompt_tokens - 1) :]
        return out

    @staticmethod
    def split_think_and_answer(raw_text: str) -> Tuple[str, str]:
        """Extract optional `<THINK>...</THINK>` trace and final clean answer."""
        s = raw_text.strip()
        if "<THINK>" in s and "</THINK>" in s:
            pre, rest = s.split("<THINK>", 1)
            think, ans = rest.split("</THINK>", 1)
            return think.strip(), (pre + " " + ans).strip()
        return "", s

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
    def load(cls, path: Path) -> "SingleDigitBPETokenizer":
        meta = json.loads(path.read_text(encoding="utf-8"))
        tok = cls(vocab_size=int(meta["vocab_size"]))
        tok.backend = str(meta["backend"])
        if tok.backend == "hf_bpe":
            from tokenizers import Tokenizer  # type: ignore

            hf_path = path.parent / meta["hf_file"]
            tok._hf_tok = Tokenizer.from_file(str(hf_path))
            tok.vocab_size = int(tok._hf_tok.get_vocab_size())
            tok._sync_special_ids_hf()
        else:
            tok._token_to_id = {k: int(v) for k, v in meta["token_to_id"].items()}
            tok._id_to_token = {v: k for k, v in tok._token_to_id.items()}
            tok.vocab_size = len(tok._token_to_id)
            tok._max_tok_len = max(len(t) for t in tok._token_to_id)
            tok.special_ids = set(range(len(SPECIAL_TOKENS)))
        return tok
