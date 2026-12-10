"""Ultra-compact 128-token Byte/Symbol Tokenizer supporting <THINK>, <MEM>, <ERR>, and Lean 4 proofs."""

from __future__ import annotations

from typing import List, Tuple


class SymbolTokenizer:
    """Compact 128-token ASCII/symbolic tokenizer with domain, reasoning, memory, and reflection tags."""

    PAD_ID = 0
    BOS_ID = 1
    EOS_ID = 2
    SEP_ID = 3
    UNK_ID = 4

    def __init__(self, vocab_size: int = 128) -> None:
        if vocab_size != 128:
            raise ValueError("SymbolTokenizer is fixed at vocab_size=128.")
        self.vocab_size = vocab_size
        self._char_to_id = {chr(c): (c - 32 + 5) for c in range(32, 127)}
        self._id_to_char = {idx: ch for ch, idx in self._char_to_id.items()}

        # Compact domain + reasoning + hippocampus memory + self-reflection tags (IDs 100..115)
        self.special_tags = {
            "<MATH>": 100,
            "<PHYS>": 101,
            "<BIO>": 102,
            "<CS>": 103,
            "<PROOF>": 104,
            "<EQ>": 105,
            "<CODE>": 106,
            "<LEAN>": 107,
            "<THINK>": 108,
            "</THINK>": 109,
            "<ANS>": 110,
            "</ANS>": 111,
            "<MEM>": 112,
            "</MEM>": 113,
            "<ERR>": 114,
            "</ERR>": 115,
            "<LANG>": 116,
            "<TRANS>": 117,
        }
        self._id_to_tag = {v: k for k, v in self.special_tags.items()}
        self.end_ans_id = self.special_tags["</ANS>"]

    def encode(self, text: str, max_len: int = 128, add_bos: bool = True, add_eos: bool = True) -> List[int]:
        ids: List[int] = []
        if add_bos:
            ids.append(self.BOS_ID)

        i = 0
        n = len(text)
        while i < n:
            matched_tag = False
            if text[i] == "<":
                for tag, tag_id in self.special_tags.items():
                    if text.startswith(tag, i):
                        ids.append(tag_id)
                        i += len(tag)
                        matched_tag = True
                        break
            if not matched_tag:
                ids.append(self._char_to_id.get(text[i], self.UNK_ID))
                i += 1

        if add_eos:
            ids.append(self.EOS_ID)

        if len(ids) > max_len:
            ids = ids[: max_len - 1] + ([self.EOS_ID] if add_eos else [ids[max_len - 1]])
        while len(ids) < max_len:
            ids.append(self.PAD_ID)
        return ids

    def decode(self, ids: List[int], skip_special: bool = True) -> str:
        out: List[str] = []
        for idx in ids:
            if idx == self.EOS_ID:
                break
            if idx in (self.PAD_ID, self.BOS_ID, self.SEP_ID):
                if not skip_special:
                    out.append(" ")
                continue
            if idx in self._id_to_tag:
                if not skip_special:
                    out.append(self._id_to_tag[idx])
                continue
            if idx in self._id_to_char:
                out.append(self._id_to_char[idx])
        return "".join(out).strip()

    @staticmethod
    def split_reasoning_and_answer(raw_text: str) -> Tuple[str, str]:
        """Extract (<THINK>...</THINK>, <ANS>...</ANS>) from decoded output with structural tags intact."""
        thinking = ""
        answer = raw_text.strip()

        if "<THINK>" in raw_text and "</THINK>" in raw_text:
            s = raw_text.index("<THINK>") + len("<THINK>")
            e = raw_text.index("</THINK>", s)
            thinking = raw_text[s:e].strip()
            remainder = raw_text[e + len("</THINK>") :].strip()
        elif "<THINK>" in raw_text:
            s = raw_text.index("<THINK>") + len("<THINK>")
            thinking = raw_text[s:].strip()
            remainder = ""
        else:
            remainder = raw_text.strip()

        if "<ANS>" in remainder:
            s = remainder.index("<ANS>") + len("<ANS>")
            e = remainder.index("</ANS>", s) if "</ANS>" in remainder[s:] else len(remainder)
            answer = remainder[s:e].strip()
        elif remainder:
            answer = remainder.replace("<ANS>", "").replace("</ANS>", "").strip()
        else:
            cleaned = raw_text
            for tag in ("<THINK>", "</THINK>", "<ANS>", "</ANS>", "<MEM>", "</MEM>", "<ERR>", "</ERR>"):
                cleaned = cleaned.replace(tag, "")
            answer = cleaned.strip()

        return thinking, answer
