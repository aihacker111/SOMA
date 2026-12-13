"""Ultra-Fast Tokenizer-Free Raw UTF-8 Byte Corpus Downloader & uint16 Memmap Packer (SOMA v3.0 — ZERO BPE!).

Supports streaming FULL or capped (`--max-mb`) open corpora from HuggingFace & local files:
  --- Language Mother + Super-Math Daughter Default Preset (`LANG_MATH_CORPUS_SOURCES`) ---
  - `cosmopedia`   : HuggingFaceTB/smollm-corpus cosmopedia-v2 (textbooks, tutorials, explanations)
  - `fineweb_edu`  : HuggingFaceFW/fineweb-edu (sample-10BT high-educational web prose)
  - `tinystories`  : roneneldan/TinyStories (clean English grammar & narrative)
  - `finemath`     : HuggingFaceTB/finemath (finemath-4plus step-by-step math reasoning)
  - `openwebmath`  : open-web-math/open-web-math (clean mathematical web derivations & textbooks)
  - `local_chat`   : All local downloaded everyday conversation JSONLs
  - `local_math`   : All 6 local downloaded Super-Math SFT JSONLs (GSM8K, MetaMath, Orca, MATH-Train, Numina-TIR, SVAMP/ASDiv)
  --- Optional Extra Sources ---
  - `simple_wiki`  : Simple English Wikipedia
  - `local_sciq`   : Local downloaded SciQ science Q&A
  - `python_code`  : Clean Python source code & algorithms
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, Iterator, List, Sequence, Tuple

import numpy as np

from soma.core.byte_codec import BYTE_VOCAB_SIZE, RawByteCodec

LANG_MATH_CORPUS_SOURCES: Tuple[str, ...] = (
    "cosmopedia",
    "fineweb_edu",
    "tinystories",
    "finemath",
    "local_chat",
)

LANGUAGE_ONLY_CORPUS_SOURCES: Tuple[str, ...] = (
    "cosmopedia",
    "fineweb_edu",
    "dclm",
    "simple_wiki",
    "tinystories",
    "ultrachat_prose",
    "local_chat",
    "local_sciq",
)


def _stream_hf_source(source_name: str, max_bytes: int) -> Iterator[str]:
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            f"Source '{source_name}' requires HuggingFace `datasets`. Install with: pip install datasets"
        ) from exc

    if source_name == "tinystories":
        ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
        field = "text"
    elif source_name == "fineweb_edu":
        ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        field = "text"
    elif source_name == "simple_wiki":
        ds = load_dataset("wikimedia/wikipedia", "20231101.simple", split="train", streaming=True)
        field = "text"
    elif source_name == "cosmopedia":
        try:
            ds = load_dataset("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", split="train", streaming=True)
        except Exception:
            ds = load_dataset("HuggingFaceTB/cosmopedia", "stories", split="train", streaming=True)
        field = "text"
    elif source_name == "dclm":
        ds = None
        field = "text"
        has_zstd = False
        try:
            import zstandard  # noqa: F401  # type: ignore

            has_zstd = True
        except ImportError:
            has_zstd = False
        candidates = (
            (("mlfoundations/dclm-baseline-1.0", None),) if has_zstd else ()
        ) + (
            ("HuggingFaceTB/smollm-corpus", "fineweb-edu-dedup"),
            ("HuggingFaceFW/fineweb-edu", "sample-10BT"),
        )
        if not has_zstd:
            print(
                "  [Corpus] `zstandard` not installed (optional: `pip install zstandard` for raw DCLM .zst); "
                "using Parquet `fineweb-edu-dedup` cleanly!",
                flush=True,
            )
        for hf_id, cfg_name in candidates:
            try:
                cand_ds = (
                    load_dataset(hf_id, cfg_name, split="train", streaming=True)
                    if cfg_name
                    else load_dataset(hf_id, split="train", streaming=True)
                )
                # Eagerly probe 1 item so lazy compression/network errors trigger clean fallback immediately!
                it_probe = iter(cand_ds)
                first_row = next(it_probe)
                import itertools

                ds = itertools.chain([first_row], it_probe)
                break
            except Exception:
                continue
        if ds is None:
            raise RuntimeError("Could not stream DCLM / FineWeb-Edu corpus from HuggingFace.")
    elif source_name == "ultrachat_prose":
        ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
        field = "__messages__"
    elif source_name == "finemath":
        try:
            ds = load_dataset("HuggingFaceTB/finemath", "finemath-4plus", split="train", streaming=True)
        except Exception:
            ds = load_dataset("HuggingFaceTB/finemath", "infiwebmath-4plus", split="train", streaming=True)
        field = "text"
    elif source_name == "openwebmath":
        ds = load_dataset("open-web-math/open-web-math", split="train", streaming=True)
        field = "text"
    elif source_name == "python_code":
        ds = None
        field = "content"
        for hf_id, cfg_name, fld in (
            ("bigcode/the-stack-smol", "data/python", "content"),
            ("codeparrot/codeparrot-clean", None, "content"),
            ("iamtarun/python_code_instructions_18k_alpaca", None, "prompt"),
        ):
            try:
                ds = (
                    load_dataset(hf_id, cfg_name, split="train", streaming=True)
                    if cfg_name
                    else load_dataset(hf_id, split="train", streaming=True)
                )
                field = fld
                break
            except Exception:
                continue
        if ds is None:
            raise RuntimeError("Could not stream a Python code corpus from HuggingFace.")
    else:
        raise ValueError(f"Unknown HuggingFace corpus source: {source_name}")

    wiki_junk = ("rowspan", "colspan", "wikitable", "{|", "|}", "||")
    latex_junk = ("\\begin{", "\\end{", "\\frac{", "$$", "\\delta", "\\rho", "\\sum_", "\\int_")
    filter_latex = source_name in {"cosmopedia", "fineweb_edu", "dclm", "simple_wiki", "tinystories", "ultrachat_prose"}
    written = 0
    for row in ds:
        if field == "__messages__":
            msgs = row.get("messages") or []
            if not isinstance(msgs, list) or len(msgs) < 2:
                continue
            parts: List[str] = []
            prev_u, prev_a = "", ""
            for i in range(0, min(len(msgs) - 1, 6), 2):
                m_u, m_a = msgs[i], msgs[i + 1]
                if not isinstance(m_u, dict) or not isinstance(m_a, dict):
                    continue
                if m_u.get("role") != "user" or m_a.get("role") != "assistant":
                    continue
                u = " ".join(str(m_u.get("content", "")).split()).strip()
                a = " ".join(str(m_a.get("content", "")).split()).strip()
                if not (4 <= len(u) <= 180 and 12 <= len(a) <= 320):
                    continue
                if any(bad in u or bad in a for bad in latex_junk) or "```" in u or "```" in a:
                    continue
                if prev_u and prev_a:
                    parts.append(f"<MEM>Prev: U:{prev_u[:56]} | A:{prev_a[:72]}</MEM><LANG>{u}|<ANS>{a}</ANS>")
                else:
                    parts.append(f"<LANG>{u}|<ANS>{a}</ANS>")
                prev_u, prev_a = u, a
            if not parts:
                continue
            txt = "\n\n".join(parts)
            yield txt
            written += len(txt.encode("utf-8", errors="ignore"))
            if max_bytes > 0 and written >= max_bytes:
                break
            continue

        raw_txt = str(row.get(field, "")).strip()
        if len(raw_txt) < 40:
            continue
        if filter_latex and sum(raw_txt.count(m) for m in latex_junk) >= 2:
            continue
        if any(bad in raw_txt for bad in wiki_junk):
            clean_lines = [ln for ln in raw_txt.splitlines() if not any(bad in ln for bad in wiki_junk)]
            txt = "\n".join(clean_lines).strip()
            if len(txt) < 40:
                continue
        else:
            txt = raw_txt
        yield txt
        written += len(txt.encode("utf-8", errors="ignore"))
        if max_bytes > 0 and written >= max_bytes:
            break


def _stream_local_sciq(data_dir: Path) -> Iterator[str]:
    sciq_path = data_dir / "sciq_train.json"
    if sciq_path.exists():
        rows = json.loads(sciq_path.read_text(encoding="utf-8", errors="ignore"))
        for r in rows:
            q = " ".join(str(r.get("question", "")).split())
            sup = " ".join(str(r.get("support", "")).split())
            ans = " ".join(str(r.get("correct_answer", "")).split())
            if q and ans:
                if sup:
                    yield f"{sup} Question: {q} Answer: {ans}."
                else:
                    yield f"Question: {q} The correct answer is {ans}."


def _stream_local_chat(data_dir: Path) -> Iterator[str]:
    for fname in (
        "daily_dialog_chat.jsonl",
        "everyday_chat.jsonl",
        "no_robots_chat.jsonl",
        "smoltalk_sft.jsonl",
        "dolly15k_sft.jsonl",
        "oasst2_sft.jsonl",
        "empathetic_sft.jsonl",
        "ultrachat_sft.jsonl",
        "openhermes_lang.jsonl",
        "slimorca_verbal.jsonl",
        "squad_mem_sft.jsonl",
    ):
        p = data_dir / fname
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            u = " ".join(str(r.get("user", "")).split()).strip()
            a = " ".join(str(r.get("assistant", "")).split()).strip()
            if not u or not a:
                continue
            mem_c = " ".join(str(r.get("mem_context", "")).split()).strip()
            prev_u = " ".join(str(r.get("prev_user", "")).split()).strip()
            prev_a = " ".join(str(r.get("prev_assistant", "")).split()).strip()
            if mem_c:
                yield f"<MEM>ROM:{mem_c[:140]}</MEM><LANG>{u[:150]}|<ANS>{a[:240]}</ANS>"
            elif prev_u and prev_a:
                yield f"<MEM>Prev: U:{prev_u[:56]} | A:{prev_a[:72]}</MEM><LANG>{u[:155]}|<ANS>{a[:280]}</ANS>"
            else:
                yield f"<LANG>{u[:160]}|<ANS>{a[:280]}</ANS>"


def _stream_local_math(data_dir: Path) -> Iterator[str]:
    """Stream all local downloaded Super-Math SFT JSONLs cleanly in SOMA `<MATH>...<THINK>...<ANS>` format."""
    for fname in (
        "gsm8k_train.jsonl",
        "metamath_sft.jsonl",
        "orca_math_sft.jsonl",
        "hendrycks_math_train.jsonl",
        "numina_math_sft.jsonl",
        "svamp_asdiv_sft.jsonl",
    ):
        p = data_dir / fname
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            q = " ".join(str(r.get("question", "")).split()).strip()
            st = " ".join(str(r.get("steps", "")).split()).strip()
            pot = str(r.get("pot", "")).strip()
            ans = str(r.get("answer", "")).strip()
            if q and ans and (st or pot):
                think = f"py: {pot} -> {ans}" if pot else st[:260]
                yield f"<MATH>{q[:240]}|<THINK>{think[:260]}</THINK><ANS>{ans[:36]}</ANS>"


def prepare_pretraining_corpus(
    corpus_dir: Path,
    data_dir: Path,
    sources: Sequence[str],
    max_mb_per_source: float = 200.0,
    vocab_size: int = BYTE_VOCAB_SIZE,
    val_fraction: float = 0.02,
    reuse_raw: bool = False,
) -> Dict[str, object]:
    """
    SOMA v2.0 Tokenizer-Free Raw UTF-8 Byte Corpus Packer (ZERO BPE!):
      1. Stream clean text into `corpus_dir/raw_corpus.txt` (or instantly reuse existing file if `reuse_raw=True`!).
      2. Save `byte_codec.json` (280 raw UTF-8 bytes + biological tags, 0 frozen dictionary!).
      3. Vectorized NumPy C-speed packing into `train.bin` & `val.bin` (`uint16` memmap, ~50-100M bytes/sec!).
    """
    corpus_dir.mkdir(parents=True, exist_ok=True)
    raw_txt = corpus_dir / "raw_corpus.txt"
    max_bytes = int(max_mb_per_source * 1024 * 1024) if max_mb_per_source > 0 else 0

    source_docs: Dict[str, int] = {}
    total_bytes = 0

    if reuse_raw and raw_txt.exists() and raw_txt.stat().st_size > 0:
        total_bytes = int(raw_txt.stat().st_size)
        source_docs["reused_raw_corpus"] = -1
        print(f"  [Corpus] Reusing existing {raw_txt} ({total_bytes / (1024*1024):.1f} MB) — skipping download!")
    else:
        from soma.core.progress import LiveProgressBar

        with raw_txt.open("w", encoding="utf-8") as fout:
            for s_idx, src in enumerate(sources, start=1):
                src_l = src.strip().lower()
                is_local = src_l in {"local_sciq", "local_chat", "local_math"}
                print(
                    f"  [Corpus {s_idx}/{len(sources)}] Collecting source='{src_l}' "
                    f"(cap={'FULL' if (max_bytes == 0 or is_local) else f'{max_mb_per_source:g} MB'})...",
                    flush=True,
                )
                if src_l == "local_sciq":
                    doc_iter = _stream_local_sciq(data_dir)
                elif src_l == "local_chat":
                    doc_iter = _stream_local_chat(data_dir)
                elif src_l == "local_math":
                    doc_iter = _stream_local_math(data_dir)
                else:
                    doc_iter = _stream_hf_source(src_l, max_bytes)
                n_docs = 0
                src_bytes = 0
                cap_mb = max(1, int(round(max_mb_per_source))) if (max_bytes > 0 and not is_local) else 0
                src_bar = (
                    LiveProgressBar(f"CORPUS {src_l}", total=cap_mb, width=20, min_interval=0.25, log_every_non_tty=max(1, cap_mb // 8), unit="MB")
                    if cap_mb > 0
                    else None
                )
                for doc in doc_iter:
                    line = doc.replace("\r", " ").strip()
                    fout.write(line + "\n\n")
                    b_len = len(line.encode("utf-8", errors="ignore")) + 2
                    total_bytes += b_len
                    src_bytes += b_len
                    n_docs += 1
                    if src_bar is not None:
                        done_mb = min(cap_mb, int(src_bytes // (1024 * 1024)))
                        if done_mb > 0:
                            src_bar.update(done_mb, info=f"docs={n_docs:,} | total={total_bytes / (1024*1024):.0f}MB")
                    elif n_docs % 25_000 == 0:
                        print(f"    ... {src_l}: {n_docs:,} docs ({src_bytes / (1024*1024):.1f} MB)", flush=True)
                if src_bar is not None:
                    src_bar.update(min(cap_mb, max(1, int(round(src_bytes / (1024 * 1024))))), info=f"docs={n_docs:,}", force=True)
                    src_bar.close(keep_final=True)
                source_docs[src_l] = n_docs
                print(f"  [Corpus] Finished '{src_l}': {n_docs:,} documents ({src_bytes / (1024*1024):.1f} MB)", flush=True)

    if total_bytes == 0:
        raise RuntimeError("No text collected for corpus! Check sources or run `python main.py download-data` first.")

    # Step 2: Initialize & Save Tokenizer-Free Raw UTF-8 Byte Codec (ZERO BPE training needed!)
    codec = RawByteCodec(vocab_size=BYTE_VOCAB_SIZE)
    codec_path = corpus_dir / "byte_codec.json"
    codec.save(codec_path)
    print(f"  [Sensory Codec] Saved tokenizer-free Raw UTF-8 Byte Codec (vocab={codec.vocab_size}, 0 BPE!) -> {codec_path}")

    # Step 3: Blazing-fast C-speed NumPy vectorized UTF-8 packing (~50-100M bytes/s!)
    print("  [Packer] Packing raw UTF-8 byte stream into uint16 memmaps (train.bin / val.bin)...")
    train_bin = corpus_dir / "train.bin"
    val_bin = corpus_dir / "val.bin"
    val_every = max(10, int(round(1.0 / max(val_fraction, 1e-4))))

    n_train = 0
    n_val = 0
    docs_done = 0
    t_enc = time.time()
    tr_docs: List[str] = []
    va_docs: List[str] = []
    flush_sz = 4096

    def _flush(f_tr, f_va) -> None:
        nonlocal n_train, n_val
        if tr_docs:
            arr_tr = codec.encode_batch_flat_np(tr_docs, add_bos=False, add_eos=True)
            if arr_tr.size > 0:
                arr_tr.tofile(f_tr)
                n_train += int(arr_tr.size)
            tr_docs.clear()
        if va_docs:
            arr_va = codec.encode_batch_flat_np(va_docs, add_bos=False, add_eos=True)
            if arr_va.size > 0:
                arr_va.tofile(f_va)
                n_val += int(arr_va.size)
            va_docs.clear()

    from soma.core.progress import LiveProgressBar

    total_mb = max(1, int(round(total_bytes / (1024 * 1024))))
    pack_bar = LiveProgressBar("PACKER", total=total_mb, width=20, min_interval=0.25, log_every_non_tty=max(1, total_mb // 8), unit="MB")
    with raw_txt.open("r", encoding="utf-8", errors="ignore") as fin, \
         train_bin.open("wb") as f_tr, \
         val_bin.open("wb") as f_va:
        buf: List[str] = []
        for line in fin:
            if line.strip():
                buf.append(line.strip())
            elif buf:
                doc = " ".join(buf)
                buf.clear()
                docs_done += 1
                if (docs_done % val_every) == 0:
                    va_docs.append(doc)
                else:
                    tr_docs.append(doc)
                if (len(tr_docs) + len(va_docs)) >= flush_sz:
                    _flush(f_tr, f_va)
                    tot = n_train + n_val
                    done_mb = min(total_mb, max(1, int(tot // (1024 * 1024))))
                    pack_bar.update(done_mb, info=f"docs={docs_done:,} | bytes={tot:,}")
        if buf:
            docs_done += 1
            tr_docs.append(" ".join(buf))
        _flush(f_tr, f_va)
    pack_bar.update(total_mb, info=f"docs={docs_done:,} | bytes={n_train + n_val:,}", force=True)
    pack_bar.close(keep_final=True)

    n_total = n_train + n_val
    dt_total = max(time.time() - t_enc, 1e-4)

    meta = {
        "sources": source_docs,
        "raw_mb": round(total_bytes / (1024 * 1024), 2),
        "tokenizer_backend": codec.backend,
        "vocab_size": codec.vocab_size,
        "total_tokens": n_total,
        "train_tokens": n_train,
        "val_tokens": n_val,
    }
    (corpus_dir / "corpus_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"  [Packer] Ready in {dt_total:.1f}s ({n_total / dt_total:,.0f} bytes/s)! "
        f"Total={n_total:,} raw bytes (train={n_train:,}, val={n_val:,}) — ZERO BPE!"
    )
    return meta
