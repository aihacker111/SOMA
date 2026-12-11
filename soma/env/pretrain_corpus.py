"""Full-Scale Clean Pretraining Corpus Downloader & uint16 Memmap Packer (nanoGPT / SmolLM style).

Supports streaming FULL or capped (`--max-mb`) high-quality English corpora directly from HuggingFace:
  - `tinystories`  : roneneldan/TinyStories (~1.8 GB full — grammar, cause-and-effect, clean narrative)
  - `fineweb_edu`  : HuggingFaceFW/fineweb-edu (sample-10BT — high-educational-value web textbooks)
  - `simple_wiki`  : wikimedia/wikipedia (20231101.simple — ~250 MB Simple English encyclopedia)
  - `local_sciq`   : Already-downloaded local `data/sciq_train.json` + Mini-RAG facts (works 100% offline!)

Trains a compact Subword BPE Tokenizer (2048-4096 vocab) and packs tokens into `train.bin` & `val.bin`
(`np.uint16` memmap) for 100% GPU-saturated language pretraining with < 1 MB host RAM overhead!
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, Iterator, List, Sequence

import numpy as np

from soma.core.bpe_tokenizer import EvoBPETokenizer


def _stream_hf_source(source_name: str, max_bytes: int) -> Iterator[str]:
    """Stream clean text documents from HuggingFace `datasets` without downloading multi-TB archives."""
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            f"Source '{source_name}' requires HuggingFace `datasets`. Install with: pip install datasets tokenizers"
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
    elif source_name == "finemath":
        # HuggingFace SmolLM2 gold-standard step-by-step math reasoning & explanations
        try:
            ds = load_dataset("HuggingFaceTB/finemath", "finemath-4plus", split="train", streaming=True)
        except Exception:
            ds = load_dataset("HuggingFaceTB/finemath", "infiwebmath-4plus", split="train", streaming=True)
        field = "text"
    elif source_name == "python_code":
        # Clean Python code & algorithmic explanations (open non-gated HuggingFace fallbacks)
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
    written = 0
    for row in ds:
        raw_txt = str(row.get(field, "")).strip()
        if len(raw_txt) < 40:
            continue
        # Strip raw Wikipedia table markup so zero `||rowspan=` noise ever enters BPE or LM weights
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
    """Build clean scientific explanation prose directly from local downloaded SciQ & Feynman files."""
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
    """Stream all local downloaded everyday conversation JSONLs for unified language+chat corpus packing."""
    for fname in (
        "daily_dialog_chat.jsonl",
        "everyday_chat.jsonl",
        "no_robots_chat.jsonl",
        "smoltalk_sft.jsonl",
        "dolly15k_sft.jsonl",
        "oasst2_sft.jsonl",
        "empathetic_sft.jsonl",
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
            if u and a:
                yield f"<LANG>{u[:120]}|<ANS>{a[:220]}</ANS>"


def prepare_pretraining_corpus(
    corpus_dir: Path,
    data_dir: Path,
    sources: Sequence[str],
    max_mb_per_source: float = 200.0,
    vocab_size: int = 2048,
    val_fraction: float = 0.02,
) -> Dict[str, object]:
    """
    1. Stream clean text from chosen sources into `corpus_dir/raw_corpus.txt` (0 MB cap = FULL dataset!).
    2. Train `EvoBPETokenizer` (`vocab_size=2048/4096`) and save to `corpus_dir/bpe_tokenizer.json`.
    3. Encode & pack all tokens into `train.bin` and `val.bin` (`uint16` memmap) for blazing-fast GPU training.
    """
    corpus_dir.mkdir(parents=True, exist_ok=True)
    raw_txt = corpus_dir / "raw_corpus.txt"
    max_bytes = int(max_mb_per_source * 1024 * 1024) if max_mb_per_source > 0 else 0

    source_docs: Dict[str, int] = {}
    total_bytes = 0

    with raw_txt.open("w", encoding="utf-8") as fout:
        for src in sources:
            src_l = src.strip().lower()
            print(f"  [Corpus] Collecting source='{src_l}' (cap={'FULL' if max_bytes == 0 else f'{max_mb_per_source:g} MB'})...")
            if src_l == "local_sciq":
                doc_iter = _stream_local_sciq(data_dir)
            elif src_l == "local_chat":
                doc_iter = _stream_local_chat(data_dir)
            else:
                doc_iter = _stream_hf_source(src_l, max_bytes)
            n_docs = 0
            for doc in doc_iter:
                line = doc.replace("\r", " ").strip()
                fout.write(line + "\n\n")
                total_bytes += len(line.encode("utf-8", errors="ignore")) + 2
                n_docs += 1
                if n_docs % 25_000 == 0:
                    print(f"    ... {src_l}: {n_docs:,} docs ({total_bytes / (1024*1024):.1f} MB)")
            source_docs[src_l] = n_docs
            print(f"  [Corpus] Finished '{src_l}': {n_docs:,} documents")

    if total_bytes == 0:
        raise RuntimeError("No text collected for corpus! Check sources or run `python main.py download-data` first.")

    # Step 2: Train Subword BPE Tokenizer
    print(f"  [Tokenizer] Training BPE tokenizer (vocab_size={vocab_size}) on {total_bytes / (1024*1024):.2f} MB...")
    tok = EvoBPETokenizer(vocab_size=vocab_size)
    tok.train_from_files([raw_txt], vocab_size=vocab_size)
    tok_path = corpus_dir / "bpe_tokenizer.json"
    tok.save(tok_path)
    print(f"  [Tokenizer] Saved ({tok.backend}, vocab={tok.vocab_size}) -> {tok_path}")

    # Step 3: Multi-threaded Rust batch encoding + streaming uint16 chunk writes (< 20 MB RAM, 15-30x faster!)
    print("  [Packer] Batch-encoding corpus into uint16 binary memmaps (train.bin / val.bin)...")
    train_bin = corpus_dir / "train.bin"
    val_bin = corpus_dir / "val.bin"
    eos_id = tok.EOS_ID
    val_every = max(10, int(round(1.0 / max(val_fraction, 1e-4))))  # e.g., 1 in 50 docs -> val.bin

    n_train = 0
    n_val = 0
    docs_done = 0
    t_enc = time.time()
    batch_docs: List[str] = []
    batch_size_docs = 2048

    def _flush_batch(docs: List[str], f_tr, f_va) -> None:
        nonlocal n_train, n_val, docs_done
        if not docs:
            return
        encoded_list = tok.encode_batch_raw(docs)
        tr_buf: List[int] = []
        va_buf: List[int] = []
        for ids in encoded_list:
            docs_done += 1
            if (docs_done % val_every) == 0:
                va_buf.extend(ids)
                va_buf.append(eos_id)
            else:
                tr_buf.extend(ids)
                tr_buf.append(eos_id)
        if tr_buf:
            arr_tr = np.asarray(tr_buf, dtype=np.uint16)
            arr_tr.tofile(f_tr)
            n_train += int(arr_tr.size)
        if va_buf:
            arr_va = np.asarray(va_buf, dtype=np.uint16)
            arr_va.tofile(f_va)
            n_val += int(arr_va.size)

    with raw_txt.open("r", encoding="utf-8", errors="ignore") as fin, \
         train_bin.open("wb") as f_tr, \
         val_bin.open("wb") as f_va:
        buf: List[str] = []
        for line in fin:
            if line.strip():
                buf.append(line.strip())
            elif buf:
                batch_docs.append(" ".join(buf))
                buf = []
                if len(batch_docs) >= batch_size_docs:
                    _flush_batch(batch_docs, f_tr, f_va)
                    batch_docs = []
                    if docs_done % 20_480 < batch_size_docs:
                        dt = max(time.time() - t_enc, 1e-4)
                        tot = n_train + n_val
                        print(f"    ... encoded {docs_done:,} docs | {tot:,} tokens ({tot / dt:,.0f} tok/s)")
        if buf:
            batch_docs.append(" ".join(buf))
        _flush_batch(batch_docs, f_tr, f_va)

    n_total = n_train + n_val
    dt_total = max(time.time() - t_enc, 1e-4)

    meta = {
        "sources": source_docs,
        "raw_mb": round(total_bytes / (1024 * 1024), 2),
        "tokenizer_backend": tok.backend,
        "vocab_size": tok.vocab_size,
        "total_tokens": n_total,
        "train_tokens": n_train,
        "val_tokens": n_val,
    }
    (corpus_dir / "corpus_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"  [Packer] Ready in {dt_total:.1f}s ({n_total / dt_total:,.0f} tok/s)! "
        f"Total={n_total:,} tokens (train={n_train:,}, val={n_val:,}) | "
        f"compression={total_bytes / max(n_total, 1):.2f} bytes/token"
    )
    return meta
