"""High-Throughput Language Pretraining Engine (Stage 1 of Full-Dataset Pipeline).

Features:
  - Zero-RAM-overhead `np.memmap` uint16 packed batches (`train.bin` / `val.bin`)
  - Linear Warmup + Cosine Decay LR schedule
  - Gradient Accumulation for large effective batch sizes on any GPU
  - Deep Supervision + PonderNet Halting KL + Engram RAM co-training
  - Periodic Validation Perplexity, live text samples & checkpoint saving (with BPE tokenizer bundled!)
"""

from __future__ import annotations

import json
import math
import shutil
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from soma.core.bpe_tokenizer import EvoBPETokenizer
from soma.core.device import RuntimeDevice, autocast_context
from soma.core.organism import EvoOrganism
from .evolution import _LiveProgressBar


class LanguagePretrainer:
    """Fast Chinchilla-style Stage 1 Language Pretrainer for EvoOrganism (Looped CPU + Engram RAM)."""

    def __init__(
        self,
        organism: EvoOrganism,
        tokenizer: EvoBPETokenizer,
        corpus_dir: Path,
        runtime: RuntimeDevice,
        run_dir: Path,
        seq_len: int = 256,
        lr: float = 2.5e-3,
        min_lr: float = 2.5e-4,
        warmup_steps: int = 200,
        deep_supervision_weight: float = 0.20,
        halt_kl_weight: float = 0.03,
        chat_dir: Optional[Path] = None,
        chat_mix: float = 0.12,
        seed: int = 42,
    ) -> None:
        self.organism = organism.to(runtime.device)
        self.tokenizer = tokenizer
        self.corpus_dir = corpus_dir
        self.runtime = runtime
        self.run_dir = run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.seq_len = seq_len
        self.base_lr = lr
        self.min_lr = min_lr
        self.warmup_steps = warmup_steps
        self.deep_supervision_weight = deep_supervision_weight
        self.halt_kl_weight = halt_kl_weight
        self.chat_mix = max(0.0, min(0.5, float(chat_mix)))
        self.rng = np.random.default_rng(seed)

        train_bin = corpus_dir / "train.bin"
        val_bin = corpus_dir / "val.bin"
        if not train_bin.exists() or not val_bin.exists():
            raise FileNotFoundError(
                f"Pretraining memmaps not found in '{corpus_dir}'. Run `python main.py prepare-corpus` first!"
            )
        self.train_data = np.memmap(str(train_bin), dtype=np.uint16, mode="r")
        self.val_data = np.memmap(str(val_bin), dtype=np.uint16, mode="r")

        # Live Mixed-Dialogue Pretraining (SmolLM2 / Qwen3 style, ZERO need to repack train.bin!):
        # Encodes all downloaded everyday chat datasets in <1s and blends them directly into every pretrain batch!
        self.chat_data: Optional[np.ndarray] = None
        self.chat_dialog_count: int = 0
        self.chat_dir: Optional[Path] = chat_dir
        if chat_dir is not None and self.chat_mix > 0.0 and chat_dir.exists():
            self.chat_data, self.chat_dialog_count = self._build_chat_token_buffer(chat_dir)

        # Use single-kernel Fused CUDA AdamW on GPU (5-10x faster optimizer step for compact <=5M models!)
        use_fused = runtime.mode == "cuda"
        try:
            self.optimizer = torch.optim.AdamW(
                self.organism.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.05, fused=use_fused
            )
        except TypeError:
            self.optimizer = torch.optim.AdamW(self.organism.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.05)
        self.scaler = torch.amp.GradScaler(
            "cuda",
            enabled=(runtime.use_amp and runtime.mode == "cuda" and runtime.amp_dtype == torch.float16),
        )
        self.metrics_path = self.run_dir / "pretrain_metrics.jsonl"
        if self.metrics_path.exists():
            self.metrics_path.unlink()

    def _build_chat_token_buffer(self, chat_dir: Path) -> tuple[Optional[np.ndarray], int]:
        """Pack local everyday chat JSONLs into a fast uint16 RAM buffer (<1s via Rust BPE batch encoding)."""
        primary_files = (
            "daily_dialog_chat.jsonl",
            "everyday_chat.jsonl",
            "no_robots_chat.jsonl",
            "smoltalk_sft.jsonl",
            "dolly15k_sft.jsonl",
            "oasst2_sft.jsonl",
        )
        primary_texts: list[str] = []
        empathy_texts: list[str] = []

        def _read_pairs(path: Path) -> list[str]:
            out_l: list[str] = []
            if not path.exists():
                return out_l
            for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                u = " ".join(str(r.get("user", "")).split()).strip()
                a = " ".join(str(r.get("assistant", "")).split()).strip()
                if u and a:
                    # Clean conversational format using SOMA's own tags so Phase 1 -> Phase 2 transfer is seamless!
                    out_l.append(f"<LANG>{u[:120]}|<ANS>{a[:220]}</ANS>")
            return out_l

        for fname in primary_files:
            primary_texts.extend(_read_pairs(chat_dir / fname))
        empathy_texts.extend(_read_pairs(chat_dir / "empathetic_sft.jsonl"))

        if not primary_texts and not empathy_texts:
            return None, 0

        # Balance empathetic chat at <= 25% of everyday dialogue so it adds warmth without dominating!
        if primary_texts and empathy_texts:
            emp_cap = max(500, int(len(primary_texts) * 0.25))
            if len(empathy_texts) > emp_cap:
                idx = self.rng.choice(len(empathy_texts), size=emp_cap, replace=False)
                empathy_texts = [empathy_texts[int(i)] for i in idx]

        all_texts = primary_texts + empathy_texts
        order = self.rng.permutation(len(all_texts))
        shuffled = [all_texts[int(i)] for i in order]

        eos_id = self.tokenizer.EOS_ID
        bos_id = self.tokenizer.BOS_ID
        flat_ids: list[int] = []
        chunk_sz = 2048
        for i in range(0, len(shuffled), chunk_sz):
            batch_enc = self.tokenizer.encode_batch_raw(shuffled[i : i + chunk_sz])
            for ids in batch_enc:
                if ids:
                    flat_ids.append(bos_id)
                    flat_ids.extend(ids)
                    flat_ids.append(eos_id)

        if len(flat_ids) < self.seq_len + 4:
            return None, 0
        return np.asarray(flat_ids, dtype=np.uint16), len(all_texts)

    def _sample_packed_batch(self, split: str, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        arr = self.train_data if split == "train" else self.val_data
        eff_len = min(self.seq_len, max(16, int(arr.size) - 2))

        n_chat = 0
        if split == "train" and self.chat_data is not None and self.chat_mix > 0.0 and int(self.chat_data.size) > eff_len + 2:
            n_chat = min(batch_size - 1, max(1, int(round(batch_size * self.chat_mix)))) if batch_size >= 2 else 0
        n_main = batch_size - n_chat

        max_start = max(1, int(arr.size) - eff_len - 1)
        starts = self.rng.integers(0, max_start, size=(n_main,), dtype=np.int64)
        offs = np.arange(eff_len + 1, dtype=np.int64)
        # Single vectorized C-level slice instead of Python per-row list comprehension!
        main_blk = arr[starts[:, None] + offs[None, :]].astype(np.int64)
        x_parts = [main_blk[:, :-1]]
        y_parts = [main_blk[:, 1:]]

        if n_chat > 0 and self.chat_data is not None:
            c_arr = self.chat_data
            c_max = max(1, int(c_arr.size) - eff_len - 1)
            c_starts = self.rng.integers(0, c_max, size=(n_chat,), dtype=np.int64)
            c_blk = c_arr[c_starts[:, None] + offs[None, :]].astype(np.int64)
            x_parts.append(c_blk[:, :-1])
            y_parts.append(c_blk[:, 1:])

        x = np.concatenate(x_parts, axis=0) if len(x_parts) > 1 else x_parts[0]
        y = np.concatenate(y_parts, axis=0) if len(y_parts) > 1 else y_parts[0]
        x_t = torch.from_numpy(x)
        y_t = torch.from_numpy(y)
        if self.runtime.mode == "cuda":
            x_t = x_t.pin_memory().to(self.runtime.device, non_blocking=True)
            y_t = y_t.pin_memory().to(self.runtime.device, non_blocking=True)
            return x_t, y_t
        return x_t.to(self.runtime.device), y_t.to(self.runtime.device)

    def _set_lr(self, step: int, total_steps: int) -> float:
        if step <= self.warmup_steps:
            lr = self.base_lr * (step / max(1, self.warmup_steps))
        else:
            progress = min(1.0, (step - self.warmup_steps) / max(1, total_steps - self.warmup_steps))
            lr = self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1.0 + math.cos(math.pi * progress))
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr
        return lr

    @torch.no_grad()
    def evaluate_val(self, batch_size: int, eval_batches: int = 6, loops: Optional[int] = None) -> tuple[float, float]:
        self.organism.eval()
        losses = []
        for _ in range(eval_batches):
            x, y = self._sample_packed_batch("val", batch_size)
            with autocast_context(self.runtime):
                logits, _, _, _ = self.organism.forward_text_only(x, loops=loops)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            losses.append(float(loss.item()))
        mean_loss = sum(losses) / max(len(losses), 1)
        ppl = math.exp(min(mean_loss, 20.0))
        return mean_loss, ppl

    def save_checkpoint(self, step: int, val_loss: float, val_ppl: float) -> None:
        # Copy the BPE tokenizer right into run_dir so `--resume` and `chat` are 100% self-contained!
        for fname in ("bpe_tokenizer.json", "bpe_tokenizer.hf.json"):
            src = self.corpus_dir / fname
            if src.exists():
                shutil.copy2(src, self.run_dir / fname)

        ckpt_path = self.run_dir / "organism.pt"
        torch.save(
            {
                "config": {
                    "d_model": self.organism.d_model,
                    "n_heads": self.organism.n_heads,
                    "n_kv_heads": self.organism.n_kv_heads,
                    "mlp_hidden": self.organism.mlp_hidden,
                    "n_blocks_per_cell": self.organism.n_blocks_per_cell,
                    "prelude_layers": self.organism.prelude_layers,
                    "coda_layers": self.organism.coda_layers,
                    "engram_buckets": self.organism.engram_buckets,
                    "engram_dim": self.organism.engram_dim,
                    "jepa_hidden": self.organism.jepa_hidden,
                    "vocab_size": self.organism.vocab_size,
                    "max_seq_len": self.organism.max_seq_len,
                    "image_size": self.organism.image_size,
                    "image_channels": self.organism.image_channels,
                    "default_loops": self.organism.default_loops,
                    "max_loops": self.organism.max_loops,
                    "max_cells": self.organism.max_cells,
                    "top_k_cells": self.organism.top_k_cells,
                    "num_cells": self.organism.num_cells,
                    "tokenizer_file": "bpe_tokenizer.json",
                },
                "cell_metadata": [
                    {
                        "index": i,
                        "specialty": c.specialty,
                        "generation": c.generation,
                        "default_loops": c.default_loops,
                        "fitness_ema": round(float(c.fitness_ema.item()), 4),
                        "usage_ema": round(float(c.usage_ema.item()), 4),
                    }
                    for i, c in enumerate(self.organism.cells)
                ],
                "pretrain_stats": {"step": step, "val_loss": round(val_loss, 4), "val_ppl": round(val_ppl, 2)},
                "parameter_breakdown": self.organism.parameter_breakdown(),
                "state_dict": {
                    k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): v
                    for k, v in self.organism.state_dict().items()
                },
            },
            ckpt_path,
        )

    def train(
        self,
        total_steps: int,
        batch_size: int = 64,
        grad_accum: int = 1,
        loops: int = 6,
        eval_every: int = 250,
        save_every: int = 500,
    ) -> None:
        stats = self.organism.parameter_breakdown()
        tokens_per_step = batch_size * grad_accum * min(self.seq_len, max(16, int(self.train_data.size) - 2))
        print(f"\n[SOMA v1.0 Language Pretraining] Device={self.runtime.description}")
        print(
            f"  Model : {stats['organism_total']:,} params ({self.organism.max_cells}-cell cap={stats['max_cells_projected_total']:,} <= 5M) | "
            f"d={self.organism.d_model} GQA={self.organism.n_heads}Q/{self.organism.n_kv_heads}KV Pre/Coda={self.organism.prelude_layers}/{self.organism.coda_layers} | "
            f"vocab={self.tokenizer.vocab_size} ({self.tokenizer.backend}) | loops={loops}"
        )
        print(
            f"  Corpus: train={self.train_data.size:,} tokens, val={self.val_data.size:,} tokens | "
            f"tokens/step={tokens_per_step:,} | planned={tokens_per_step * total_steps:,} tokens"
        )
        if self.chat_data is not None and self.chat_mix > 0.0:
            print(
                f"  ChatMix: {self.chat_mix * 100:.0f}% of every batch blended from {self.chat_dialog_count:,} "
                f"everyday dialogues ({self.chat_data.size:,} tokens in '{self.chat_dir}')"
            )
        print()

        t0 = time.time()
        best_val = float("inf")
        last_val_loss, last_val_ppl = 0.0, 0.0
        pre_bar = _LiveProgressBar(
            "PRETRAIN",
            total=total_steps,
            width=20,
            min_interval=0.25,
            log_every_non_tty=max(1, min(eval_every, total_steps // 10 if total_steps >= 10 else 1)),
        )

        last_lm_disp = 0.0
        for step in range(1, total_steps + 1):
            lr = self._set_lr(step, total_steps)
            self.organism.train()
            self.optimizer.zero_grad(set_to_none=True)

            # Accumulate scalar metrics on GPU with ZERO `.item()` CPU-GPU sync stalls inside the hot loop!
            acc_lm_t = torch.zeros((), device=self.runtime.device, dtype=torch.float32)
            acc_mid_t = torch.zeros((), device=self.runtime.device, dtype=torch.float32)
            acc_loops_t = torch.zeros((), device=self.runtime.device, dtype=torch.float32)
            for _ in range(grad_accum):
                x, y = self._sample_packed_batch("train", batch_size)
                with autocast_context(self.runtime):
                    logits, mid_logits, halt_kl, eff_l = self.organism.forward_text_only(x, loops=loops)
                    lm_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
                    mid_loss = F.cross_entropy(mid_logits.reshape(-1, mid_logits.size(-1)), y.reshape(-1))
                    loss = (lm_loss + self.deep_supervision_weight * mid_loss + self.halt_kl_weight * halt_kl) / grad_accum
                self.scaler.scale(loss).backward()
                acc_lm_t = acc_lm_t + lm_loss.detach().float() / grad_accum
                acc_mid_t = acc_mid_t + mid_loss.detach().float() / grad_accum
                eff_t = eff_l.detach().float() if isinstance(eff_l, torch.Tensor) else torch.tensor(float(eff_l), device=self.runtime.device)
                acc_loops_t = acc_loops_t + eff_t / grad_accum

            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.organism.parameters(), max_norm=1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            is_log = step == 1 or step % max(1, min(eval_every, total_steps // 5 or 1)) == 0 or step == total_steps
            need_bar_sync = pre_bar.is_tty and (step == 1 or step % 20 == 0 or step == total_steps)
            dt = max(time.time() - t0, 1e-4)
            tok_s = (step * tokens_per_step) / dt
            if is_log:
                acc_lm = float(acc_lm_t.item())
                acc_mid = float(acc_mid_t.item())
                acc_loops = float(acc_loops_t.item())
                last_lm_disp = acc_lm
                pre_bar.clear()
                # Use same batch_size as training so torch.compile reuses the SINGLE compiled kernel (0 recompiles!)
                val_loss, val_ppl = self.evaluate_val(batch_size=batch_size, eval_batches=2, loops=loops)
                last_val_loss, last_val_ppl = val_loss, val_ppl
                print(
                    f"  step {step:5d}/{total_steps} | lr={lr:.2e} | "
                    f"train_lm={acc_lm:.4f} (mid={acc_mid:.4f}) | val_lm={val_loss:.4f} (ppl={val_ppl:.2f}) | "
                    f"loops={acc_loops:.1f} | {tok_s:,.0f} tok/s",
                    flush=True,
                )
                with self.metrics_path.open("a", encoding="utf-8") as f:
                    f.write(
                        json.dumps(
                            {
                                "step": step,
                                "lr": round(lr, 6),
                                "train_lm": round(acc_lm, 4),
                                "val_lm": round(val_loss, 4),
                                "val_ppl": round(val_ppl, 2),
                                "tokens_seen": step * tokens_per_step,
                            }
                        )
                        + "\n"
                    )
                if val_loss < best_val:
                    best_val = val_loss
                    self.save_checkpoint(step, val_loss, val_ppl)

                # Print live fluent generation preview so you can watch language emerge!
                sample_out = self.organism.generate_text_continuation(
                    "Science explains that", self.tokenizer, max_new_tokens=28, loops=loops
                )
                print(f'    [Sample] "Science explains that {sample_out}"', flush=True)
            elif need_bar_sync:
                last_lm_disp = float(acc_lm_t.item())
            if pre_bar.is_tty and (is_log or need_bar_sync):
                pre_bar.update(
                    step,
                    info=f"lm={last_lm_disp:.3f} lr={lr:.1e} {tok_s:,.0f} tok/s",
                    force=is_log,
                )

            if step % max(1, save_every) == 0:
                self.save_checkpoint(step, last_val_loss, last_val_ppl)

        pre_bar.close(keep_final=False)
        self.save_checkpoint(total_steps, last_val_loss, last_val_ppl)
        print(f"\n[SOMA v1.0] Saved pretrained BPE checkpoint -> {(self.run_dir / 'organism.pt').resolve()}\n", flush=True)
