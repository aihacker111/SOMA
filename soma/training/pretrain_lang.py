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
        self.rng = np.random.default_rng(seed)

        train_bin = corpus_dir / "train.bin"
        val_bin = corpus_dir / "val.bin"
        if not train_bin.exists() or not val_bin.exists():
            raise FileNotFoundError(
                f"Pretraining memmaps not found in '{corpus_dir}'. Run `python main.py prepare-corpus` first!"
            )
        self.train_data = np.memmap(str(train_bin), dtype=np.uint16, mode="r")
        self.val_data = np.memmap(str(val_bin), dtype=np.uint16, mode="r")

        self.optimizer = torch.optim.AdamW(self.organism.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.05)
        self.scaler = torch.amp.GradScaler(
            "cuda",
            enabled=(runtime.use_amp and runtime.mode == "cuda" and runtime.amp_dtype == torch.float16),
        )
        self.metrics_path = self.run_dir / "pretrain_metrics.jsonl"
        if self.metrics_path.exists():
            self.metrics_path.unlink()

    def _sample_packed_batch(self, split: str, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        arr = self.train_data if split == "train" else self.val_data
        eff_len = min(self.seq_len, max(16, int(arr.size) - 2))
        max_start = max(1, int(arr.size) - eff_len - 1)
        starts = self.rng.integers(0, max_start, size=(batch_size,))
        x = np.stack([arr[s : s + eff_len].astype(np.int64) for s in starts], axis=0)
        y = np.stack([arr[s + 1 : s + 1 + eff_len].astype(np.int64) for s in starts], axis=0)
        return (
            torch.from_numpy(x).to(self.runtime.device),
            torch.from_numpy(y).to(self.runtime.device),
        )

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
            f"tokens/step={tokens_per_step:,} | planned={tokens_per_step * total_steps:,} tokens\n"
        )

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

        for step in range(1, total_steps + 1):
            lr = self._set_lr(step, total_steps)
            self.organism.train()
            self.optimizer.zero_grad(set_to_none=True)

            acc_lm, acc_mid, acc_loops = 0.0, 0.0, 0.0
            for _ in range(grad_accum):
                x, y = self._sample_packed_batch("train", batch_size)
                with autocast_context(self.runtime):
                    logits, mid_logits, halt_kl, eff_l = self.organism.forward_text_only(x, loops=loops)
                    lm_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
                    mid_loss = F.cross_entropy(mid_logits.reshape(-1, mid_logits.size(-1)), y.reshape(-1))
                    loss = (lm_loss + self.deep_supervision_weight * mid_loss + self.halt_kl_weight * halt_kl) / grad_accum
                self.scaler.scale(loss).backward()
                acc_lm += float(lm_loss.item()) / grad_accum
                acc_mid += float(mid_loss.item()) / grad_accum
                acc_loops += (float(eff_l.item()) if isinstance(eff_l, torch.Tensor) else float(eff_l)) / grad_accum

            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.organism.parameters(), max_norm=1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            is_log = step == 1 or step % max(1, min(eval_every, total_steps // 5 or 1)) == 0 or step == total_steps
            dt = max(time.time() - t0, 1e-4)
            tok_s = (step * tokens_per_step) / dt
            if is_log:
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
            if pre_bar.is_tty:
                pre_bar.update(
                    step,
                    info=f"lm={acc_lm:.3f} lr={lr:.1e} {tok_s:,.0f} tok/s",
                )

            if step % max(1, save_every) == 0:
                self.save_checkpoint(step, last_val_loss, last_val_ppl)

        pre_bar.close(keep_final=False)
        self.save_checkpoint(total_steps, last_val_loss, last_val_ppl)
        print(f"\n[SOMA v1.0] Saved pretrained BPE checkpoint -> {(self.run_dir / 'organism.pt').resolve()}\n", flush=True)
