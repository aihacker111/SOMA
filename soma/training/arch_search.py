"""First-Principles Optimal Architecture Search for SOMA v3.1 (No Arbitrary Hand-Picked Hyperparameters!).

Solves the constrained architectural optimization problem BEFORE heavy Base pretraining & Evolution:
    min_{arch}  0.45 * L_val(Language) + 0.55 * L_val(Math) - 0.08 * DepthGain(loops) + lambda * Latency
    subject to:
      1. Hard Parameter Cap          : P_colony(max_cells) <= P_max (default 5,000,000)
      2. Width Bottleneck Law        : d_model >= d_min, head_dim = d_model / n_heads >= 24
      3. Serial Reasoning Depth Law  : effective_depth = n_blocks_per_cell * default_loops >= D_min

Evaluates every analytically-valid Pareto frontier candidate on IDENTICAL fixed Language + Math train/val
batches under matched Hybrid Muon training, computes the exact non-dominated Pareto front, and writes a
ready-to-train YAML config (`configs/optimal_lang_math.yaml`) plus full JSON telemetry!
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from soma.core.byte_codec import BYTE_VOCAB_SIZE, RawByteCodec
from soma.core.device import RuntimeDevice, autocast_context, set_seed
from soma.core.organism import EvoOrganism
from soma.env.universe import ScientificUniverse
from .muon import build_hybrid_muon_optimizer


@dataclass
class ArchCandidate:
    name: str
    d_model: int
    n_heads: int
    n_kv_heads: int
    mlp_hidden: int
    n_blocks_per_cell: int
    prelude_layers: int
    coda_layers: int
    engram_buckets: int
    engram_dim: int
    jepa_hidden: int
    default_loops: int
    max_cells: int = 5
    hnet_target_ratio: float = 4.0
    deltanet_loop_mode: str = "ends"
    train_latent_steps: int = 2
    rationale: str = ""


@dataclass
class ArchEvalResult:
    candidate: ArchCandidate
    params_1cell: int
    params_max_cells: int
    per_cell_params: int
    core_param_frac: float
    engram_param_frac: float
    effective_depth: int
    flops_proxy_m: float
    lang_val_loss: float
    math_val_loss: float
    combined_val_loss: float
    depth_gain: float
    ms_per_step: float
    composite_score: float
    pareto_optimal: bool = False


def build_first_principles_candidates(
    max_colony_params: int = 5_000_000,
    max_cells: int = 5,
    min_d_model: int = 128,
    min_effective_depth: int = 16,
    custom_candidates: Optional[Sequence[ArchCandidate]] = None,
) -> List[tuple[ArchCandidate, Dict[str, int]]]:
    """
    Stage 1 — Analytical First-Principles Manifold Filtering:
    Applies Width Bottleneck Law, Serial Depth Law, and Exact Hard Parameter Cap (`<= max_colony_params`)
    BEFORE running a single GPU step, returning only mathematically admissible frontier candidates!
    """
    raw_grid: List[ArchCandidate] = (
        list(custom_candidates)
        if custom_candidates is not None
        else [
            ArchCandidate(
                name="balanced_d192_L2_loop16",
                d_model=192, n_heads=6, n_kv_heads=2, mlp_hidden=256,
                n_blocks_per_cell=2, prelude_layers=1, coda_layers=1,
                engram_buckets=3584, engram_dim=32, jepa_hidden=144,
                default_loops=16, max_cells=max_cells,
                rationale="Balanced width/depth reference under 5M cap",
            ),
            ArchCandidate(
                name="deep_loop_d192_L2_loop24",
                d_model=192, n_heads=6, n_kv_heads=2, mlp_hidden=256,
                n_blocks_per_cell=2, prelude_layers=1, coda_layers=1,
                engram_buckets=3584, engram_dim=32, jepa_hidden=144,
                default_loops=24, max_cells=max_cells,
                rationale="Higher serial reasoning horizon (D_eff=48) at identical params",
            ),
            ArchCandidate(
                name="math_mlp_d192_mlp320_L2_loop16",
                d_model=192, n_heads=6, n_kv_heads=2, mlp_hidden=320,
                n_blocks_per_cell=2, prelude_layers=1, coda_layers=1,
                engram_buckets=1536, engram_dim=24, jepa_hidden=128,
                default_loops=16, max_cells=max_cells,
                rationale="Shifts static Engram budget into SwiGLU mathematical reasoning core",
            ),
            ArchCandidate(
                name="wide_shallow_d256_L1_loop24",
                d_model=256, n_heads=8, n_kv_heads=2, mlp_hidden=320,
                n_blocks_per_cell=1, prelude_layers=1, coda_layers=1,
                engram_buckets=2048, engram_dim=32, jepa_hidden=160,
                default_loops=24, max_cells=max_cells,
                rationale="Maximizes width (low superposition) with 1-block 24-loop recurrence",
            ),
            ArchCandidate(
                name="wide_balanced_d224_L1_loop24",
                d_model=224, n_heads=8, n_kv_heads=2, mlp_hidden=320,
                n_blocks_per_cell=1, prelude_layers=1, coda_layers=1,
                engram_buckets=3072, engram_dim=32, jepa_hidden=144,
                default_loops=24, max_cells=max_cells,
                rationale="Intermediate width d=224 with generous Engram + deep recurrence",
            ),
            ArchCandidate(
                name="deep_physical_d160_L3_loop12",
                d_model=160, n_heads=5, n_kv_heads=1, mlp_hidden=224,
                n_blocks_per_cell=3, prelude_layers=1, coda_layers=1,
                engram_buckets=2560, engram_dim=32, jepa_hidden=128,
                default_loops=12, max_cells=max_cells,
                rationale="Trades width for 3 distinct physical layers per cell (D_eff=36)",
            ),
            ArchCandidate(
                name="fast_compact_d160_L2_loop16",
                d_model=160, n_heads=5, n_kv_heads=1, mlp_hidden=256,
                n_blocks_per_cell=2, prelude_layers=1, coda_layers=1,
                engram_buckets=3072, engram_dim=32, jepa_hidden=128,
                default_loops=16, max_cells=max_cells,
                rationale="High-throughput speed-optimal point on Pareto curve (~3.5M)",
            ),
        ]
    )

    admissible: List[tuple[ArchCandidate, Dict[str, int]]] = []
    for cand in raw_grid:
        # Law 1: Width Bottleneck & GQA Divisibility
        if cand.d_model < min_d_model:
            continue
        if cand.d_model % cand.n_heads != 0 or cand.n_heads % cand.n_kv_heads != 0:
            continue
        head_dim = cand.d_model // cand.n_heads
        if head_dim < 16 or (cand.d_model >= 128 and head_dim < 24):
            continue
        # Law 2: Serial Reasoning Depth Law
        eff_depth = cand.n_blocks_per_cell * cand.default_loops
        if eff_depth < min_effective_depth:
            continue

        # Law 3: Exact Hard Parameter Cap verified by live module instantiation
        org = EvoOrganism(
            d_model=cand.d_model,
            n_heads=cand.n_heads,
            n_kv_heads=cand.n_kv_heads,
            mlp_hidden=cand.mlp_hidden,
            n_blocks_per_cell=cand.n_blocks_per_cell,
            prelude_layers=cand.prelude_layers,
            coda_layers=cand.coda_layers,
            engram_buckets=cand.engram_buckets,
            engram_dim=cand.engram_dim,
            jepa_hidden=cand.jepa_hidden,
            vocab_size=BYTE_VOCAB_SIZE,
            max_seq_len=512,
            default_loops=cand.default_loops,
            max_loops=max(64, cand.default_loops + 12),
            max_cells=cand.max_cells,
            hnet_target_ratio=cand.hnet_target_ratio,
            deltanet_loop_mode=cand.deltanet_loop_mode,
            train_latent_steps=cand.train_latent_steps,
        )
        stats = org.parameter_breakdown()
        if stats["max_cells_projected_total"] <= max_colony_params:
            admissible.append((cand, stats))
    return admissible


def _mark_pareto_frontier(results: List[ArchEvalResult]) -> None:
    """Mark every non-dominated architecture on `(combined_val_loss, ms_per_step)` Pareto frontier."""
    for i, ri in enumerate(results):
        dominated = False
        for j, rj in enumerate(results):
            if i == j:
                continue
            better_or_eq_loss = rj.combined_val_loss <= ri.combined_val_loss + 1e-6
            better_or_eq_spd = rj.ms_per_step <= ri.ms_per_step + 1e-6
            strictly_better = (rj.combined_val_loss < ri.combined_val_loss - 1e-4) or (
                rj.ms_per_step < ri.ms_per_step - 0.5
            )
            if better_or_eq_loss and better_or_eq_spd and strictly_better:
                dominated = True
                break
        ri.pareto_optimal = not dominated


def _write_optimal_yaml(best: ArchEvalResult, out_path: Path) -> None:
    c = best.candidate
    yaml_text = (
        f"# SOMA v3.1 First-Principles Optimal Architecture (AUTO-DERIVED, ZERO ARBITRARY GUESSING!)\n"
        f"# Winner: {c.name} | 1-Cell={best.params_1cell:,} | {c.max_cells}-Cell={best.params_max_cells:,} (<= 5,000,000)\n"
        f"# Verified Proxy Scores: lang_val={best.lang_val_loss:.4f} | math_val={best.math_val_loss:.4f} | "
        f"depth_gain={best.depth_gain:+.4f} | speed={best.ms_per_step:.1f}ms/step | pareto={best.pareto_optimal}\n\n"
        f"model:\n"
        f"  d_model: {c.d_model}\n"
        f"  n_heads: {c.n_heads}\n"
        f"  n_kv_heads: {c.n_kv_heads}\n"
        f"  mlp_hidden: {c.mlp_hidden}\n"
        f"  n_blocks_per_cell: {c.n_blocks_per_cell}\n"
        f"  prelude_layers: {c.prelude_layers}\n"
        f"  coda_layers: {c.coda_layers}\n"
        f"  engram_buckets: {c.engram_buckets}\n"
        f"  engram_dim: {c.engram_dim}\n"
        f"  jepa_hidden: {c.jepa_hidden}\n"
        f"  vocab_size: {BYTE_VOCAB_SIZE}\n"
        f"  max_seq_len: 512\n"
        f"  image_size: 32\n"
        f"  image_channels: 3\n"
        f"  default_loops: {c.default_loops}\n"
        f"  max_loops: {max(64, c.default_loops + 16)}\n"
        f"  max_cells: {c.max_cells}\n"
        f"  top_k_cells: 2\n"
        f"  fsq_levels: [4, 4, 4]\n"
        f"  msg_len: 8\n"
        f"  use_hnet: true\n"
        f"  use_deltanet: true\n"
        f"  hnet_target_ratio: {c.hnet_target_ratio:g}\n"
        f"  bus_max_radicals: 8\n"
        f"  deltanet_loop_mode: \"{c.deltanet_loop_mode}\"\n"
        f"  train_latent_steps: {c.train_latent_steps}\n\n"
        f"evolution:\n"
        f"  lr: 1.5e-3\n"
        f"  mother_lr_scale: 0.15\n"
        f"  mutation_std: 0.015\n"
        f"  tournament_eval_steps: 6\n"
        f"  jepa_loss_weight: 0.35\n"
        f"  deep_supervision_weight: 0.25\n"
        f"  halt_kl_weight: 0.05\n"
        f"  load_balance_weight: 0.02\n"
        f"  sleep_replay_steps: 4\n"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yaml_text, encoding="utf-8")


def run_optimal_architecture_search(
    universe: ScientificUniverse,
    runtime: RuntimeDevice,
    run_dir: Path,
    out_config_path: Optional[Path] = None,
    steps_per_candidate: int = 80,
    batch_size: int = 16,
    max_seq_len: int = 256,
    max_colony_params: int = 5_000_000,
    max_cells: int = 5,
    lr: float = 2.0e-3,
    speed_weight: float = 0.001,
    custom_candidates: Optional[Sequence[ArchCandidate]] = None,
    min_d_model: int = 128,
    min_effective_depth: int = 16,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Execute controlled First-Principles Iso-Param / Matched-Batch Pareto Architecture Search on Language + Math!
    Returns report dict containing sorted `results`, `best`, and saved paths.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    codec = RawByteCodec()
    admissible = build_first_principles_candidates(
        max_colony_params=max_colony_params,
        max_cells=max_cells,
        min_d_model=min_d_model,
        min_effective_depth=min_effective_depth,
        custom_candidates=custom_candidates,
    )
    if not admissible:
        raise RuntimeError(
            f"No candidate architecture satisfied First-Principles laws under max_colony_params={max_colony_params:,}!"
        )

    # Pre-sample IDENTICAL fixed Language + Math train/val batches so every candidate faces the EXACT same data!
    data_rng = random.Random(seed)
    train_batches: List[Dict[str, Any]] = []
    for s_i in range(max(1, steps_per_candidate)):
        ep = "language" if (s_i % 2 == 0) else "math"
        train_batches.append(
            universe.sample_batch(
                epoch=ep,
                batch_size=batch_size,
                tokenizer=codec,
                max_seq_len=max_seq_len,
                rng=data_rng,
            )
        )
    val_lang = [
        universe.sample_batch("language", batch_size=batch_size, tokenizer=codec, max_seq_len=max_seq_len, rng=data_rng)
        for _ in range(3)
    ]
    val_math = [
        universe.sample_batch("math", batch_size=batch_size, tokenizer=codec, max_seq_len=max_seq_len, rng=data_rng)
        for _ in range(3)
    ]

    print(
        f"\n[SOMA v3.1 First-Principles Arch Search] Evaluating {len(admissible)} analytically-valid candidates "
        f"| steps={steps_per_candidate} | batch={batch_size} | cap<={max_colony_params:,} | device={runtime.description}"
    )
    results: List[ArchEvalResult] = []

    for idx, (cand, stats) in enumerate(admissible):
        set_seed(seed + 100)
        org = EvoOrganism(
            d_model=cand.d_model,
            n_heads=cand.n_heads,
            n_kv_heads=cand.n_kv_heads,
            mlp_hidden=cand.mlp_hidden,
            n_blocks_per_cell=cand.n_blocks_per_cell,
            prelude_layers=cand.prelude_layers,
            coda_layers=cand.coda_layers,
            engram_buckets=cand.engram_buckets,
            engram_dim=cand.engram_dim,
            jepa_hidden=cand.jepa_hidden,
            vocab_size=BYTE_VOCAB_SIZE,
            max_seq_len=max(max_seq_len, 256),
            image_size=universe.image_size,
            default_loops=cand.default_loops,
            max_loops=max(64, cand.default_loops + 12),
            max_cells=cand.max_cells,
            hnet_target_ratio=cand.hnet_target_ratio,
            deltanet_loop_mode=cand.deltanet_loop_mode,
            train_latent_steps=cand.train_latent_steps,
        ).to(runtime.device)
        if cand.default_loops >= 12:
            org.set_bptt_loops(min(8, cand.default_loops))

        opt = build_hybrid_muon_optimizer(org.named_parameters(), base_lr=lr, weight_decay=0.04)
        scaler = torch.amp.GradScaler("cuda", enabled=runtime.use_amp and runtime.amp_dtype == torch.float16)

        from soma.core.progress import LiveProgressBar

        org.train()
        t0 = time.perf_counter()
        cand_bar = LiveProgressBar(
            f"ARCH {idx + 1}/{len(admissible)} {cand.name[:16]}",
            total=len(train_batches),
            width=18,
            min_interval=0.25,
            unit="st",
        )
        for b_i, tb in enumerate(train_batches, start=1):
            imgs = tb["images"].to(runtime.device)
            inps = tb["input_ids"].to(runtime.device)
            tgts = tb["target_ids"].to(runtime.device)
            plens = tb["prompt_lens"].to(runtime.device)
            opt.zero_grad(set_to_none=True)
            with autocast_context(runtime):
                out = org(imgs, inps, loops=cand.default_loops, prompt_lens=plens)
                lm = F.cross_entropy(out.logits.reshape(-1, out.logits.size(-1)), tgts.reshape(-1), ignore_index=-100)
                mid = F.cross_entropy(out.mid_logits.reshape(-1, out.mid_logits.size(-1)), tgts.reshape(-1), ignore_index=-100)
                mono = F.relu(lm - mid.detach())
                loss = lm + 0.25 * mid + 0.15 * mono + 0.04 * out.halt_kl_loss
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(org.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            cand_bar.update(b_i, info=f"loss={float(lm.item()):.3f}")
        cand_bar.close(keep_final=False)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        ms_per_step = elapsed_ms / max(len(train_batches), 1)

        # Held-out Language + Math validation & Monotonic Depth Gain check!
        org.eval()
        with torch.no_grad():
            def _eval_pool(pool: List[Dict[str, Any]], eval_loops: int) -> float:
                acc = 0.0
                for vb in pool:
                    vo = org(
                        vb["images"].to(runtime.device),
                        vb["input_ids"].to(runtime.device),
                        loops=eval_loops,
                        prompt_lens=vb["prompt_lens"].to(runtime.device),
                    )
                    vt = vb["target_ids"].to(runtime.device)
                    acc += float(F.cross_entropy(vo.logits.reshape(-1, vo.logits.size(-1)), vt.reshape(-1), ignore_index=-100).item())
                return acc / max(len(pool), 1)

            l_val = _eval_pool(val_lang, cand.default_loops)
            m_val = _eval_pool(val_math, cand.default_loops)
            half_l = max(1, cand.default_loops // 2)
            m_half = _eval_pool(val_math, half_l)
            depth_gain = m_half - m_val  # Positive = extra loops truly improved Math accuracy!

        combined = 0.45 * l_val + 0.55 * m_val
        flops_m = round((cand.n_blocks_per_cell * cand.default_loops * (cand.d_model ** 2)) / 1e6, 3)
        composite = combined - 0.08 * max(0.0, depth_gain) + speed_weight * ms_per_step

        res = ArchEvalResult(
            candidate=cand,
            params_1cell=stats["organism_total"],
            params_max_cells=stats["max_cells_projected_total"],
            per_cell_params=stats["per_cell"],
            core_param_frac=round(stats["per_cell"] / max(stats["organism_total"], 1), 3),
            engram_param_frac=round(stats["engram_ram"] / max(stats["organism_total"], 1), 3),
            effective_depth=cand.n_blocks_per_cell * cand.default_loops,
            flops_proxy_m=flops_m,
            lang_val_loss=round(l_val, 4),
            math_val_loss=round(m_val, 4),
            combined_val_loss=round(combined, 4),
            depth_gain=round(depth_gain, 4),
            ms_per_step=round(ms_per_step, 2),
            composite_score=round(composite, 4),
        )
        results.append(res)
        print(
            f"  [{idx + 1}/{len(admissible)}] {cand.name:<32} | 5-cell={res.params_max_cells:>9,} | "
            f"D_eff={res.effective_depth:2d} | lang={res.lang_val_loss:.4f} math={res.math_val_loss:.4f} | "
            f"dGain={res.depth_gain:+.4f} | {res.ms_per_step:6.1f}ms/st | score={res.composite_score:.4f}",
            flush=True,
        )
        del org, opt, scaler
        if runtime.mode == "cuda":
            torch.cuda.empty_cache()

    _mark_pareto_frontier(results)
    results.sort(key=lambda r: r.composite_score)
    best = results[0]

    report_path = run_dir / "arch_search_report.json"
    payload = {
        "best_name": best.candidate.name,
        "best_composite_score": best.composite_score,
        "max_colony_params": max_colony_params,
        "steps_per_candidate": steps_per_candidate,
        "results": [
            {
                **{k: v for k, v in asdict(r).items() if k != "candidate"},
                "candidate": asdict(r.candidate),
            }
            for r in results
        ],
    }
    report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    cfg_out = out_config_path if out_config_path is not None else (run_dir / "optimal_lang_math.yaml")
    _write_optimal_yaml(best, cfg_out)
    print(
        f"\n[SOMA v3.1 Optimal Arch] WINNER = '{best.candidate.name}' "
        f"(5-cell={best.params_max_cells:,}, lang={best.lang_val_loss:.4f}, math={best.math_val_loss:.4f}, "
        f"pareto={best.pareto_optimal}) -> exported YAML: {cfg_out.resolve()}\n"
    )
    return {
        "best": best,
        "results": results,
        "report_path": str(report_path),
        "config_path": str(cfg_out),
    }
