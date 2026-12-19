"""Command line interface (SOMA v8.2). Settings come from the YAML config; a CLI flag always wins."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch
import yaml

from .core import SOMAConfig, SOMAOrganism, load_checkpoint
from .core.generation import THINK_MODES
from .corpus.prepare import load_tokenizer, prepare_all_datasets, prepare_smoke_dataset, refresh_chat_dataset
from .utils import resolve_device, set_seed

DEFAULT_CONFIG = "configs/soma_v8_5m.yaml"
DEFAULT_DATA = "data/soma_v6_3k_v2"


def load_config(path: str) -> Dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def stage_settings(config: Dict[str, Any], stage: str, args: argparse.Namespace) -> Dict[str, Any]:
    """YAML section of a stage, overridden by every flag the user actually passed."""
    settings = dict(config.get(stage, {}))
    flags = {k: v for k, v in vars(args).items() if k in args.overrides and v is not None}
    for length in ("", "dpo_"):
        steps, epochs = f"{length}steps", f"{length}epochs"
        if steps in flags or epochs in flags:
            settings.pop(steps, None)
            settings.pop(epochs, None)
    return {**settings, **flags}


def model_config(config: Dict[str, Any], vocab_size: Optional[int] = None) -> SOMAConfig:
    values = dict(config.get("model", {}))
    if vocab_size is not None:
        values["vocab_size"] = vocab_size
    return SOMAConfig.from_dict(values)


def _calibration_upgrades(config: Dict[str, Any]) -> Dict[str, Any]:
    """Extract safe v8.2 self-calibration fields from YAML so v8.1 Stage 1 checkpoints upgrade cleanly."""
    model_cfg = config.get("model", {})
    keys = ("use_self_calibration", "meta_loss_weight", "value_loss_weight", "stochastic_kl_weight")
    return {k: model_cfg[k] for k in keys if k in model_cfg}


def _parse_breadth(raw: Union[int, str]) -> Union[int, str]:
    if isinstance(raw, int):
        return max(1, min(8, raw))
    text = str(raw).strip().lower()
    if text == "auto":
        return "auto"
    try:
        return max(1, min(8, int(text)))
    except ValueError as exc:
        raise SystemExit(f"Invalid --breadth {raw!r}: expected 'auto' or an integer 1..8.") from exc


def _parse_temperature(raw: Union[float, str]) -> Union[float, str]:
    if isinstance(raw, (int, float)):
        return max(0.0, min(2.0, float(raw)))
    text = str(raw).strip().lower()
    if text == "auto":
        return "auto"
    try:
        return max(0.0, min(2.0, float(text)))
    except ValueError as exc:
        raise SystemExit(f"Invalid --temperature {raw!r}: expected 'auto' or a float 0.0..2.0.") from exc


# ---------------------------------------------------------------------- commands

def cmd_inspect(args: argparse.Namespace) -> None:
    from .evaluation import TransformerBaseline

    runtime = resolve_device(args.device, use_amp=args.amp)
    set_seed(args.seed)
    model = SOMAOrganism(model_config(load_config(args.config))).to(runtime.device)
    cfg, parts = model.cfg, model.parameter_breakdown()
    ids = torch.randint(12, min(cfg.vocab_size, 512), (2, 32), device=runtime.device)
    with torch.no_grad():
        out = model(ids, record_trace=True)

    print(f"\nSOMA v8.2 | {args.config} | {runtime.description}")
    cols = f"{cfg.n_columns}x{cfg.d_model // max(1, cfg.n_columns)}" if cfg.n_columns > 1 else "dense"
    thal = f" thalamus={cfg.thalamus_dim}" if 0 < cfg.thalamus_dim < cfg.d_model else ""
    flags = (
        f"engram={'ON' if cfg.use_engram else 'OFF'} "
        f"h_lpt={'ON' if cfg.use_shared_kv else 'OFF'} "
        f"stoch={'ON' if cfg.use_stochastic_loops else 'OFF'} "
        f"cal={'ON' if cfg.use_self_calibration else 'OFF'} "
        f"eq={cfg.eq_bptt_mode} "
        f"ws={cfg.ws_slots}x{cfg.ws_dim} rim={cfg.rim_top_k} "
        f"ep={cfg.ep_mode}/{'temp' if cfg.ep_temporal else 'bag'}/{cfg.ep_write_source}"
    )
    print(f"  width={cfg.d_model} ({cols}{thal}) vocab={cfg.vocab_size} window={cfg.max_seq_len} loops={cfg.default_loops}")
    print(f"  arch={cfg.core_arch}/{cfg.ffn_type} | {flags}")
    for name in (
        "language_adapter", "engram_memory", "sensory_memory", "recurrent_cortex",
        "global_workspace", "self_calibration", "rim_cells", "motor_readout",
    ):
        print(f"  {name:24s}{parts[name]:>12,}")
    total, grown, capped = parts["total_params"], parts["projected_max_cells_params"], parts["projected_capped_params"]
    print(f"  {f'total at K={model.num_cells}':24s}{total:>12,}")
    cap = f"(cap {cfg.param_cap:,}, {cfg.param_cap - capped:,} free)" if cfg.param_cap else ""
    cap_note = " [engram host-offloaded]" if not cfg.engram_counts_toward_cap else ""
    print(f"  {f'total at K={cfg.max_cells}':24s}{grown:>12,}  {cap}{cap_note}")
    baseline = TransformerBaseline.matching(cfg, capped)
    print(f"  {'transformer reference':24s}{baseline.count_parameters():>12,}  ({len(baseline.layers)} layers)")
    print(
        f"  forward pass ok: logits {tuple(out.logits.shape)}, residual {out.fp_residual:.4f}, "
        f"engram_gate {out.engram_gate:.3f}, sigma {out.langevin_sigma:.4f}\n"
    )


def cmd_prepare_data(args: argparse.Namespace) -> None:
    cfg = model_config(load_config(args.config))
    if args.smoke:
        manifest = prepare_smoke_dataset(Path(args.data_dir), min(cfg.vocab_size, 1024), cfg.max_seq_len, args.seed)
    elif args.chat_only:
        manifest = refresh_chat_dataset(
            Path(args.data_dir), args.max_sft_convs, cfg.max_seq_len, args.allow_missing_sources, args.seed
        )
    else:
        manifest = prepare_all_datasets(
            Path(args.data_dir), cfg.vocab_size, args.pretrain_tokens, args.max_sft_convs, args.max_dpo_pairs,
            cfg.max_seq_len, args.allow_missing_sources, args.seed,
        )
    print(f"\nData ready in {args.data_dir}: {manifest}")


def cmd_pretrain(args: argparse.Namespace) -> None:
    from .training import run_pretrain

    config = load_config(args.config)
    runtime = resolve_device(args.device, use_amp=args.amp)
    set_seed(args.seed)
    if args.init_from:
        model, _ = load_checkpoint(
            Path(args.init_from), runtime.device, upgrade_config=_calibration_upgrades(config)
        )
        tokenizer = load_tokenizer(Path(args.init_from))
    else:
        tokenizer = load_tokenizer(Path(args.data_dir))
        model = SOMAOrganism(model_config(config, tokenizer.vocab_size))
    if args.no_grad_checkpoint:
        model.cfg.grad_checkpoint = False
    result = run_pretrain(
        model, tokenizer, Path(args.data_dir), Path(args.run_dir), runtime, seed=args.seed,
        preload_gpu=args.preload_gpu, use_compile=args.compile, imprint_only=args.imprint_only,
        **stage_settings(config, "pretrain", args),
    )
    print(f"\nStage 1 done: {result}\nBest checkpoint: {args.run_dir}")


def cmd_evolve(args: argparse.Namespace) -> None:
    from .training import run_evolution

    config = load_config(args.config)
    runtime = resolve_device(args.device, use_amp=args.amp)
    set_seed(args.seed)
    model, _ = load_checkpoint(
        Path(args.init_from), runtime.device, upgrade_config=_calibration_upgrades(config)
    )
    if args.no_grad_checkpoint:
        model.cfg.grad_checkpoint = False
    tokenizer = load_tokenizer(Path(args.init_from))
    result = run_evolution(
        model, tokenizer, Path(args.data_dir), Path(args.run_dir), runtime, seed=args.seed,
        use_compile=args.compile, **stage_settings(config, "evolve", args),
    )
    print(f"\nStage 2 (Attractor + GNG Mitosis + Self-Calibration) done: {result}\nBest checkpoint: {args.run_dir}")


def cmd_evolve_rl(args: argparse.Namespace) -> None:
    from .training import run_evolve_rl

    config = load_config(args.config)
    runtime = resolve_device(args.device, use_amp=args.amp)
    set_seed(args.seed)
    model, _ = load_checkpoint(
        Path(args.init_from), runtime.device, upgrade_config=_calibration_upgrades(config)
    )
    if args.no_grad_checkpoint:
        model.cfg.grad_checkpoint = False
    tokenizer = load_tokenizer(Path(args.init_from))
    result = run_evolve_rl(
        model, tokenizer, Path(args.data_dir), Path(args.run_dir), runtime, seed=args.seed,
        use_compile=args.compile, **stage_settings(config, "evolve_rl", args),
    )
    print(f"\nStage 3 (evolve-rl) done: {result}\nBest checkpoint: {args.run_dir}")


def cmd_align_rl(args: argparse.Namespace) -> None:
    from .training import run_align_rl

    config = load_config(args.config)
    runtime = resolve_device(args.device, use_amp=args.amp)
    set_seed(args.seed)
    model, _ = load_checkpoint(Path(args.init_from), runtime.device)
    tokenizer = load_tokenizer(Path(args.init_from))
    result = run_align_rl(
        model, tokenizer, Path(args.data_dir), Path(args.run_dir), runtime, seed=args.seed,
        **stage_settings(config, "align_rl", args),
    )
    print(f"\nStage 3 (classic align-rl) done: {result}\nCheckpoint: {args.run_dir}")


def cmd_benchmark(args: argparse.Namespace) -> None:
    from .evaluation import run_benchmark

    runtime = resolve_device(args.device, use_amp=args.amp)
    set_seed(args.seed)
    run_dir = Path(args.run_dir)
    model, _ = load_checkpoint(run_dir, runtime.device)
    run_benchmark(
        model, load_tokenizer(run_dir), runtime, args.num_tasks, [int(n) for n in args.loops.split(",")],
        Path(args.out) if args.out else run_dir / "benchmark.json",
    )


def cmd_ablate(args: argparse.Namespace) -> None:
    from .evaluation import run_ablation
    from .evaluation.ablation import BASELINE, VARIANTS

    runtime = resolve_device(args.device, use_amp=args.amp)
    cfg = model_config(load_config(args.config), load_tokenizer(Path(args.data_dir)).vocab_size)
    run_ablation(
        cfg, Path(args.data_dir), runtime, args.variants.split(",") if args.variants else [*VARIANTS, BASELINE],
        args.steps, args.batch_size, args.seq_len, args.lr, seeds=range(args.seeds), out_path=Path(args.out),
        use_compile=args.compile,
    )
    print(f"\nSaved {args.out}")


def cmd_chat(args: argparse.Namespace) -> None:
    from .interface import ChatSettings, run_terminal_chat

    runtime = resolve_device(args.device)
    set_seed(args.seed)
    model, _ = load_checkpoint(Path(args.run_dir), runtime.device)
    settings = ChatSettings(
        loops=args.loops or model.cfg.default_loops,
        breadth=_parse_breadth(args.breadth),
        temperature=_parse_temperature(args.temperature),
        top_p=args.top_p,
        max_new_tokens=args.max_new_tokens,
        think_mode=args.think,
    )
    run_terminal_chat(model, load_tokenizer(Path(args.run_dir)), settings, args.type_delay)


# ---------------------------------------------------------------------- parser

def _add_overrides(parser: argparse.ArgumentParser, **types: type) -> None:
    """Flags that override a YAML value of the same name. They default to None, meaning 'not given'."""
    for name, kind in types.items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=kind, default=None, help="overrides the config")
    parser.set_defaults(overrides=tuple(types))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="main.py", description="SOMA v8.2: train, evolve, align, evaluate and chat.")
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name: str, func, help_text: str, config: bool = False, data: bool = False, amp: bool = True):
        p = commands.add_parser(name, help=help_text)
        p.set_defaults(func=func)
        p.add_argument("--device", default="auto", help="auto, cpu, mps, cuda or cuda:<index>")
        p.add_argument("--seed", type=int, default=42)
        if amp:
            p.add_argument("--amp", action="store_true", help="mixed precision on CUDA")
        if config:
            p.add_argument("--config", default=DEFAULT_CONFIG)
        if data:
            p.add_argument("--data-dir", default=DEFAULT_DATA)
        return p

    command("inspect", cmd_inspect, "show the SOMA v8.2 parameter budget and test a forward pass", config=True)

    p = command("prepare-data", cmd_prepare_data, "download and pack the training data", config=True, data=True, amp=False)
    p.add_argument("--pretrain-tokens", type=int, default=300_000_000)
    p.add_argument("--max-sft-convs", type=int, default=120_000)
    p.add_argument("--max-dpo-pairs", type=int, default=20_000)
    p.add_argument("--allow-missing-sources", action="store_true", help="continue when a source cannot be opened")
    p.add_argument("--chat-only", action="store_true", help="refresh only sft_train/sft_val using existing tokenizer")
    p.add_argument("--smoke", action="store_true", help="tiny offline dataset for testing")

    p = command("pretrain", cmd_pretrain, "stage 1: K=1 embryo pretraining (Engram + H-LPT + InfiLoop + DistDAM)", config=True, data=True)
    p.add_argument("--init-from", default=None, help="optional saved Stage 1 checkpoint to resume / imprint from")
    p.add_argument("--imprint-only", action="store_true", help="skip Stage 1A pretraining and run Stage 1B imprinting only")
    p.add_argument("--run-dir", default="runs/v8_stage1")
    p.add_argument("--compile", action="store_true", help="torch.compile the fixed-shape blocks (CUDA)")
    p.add_argument("--no-grad-checkpoint", action="store_true", help="disable activation checkpointing for ~30%% faster steps (needs >=12GB VRAM)")
    p.add_argument("--preload-gpu", action="store_true", help="keep the token file in GPU memory")
    _add_overrides(p, steps=int, epochs=float, batch_size=int, grad_accum=int, seq_len=int, lr=float,
                   engram_lr_scale=float, warmup_steps=int, carry_prob=float, imprint_steps=int, imprint_lr=float,
                   eval_every=int, save_every=int)

    p = command("evolve", cmd_evolve, "stage 2: attractor shaping (FPF+Replay), self-calibration, multi-turn chat/think SFT & GNG mitosis", config=True, data=True)
    p.add_argument("--init-from", required=True, help="stage 1 run directory")
    p.add_argument("--run-dir", default="runs/v8_stage2_evolve")
    p.add_argument("--compile", action="store_true", help="torch.compile cortical blocks with dynamic shapes (CUDA)")
    p.add_argument("--no-grad-checkpoint", action="store_true", help="disable activation checkpointing for ~30%% faster steps (needs >=12GB VRAM)")
    _add_overrides(p, steps=int, epochs=float, batch_size=int, grad_accum=int, lr=float, growth_lr_scale=float,
                   fpf_prob=float, fpf_free_loops=int, fpf_noise_std=float, diff_weight=float, dsm_eqprop_every=int,
                   target_cells=int, tournament_candidates=int, es_every=int, es_pop=int, apoptosis_every=int,
                   replay_every=int, carry_prob=float, task_mix=float, recall_mix=float, stitch_mix=float,
                   eval_every=int, save_every=int,
                   hgt_every=int, hgt_candidates=int, hgt_mutation=float, hgt_anti_clone=float)

    p = command("evolve-rl", cmd_evolve_rl, "stage 3: forward-only SGES RL (or compact H-LPT GRPO) + self-verifier + GNG evolution", config=True, data=True)
    p.add_argument("--init-from", required=True, help="stage 1 or stage 2 run directory")
    p.add_argument("--run-dir", default="runs/v8_stage3_sges")
    p.add_argument("--compile", action="store_true", help="torch.compile cortical blocks with dynamic shapes (CUDA)")
    p.add_argument("--no-grad-checkpoint", action="store_true", help="disable activation checkpointing in GRPO mode")
    _add_overrides(p, rl_method=str, steps=int, sges_pairs=int, sges_sigma=float, sges_lr=float,
                   sges_math_tasks=int, sges_recall_tasks=int, grpo_group=int, lr=float, growth_lr_scale=float,
                   kl_beta=float, dpo_beta=float, dpo_batch_size=int, dpo_micro_batch=int, grpo_micro_batch=int,
                   sft_prob=float, sft_batch_size=int, sft_micro_batch=int, sft_carry_prob=float,
                   verifiable_prob=float, recall_prob=float, diff_weight=float, target_cells=int,
                   tournament_candidates=int, apoptosis_every=int, es_every=int, es_pop=int, loops=int,
                   rollout_tokens=int, eval_every=int, save_every=int,
                   hgt_every=int, hgt_candidates=int, hgt_mutation=float, hgt_anti_clone=float)

    p = command("align-rl", cmd_align_rl, "stage 3 (classic optional): standalone GRPO then DPO", config=True, data=True)
    p.add_argument("--init-from", required=True, help="stage 2 run directory")
    p.add_argument("--run-dir", default="runs/v8_stage3_aligned")
    _add_overrides(p, grpo_steps=int, grpo_group=int, dpo_steps=int, dpo_epochs=float, dpo_batch_size=int, loops=int)

    p = command("benchmark", cmd_benchmark, "reasoning, memory, lesion and emergent specialization tests")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--loops", default="4,8,12,24")
    p.add_argument("--num-tasks", type=int, default=100)
    p.add_argument("--out", default="")

    p = command("ablate", cmd_ablate, "train short runs with one component removed at a time", config=True, data=True)
    p.add_argument("--variants", default="", help="comma separated; default: all plus the plain transformer")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--lr", type=float, default=2.0e-3)
    p.add_argument("--seeds", type=int, default=2, help="number of seeds per variant")
    p.add_argument("--compile", action="store_true", help="torch.compile fixed-shape blocks (CUDA)")
    p.add_argument("--out", default="runs/v8_ablation.json")

    p = command("chat", cmd_chat, "talk to a trained SOMA v8.2 model", amp=False)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--loops", type=int, default=0)
    p.add_argument("--breadth", default="auto", help="auto (learned meta_head) or 1..8 parallel replies")
    p.add_argument("--temperature", default="auto", help="auto (learned temp_head) or sampling temperature 0.0..2.0")
    p.add_argument("--top-p", type=float, default=0.90)
    p.add_argument("--max-new-tokens", type=int, default=192)
    p.add_argument("--think", choices=THINK_MODES, default="auto")
    p.add_argument("--type-delay", type=float, default=0.012, help="seconds per typed character")
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)