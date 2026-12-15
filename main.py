"""SOMA v4.5 Unified CLI — Cortical Engram Morphogenesis LM (Supports --epochs and --steps)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import yaml

from soma.benchmark import StandardTransformerBaseline, run_scientific_proof_suite
from soma.chat import run_chat_session
from soma.data import prepare_all_datasets
from soma.device import resolve_device, set_seed
from soma.model import SOMAConfig, SOMAOrganism, load_checkpoint
from soma.tokenizer import SingleDigitBPETokenizer
from soma.train import run_align_rl, run_evolution, run_pretrain


def load_yaml_config(path: str) -> Dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def build_model_from_cfg(cfg_dict: Dict[str, Any]) -> SOMAOrganism:
    return SOMAOrganism(SOMAConfig.from_dict(cfg_dict.get("model", {})))


def _load_tokenizer_for_run(run_dir: Optional[Path], data_dir: Path, vocab_size: int) -> SingleDigitBPETokenizer:
    for cand in (
        (Path(run_dir) / "tokenizer.json") if run_dir is not None else None,
        Path(data_dir) / "tokenizer.json",
    ):
        if cand is not None and cand.exists():
            return SingleDigitBPETokenizer.load(cand)
    return SingleDigitBPETokenizer(vocab_size=vocab_size)


def cmd_inspect(args: argparse.Namespace) -> None:
    cfg = load_yaml_config(args.config)
    rt = resolve_device(args.device, use_amp=args.amp)
    set_seed(args.seed)
    model = build_model_from_cfg(cfg).to(rt.device)
    pb = model.parameter_breakdown()

    x = torch.randint(12, min(model.cfg.vocab_size, 512), (2, 32), device=rt.device)
    with torch.no_grad():
        out = model(x, loops=model.cfg.default_loops)

    base = StandardTransformerBaseline(
        vocab_size=model.cfg.vocab_size,
        emb_dim=model.cfg.emb_dim,
        d_model=model.cfg.d_model,
        n_layers=6,
        n_heads=model.cfg.n_heads,
        n_kv_heads=model.cfg.n_kv_heads,
        mlp_hidden=model.cfg.core_mlp,
        rope_base=model.cfg.rope_base,
    )

    print("\n================ SOMA v4.5 Cortical Engram Inspection ================")
    print(f"Runtime Device            : {rt.description}")
    print(f"Config                    : {args.config}")
    print(
        f"Core Architecture         : d={model.cfg.d_model}, emb={model.cfg.emb_dim}, "
        f"vocab={model.cfg.vocab_size}, max_seq={model.cfg.max_seq_len}"
    )
    print(
        f"Cortical Microcircuit     : 1L Prelude -> Engram -> {model.cfg.core_layers}L Mother DNA "
        f"(mlp={model.cfg.core_mlp}) -> 1L Coda"
    )
    print(f"Cortical Graph            : Complete K{model.cfg.max_cells} (deg={model.cfg.max_degree}, diameter=1)")
    print("----------------------------------------------------------------------")
    print(f"Factorized Tied BPE Emb   : {pb['factorized_bpe_emb']:>10,} params")
    print(f"Prelude + Coda (+QK-Norm) : {pb['prelude_coda_shell']:>10,} params")
    print(f"DeepSeek Engram (K=1)     : {pb['deepseek_engram_memory']:>10,} params")
    print(f"Canonical Mother DNA (2L) : {pb['canonical_mother_dna']:>10,} params")
    print(f"Cortical Diffusion Engine : {pb['cortical_diffusion_engine']:>10,} params")
    print(f"1-Cell Stem Embryo (K=1)  : {pb['total_params']:>10,} params")
    print(f"{model.cfg.max_cells}-Cell Full Cortex (K={model.cfg.max_cells})   : {pb['projected_max_cells_params']:>10,} params (< 5,000,000)")
    print(f"Iso-Param Dense Baseline  : {base.count_parameters():>10,} params (6L non-looped Transformer)")
    print("======================================================================")
    print(
        f"[OK] Forward pass succeeded | logits={tuple(out.logits.shape)} | "
        f"fp_res={out.fp_residual:.4f} | engram_a={out.engram_gate_mean:.3f}\n"
    )


def cmd_prepare_data(args: argparse.Namespace) -> None:
    cfg = load_yaml_config(args.config)
    m_cfg = SOMAConfig.from_dict(cfg.get("model", {}))
    stats = prepare_all_datasets(
        data_dir=Path(args.data_dir),
        vocab_size=args.vocab_size or m_cfg.vocab_size,
        pretrain_tokens=args.pretrain_tokens,
        max_sft_convs=args.max_sft,
        max_dpo_pairs=args.max_dpo,
        max_seq_len=args.max_seq_len or m_cfg.max_seq_len,
        synthetic_only=args.synthetic,
        seed=args.seed,
    )
    print(f"\n[SOMA v4.5 Data] Complete -> {stats}", flush=True)


def cmd_pretrain(args: argparse.Namespace) -> None:
    cfg = load_yaml_config(args.config)
    p_cfg = cfg.get("pretrain", {})
    rt = resolve_device(args.device, use_amp=args.amp)
    set_seed(args.seed)
    data_dir = Path(args.data_dir)
    tok = _load_tokenizer_for_run(None, data_dir, cfg.get("model", {}).get("vocab_size", 8192))
    cfg.setdefault("model", {})["vocab_size"] = tok.vocab_size
    model = build_model_from_cfg(cfg)

    if args.steps > 0:
        eff_steps, eff_epochs = args.steps, 0.0
    elif args.epochs > 0.0:
        eff_steps, eff_epochs = 0, args.epochs
    else:
        eff_steps = int(p_cfg.get("steps", 14000))
        eff_epochs = float(p_cfg.get("epochs", 0.0))

    res = run_pretrain(
        model=model,
        tokenizer=tok,
        data_dir=data_dir,
        run_dir=Path(args.run_dir),
        runtime=rt,
        steps=eff_steps,
        epochs=eff_epochs,
        batch_size=args.batch_size or int(p_cfg.get("batch_size", 32)),
        grad_accum=args.grad_accum or int(p_cfg.get("grad_accum", 4)),
        seq_len=args.seq_len or int(p_cfg.get("seq_len", 1024)),
        lr=args.lr or float(p_cfg.get("lr", 2.0e-3)),
        engram_lr_mult=float(p_cfg.get("engram_lr_mult", 5.0)),
        warmup_steps=args.warmup_steps or int(p_cfg.get("warmup_steps", 400)),
        eval_every=args.eval_every or int(p_cfg.get("eval_every", 500)),
        save_every=args.save_every or int(p_cfg.get("save_every", 2000)),
        preload_gpu=args.preload_gpu,
        use_compile=args.compile,
        seed=args.seed,
    )
    print(f"\n[Stage 1 Done] {res} -> saved to {args.run_dir}", flush=True)


def cmd_evolve(args: argparse.Namespace) -> None:
    cfg = load_yaml_config(args.config)
    e_cfg = cfg.get("evolve", {})
    rt = resolve_device(args.device, use_amp=args.amp)
    set_seed(args.seed)
    data_dir = Path(args.data_dir)

    if args.resume:
        model, _ = load_checkpoint(Path(args.resume), device=rt.device)
        tok = _load_tokenizer_for_run(Path(args.resume), data_dir, model.cfg.vocab_size)
    else:
        tok = _load_tokenizer_for_run(None, data_dir, cfg.get("model", {}).get("vocab_size", 8192))
        cfg.setdefault("model", {})["vocab_size"] = tok.vocab_size
        model = build_model_from_cfg(cfg)

    if args.steps > 0:
        eff_steps, eff_epochs = args.steps, 0.0
    elif args.epochs > 0.0:
        eff_steps, eff_epochs = 0, args.epochs
    else:
        eff_steps = int(e_cfg.get("steps", 8000))
        eff_epochs = float(e_cfg.get("epochs", 0.0))

    res = run_evolution(
        model=model,
        tokenizer=tok,
        data_dir=data_dir,
        run_dir=Path(args.run_dir),
        runtime=rt,
        steps=eff_steps,
        epochs=eff_epochs,
        batch_size=args.batch_size or int(e_cfg.get("batch_size", 16)),
        grad_accum=args.grad_accum or int(e_cfg.get("grad_accum", 2)),
        lr=args.lr or float(e_cfg.get("lr", 6.0e-4)),
        mother_lr_scale=float(e_cfg.get("mother_lr_scale", 0.65)),
        shell_lr_scale=float(e_cfg.get("shell_lr_scale", 0.75)),
        engram_table_lr_scale=float(e_cfg.get("engram_table_lr_scale", 0.15)),
        target_cells=args.target_cells or int(e_cfg.get("target_cells", 4)),
        tournament_candidates=args.tournament_candidates or int(e_cfg.get("tournament_candidates", 4)),
        es_every=args.es_every if args.es_every is not None else int(e_cfg.get("es_every", 400)),
        es_pop=args.es_pop or int(e_cfg.get("es_pop", 6)),
        es_sigma=float(e_cfg.get("es_sigma", 0.04)),
        apoptosis_every=int(e_cfg.get("apoptosis_every", 1000)),
        replay_every=int(e_cfg.get("replay_every", 6)),
        save_every=args.save_every or int(e_cfg.get("save_every", 1000)),
        seed=args.seed,
    )
    print(f"\n[Stage 2 Done] {res} -> saved to {args.run_dir}", flush=True)


def cmd_align_rl(args: argparse.Namespace) -> None:
    cfg = load_yaml_config(args.config)
    a_cfg = cfg.get("align_rl", {})
    rt = resolve_device(args.device, use_amp=args.amp)
    set_seed(args.seed)
    data_dir = Path(args.data_dir)
    model, _ = load_checkpoint(Path(args.resume), device=rt.device)
    tok = _load_tokenizer_for_run(Path(args.resume), data_dir, model.cfg.vocab_size)

    if args.dpo_steps is not None:
        eff_dpo_steps, eff_dpo_epochs = int(args.dpo_steps), 0.0
    elif args.dpo_epochs > 0.0:
        eff_dpo_steps, eff_dpo_epochs = 0, float(args.dpo_epochs)
    else:
        eff_dpo_steps = int(a_cfg.get("dpo_steps", 400))
        eff_dpo_epochs = float(a_cfg.get("dpo_epochs", 0.0))

    res = run_align_rl(
        model=model,
        tokenizer=tok,
        data_dir=data_dir,
        run_dir=Path(args.run_dir),
        runtime=rt,
        grpo_steps=args.grpo_steps if args.grpo_steps is not None else int(a_cfg.get("grpo_steps", 150)),
        grpo_group=args.grpo_group or int(a_cfg.get("grpo_group", 4)),
        grpo_lr=float(a_cfg.get("grpo_lr", 4.0e-5)),
        grpo_kl_beta=float(a_cfg.get("grpo_kl_beta", 0.10)),
        dpo_steps=eff_dpo_steps,
        dpo_epochs=eff_dpo_epochs,
        dpo_batch_size=args.dpo_batch_size or int(a_cfg.get("dpo_batch_size", 16)),
        dpo_lr=float(a_cfg.get("dpo_lr", 3.0e-5)),
        dpo_beta=float(a_cfg.get("dpo_beta", 0.12)),
        loops=args.loops,
        seed=args.seed,
    )
    print(f"\n[Stage 3 Done] {res} -> saved to {args.run_dir}", flush=True)


def cmd_benchmark(args: argparse.Namespace) -> None:
    rt = resolve_device(args.device, use_amp=args.amp)
    set_seed(args.seed)
    run_dir = Path(args.run_dir)
    model, _ = load_checkpoint(run_dir, device=rt.device)
    tok = _load_tokenizer_for_run(run_dir, Path(args.data_dir), model.cfg.vocab_size)
    loops_list = [int(x) for x in args.loops.split(",") if x.strip()]
    out_p = Path(args.out) if args.out else (run_dir / "proof_report.json")
    run_scientific_proof_suite(model, tok, rt, out_path=out_p, num_tasks=args.num_tasks, loop_schedule=loops_list)


def cmd_chat(args: argparse.Namespace) -> None:
    rt = resolve_device(args.device, use_amp=False)
    set_seed(args.seed)
    run_dir = Path(args.run_dir)
    model, _ = load_checkpoint(run_dir, device=rt.device)
    tok = _load_tokenizer_for_run(run_dir, Path(args.data_dir), model.cfg.vocab_size)
    run_chat_session(
        model=model,
        tokenizer=tok,
        runtime=rt,
        loops=args.loops or model.cfg.default_loops,
        breadth=args.breadth,
        temperature=args.temperature,
        top_p=args.top_p,
        max_new_tokens=args.max_new_tokens,
        think_mode=args.think_mode,
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="SOMA v4.5 — Cortical Engram Morphogenesis LM")
    sub = p.add_subparsers(dest="command", required=True)

    p_ins = sub.add_parser("inspect", help="Inspect parameter budget (< 5M) & Engram forward pass")
    p_ins.add_argument("--config", default="configs/micro_5m.yaml")
    p_ins.add_argument("--device", default="auto")
    p_ins.add_argument("--amp", action="store_true")
    p_ins.add_argument("--seed", type=int, default=42)
    p_ins.set_defaults(func=cmd_inspect)

    p_dat = sub.add_parser("prepare-data", help="Prepare Parquet-native Hybrid Chat + Reasoning datasets")
    p_dat.add_argument("--config", default="configs/micro_5m.yaml")
    p_dat.add_argument("--data-dir", default="data/v45")
    p_dat.add_argument("--vocab-size", type=int, default=0)
    p_dat.add_argument("--pretrain-tokens", type=int, default=120_000_000)
    p_dat.add_argument("--max-sft", "--max-sft-convs", dest="max_sft", type=int, default=100_000)
    p_dat.add_argument("--max-dpo", "--max-dpo-pairs", dest="max_dpo", type=int, default=25_000)
    p_dat.add_argument("--max-seq-len", type=int, default=0)
    p_dat.add_argument("--synthetic", action="store_true")
    p_dat.add_argument("--seed", type=int, default=42)
    p_dat.set_defaults(func=cmd_prepare_data)

    p_pre = sub.add_parser("pretrain", help="Stage 1: Embryo Pretraining (K=1 + DeepSeek Engram 5x LR)")
    p_pre.add_argument("--config", default="configs/micro_5m.yaml")
    p_pre.add_argument("--data-dir", default="data/v45")
    p_pre.add_argument("--run-dir", default="runs/v45_stage1_embryo")
    p_pre.add_argument("--device", default="auto")
    p_pre.add_argument("--amp", action="store_true")
    p_pre.add_argument("--compile", action="store_true")
    p_pre.add_argument("--preload-gpu", action="store_true")
    p_pre.add_argument("--steps", type=int, default=0)
    p_pre.add_argument("--epochs", type=float, default=0.0, help="Train by epochs (overrides YAML steps)")
    p_pre.add_argument("--batch-size", type=int, default=0)
    p_pre.add_argument("--grad-accum", type=int, default=0)
    p_pre.add_argument("--seq-len", type=int, default=0)
    p_pre.add_argument("--lr", type=float, default=0.0)
    p_pre.add_argument("--warmup-steps", type=int, default=0)
    p_pre.add_argument("--eval-every", type=int, default=0)
    p_pre.add_argument("--save-every", type=int, default=0)
    p_pre.add_argument("--seed", type=int, default=42)
    p_pre.set_defaults(func=cmd_pretrain)

    p_evo = sub.add_parser("evolve", help="Stage 2: Cortical Morphogenesis (1 -> 4 Cells + NES + Hybrid SFT)")
    p_evo.add_argument("--config", default="configs/micro_5m.yaml")
    p_evo.add_argument("--data-dir", default="data/v45")
    p_evo.add_argument("--resume", "--init-from", dest="resume", default=None)
    p_evo.add_argument("--run-dir", default="runs/v45_stage2_cortex")
    p_evo.add_argument("--device", default="auto")
    p_evo.add_argument("--amp", action="store_true")
    p_evo.add_argument("--steps", type=int, default=0)
    p_evo.add_argument("--epochs", type=float, default=0.0, help="Train by epochs over SFT dataset")
    p_evo.add_argument("--batch-size", type=int, default=0)
    p_evo.add_argument("--grad-accum", type=int, default=0)
    p_evo.add_argument("--lr", type=float, default=0.0)
    p_evo.add_argument("--target-cells", type=int, default=0)
    p_evo.add_argument("--tournament-candidates", type=int, default=0)
    p_evo.add_argument("--es-every", type=int, default=None)
    p_evo.add_argument("--es-pop", type=int, default=0)
    p_evo.add_argument("--save-every", type=int, default=0)
    p_evo.add_argument("--seed", type=int, default=42)
    p_evo.set_defaults(func=cmd_evolve)

    p_rl = sub.add_parser("align-rl", help="Stage 3: Frozen-Engram Verifiable GRPO + RPO-DPO")
    p_rl.add_argument("--config", default="configs/micro_5m.yaml")
    p_rl.add_argument("--data-dir", default="data/v45")
    p_rl.add_argument("--resume", "--init-from", dest="resume", required=True)
    p_rl.add_argument("--run-dir", default="runs/v45_stage3_aligned")
    p_rl.add_argument("--device", default="auto")
    p_rl.add_argument("--amp", action="store_true")
    p_rl.add_argument("--grpo-steps", type=int, default=None)
    p_rl.add_argument("--grpo-group", type=int, default=0)
    p_rl.add_argument("--dpo-steps", type=int, default=None)
    p_rl.add_argument("--dpo-epochs", type=float, default=0.0, help="Train DPO by epochs over preference pairs")
    p_rl.add_argument("--dpo-batch-size", type=int, default=0)
    p_rl.add_argument("--loops", type=int, default=None)
    p_rl.add_argument("--seed", type=int, default=42)
    p_rl.set_defaults(func=cmd_align_rl)

    p_bm = sub.add_parser("benchmark", help="Run 4-part Scientific Proof Suite")
    p_bm.add_argument("--run-dir", required=True)
    p_bm.add_argument("--data-dir", default="data/v45")
    p_bm.add_argument("--device", default="auto")
    p_bm.add_argument("--amp", action="store_true")
    p_bm.add_argument("--loops", default="4,8,12,24")
    p_bm.add_argument("--num-tasks", type=int, default=20)
    p_bm.add_argument("--out", default="")
    p_bm.add_argument("--seed", type=int, default=42)
    p_bm.set_defaults(func=cmd_benchmark)

    p_ch = sub.add_parser("chat", help="Interactive Multi-Turn ChatML Terminal")
    p_ch.add_argument("--run-dir", required=True)
    p_ch.add_argument("--data-dir", default="data/v45")
    p_ch.add_argument("--device", default="auto")
    p_ch.add_argument("--loops", type=int, default=0)
    p_ch.add_argument("--breadth", type=int, default=1)
    p_ch.add_argument("--temperature", type=float, default=0.65)
    p_ch.add_argument("--top-p", type=float, default=0.90)
    p_ch.add_argument("--max-new-tokens", type=int, default=192)
    p_ch.add_argument("--think-mode", default="auto", choices=["auto", "on", "off"])
    p_ch.add_argument("--seed", type=int, default=42)
    p_ch.set_defaults(func=cmd_chat)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()