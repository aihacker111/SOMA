#!/usr/bin/env python3
"""CLI entrypoint for SOMA v3.0 (Biological Evolution | Diachronic GOD Language | 0-Param Deep Thinking | Endosymbiosis)."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from soma.core import (
    BYTE_VOCAB_SIZE,
    EvoBPETokenizer,
    EvoOrganism,
    RawByteCodec,
    SymbolTokenizer,
    describe_temperament,
    load_any_tokenizer,
    load_checkpoint_dict,
    load_organism_checkpoint,
    resolve_device,
    set_seed,
)
from soma.env import (
    DATASET_URLS,
    LANG_MATH_CORPUS_SOURCES,
    LANGUAGE_ONLY_CORPUS_SOURCES,
    RealDatasetHub,
    ScientificUniverse,
    download_real_datasets,
    prepare_pretraining_corpus,
    verify_in_sandbox,
)
from soma.eval import ALL_BENCHMARK_TASKS, LANG_MATH_BENCHMARK_TASKS, run_benchmark_suite
from soma.interface import InteractiveTerminalMind, SolarObservatoryServer
from soma.memory import CellularLanguageTranslator, EpisodicSporeBank, SharedHippocampus, format_reasoning_report
from soma.training import (
    CellularEvolutionEngine,
    LanguagePretrainer,
    ProofGuidedEcosystem,
    run_endosymbiotic_assimilation,
    run_optimal_architecture_search,
)


def load_yaml_config(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        import yaml  # type: ignore

        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except ImportError:
        return {}


def build_organism_from_cfg(
    cfg: Dict[str, Any],
    loops: int | None,
    max_cells: int | None,
    vocab_size: int | None = None,
    max_seq_len: int | None = None,
) -> EvoOrganism:
    m = cfg.get("model", {})
    eff_loops = loops if loops is not None else int(m.get("default_loops", 16))
    eff_max_loops = max(int(m.get("max_loops", 64)), eff_loops + 8)
    n_heads = int(m.get("n_heads", 6))
    eff_vocab = vocab_size if vocab_size is not None else int(m.get("vocab_size", BYTE_VOCAB_SIZE))
    return EvoOrganism(
        d_model=int(m.get("d_model", 192)),
        n_heads=n_heads,
        n_kv_heads=int(m.get("n_kv_heads", 2)),
        mlp_hidden=int(m.get("mlp_hidden", 256)),
        n_blocks_per_cell=int(m.get("n_blocks_per_cell", 2)),
        prelude_layers=int(m.get("prelude_layers", 1)),
        coda_layers=int(m.get("coda_layers", 1)),
        engram_buckets=int(m.get("engram_buckets", 3584)),
        engram_dim=int(m.get("engram_dim", 32)),
        jepa_hidden=int(m.get("jepa_hidden", 144)),
        vocab_size=eff_vocab,
        max_seq_len=max_seq_len if max_seq_len is not None else int(m.get("max_seq_len", 512)),
        image_size=int(m.get("image_size", 32)),
        image_channels=int(m.get("image_channels", 3)),
        default_loops=eff_loops,
        max_loops=eff_max_loops,
        max_cells=max_cells if max_cells is not None else int(m.get("max_cells", 5)),
        top_k_cells=int(m.get("top_k_cells", 2)),
        fsq_levels=tuple(m.get("fsq_levels", [4, 4, 4])),
        msg_len=int(m.get("msg_len", 8)),
        use_hnet=bool(m.get("use_hnet", eff_vocab == BYTE_VOCAB_SIZE)),
        use_deltanet=bool(m.get("use_deltanet", True)),
        hnet_target_ratio=float(m.get("hnet_target_ratio", 4.0)),
        bus_max_radicals=int(m.get("bus_max_radicals", 8)),
        deltanet_loop_mode=str(m.get("deltanet_loop_mode", "ends")),
        train_latent_steps=int(m.get("train_latent_steps", 0)),
        equilibrium_mode=bool(m.get("equilibrium_mode", False)),
        step_emb_scale=float(m["step_emb_scale"]) if "step_emb_scale" in m else None,
        use_nca_tissue=bool(m.get("use_nca_tissue", False)),
        nca_tissue_cells=int(m.get("nca_tissue_cells", 1)),
        max_tissue_cells=int(m.get("max_tissue_cells", 8)),
        nca_niche_mlp=int(m["nca_niche_mlp"]) if "nca_niche_mlp" in m else None,
    )


def cmd_prepare_corpus(args: argparse.Namespace) -> None:
    raw_s = str(args.sources).strip().lower()
    if raw_s in {"language_only", "lang_only", "language"}:
        sources = list(LANGUAGE_ONLY_CORPUS_SOURCES)
    elif raw_s in {"lang_math", "language_math"}:
        sources = list(LANG_MATH_CORPUS_SOURCES)
    else:
        sources = [s.strip() for s in args.sources.split(",") if s.strip()]
    print(f"\n[SOMA v3.3] Preparing tokenizer-free Raw UTF-8 Byte corpus ({sources}) -> {Path(args.corpus_dir).resolve()}")
    prepare_pretraining_corpus(
        corpus_dir=Path(args.corpus_dir),
        data_dir=Path(args.data_dir),
        sources=sources,
        max_mb_per_source=args.max_mb,
        vocab_size=BYTE_VOCAB_SIZE,
        reuse_raw=bool(args.reuse_raw),
    )


def cmd_pretrain_lang(args: argparse.Namespace) -> None:
    cfg = load_yaml_config(Path(args.config))
    runtime = resolve_device(args.device, use_amp=args.amp)
    set_seed(args.seed)

    corpus_dir = Path(args.corpus_dir)
    if (corpus_dir / "byte_codec.json").exists():
        tokenizer = RawByteCodec.load(corpus_dir / "byte_codec.json")
    elif (corpus_dir / "bpe_tokenizer.json").exists():
        tokenizer = EvoBPETokenizer.load(corpus_dir / "bpe_tokenizer.json")
    else:
        raise FileNotFoundError(
            f"No codec/tokenizer found in {corpus_dir}. Run `python main.py prepare-corpus` (or `--reuse-raw`) first!"
        )

    organism = build_organism_from_cfg(
        cfg,
        loops=args.loops,
        max_cells=args.max_cells,
        vocab_size=tokenizer.vocab_size,
        max_seq_len=args.seq_len,
    )
    eff_loops = args.loops if args.loops is not None else organism.default_loops
    if getattr(args, "equilibrium", False):
        organism.set_equilibrium_mode(
            enabled=True,
            step_emb_scale=0.0,
            eq_noise_std=0.12,
            async_fire_prob=0.82,
            uniform_loop_core=True,
        )
        print("[SOMA v3.3] Enabled Pure Autonomous Equilibrium Reasoner (arXiv:2605.21488: step_emb=0, uniform core!)")
    if args.bptt_loops > 0:
        organism.set_bptt_loops(args.bptt_loops)
        print(f"[SOMA v3.3] Enabled Truncated Loop BPTT (forward={eff_loops} loops, backward last {args.bptt_loops} loops)")

    trainer = LanguagePretrainer(
        organism=organism,
        tokenizer=tokenizer,
        corpus_dir=corpus_dir,
        runtime=runtime,
        run_dir=Path(args.run_dir),
        seq_len=args.seq_len,
        lr=args.lr,
        warmup_steps=args.warmup_steps,
        chat_dir=Path(args.chat_dir) if args.chat_dir else None,
        chat_mix=float(args.chat_mix),
        use_muon=not bool(args.no_muon),
        preload_gpu=bool(args.preload_gpu),
        hnet_chunks=int(getattr(args, "hnet_chunks", 0)),
        compile_graph=bool(args.compile),
        compile_mode=str(getattr(args, "compile_mode", "default")),
        seed=args.seed,
    )
    obs = _maybe_start_dashboard(args, Path(args.run_dir))
    try:
        trainer.train(
            total_steps=args.steps,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            loops=eff_loops,
            eval_every=args.eval_every,
            save_every=args.save_every,
        )
    finally:
        _maybe_stop_dashboard(obs, args)


def cmd_download_data(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir)
    which = [x.strip() for x in args.datasets.split(",") if x.strip()]
    print(f"\n[SOMA v2.0] Downloading real open scientific datasets into: {data_dir.resolve()}")
    results = download_real_datasets(data_dir, which=which)
    print("\n--- Download Summary ---")
    for name, msg in results.items():
        print(f"  {name:<15}: {msg}")

    hub = RealDatasetHub(data_dir)
    print("\n--- Parsed Real Records Ready for Evolution ---")
    for k, v in hub.summary().items():
        print(f"  {k:<20}: {v:>5} records")
    print()


def cmd_inspect(args: argparse.Namespace) -> None:
    cfg = load_yaml_config(Path(args.config))
    runtime = resolve_device(args.device, use_amp=args.amp)
    set_seed(args.seed)

    organism = build_organism_from_cfg(cfg, loops=args.loops, max_cells=args.max_cells).to(runtime.device)
    stats = organism.parameter_breakdown()
    hub = RealDatasetHub(Path(args.data_dir))

    print("\n============== SOMA v3.0 True Living Organism Inspection ==============")
    print(f"Runtime Device        : {runtime.description}")
    print(
        f"Core Architecture     : d={organism.d_model}, GQA={organism.n_heads}Q/{organism.n_kv_heads}KV + Gated DeltaNet + mHC-2 | "
        f"H-Net={'ON' if organism.use_hnet else 'OFF'} | Pre={organism.prelude_layers}L + Cell({organism.n_blocks_per_cell}L x {organism.default_loops} loops) + Coda={organism.coda_layers}L"
    )
    print(f"Infinite Token Axes   : 1) Raw UTF-8 Bytes + H-Net (0 BPE) | 2) Gated DeltaNet + Episodic Spores | 3) PQ Visual + Living GOD Bus ({organism.fsq_bus.vocab_size:,} core glyphs)")
    print(f"Biological Thinking   : Causal COCONUT latent_steps={organism.train_latent_steps} (+0 params) | Genome/ATP DNA (+0 params) | Preplay+Backtrack (+0 params)")
    print(f"Shared Vision Encoder : {stats['vision_encoder']:>10,} params")
    print(f"Raw Byte Embeddings   : {stats['symbol_embeddings']:>10,} params (vocab={organism.vocab_size}, tied with LM head)")
    print(f"H-Net Byte Router     : {stats['hnet_byte_router']:>10,} params (strictly-causal ~{organism.hnet_target_ratio:g}x dynamic chunking)")
    print(f"Prelude + Coda Shell  : {stats['prelude_coda']:>10,} params (Local FlashAttn + Gated DeltaNet)")
    print(f"MTP 2-Step Lookahead  : {stats['mtp_lookahead']:>10,} params (predicts x_(t+2) for planning)")
    print(f"Engram RAM Table      : {stats['engram_ram']:>10,} params (O(1) hashed 2-byte+3-byte)")
    print(f"Sparse Colony Router  : {stats['sparse_router']:>10,} params (Colony Global Workspace top-k)")
    print(f"PQ Visual + GOD Bus   : {stats['fsq_language_bus']:>10,} params ({organism.fsq_bus.max_radicals}^4={organism.fsq_bus.vocab_size:,} core glyphs + Diachronic Living Utterance)")
    print(f"Empowerment Organ     : {stats['empowerment_organ']:>10,} params (Social + Memory + Evolutionary + Tool MI)")
    print(f"Neural Vocal Tract    : {stats['neural_vocal_tract']:>10,} params (warm glottal, 0 external TTS)")
    print(f"Meta-Surgeon Policy   : {stats['meta_surgeon']:>10,} params (14-dim LP+Empowerment self-surgery)")
    print(f"Epigenetic Plasmids   : {stats['epigenetic_plasmids']:>10,} params ({len(organism.plasmids)} absorbed Mitochondrial Plasmid(s))")
    if organism.nca_tissue is not None:
        print(
            f"NCA Language Tissue   : {stats['nca_tissue']:>10,} params "
            f"({organism.nca_tissue.num_tissue_cells}/{organism.nca_tissue.max_tissue_cells} cells, "
            f"EqR={'ON' if organism.equilibrium_mode else 'OFF'}, step_emb={organism.cells[0].step_emb_scale:g})"
        )
    print(f"Per LoopedCell (CPU)  : {stats['per_cell']:>10,} params (DeltaNet[{organism.deltanet_loop_mode}] + mHC2 + Gaussian JEPA + Verifier + DNA/ATP)")
    print("-----------------------------------------------------------------------")
    print(f"1-Cell (Day-0 Stem)   : {stats['organism_total']:>10,} params")
    if organism.nca_tissue is not None:
        print(f"{organism.nca_tissue.max_tissue_cells}-Cell NCA Tissue Cap : {stats['max_cells_projected_total']:>10,} params (<= 5,000,000 hard cap)")
    else:
        print(f"{organism.max_cells}-Cell (Hard Cap)     : {stats['max_cells_projected_total']:>10,} params (<= 5,000,000 hard cap)")
    print(f"Local Real Datasets   : {hub.summary()}")
    print("=======================================================================\n")

    tokenizer = RawByteCodec() if organism.vocab_size == BYTE_VOCAB_SIZE else SymbolTokenizer(organism.vocab_size)
    if args.data_mode == "synthetic":
        mode = "synthetic"
    elif args.data_mode == "real":
        mode = "real" if hub.has_any() else "synthetic"
    else:
        mode = "hybrid" if hub.has_any() else "synthetic"
    universe = ScientificUniverse(organism.image_size, data_mode=mode, data_dir=Path(args.data_dir))
    batch = universe.sample_batch("proof", batch_size=4, tokenizer=tokenizer, max_seq_len=organism.max_seq_len, rng=random.Random(args.seed))
    out = organism(
        batch["images"].to(runtime.device),
        batch["input_ids"].to(runtime.device),
        next_images=batch["next_images"].to(runtime.device),
        record_trace=True,
    )
    print(
        f"[OK] Forward pass succeeded on {runtime.mode.upper()} (data_mode={mode}) | "
        f"logits={tuple(out.logits.shape)} | mid_logits={tuple(out.mid_logits.shape)} | "
        f"halt_kl={out.halt_kl_loss.item():.4f} | effective_loops={out.effective_loops:.2f}"
    )


def cmd_evolve(args: argparse.Namespace) -> None:
    cfg = load_yaml_config(Path(args.config))
    evo_cfg = cfg.get("evolution", {})
    runtime = resolve_device(args.device, use_amp=args.amp)
    set_seed(args.seed)

    resume_dir = Path(args.resume) if args.resume else None
    if resume_dir is not None:
        organism, _, tokenizer = load_organism_checkpoint(
            resume_dir,
            runtime.device,
            override_max_cells=args.max_cells,
            allow_migrate=bool(args.allow_migrate),
        )
        print(f"[SOMA v2.0] Resumed living organism from: {resume_dir.resolve()} ({organism.num_cells} cells, vocab={tokenizer.vocab_size} [{tokenizer.backend}])")
    else:
        organism = build_organism_from_cfg(cfg, loops=args.loops, max_cells=args.max_cells)
        tokenizer = RawByteCodec() if organism.vocab_size == BYTE_VOCAB_SIZE else SymbolTokenizer(organism.vocab_size)

    eff_loops = args.loops if args.loops is not None else organism.default_loops
    if args.train_latent_steps is not None:
        organism.train_latent_steps = max(0, min(int(args.train_latent_steps), 4))
    if getattr(args, "equilibrium", False):
        # When resuming a non-EqR pretrained base, keep initial step_emb_scale=1.0 so EvolutionEngine smoothly anneals it -> 0.0!
        init_scale = float(getattr(organism, "step_emb_scale", 1.0)) if (resume_dir is not None and not organism.equilibrium_mode) else 0.0
        organism.set_equilibrium_mode(
            enabled=True,
            step_emb_scale=init_scale,
            eq_noise_std=0.06 if init_scale > 0.0 else 0.12,
            async_fire_prob=0.80,
            uniform_loop_core=(resume_dir is None),
        )
        print(
            f"[SOMA v3.3] Equilibrium Reasoner ON (step_emb_scale={init_scale:.2f} -> 0.00, "
            f"fixed-point contraction + async firing!)"
        )
    if getattr(args, "nca_tissue", False):
        max_tc = max(1, int(getattr(args, "max_tissue_cells", 8)))
        init_tc = max(1, min(int(getattr(args, "init_tissue_cells", 1)), max_tc))
        organism.enable_nca_tissue(num_cells=init_tc, max_tissue_cells=max_tc)
        t_stats = organism.parameter_breakdown()
        print(
            f"[SOMA v3.3] Two-Scale NCA Language Tissue ON (start={organism.nca_tissue.num_tissue_cells} -> "
            f"target={max(init_tc, int(getattr(args, 'tissue_cells', max_tc)))}/{max_tc} cells | "
            f"current={t_stats['organism_total']:,}, projected_max={t_stats['max_cells_projected_total']:,} <= 5,000,000)"
        )
    if args.bptt_loops > 0:
        organism.set_bptt_loops(args.bptt_loops)
        print(f"[SOMA v3.0] Enabled Truncated Loop BPTT (forward={eff_loops} loops, backward last {args.bptt_loops} loops)")

    if args.compile and runtime.mode == "cuda":
        if organism.nca_tissue is not None:
            print("[SOMA v3.3] NCA Tissue dynamic budding active — running eager batched einsum/FlashAttn (avoids compile graph breaks).")
        else:
            try:
                organism.cells[0] = torch.compile(organism.cells[0])  # type: ignore[assignment]
                print("[SOMA v3.0] Enabled torch.compile (Triton/Inductor fused kernels on CUDA)")
            except Exception as exc:
                print(f"[SOMA v3.0] torch.compile skipped: {exc}")

    universe = ScientificUniverse(organism.image_size, data_mode=args.data_mode, data_dir=Path(args.data_dir))

    is_resume_sft = (resume_dir is not None)
    is_nca = organism.nca_tissue is not None
    cfg_lr = float(evo_cfg.get("lr", 1.5e-3))
    if getattr(args, "lr", None) is not None:
        eff_lr = float(args.lr)
    elif is_resume_sft:
        eff_lr = min(cfg_lr, 6.0e-4)
    else:
        eff_lr = cfg_lr
    eff_jepa_w = 0.10 if (is_resume_sft and is_nca) else float(evo_cfg.get("jepa_loss_weight", 0.35))
    eff_halt_w = 0.0 if is_nca else float(evo_cfg.get("halt_kl_weight", 0.05))

    engine = CellularEvolutionEngine(
        organism=organism,
        tokenizer=tokenizer,
        universe=universe,
        runtime=runtime,
        run_dir=Path(args.run_dir),
        lr=eff_lr,
        mother_lr_scale=float(evo_cfg.get("mother_lr_scale", 0.15)),
        shell_lr_scale=float(evo_cfg.get("shell_lr_scale", 0.25)),
        mutation_std=float(evo_cfg.get("mutation_std", 0.015)),
        tournament_candidates=args.tournament_candidates,
        tournament_eval_steps=int(evo_cfg.get("tournament_eval_steps", 6)),
        jepa_loss_weight=eff_jepa_w,
        deep_supervision_weight=float(evo_cfg.get("deep_supervision_weight", 0.25)),
        halt_kl_weight=eff_halt_w,
        load_balance_weight=float(evo_cfg.get("load_balance_weight", 0.02)),
        sleep_replay_steps=int(evo_cfg.get("sleep_replay_steps", 4)),
        enable_self_surgery=not args.no_self_surgery,
        use_native_lean=args.native_lean,
        resume_dir=resume_dir,
        eco_selection=bool(args.eco_selection),
        asymmetric_colony=not bool(args.no_asymmetric),
        variable_loops=not bool(args.no_variable_loops),
        seed=args.seed,
    )

    epochs = [e.strip() for e in args.epochs.split(",") if e.strip()]
    obs = _maybe_start_dashboard(args, Path(args.run_dir))
    try:
        engine.evolve_curriculum(
            epochs=epochs,
            steps_per_epoch=args.steps_per_epoch,
            batch_size=args.batch_size,
            loops=eff_loops,
            target_cells=args.target_cells,
            target_tissue_cells=int(getattr(args, "tissue_cells", 0)),
            grpo_steps=args.grpo_steps,
            grpo_group_size=args.grpo_group,
        )
    finally:
        _maybe_stop_dashboard(obs, args)


def cmd_reason(args: argparse.Namespace) -> None:
    runtime = resolve_device(args.device, use_amp=False)
    set_seed(args.seed)
    run_dir = Path(args.run_dir)
    organism, specs, tokenizer = load_organism_checkpoint(
        run_dir, runtime.device, allow_migrate=bool(args.allow_migrate)
    )
    organism.eval()

    dict_path = run_dir / "cellular_dictionary.json"
    translator = CellularLanguageTranslator.load(dict_path) if dict_path.exists() else CellularLanguageTranslator()
    hippocampus = SharedHippocampus.load(run_dir / "hippocampus_memories.json")

    universe = ScientificUniverse(organism.image_size, data_mode=args.data_mode, data_dir=Path(args.data_dir))
    rng = random.Random(args.seed)

    print(
        f"\n[SOMA v2.0 Reasoner] Device={runtime.description} | Cells={organism.num_cells} | "
        f"Data={args.data_mode.upper()} | Hippocampus={len(hippocampus)} | Reflection={'ON' if args.reflect else 'OFF'} | Epoch={args.epoch.upper()}\n"
    )
    for _ in range(args.samples):
        sample = universe.sample_one(args.epoch, rng)
        query_jepa = organism.encode_visual_latent(sample.image)
        mem_hint, _ = hippocampus.retrieve_hint(query_jepa)

        def _verify(ans: str):
            vr = verify_in_sandbox(ans, sample, use_native_lean=args.native_lean)
            return vr.passed, vr.note

        if args.reflect:
            ref = organism.generate_with_reflection(
                image=sample.image,
                base_prompt=sample.prompt,
                tokenizer=tokenizer,
                verify_fn=_verify,
                memory_hint=mem_hint,
                loops=args.loops,
            )
            gen = ref["final"]  # type: ignore[assignment]
            ok, note, reflected = bool(ref["passed"]), str(ref["note"]), bool(ref["reflected"])
        else:
            p = f"<MEM>{mem_hint}</MEM>{sample.prompt}" if mem_hint else sample.prompt
            gen = organism.generate_with_reasoning(sample.image, p, tokenizer, loops=args.loops)
            ok, note = _verify(str(gen["answer"]))
            reflected = False

        en = translator.translate_message(gen["fsq_symbols"], gen["active_cells"], specs)  # type: ignore[arg-type]
        print(
            format_reasoning_report(
                epoch=f"{args.epoch}:{sample.source_dataset}",
                prompt=sample.prompt,
                target_expr=sample.target_expr,
                gen=gen,
                translated_en=en,
                verification_passed=ok,
                verification_note=note,
                cell_specialties=specs,
                memory_hint=mem_hint,
                reflected=reflected,
            )
        )
        print()


def cmd_chat(args: argparse.Namespace) -> None:
    """Launch live interactive Terminal session (Language + Reasoning + Vision + Voice + /teach + /sleep)."""
    cfg = load_yaml_config(Path(args.config))
    runtime = resolve_device(args.device, use_amp=False)
    set_seed(args.seed)

    run_dir = Path(args.run_dir)
    ckpt_path = run_dir / "organism.pt"
    if ckpt_path.exists():
        organism, _, tokenizer = load_organism_checkpoint(
            run_dir, runtime.device, allow_migrate=bool(args.allow_migrate)
        )
    else:
        print(f"[SOMA v2.0] No checkpoint at {ckpt_path} — hatching a newborn Day-0 tokenizer-free organism!")
        organism = build_organism_from_cfg(cfg, loops=args.loops, max_cells=args.max_cells)
        tokenizer = RawByteCodec() if organism.vocab_size == BYTE_VOCAB_SIZE else SymbolTokenizer(organism.vocab_size)

    eff_loops = args.loops if args.loops is not None else organism.default_loops
    if args.early_exit > 0.0:
        organism.set_early_exit(args.early_exit)
        print(f"[SOMA] Dynamic Early-Exit enabled (dH tol={args.early_exit:.2f}, max_loops={eff_loops})")
    if int(getattr(args, "eq_breadth", 1)) > 1:
        organism.set_eq_breadth(int(args.eq_breadth))
        print(f"[SOMA v3.3] EqR Breadth Scaling ON (K={organism.eq_breadth} parallel attractors + NCA diversity pruning!)")
    temp_arg = str(args.temp).strip().lower()
    chat_temp: Optional[float] = None if temp_arg in {"auto", "adaptive", "none", ""} else float(temp_arg)
    mind = InteractiveTerminalMind(
        organism=organism,
        tokenizer=tokenizer,
        runtime=runtime,
        run_dir=run_dir,
        loops=eff_loops,
        voice_enabled=args.voice,
        temperature=chat_temp,
    )
    if getattr(args, "deep", False):
        mind.deep_thinking = True
        print("[SOMA v3.1] 0-Param Deep Preplay + Thought Apoptosis + ACC Backtracking: ON")
    mind.run_repl()


def _maybe_start_dashboard(args: argparse.Namespace, run_dir: Path) -> Optional[SolarObservatoryServer]:
    port = int(getattr(args, "dashboard_port", 0) or 0)
    if port <= 0:
        return None
    host = str(getattr(args, "dashboard_host", "127.0.0.1"))
    obs = SolarObservatoryServer(run_dir=run_dir, host=host, port=port, demo_mode=False)
    url = obs.start(background=True)
    print(f"[SOMA v3.1 3D Solar-System Observatory] Live dashboard streaming at: {url} (open in browser!)", flush=True)
    return obs


def _maybe_stop_dashboard(obs: Optional[SolarObservatoryServer], args: argparse.Namespace) -> None:
    if obs is None:
        return
    if not bool(getattr(args, "keep_dashboard", False)):
        obs.stop()
        return
    host = str(getattr(args, "dashboard_host", "127.0.0.1"))
    print(f"[SOMA Observatory] Run finished; keeping 3D Solar System live at http://{host}:{obs.port} (Ctrl+C to exit).")
    try:
        import time as _t

        while True:
            _t.sleep(1.0)
    except KeyboardInterrupt:
        obs.stop()


def cmd_arch_search(args: argparse.Namespace) -> None:
    """First-Principles Constrained Optimal Architecture Search (Iso-Param / Pareto Frontier -> optimal YAML)."""
    runtime = resolve_device(args.device, use_amp=args.amp)
    set_seed(args.seed)
    universe = ScientificUniverse(image_size=32, data_mode=args.data_mode, data_dir=Path(args.data_dir))
    out_cfg = Path(args.out_config) if args.out_config else None
    run_optimal_architecture_search(
        universe=universe,
        runtime=runtime,
        run_dir=Path(args.run_dir),
        out_config_path=out_cfg,
        steps_per_candidate=args.steps_per_candidate,
        batch_size=args.batch_size,
        max_seq_len=args.seq_len,
        max_colony_params=args.max_params,
        max_cells=args.max_cells,
        lr=args.lr,
        seed=args.seed,
    )


def cmd_ecosystem(args: argparse.Namespace) -> None:
    """Run the 8-Planet x K-Slot First-Principles Proof-Guided Evolutionary Ecosystem + optional live 3D Observatory!"""
    cfg = load_yaml_config(Path(args.config))
    runtime = resolve_device(args.device, use_amp=args.amp)
    set_seed(args.seed)
    run_dir = Path(args.run_dir)

    # Auto-load organism.pt from --resume-ecosystem when --resume is omitted (prevents shape mismatch on resume!)
    org_resume_path: Optional[Path] = None
    if args.resume:
        org_resume_path = Path(args.resume)
    elif args.resume_ecosystem and (Path(args.resume_ecosystem) / "organism.pt").exists():
        org_resume_path = Path(args.resume_ecosystem)

    if org_resume_path is not None:
        organism, _, tokenizer = load_organism_checkpoint(
            org_resume_path,
            runtime.device,
            override_max_cells=args.max_cells,
            allow_migrate=bool(args.allow_migrate),
        )
        print(f"[SOMA v3.2 Ecosystem] Loaded Base Organism from {org_resume_path.resolve()} ({organism.num_cells} cells)")
    else:
        organism = build_organism_from_cfg(cfg, loops=args.loops, max_cells=args.max_cells)
        tokenizer = RawByteCodec() if organism.vocab_size == BYTE_VOCAB_SIZE else SymbolTokenizer(organism.vocab_size)

    eff_loops = args.loops if args.loops is not None else organism.default_loops
    if args.bptt_loops > 0 and str(args.evo_mode).lower() != "be3":
        organism.set_bptt_loops(args.bptt_loops)

    universe = ScientificUniverse(organism.image_size, data_mode=args.data_mode, data_dir=Path(args.data_dir))
    eco = ProofGuidedEcosystem(
        organism=organism,
        tokenizer=tokenizer,
        universe=universe,
        runtime=runtime,
        run_dir=run_dir,
        num_slots=args.slots,
        loops=eff_loops,
        batch_size=args.batch_size,
        rollouts_per_trial=args.rollouts_per_trial,
        dpo_beta=args.dpo_beta,
        adapt_lr=args.lr,
        mutation_std=args.mutation_std,
        migrate_every=args.migrate_every,
        evo_mode=str(args.evo_mode),
        es_pairs=int(args.es_pairs),
        be3_steps=args.be3_steps,
        domain=str(getattr(args, "domain", "lang_math")),
        resume_ecosystem_dir=Path(args.resume_ecosystem) if args.resume_ecosystem else None,
        seed=args.seed,
    )

    obs = _maybe_start_dashboard(args, run_dir)
    try:
        eco.evolve(
            generations=args.generations,
            eval_trials=args.eval_trials,
            dpo_steps=args.dpo_steps,
            max_new_tokens=args.max_new_tokens,
            eval_slots_per_gen=args.eval_slots_per_gen,
            save_every=args.save_every,
        )
    finally:
        _maybe_stop_dashboard(obs, args)


def cmd_observatory(args: argparse.Namespace) -> None:
    """Launch standalone Real-Time 3D Solar-System Web Observatory (watch live `--run-dir` or run `--demo`!)."""
    run_dir = Path(args.run_dir) if args.run_dir else None
    obs = SolarObservatoryServer(
        run_dir=run_dir,
        host=args.host,
        port=args.port,
        demo_mode=bool(args.demo),
    )
    obs.start(background=False)


def cmd_assimilate(args: argparse.Namespace) -> None:
    """Endosymbiotic Assimilation: absorb specialist daughters into Mother Cell 0 + compact Mitochondrial Plasmids."""
    runtime = resolve_device(args.device, use_amp=args.amp)
    set_seed(args.seed)
    resume_dir = Path(args.resume)
    run_dir = Path(args.run_dir)
    organism, _, tokenizer = load_organism_checkpoint(
        resume_dir, runtime.device, allow_migrate=bool(args.allow_migrate)
    )
    universe = ScientificUniverse(organism.image_size, data_mode=args.data_mode, data_dir=Path(args.data_dir))
    epochs = [e.strip() for e in args.epochs.split(",") if e.strip()]
    eff_loops = args.loops if args.loops is not None else organism.default_loops

    print(
        f"\n[SOMA v3.0 Endosymbiosis] Absorbing {max(0, organism.num_cells - 1)} daughter cell(s) into Mother Cell 0\n"
        f"  Source Colony : {resume_dir.resolve()} ({organism.num_cells} cells, {organism.parameter_breakdown()['organism_total']:,} params)\n"
        f"  Output Dir    : {run_dir.resolve()}\n"
        f"  Config        : epochs={epochs} | steps={args.steps} | batch={args.batch_size} | loops={eff_loops} | plasmid_rank={args.plasmid_rank} | ewc={args.ewc_lambda}"
    )
    obs = _maybe_start_dashboard(args, run_dir)
    try:
        report = run_endosymbiotic_assimilation(
            organism=organism,
            tokenizer=tokenizer,
            universe=universe,
            runtime=runtime,
            run_dir=run_dir,
            epochs=epochs,
            steps=args.steps,
            batch_size=args.batch_size,
            loops=eff_loops,
            plasmid_rank=args.plasmid_rank,
            lr=args.lr,
            ewc_lambda=args.ewc_lambda,
            max_lang_degrade=args.max_lang_degrade,
            force_commit=bool(args.force_assimilate),
            seed=args.seed,
        )
    finally:
        _maybe_stop_dashboard(obs, args)
    verdict = "COMMITTED" if report.committed else "ROLLED_BACK"
    print(f"\n================ Endosymbiotic Assimilation ({verdict}) ================")
    print(f"  Cells          : {report.cells_before} -> {report.cells_after} (+{report.plasmids_absorbed} Mitochondrial Plasmids)")
    print(f"  Total Params   : {report.params_before:,} -> {report.params_after:,} (-{report.param_reduction_pct:.1f}%)")
    print(f"  Colony Val     : {report.colony_val_by_epoch}")
    print(f"  Mother Before  : {report.mother_before_by_epoch}")
    print(f"  Mother After   : {report.mother_after_by_epoch}")
    print(f"  Verdict Note   : {report.note}")
    print("=========================================================================\n")


def cmd_analyze(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir)
    ckpt_path = run_dir / "organism.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"No checkpoint found at {ckpt_path}. Run 'python main.py evolve' first.")

    ckpt = load_checkpoint_dict(ckpt_path, map_location="cpu")
    stats = ckpt["parameter_breakdown"]
    print(f"\n================ SOMA v3.0 Analysis: {run_dir} ================")
    print(
        f"Total Cells : {stats['num_cells']} | Plasmids : {len(ckpt.get('plasmid_metadata', []))} | "
        f"Total Params : {stats['organism_total']:,} | Version : {ckpt.get('version', 'unknown')}"
    )

    print("\n--- Specialized Cells (DNA Temperament & ATP Vitality) ---")
    for c in ckpt.get("cell_metadata", []):
        dna = c.get("temperament_dna")
        arch = describe_temperament(torch.tensor(dna))[1] if dna else "balanced"
        atp = c.get("atp_energy", 1.0)
        act = c.get("active_neuron_frac", 1.0)
        print(
            f"  Cell {c['index']}: specialty={c['specialty']:<16} gen={c['generation']} "
            f"loops={c['default_loops']} ATP={atp:.2f} active={act*100:.0f}% soul='{arch}' "
            f"fitness={c['fitness_ema']:.4f} usage={c['usage_ema']:.4f}"
        )

    plasmids_meta = ckpt.get("plasmid_metadata", [])
    if plasmids_meta:
        print(f"\n--- Absorbed Epigenetic Mitochondrial Plasmids ({len(plasmids_meta)}) ---")
        for pm in plasmids_meta:
            print(
                f"  Plasmid[{pm['source_specialty']:<16}] rank={pm['rank']} params={pm['params']:,} "
                f"gate_scale={pm['gate_scale']:.3f}"
            )

    assim_path = run_dir / "assimilation_report.json"
    if assim_path.exists():
        ar = json.loads(assim_path.read_text(encoding="utf-8"))
        print(
            f"\n--- Endosymbiosis Report ({'COMMITTED' if ar.get('committed') else 'ROLLED_BACK'}) ---\n"
            f"  Cells: {ar.get('cells_before')} -> {ar.get('cells_after')} | "
            f"Params: {ar.get('params_before', 0):,} -> {ar.get('params_after', 0):,} (-{ar.get('param_reduction_pct', 0):.1f}%)\n"
            f"  Mother Val After: {ar.get('mother_after_by_epoch')}"
        )

    chron_path = run_dir / "language_chronicle.jsonl"
    if chron_path.exists():
        c_rows = [json.loads(ln) for ln in chron_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if c_rows:
            print(f"\n--- Diachronic Language Chronicle ({len(c_rows)} snapshots -> GOD) ---")
            for row in c_rows[-5:]:
                print(
                    f"  step={row.get('step', 0):4d} [{row.get('stage', 'proto'):<7}] "
                    f"god_contact={row.get('god_contact', 0.0):.2f} intel={row.get('intelligibility', 0.0):.2f} | "
                    f"\"{row.get('living_utterance', '')[:64]}\""
                )

    hist_path = run_dir / "evolution_history.json"
    if hist_path.exists():
        hist = json.loads(hist_path.read_text(encoding="utf-8"))
        print(f"\n--- Evolution Events ({len(hist)}) ---")
        for ev in hist:
            print(
                f"  step={ev['step']:4d} [{ev['event_type']}] {ev['epoch']}: "
                f"Cell {ev['mother_cell']} -> Cell {ev['child_cell']} | params={ev['total_params']:,}"
            )

    surg_path = run_dir / "surgery_history.json"
    if surg_path.exists():
        surgs = json.loads(surg_path.read_text(encoding="utf-8"))
        print(f"\n--- Self-Directed Brain Surgery Log ({len(surgs)} operations) ---")
        for s in surgs:
            verdict = "COMMITTED" if s["committed"] else "ROLLED_BACK"
            print(
                f"  step={s['step']:4d} [{s['action']:<17} -> {verdict:<11}] {s['epoch']}: {s['details']} "
                f"(val {s['val_loss_before']:.3f}->{s['val_loss_after']:.3f}, r={s['reward']:+.3f})"
            )

    lib_path = run_dir / "symbolic_library.json"
    if lib_path.exists():
        lib = json.loads(lib_path.read_text(encoding="utf-8"))
        print(f"\n--- Symbolic Library ({len(lib)} verified laws, proofs & functions) ---")
        for item in lib[:12]:
            print(f"  [{item['epoch']}] {item['expression']} (ood_mae={item['best_ood_mae']}, seen={item['discoveries']}x)")

    hippo_path = run_dir / "hippocampus_memories.json"
    if hippo_path.exists():
        mems = json.loads(hippo_path.read_text(encoding="utf-8"))
        print(f"\n--- Shared Hippocampus Verified <THINK> Memories ({len(mems)}) ---")
        for m in mems[:8]:
            print(
                f"  [{m['epoch']:<7}] Cell {m['source_cell']} | <THINK> {m['thinking_trace'][:32]} "
                f"=> <ANS> {m['answer']} (reused={m['times_reused']}x)"
            )

    dict_path = run_dir / "cellular_dictionary.json"
    if dict_path.exists():
        d = json.loads(dict_path.read_text(encoding="utf-8"))
        print(f"\n--- Compiled Cellular-to-English Dictionary ({d['active_symbols']}/{d['vocab_size']} active symbols) ---")
        for ent in d.get("entries", [])[:10]:
            print(
                f"  FSQ#{ent['symbol_id']:02d} ({ent['dominant_epoch']:<7}) -> "
                f"\"{ent['english_gloss']}\" [concept={ent['grounded_concept']}, conf={ent['confidence']:.2f}, seen={ent['count']}x]"
            )

    metrics_path = run_dir / "metrics.jsonl"
    if metrics_path.exists():
        rows = [json.loads(ln) for ln in metrics_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if rows:
            first, last = rows[0], rows[-1]
            print(
                f"\n--- Metrics Trajectory ({len(rows)} steps logged in metrics.jsonl) ---\n"
                f"  Start (step {first['step']}): loss={first['total_loss']:.4f}, jepa={first['jepa_loss']:.4f}, loops={first['eff_loops']}\n"
                f"  End   (step {last['step']}): loss={last['total_loss']:.4f}, jepa={last['jepa_loss']:.4f}, loops={last['eff_loops']}"
            )
    print("=====================================================\n")


def cmd_benchmark(args: argparse.Namespace) -> None:
    """Run official Qwen / DeepSeek / OpenAI Codex benchmarks + Test-Time Loop Scaling sweep."""
    runtime = resolve_device(args.device, use_amp=args.amp)
    set_seed(args.seed)
    run_dir = Path(args.run_dir)
    organism, _, tokenizer = load_organism_checkpoint(
        run_dir, runtime.device, allow_migrate=bool(args.allow_migrate)
    )

    t_arg = args.tasks.strip().lower()
    if t_arg == "all":
        tasks = list(ALL_BENCHMARK_TASKS)
    elif t_arg in {"lang_math", "language_math", "math_lang"}:
        tasks = list(LANG_MATH_BENCHMARK_TASKS)
    else:
        tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]

    if args.loop_sweep:
        sweep = [int(x.strip()) for x in args.loop_sweep.split(",") if x.strip()]
    else:
        sweep = [int(args.loops)]

    run_benchmark_suite(
        organism=organism,
        tokenizer=tokenizer,
        runtime=runtime,
        run_dir=run_dir,
        data_dir=Path(args.data_dir),
        tasks=tasks,
        loop_sweep=sweep,
        limit=args.limit,
        seed=args.seed,
        best_of=args.best_of,
    )


def cmd_stream(args: argparse.Namespace) -> None:
    """Stream an arbitrarily long UTF-8 text file through SOMA v2.0 Gated DeltaNet + Episodic Spores (O(1) VRAM)."""
    runtime = resolve_device(args.device, use_amp=args.amp)
    set_seed(args.seed)
    run_dir = Path(args.run_dir)
    organism, _, tokenizer = load_organism_checkpoint(
        run_dir, runtime.device, allow_migrate=bool(args.allow_migrate)
    )
    fpath = Path(args.file).expanduser()
    if not fpath.exists() or not fpath.is_file():
        raise FileNotFoundError(f"Input file not found: {fpath}")
    text = fpath.read_text(encoding="utf-8", errors="ignore")
    eff_loops = args.loops if args.loops is not None else organism.default_loops
    stats = organism.stream_infinite_text(
        text=text,
        tokenizer=tokenizer,
        window_bytes=int(args.window_bytes),
        loops=eff_loops,
        record_spores=not bool(args.no_spores),
    )
    if args.save_spores and not args.no_spores:
        organism.spore_bank.save(run_dir / "episodic_spores.pt")
    print(
        f"\n[SOMA v2.0 Infinite Stream] File='{fpath.name}' | bytes={stats['total_bytes']:,} | "
        f"windows={stats['windows']} (window={args.window_bytes}B) | loops={eff_loops} | "
        f"spores_budded=+{stats['spores_budded']} (total={stats['total_spores']})\n"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="soma",
        description="SOMA v3.0: Biological Self-Evolving Organism (Diachronic GOD Language | 0-Param Deep Thinking | Endosymbiosis | <=5M)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_dl = sub.add_parser("download-data", help="Download real open datasets (default: `lang_math` = Language Mother + Super-Math Daughter ONLY!)")
    p_dl.add_argument("--data-dir", default="data")
    p_dl.add_argument(
        "--datasets",
        default="lang_math",
        help=f"Presets (`lang_math`, `language`, `math`, `all`) or comma-separated names from: {','.join(DATASET_URLS.keys())}",
    )
    p_dl.set_defaults(func=cmd_download_data)

    p_prep = sub.add_parser("prepare-corpus", help="Pack raw UTF-8 byte stream into train.bin/val.bin (ZERO BPE! Default: Language + Math ONLY)")
    p_prep.add_argument(
        "--sources",
        default=",".join(LANG_MATH_CORPUS_SOURCES),
        help="Sources: cosmopedia,fineweb_edu,tinystories,finemath,openwebmath,local_chat,local_math,simple_wiki,local_sciq,python_code",
    )
    p_prep.add_argument("--max-mb", type=float, default=0.0, help="MB cap per source (0 = FULL dataset!)")
    p_prep.add_argument("--vocab-size", type=int, default=BYTE_VOCAB_SIZE, help="Raw UTF-8 byte sensory size (fixed 280, 0 BPE!)")
    p_prep.add_argument("--reuse-raw", action="store_true", help="Instantly repack existing raw_corpus.txt into raw UTF-8 bytes without re-downloading!")
    p_prep.add_argument("--corpus-dir", default="data/corpus_v2")
    p_prep.add_argument("--data-dir", default="data")
    p_prep.set_defaults(func=cmd_prepare_corpus)

    p_pre = sub.add_parser("pretrain-lang", help="Stage 1: Blazing-fast Tokenizer-Free Byte Pretraining (Muon + H-Net + DeltaNet + MTP)")
    p_pre.add_argument("--corpus-dir", default="data/corpus_v2")
    p_pre.add_argument("--chat-dir", default="data", help="Directory with downloaded chat JSONLs to live-mix into Phase 1 (empty to disable)")
    p_pre.add_argument("--chat-mix", type=float, default=0.12, help="Fraction of every Phase 1 batch drawn from everyday dialogues (default: 0.12)")
    p_pre.add_argument("--device", default="auto", help="auto, cpu, mps, cuda, or cuda:<idx> (e.g. cuda:0, cuda:1)")
    p_pre.add_argument("--amp", action="store_true", help="Enable AMP mixed precision (CUDA)")
    p_pre.add_argument("--compile", action="store_true", help="Enable Full-Graph torch.compile Triton/Inductor fusion (CUDA)")
    p_pre.add_argument(
        "--compile-mode",
        default="default",
        choices=["default", "reduce-overhead", "max-autotune-no-cudagraphs"],
        help="torch.compile backend mode: 'default' (safe fast Triton fusion) or 'reduce-overhead' (CUDA Graphs)",
    )
    p_pre.add_argument("--hnet-chunks", type=int, default=0, help="Static H-Net chunk cap for pretraining (0=auto ~seq_len/3.2 -> 160 for 512B)")
    p_pre.add_argument("--no-muon", action="store_true", help="Disable Hybrid Muon optimizer and fall back to pure AdamW")
    p_pre.add_argument("--equilibrium", action="store_true", help="Enable Pure Autonomous Equilibrium Reasoner (arXiv:2605.21488) from Step 0")
    p_pre.add_argument(
        "--preload-gpu",
        action="store_true",
        help="Load train.bin & chat buffer directly onto GPU VRAM (~4.4 GB for 2.2B bytes) for ZERO CPU/disk wait!",
    )
    p_pre.add_argument("--steps", type=int, default=12000)
    p_pre.add_argument("--batch-size", type=int, default=128)
    p_pre.add_argument("--grad-accum", type=int, default=2)
    p_pre.add_argument("--seq-len", type=int, default=512)
    p_pre.add_argument("--loops", type=int, default=None, help="Recurrent loops per cell (defaults to config: 16)")
    p_pre.add_argument("--bptt-loops", type=int, default=0, help="Huginn Truncated BPTT: backprop only last K loops (e.g. 8)")
    p_pre.add_argument("--max-cells", type=int, default=None, help="Max cells cap (defaults to config: 5 <= 5M)")
    p_pre.add_argument("--lr", type=float, default=2.0e-3)
    p_pre.add_argument("--warmup-steps", type=int, default=400)
    p_pre.add_argument("--eval-every", type=int, default=500)
    p_pre.add_argument("--save-every", type=int, default=2000)
    p_pre.add_argument("--seed", type=int, default=42)
    p_pre.add_argument("--dashboard-port", type=int, default=0, help="Stream live 3D Solar-System Observatory during pretraining (e.g. 8080)")
    p_pre.add_argument("--dashboard-host", default="127.0.0.1")
    p_pre.add_argument("--keep-dashboard", action="store_true")
    p_pre.add_argument("--run-dir", default="runs/soma_v2_pretrain")
    p_pre.add_argument("--config", default="configs/default.yaml")
    p_pre.set_defaults(func=cmd_pretrain_lang)

    p_inspect = sub.add_parser("inspect", help="Inspect SOMA v2.0 parameter budget (<=5M), device, and loaded real datasets")
    p_inspect.add_argument("--device", default="auto", help="auto, cpu, mps, cuda, or cuda:<idx> (e.g. cuda:0, cuda:1)")
    p_inspect.add_argument("--amp", action="store_true")
    p_inspect.add_argument("--data-mode", default="real", choices=["real", "hybrid", "synthetic"])
    p_inspect.add_argument("--data-dir", default="data")
    p_inspect.add_argument("--loops", type=int, default=None)
    p_inspect.add_argument("--max-cells", type=int, default=None)
    p_inspect.add_argument("--seed", type=int, default=42)
    p_inspect.add_argument("--config", default="configs/default.yaml")
    p_inspect.set_defaults(func=cmd_inspect)

    p_evolve = sub.add_parser("evolve", help="Run cellular evolution + optional Darwinian GRPO on Real/Hybrid/Synthetic datasets")
    p_evolve.add_argument("--device", default="auto", help="auto, cpu, mps, cuda, or cuda:<idx> (e.g. cuda:0, cuda:1)")
    p_evolve.add_argument("--amp", action="store_true", help="Enable AMP mixed precision (CUDA)")
    p_evolve.add_argument("--compile", action="store_true", help="Enable torch.compile Triton/Inductor kernels (CUDA)")
    p_evolve.add_argument("--data-mode", default="real", choices=["real", "hybrid", "synthetic"])
    p_evolve.add_argument("--data-dir", default="data")
    p_evolve.add_argument("--resume", default=None, help="Resume evolution from an existing run directory (e.g. runs/stage1)")
    p_evolve.add_argument("--allow-migrate", action="store_true", help="Allow partial weight migration if checkpoint architecture differs")
    p_evolve.add_argument("--loops", type=int, default=None, help="Recurrent loops per cell (defaults to checkpoint/config)")
    p_evolve.add_argument("--bptt-loops", type=int, default=0, help="Huginn Truncated BPTT: backprop only last K loops")
    p_evolve.add_argument("--max-cells", type=int, default=None, help="Max cells cap (defaults to config: 5 <= 5M)")
    p_evolve.add_argument("--target-cells", type=int, default=0, help="Target cells to evolve up to in this run (e.g. 5)")
    p_evolve.add_argument("--equilibrium", action="store_true", help="Enable Equilibrium Reasoner (arXiv:2605.21488: autonomous attractors + fixed-point contraction)")
    p_evolve.add_argument("--nca-tissue", action="store_true", help="Grow Two-Scale NCA Language Tissue (arXiv:2609.36126) organically from Mother Cell 0")
    p_evolve.add_argument("--tissue-cells", type=int, default=8, help="Target number of NCA Tissue cells to bud progressively (default: 8 <= 5M)")
    p_evolve.add_argument("--max-tissue-cells", type=int, default=8, help="Max capacity of NCA Tissue cells (default: 8)")
    p_evolve.add_argument("--init-tissue-cells", type=int, default=1, help="Starting NCA Tissue cells before progressive budding (default: 1)")
    p_evolve.add_argument("--grpo-steps", type=int, default=0, help="Darwinian GRPO/RLVR steps per epoch using real Sandbox rewards (0=off, e.g. 30-60)")
    p_evolve.add_argument("--grpo-group", type=int, default=4, help="Competing rollouts per GRPO task (default: 4)")
    p_evolve.add_argument("--steps-per-epoch", type=int, default=60)
    p_evolve.add_argument("--batch-size", type=int, default=32)
    p_evolve.add_argument("--lr", type=float, default=None, help="Override peak evolution/SFT learning rate (default: 6e-4 for NCA SFT resume)")
    p_evolve.add_argument("--tournament-candidates", type=int, default=3)
    p_evolve.add_argument("--epochs", default="language,math", help="Comma-separated epochs (default: `language,math` for Language Mother + Super-Math Daughters)")
    p_evolve.add_argument("--native-lean", action="store_true")
    p_evolve.add_argument("--no-self-surgery", action="store_true", help="Disable Level 1+2 Meta-Surgeon self-surgery (for ablation)")
    p_evolve.add_argument("--eco-selection", action="store_true", help="Enable biological ATP-driven organic Mitosis & Apoptosis")
    p_evolve.add_argument("--no-asymmetric", action="store_true", help="Disable Asymmetric Colony partial observability (for ablation)")
    p_evolve.add_argument("--no-variable-loops", action="store_true", help="Disable Variable-Loop Recurrence + Monotonic Depth Loss")
    p_evolve.add_argument("--train-latent-steps", type=int, default=None, help="Override causal COCONUT <LATENT> slots (0..4, +0 params)")
    p_evolve.add_argument("--seed", type=int, default=42)
    p_evolve.add_argument("--dashboard-port", type=int, default=0, help="Stream live 3D Solar-System Observatory during evolution (e.g. 8080)")
    p_evolve.add_argument("--dashboard-host", default="127.0.0.1")
    p_evolve.add_argument("--keep-dashboard", action="store_true")
    p_evolve.add_argument("--run-dir", default="runs/default")
    p_evolve.add_argument("--config", default="configs/default.yaml")
    p_evolve.set_defaults(func=cmd_evolve)

    p_assim = sub.add_parser("assimilate", help="Endosymbiotic Assimilation: compress multi-cell Colony into 1 Mother + Mitochondrial Plasmids (~1.78M)")
    p_assim.add_argument("--resume", required=True, help="Source multi-cell Colony checkpoint directory")
    p_assim.add_argument("--run-dir", required=True, help="Destination directory for assimilated compact 1-cell Mother")
    p_assim.add_argument("--epochs", default="language,math", help="Comma-separated domains to preserve during distillation (default: `language,math`)")
    p_assim.add_argument("--steps", type=int, default=400, help="Colony-to-Mother KL + CE + Fisher EWC self-distillation steps")
    p_assim.add_argument("--batch-size", type=int, default=16)
    p_assim.add_argument("--loops", type=int, default=None)
    p_assim.add_argument("--plasmid-rank", type=int, default=12, help="SVD rank per Epigenetic Mitochondrial Plasmid (~5.2K params at rank=12)")
    p_assim.add_argument("--lr", type=float, default=8.0e-4)
    p_assim.add_argument("--ewc-lambda", type=float, default=0.08, help="Mother Language Fisher EWC protection weight")
    p_assim.add_argument("--max-lang-degrade", type=float, default=0.12, help="Max allowed language val loss increase before atomic rollback")
    p_assim.add_argument("--force-assimilate", action="store_true", help="Commit assimilated Mother even if validation gate fails")
    p_assim.add_argument("--data-mode", default="real", choices=["real", "hybrid", "synthetic"])
    p_assim.add_argument("--data-dir", default="data")
    p_assim.add_argument("--allow-migrate", action="store_true")
    p_assim.add_argument("--device", default="auto")
    p_assim.add_argument("--amp", action="store_true")
    p_assim.add_argument("--seed", type=int, default=42)
    p_assim.add_argument("--dashboard-port", type=int, default=0, help="Stream live 3D Solar-System Observatory during assimilation (e.g. 8080)")
    p_assim.add_argument("--dashboard-host", default="127.0.0.1")
    p_assim.add_argument("--keep-dashboard", action="store_true")
    p_assim.set_defaults(func=cmd_assimilate)

    p_arch = sub.add_parser("arch-search", help="First-Principles Optimal Architecture Search (Iso-Param / Pareto Frontier -> optimal YAML)")
    p_arch.add_argument("--device", default="auto")
    p_arch.add_argument("--amp", action="store_true")
    p_arch.add_argument("--data-mode", default="real", choices=["real", "hybrid", "synthetic"])
    p_arch.add_argument("--data-dir", default="data")
    p_arch.add_argument("--steps-per-candidate", type=int, default=80, help="Matched training steps per Pareto frontier candidate")
    p_arch.add_argument("--batch-size", type=int, default=16)
    p_arch.add_argument("--seq-len", type=int, default=256)
    p_arch.add_argument("--max-params", type=int, default=5_000_000, help="Hard colony parameter cap (default: 5,000,000)")
    p_arch.add_argument("--max-cells", type=int, default=5)
    p_arch.add_argument("--lr", type=float, default=2.0e-3)
    p_arch.add_argument("--run-dir", default="runs/arch_search")
    p_arch.add_argument("--out-config", default="configs/optimal_lang_math.yaml")
    p_arch.add_argument("--seed", type=int, default=42)
    p_arch.set_defaults(func=cmd_arch_search)

    p_eco = sub.add_parser("ecosystem", help="8-Planet x K-Slot Proof-Guided First-Principles Evolution (+ Proof DPO & Live 3D Solar Observatory)")
    p_eco.add_argument("--resume", default=None, help="Base Organism checkpoint directory (trained via pretrain-lang / evolve)")
    p_eco.add_argument("--resume-ecosystem", default=None, help="Resume all 10 Monster Slots + lineage from an existing ecosystem_ckpt.pt dir")
    p_eco.add_argument("--run-dir", default="runs/soma_v31_ecosystem")
    p_eco.add_argument("--config", default="configs/default.yaml")
    p_eco.add_argument("--device", default="auto")
    p_eco.add_argument("--amp", action="store_true")
    p_eco.add_argument("--data-mode", default="real", choices=["real", "hybrid", "synthetic"])
    p_eco.add_argument("--data-dir", default="data")
    p_eco.add_argument("--slots", type=int, default=10, help="Fixed monster carrying-capacity slots (continuous birth/death, default: 10)")
    p_eco.add_argument(
        "--evo-mode",
        default="be3",
        choices=["be3", "hybrid", "dpo"],
        help="Evolution adaptation engine: `be3` (100%% Backprop-Free Baldwinian 3-Factor + Low-Rank ES across ALL loops!), `hybrid`, or `dpo`",
    )
    p_eco.add_argument("--es-pairs", type=int, default=8, help="Antithetic perturbation pairs (2x candidates in ONE GPU forward) for B-E3 (default: 8)")
    p_eco.add_argument("--be3-steps", type=int, default=None, help="B-E3 backprop-free lifetime adaptation steps per newborn offspring (default: auto from dpo-steps)")
    p_eco.add_argument(
        "--domain",
        default="lang_math",
        choices=["lang_math", "language"],
        help="Ecosystem planet suite: `language` (8 pure Language niches for NCA Tissue!) or `lang_math` (2 Lang + 6 Math)",
    )
    p_eco.add_argument("--generations", type=int, default=400, help="Number of evolutionary generations across all 8 planets (default: 400)")
    p_eco.add_argument("--batch-size", type=int, default=32, help="H200 mini-batch size for Proof-DPO planet grounding (default: 32)")
    p_eco.add_argument("--rollouts-per-trial", type=int, default=2, help="Batched parallel rollouts per trial for on-policy Proof DPO (default: 2)")
    p_eco.add_argument("--eval-trials", type=int, default=4, help="Proof-guided trials per evaluated monster (default: 4)")
    p_eco.add_argument("--eval-slots-per-gen", type=int, default=5, help="How many monster slots evaluate per generation (default: 5)")
    p_eco.add_argument("--dpo-steps", type=int, default=16, help="Proof-verified DPO + counterexample adaptation steps per offspring (default: 16)")
    p_eco.add_argument("--save-every", type=int, default=25, help="Save atomic ecosystem_ckpt.pt every N generations (default: 25)")
    p_eco.add_argument("--dpo-beta", type=float, default=0.15)
    p_eco.add_argument("--lr", type=float, default=8.0e-4)
    p_eco.add_argument("--mutation-std", type=float, default=0.008)
    p_eco.add_argument("--migrate-every", type=int, default=3, help="Inter-planet island migration cadence (generations)")
    p_eco.add_argument("--loops", type=int, default=None)
    p_eco.add_argument("--bptt-loops", type=int, default=8)
    p_eco.add_argument("--max-cells", type=int, default=5)
    p_eco.add_argument("--max-new-tokens", type=int, default=192)
    p_eco.add_argument("--dashboard-port", type=int, default=8080, help="Start live 3D Solar-System Web Observatory on this port (0=off)")
    p_eco.add_argument("--dashboard-host", default="127.0.0.1")
    p_eco.add_argument("--keep-dashboard", action="store_true", help="Keep 3D Solar-System server alive after evolution finishes")
    p_eco.add_argument("--allow-migrate", action="store_true")
    p_eco.add_argument("--seed", type=int, default=42)
    p_eco.set_defaults(func=cmd_ecosystem)

    p_obs = sub.add_parser("observatory", help="Launch Real-Time 3D Solar-System Web Observatory (8 Planets x 10 Monster Slots)")
    p_obs.add_argument("--run-dir", default="runs/soma_v31_ecosystem", help="Ecosystem directory to watch live (auto-falls back to 3D simulator if empty)")
    p_obs.add_argument("--host", default="127.0.0.1")
    p_obs.add_argument("--port", type=int, default=8080)
    p_obs.add_argument("--demo", action="store_true", help="Run built-in interactive 3D Solar-System evolutionary simulator immediately")
    p_obs.set_defaults(func=cmd_observatory)

    p_reason = sub.add_parser("reason", help="Show step-by-step reasoning + Hippocampus <MEM> + English FSQ translation")
    p_reason.add_argument("--run-dir", required=True)
    p_reason.add_argument("--epoch", default="math", choices=["language", "voice", "math", "proof", "physics", "biology", "cs"])
    p_reason.add_argument("--data-mode", default="real", choices=["real", "hybrid", "synthetic"])
    p_reason.add_argument("--data-dir", default="data")
    p_reason.add_argument("--samples", type=int, default=3)
    p_reason.add_argument("--loops", type=int, default=6)
    p_reason.add_argument("--reflect", action="store_true", help="Enable 2-Pass Sandbox Self-Reflection")
    p_reason.add_argument("--device", default="auto", help="auto, cpu, mps, cuda, or cuda:<idx> (e.g. cuda:0, cuda:1)")
    p_reason.add_argument("--native-lean", action="store_true")
    p_reason.add_argument("--allow-migrate", action="store_true", help="Allow partial weight migration if checkpoint architecture differs")
    p_reason.add_argument("--seed", type=int, default=42)
    p_reason.set_defaults(func=cmd_reason)

    p_chat = sub.add_parser("chat", help="Interactive Terminal Mind (Language + Reasoning + Vision + Voice + /teach)")
    p_chat.add_argument("--run-dir", default="runs/live_demo", help="Checkpoint directory to load/save mind state")
    p_chat.add_argument("--device", default="auto", help="auto, cpu, mps, cuda, or cuda:<idx> (e.g. cuda:0, cuda:1)")
    p_chat.add_argument("--loops", type=int, default=None, help="Thinking loops per turn (defaults to checkpoint's trained loops)")
    p_chat.add_argument("--early-exit", type=float, default=0.0, help="Dynamic early-exit dH threshold (e.g. 2.0 for 3-5x faster chat!)")
    p_chat.add_argument("--eq-breadth", type=int, default=1, help="EqR Test-Time Breadth (1..8 parallel stochastic attractors + NCA diversity pruning)")
    p_chat.add_argument("--temp", default="auto", help="Sampling temperature: 'auto' (self-regulated Entropy+Min-P) or float e.g. 0.0")
    p_chat.add_argument("--max-cells", type=int, default=5)
    p_chat.add_argument("--voice", action="store_true", help="Enable self-evolved Neural Vocal Tract (.wav, 0 external TTS)")
    p_chat.add_argument("--deep", action="store_true", help="Start chat with 0-param Hippocampal Preplay + ACC Backtracking enabled")
    p_chat.add_argument("--allow-migrate", action="store_true", help="Allow partial weight migration if checkpoint architecture differs")
    p_chat.add_argument("--seed", type=int, default=42)
    p_chat.add_argument("--config", default="configs/default.yaml")
    p_chat.set_defaults(func=cmd_chat)

    p_analyze = sub.add_parser("analyze", help="Analyze cells, Hippocampus memories, dictionary & metrics")
    p_analyze.add_argument("--run-dir", required=True)
    p_analyze.set_defaults(func=cmd_analyze)

    p_bench = sub.add_parser("benchmark", help="Official Claude/Qwen/DeepSeek/Codex benchmarks (MMLU, ARC, SciQ, GSM8K, MATH-500, HumanEval, MBPP, MiniF2F)")
    p_bench.add_argument("--run-dir", required=True, help="Checkpoint directory to evaluate")
    p_bench.add_argument("--device", default="auto", help="auto, cpu, mps, cuda, or cuda:<idx>")
    p_bench.add_argument("--amp", action="store_true", help="Enable AMP mixed precision on CUDA")
    p_bench.add_argument(
        "--tasks",
        default="lang_math",
        help=f"Presets (`lang_math`, `all`) or comma-separated tasks. Valid: {','.join(ALL_BENCHMARK_TASKS)}",
    )
    p_bench.add_argument("--loops", type=int, default=24, help="Thinking loops for evaluation")
    p_bench.add_argument("--loop-sweep", default="", help="Optional comma-separated loop depths to compare (e.g. 6,12,24)")
    p_bench.add_argument("--best-of", type=int, default=1, help="Test-Time Compute Best-of-N (1=strict pass@1, 8=maj@8/pass@8 Sandbox voting)")
    p_bench.add_argument("--limit", type=int, default=200, help="Max examples per task (0 = FULL official split)")
    p_bench.add_argument("--data-dir", default="data")
    p_bench.add_argument("--allow-migrate", action="store_true", help="Allow partial weight migration if checkpoint architecture differs")
    p_bench.add_argument("--seed", type=int, default=42)
    p_bench.set_defaults(func=cmd_benchmark)

    p_stream = sub.add_parser("stream", help="Stream an arbitrarily long text file through SOMA v2.0 O(1) DeltaNet + Spores")
    p_stream.add_argument("--run-dir", required=True, help="Checkpoint directory to load")
    p_stream.add_argument("--file", required=True, help="Path to UTF-8 text file to stream")
    p_stream.add_argument("--window-bytes", type=int, default=512, help="Per-window byte chunk size (constant VRAM!)")
    p_stream.add_argument("--loops", type=int, default=None)
    p_stream.add_argument("--no-spores", action="store_true", help="Disable budding new Episodic Spores while streaming")
    p_stream.add_argument("--save-spores", action="store_true", help="Persist newly budded spores to episodic_spores.pt")
    p_stream.add_argument("--allow-migrate", action="store_true", help="Allow partial weight migration if checkpoint architecture differs")
    p_stream.add_argument("--device", default="auto")
    p_stream.add_argument("--amp", action="store_true")
    p_stream.add_argument("--seed", type=int, default=42)
    p_stream.set_defaults(func=cmd_stream)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
