"""Unified Safe Checkpoint Persistence for SOMA v2.0.

Guarantees:
  - Single canonical config schema shared across Pretrain, Evolution, Chat, and CLI (including
    `hnet_target_ratio`, `bus_max_radicals`, `deltanet_loop_mode`, `use_hnet`, `use_deltanet`).
  - Safe `weights_only=True` deserialization everywhere (zero arbitrary pickle code execution).
  - Atomic disk writes via temporary file + `os.replace`, with optional automatic backup (`organism.pt.bak`
    and one-time `organism.pt.orig.bak`) for interactive `/teach` and `/sleep` mutations.
  - Strict architecture verification on load: raises `RuntimeError` on mismatch unless `allow_migrate=True`.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from soma.core.bpe_tokenizer import load_any_tokenizer
from soma.core.byte_codec import BYTE_VOCAB_SIZE
from soma.core.genome import MitochondrialPlasmid
from soma.core.organism import EvoOrganism
from soma.memory.spores import EpisodicSporeBank


def build_organism_config(organism: EvoOrganism, tokenizer_file: Optional[str] = None) -> Dict[str, Any]:
    """Build the canonical checkpoint config dict from a live EvoOrganism."""
    bus_max_radicals = int(getattr(organism.fsq_bus, "max_vocab", getattr(organism, "bus_max_radicals", 8)))
    tissue = getattr(organism, "nca_tissue", None)
    return {
        "version": "3.3" if (tissue is not None or bool(getattr(organism, "equilibrium_mode", False))) else "3.0",
        "d_model": int(organism.d_model),
        "n_heads": int(organism.n_heads),
        "n_kv_heads": int(organism.n_kv_heads),
        "mlp_hidden": int(organism.mlp_hidden),
        "n_blocks_per_cell": int(organism.n_blocks_per_cell),
        "prelude_layers": int(organism.prelude_layers),
        "coda_layers": int(organism.coda_layers),
        "engram_buckets": int(organism.engram_buckets),
        "engram_dim": int(organism.engram_dim),
        "jepa_hidden": int(organism.jepa_hidden),
        "vocab_size": int(organism.vocab_size),
        "max_seq_len": int(organism.max_seq_len),
        "image_size": int(organism.image_size),
        "image_channels": int(organism.image_channels),
        "default_loops": int(organism.default_loops),
        "max_loops": int(organism.max_loops),
        "max_cells": int(organism.max_cells),
        "top_k_cells": int(organism.top_k_cells),
        "num_cells": int(organism.num_cells),
        "num_plasmids": len(getattr(organism, "plasmids", [])),
        "use_hnet": bool(organism.use_hnet),
        "use_deltanet": bool(organism.use_deltanet),
        "hnet_target_ratio": float(getattr(organism, "hnet_target_ratio", 4.0)),
        "bus_max_radicals": bus_max_radicals,
        "bus_max_msg_len": int(getattr(organism.fsq_bus, "max_msg_len", 8)),
        "deltanet_loop_mode": str(getattr(organism, "deltanet_loop_mode", "ends")),
        "train_latent_steps": int(getattr(organism, "train_latent_steps", 0)),
        "equilibrium_mode": bool(getattr(organism, "equilibrium_mode", False)),
        "step_emb_scale": float(getattr(organism, "step_emb_scale", 1.0)),
        "use_nca_tissue": tissue is not None,
        "nca_tissue_cells": int(tissue.num_tissue_cells) if tissue is not None else 0,
        "max_tissue_cells": int(tissue.max_tissue_cells) if tissue is not None else int(getattr(organism, "max_tissue_cells", 8)),
        "nca_niche_mlp": int(tissue.niche_mlp) if tissue is not None else int(getattr(organism, "nca_niche_mlp", organism.mlp_hidden)),
        "nca_specialties": list(tissue.cell_specialties) if tissue is not None else [],
        "tokenizer_file": tokenizer_file,
    }


def build_checkpoint_payload(
    organism: EvoOrganism,
    tokenizer_file: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a weights_only=True-safe checkpoint payload containing only Python primitives and tensors."""
    payload: Dict[str, Any] = {
        "config": build_organism_config(organism, tokenizer_file=tokenizer_file),
        "cell_metadata": [
            {
                "index": i,
                "specialty": str(c.specialty),
                "generation": int(c.generation),
                "default_loops": int(c.default_loops),
                "decay_gene": [round(float(v), 3) for v in c.decay_gene.detach().cpu().tolist()],
                "temperament_dna": [round(float(v), 3) for v in c.temperament_dna.detach().cpu().tolist()] if hasattr(c, "temperament_dna") else [0.55, 0.55, 0.55, 0.45],
                "atp_energy": round(float(c.atp_energy.item()), 4) if hasattr(c, "atp_energy") else 1.0,
                "active_neuron_frac": round(float(c.swiglu_plasticity_mask.mean().item()), 4) if hasattr(c, "swiglu_plasticity_mask") else 1.0,
                "fitness_ema": round(float(c.fitness_ema.item()), 4),
                "usage_ema": round(float(c.usage_ema.item()), 4),
            }
            for i, c in enumerate(organism.cells)
        ],
        "plasmid_metadata": organism.plasmids.metadata() if hasattr(organism, "plasmids") else [],
        "parameter_breakdown": {str(k): int(v) for k, v in organism.parameter_breakdown().items()},
        "state_dict": {
            k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): v.detach().cpu()
            for k, v in organism.state_dict().items()
        },
    }
    if extra:
        payload.update(extra)
    return payload


def save_organism_checkpoint(
    organism: EvoOrganism,
    run_dir: Path,
    tokenizer: Any = None,
    tokenizer_file: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
    backup: bool = False,
) -> Path:
    """
    Atomically save `organism.pt` (and codec file if byte-level) into `run_dir`.
    When `backup=True` (used by `/teach` and `/sleep`), preserves `organism.pt.orig.bak` (first backup)
    and rolling `organism.pt.bak` before replacing `organism.pt` atomically.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    tok_fname = tokenizer_file
    if tok_fname is None:
        if organism.vocab_size == BYTE_VOCAB_SIZE:
            tok_fname = "byte_codec.json"
            if tokenizer is not None and not (run_dir / tok_fname).exists() and hasattr(tokenizer, "save"):
                tokenizer.save(run_dir / tok_fname)
        elif (run_dir / "bpe_tokenizer.json").exists():
            tok_fname = "bpe_tokenizer.json"

    ckpt_path = run_dir / "organism.pt"
    if backup and ckpt_path.exists():
        orig_bak = run_dir / "organism.pt.orig.bak"
        if not orig_bak.exists():
            shutil.copy2(ckpt_path, orig_bak)
        shutil.copy2(ckpt_path, run_dir / "organism.pt.bak")

    payload = build_checkpoint_payload(organism, tokenizer_file=tok_fname, extra=extra)
    tmp_path = run_dir / "organism.pt.tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, ckpt_path)
    return ckpt_path


def load_checkpoint_dict(ckpt_path: Path, map_location: Any = "cpu") -> Dict[str, Any]:
    """Load a checkpoint safely using `weights_only=True` (prevents arbitrary pickle execution)."""
    return torch.load(ckpt_path, map_location=map_location, weights_only=True)


def load_organism_checkpoint(
    run_dir: Path,
    device: torch.device,
    override_max_cells: Optional[int] = None,
    allow_migrate: bool = False,
) -> tuple[EvoOrganism, Dict[int, str], Any]:
    """
    Load a saved SOMA organism strictly and safely (`weights_only=True`).
    Raises RuntimeError if checkpoint tensors do not match the current architecture unless `allow_migrate=True`.
    """
    ckpt_path = run_dir / "organism.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"No checkpoint found at {ckpt_path}. Run 'python main.py evolve' or 'pretrain-lang' first."
        )
    ckpt = load_checkpoint_dict(ckpt_path, map_location=device)
    c = ckpt["config"]
    saved_max_cells = int(c["max_cells"])
    if override_max_cells is not None and override_max_cells != saved_max_cells:
        print(f"  [Resume] Preserving router max_cells={saved_max_cells} from checkpoint.")

    clean_sd = {
        k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): v
        for k, v in ckpt["state_dict"].items()
    }

    # Auto-infer bus_max_radicals & bus_max_msg_len from saved tensors if checkpoint predates config keys
    inferred_bus_radicals = int(c.get("bus_max_radicals", 8))
    if "bus_max_radicals" not in c and "fsq_bus.radicals" in clean_sd:
        inferred_bus_radicals = int(clean_sd["fsq_bus.radicals"].shape[1])
    inferred_msg_len = int(c.get("bus_max_msg_len", 8))
    if "bus_max_msg_len" not in c and "fsq_bus.slot_roles" in clean_sd:
        inferred_msg_len = int(clean_sd["fsq_bus.slot_roles"].shape[0])

    organism = EvoOrganism(
        d_model=int(c["d_model"]),
        n_heads=int(c["n_heads"]),
        n_kv_heads=int(c.get("n_kv_heads", c["n_heads"])),
        mlp_hidden=int(c["mlp_hidden"]),
        n_blocks_per_cell=int(c["n_blocks_per_cell"]),
        prelude_layers=int(c.get("prelude_layers", 0)),
        coda_layers=int(c.get("coda_layers", 0)),
        engram_buckets=int(c.get("engram_buckets", 2048)),
        engram_dim=int(c.get("engram_dim", 32)),
        jepa_hidden=int(c["jepa_hidden"]),
        vocab_size=int(c["vocab_size"]),
        max_seq_len=int(c["max_seq_len"]),
        image_size=int(c["image_size"]),
        image_channels=int(c["image_channels"]),
        default_loops=int(c["default_loops"]),
        max_loops=int(c["max_loops"]),
        max_cells=saved_max_cells,
        top_k_cells=int(c["top_k_cells"]),
        msg_len=inferred_msg_len,
        use_hnet=bool(c.get("use_hnet", int(c["vocab_size"]) == BYTE_VOCAB_SIZE)),
        use_deltanet=bool(c.get("use_deltanet", True)),
        hnet_target_ratio=float(c.get("hnet_target_ratio", 4.0)),
        bus_max_radicals=inferred_bus_radicals,
        deltanet_loop_mode=str(c.get("deltanet_loop_mode", "ends")),
        train_latent_steps=int(c.get("train_latent_steps", 0)),
        equilibrium_mode=bool(c.get("equilibrium_mode", False)),
        step_emb_scale=float(c["step_emb_scale"]) if "step_emb_scale" in c else None,
        use_nca_tissue=bool(c.get("use_nca_tissue", False)),
        nca_tissue_cells=max(1, int(c.get("nca_tissue_cells", 1))),
        max_tissue_cells=max(1, int(c.get("max_tissue_cells", 8))),
        nca_niche_mlp=int(c["nca_niche_mlp"]) if "nca_niche_mlp" in c else None,
    )
    if organism.nca_tissue is not None and c.get("nca_specialties"):
        for s_i, sp_n in enumerate(c["nca_specialties"][: organism.nca_tissue.num_tissue_cells]):
            organism.nca_tissue.cell_specialties[s_i] = str(sp_n)
    meta = ckpt.get("cell_metadata", [])
    for i in range(1, int(c["num_cells"])):
        spec = meta[i]["specialty"] if i < len(meta) else f"cell_{i}"
        gen = meta[i]["generation"] if i < len(meta) else i
        dloops = meta[i]["default_loops"] if i < len(meta) else int(c["default_loops"])
        organism.cells.append(organism._make_cell(specialty=spec, generation=gen, default_loops=dloops))
    if meta:
        organism.cells[0].specialty = meta[0]["specialty"]
        organism.cells[0].default_loops = int(meta[0]["default_loops"])

    # Recreate absorbed Epigenetic Mitochondrial Plasmids before strict state_dict loading!
    for pm in ckpt.get("plasmid_metadata", []):
        organism.plasmids.add_plasmid(
            MitochondrialPlasmid(
                d_model=int(c["d_model"]),
                rank=int(pm.get("rank", 12)),
                specialty=str(pm.get("specialty", "organelle")),
                origin_temperament=pm.get("origin_temperament"),
            )
        )

    # Graceful backward compatibility for non-trainable v3.3.1 evolutionary buffer `cell_temperament_dna`
    # when loading an earlier v3.3 NCA checkpoint strictly (still enforces strict=True on ALL trainable params!).
    if (
        organism.nca_tissue is not None
        and "nca_tissue.cell_temperament_dna" not in clean_sd
        and any(k.startswith("nca_tissue.") for k in clean_sd)
    ):
        clean_sd["nca_tissue.cell_temperament_dna"] = organism.nca_tissue.cell_temperament_dna.detach().clone()

    try:
        organism.load_state_dict(clean_sd, strict=True)
    except RuntimeError as exc:
        model_sd = organism.state_dict()
        shape_mismatches = [
            f"{k}: ckpt={tuple(v.shape)} vs model={tuple(model_sd[k].shape)}"
            for k, v in clean_sd.items()
            if k in model_sd and model_sd[k].shape != v.shape
        ]
        missing_keys = [k for k in model_sd.keys() if k not in clean_sd]
        unexpected_keys = [k for k in clean_sd.keys() if k not in model_sd]
        if not allow_migrate:
            raise RuntimeError(
                f"Checkpoint architecture mismatch for '{ckpt_path}': "
                f"{len(missing_keys)} missing, {len(unexpected_keys)} unexpected, "
                f"{len(shape_mismatches)} shape-mismatched tensor(s). "
                f"Pass `--allow-migrate` explicitly if you want partial weight migration into SOMA v2.0.\n"
                f"Details: {exc}"
            ) from exc
        compat_sd = {k: v for k, v in clean_sd.items() if k in model_sd and model_sd[k].shape == v.shape}
        missing = organism.load_state_dict(compat_sd, strict=False)
        print(
            f"  [Migrate (--allow-migrate)] Loaded {len(compat_sd)}/{len(model_sd)} compatible tensors into SOMA v2.0 "
            f"(freshly initialized: {len(missing.missing_keys)} tensor(s), skipped shape mismatches: {len(shape_mismatches)})."
        )

    if (run_dir / "episodic_spores.pt").exists():
        organism.spore_bank = EpisodicSporeBank.load(run_dir / "episodic_spores.pt", d_model=organism.d_model)
    organism.to(device)
    if organism.nca_tissue is not None:
        specs = {i: sp for i, sp in enumerate(organism.nca_tissue.cell_specialties)}
    else:
        specs = {i: cell.specialty for i, cell in enumerate(organism.cells)}

    tok_file = c.get("tokenizer_file")
    if tok_file and (run_dir / tok_file).exists():
        tok_path = run_dir / tok_file
    elif (run_dir / "byte_codec.json").exists():
        tok_path = run_dir / "byte_codec.json"
    elif (run_dir / "bpe_tokenizer.json").exists():
        tok_path = run_dir / "bpe_tokenizer.json"
    else:
        tok_path = None
    tokenizer = load_any_tokenizer(tok_path, vocab_size=int(c["vocab_size"]))
    return organism, specs, tokenizer
