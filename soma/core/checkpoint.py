"""Checkpoints: plain tensors plus config, loadable with `weights_only=True` (with safe v8.1 -> v8.2 head upgrade)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch

from .config import SOMAConfig
from .organism import SOMAOrganism

FORMAT = "soma_v8"
CHECKPOINT_NAME = "organism.pt"

_SAFE_UPGRADE_KEYS = (
    "use_self_calibration",
    "meta_loss_weight",
    "value_loss_weight",
    "stochastic_kl_weight",
)
_ALLOWED_NEW_CALIBRATION_KEYS = frozenset({
    "adapter.temp_head.weight",
    "adapter.temp_head.bias",
    "meta_head.weight",
    "meta_head.bias",
    "value_head.weight",
    "value_head.bias",
    "turn_ce_ema",
})


def save_checkpoint(
    model: SOMAOrganism, run_dir: Path, tokenizer=None, meta: Optional[Dict[str, Any]] = None
) -> Path:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": FORMAT,
        "config": model.cfg.to_dict(),
        "num_cells": model.num_cells,
        "cell_labels": list(model.cell_labels),
        # torch.compile wraps submodules, which inserts "_orig_mod." into parameter names
        "state_dict": {k.replace("_orig_mod.", ""): v.detach().cpu() for k, v in model.state_dict().items()},
        "meta": dict(meta or {}),
    }
    path = run_dir / CHECKPOINT_NAME
    partial = path.with_suffix(".tmp")
    torch.save(payload, partial)
    partial.replace(path)  # an interrupted save never destroys the previous checkpoint
    if tokenizer is not None:
        tokenizer.save(run_dir / "tokenizer.json")
    return path


def load_checkpoint(
    run_dir: Path,
    device: torch.device = torch.device("cpu"),
    upgrade_config: Optional[Dict[str, Any]] = None,
) -> Tuple[SOMAOrganism, Dict[str, Any]]:
    path = Path(run_dir)
    if path.is_dir():
        path = path / CHECKPOINT_NAME
    if not path.exists():
        raise FileNotFoundError(f"No checkpoint at {path}.")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") != FORMAT:
        raise ValueError(
            f"{path} is a '{payload.get('format')}' checkpoint. SOMA v8 introduces Engram, H-LPT Shared KV, "
            "InfiLoop, Distributed DAM, and RIM/Global Workspace, so earlier checkpoints cannot be converted: "
            "train Stage 1 again."
        )
    cfg = replace(SOMAConfig.from_dict(payload["config"]), init_cells=payload["num_cells"])

    upgraded_calibration = False
    if upgrade_config:
        updates = {k: upgrade_config[k] for k in _SAFE_UPGRADE_KEYS if k in upgrade_config}
        if updates.get("use_self_calibration") and not cfg.use_self_calibration:
            upgraded_calibration = True
        if updates:
            cfg = replace(cfg, **updates)

    model = SOMAOrganism(cfg)
    model.cell_labels = list(payload["cell_labels"])

    if upgraded_calibration:
        incompat = model.load_state_dict(payload["state_dict"], strict=False)
        bad_missing = set(incompat.missing_keys) - _ALLOWED_NEW_CALIBRATION_KEYS
        if bad_missing or incompat.unexpected_keys:
            raise RuntimeError(
                f"Checkpoint upgrade mismatch at {path}: missing={sorted(bad_missing)}, "
                f"unexpected={sorted(incompat.unexpected_keys)}"
            )
        if incompat.missing_keys:
            print(
                f"  [SOMA v8.2] Upgraded v8.1 checkpoint with zero-jump self-calibration heads "
                f"({len(incompat.missing_keys)} tensors, total K={model.num_cells}: {model.count_parameters():,} params)",
                flush=True,
            )
            # Wake up Langevin diffusion bias if Stage 1 variance-KL collapsed it deeply negative
            if model.sigma_up is not None and float(model.sigma_up.bias.detach().mean().item()) < -3.0:
                with torch.no_grad():
                    model.sigma_up.bias.fill_(-1.1)
                print("  [SOMA v8.2] Re-initialized collapsed Langevin sigma_up.bias -> -1.1 for heteroscedastic calibration", flush=True)
    else:
        model.load_state_dict(payload["state_dict"], strict=True)

    return model.to(device), dict(payload["meta"])