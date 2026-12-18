"""Checkpoints: plain tensors plus config, loadable with `weights_only=True`."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch

from .config import SOMAConfig
from .organism import SOMAOrganism

FORMAT = "soma_v8"
CHECKPOINT_NAME = "organism.pt"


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


def load_checkpoint(run_dir: Path, device: torch.device = torch.device("cpu")) -> Tuple[SOMAOrganism, Dict[str, Any]]:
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
    model = SOMAOrganism(cfg)
    model.cell_labels = list(payload["cell_labels"])
    model.load_state_dict(payload["state_dict"], strict=True)
    return model.to(device), dict(payload["meta"])
