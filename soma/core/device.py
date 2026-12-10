"""Device management for CUDA, CPU, and Apple Silicon MPS."""

from __future__ import annotations

import contextlib
import random
from dataclasses import dataclass
from typing import Iterator

import numpy as np
import torch


@dataclass(frozen=True)
class RuntimeDevice:
    device: torch.device
    mode: str
    use_amp: bool
    amp_dtype: torch.dtype
    description: str


def set_seed(seed: int) -> None:
    """Set random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str = "auto", use_amp: bool = False) -> RuntimeDevice:
    """Resolve runtime device with explicit support for 'cuda', 'cpu', 'mps', and 'auto'."""
    req = requested.strip().lower()
    if req not in {"auto", "cuda", "cpu", "mps"}:
        raise ValueError(f"Unsupported device '{requested}'. Choose from: auto, cuda, cpu, mps.")

    if req == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "Requested '--device cuda', but CUDA is not available on this machine. "
                "Install a CUDA-enabled PyTorch build or run with '--device cpu'."
            )
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        desc = f"CUDA ({gpu_name}, AMP={'ON' if use_amp else 'OFF'})"
        return RuntimeDevice(device=device, mode="cuda", use_amp=use_amp, amp_dtype=amp_dtype, description=desc)

    if req == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError(
                "Requested '--device mps', but Apple Silicon MPS is not available. "
                "Run with '--device cpu' or '--device auto'."
            )
        device = torch.device("mps")
        desc = "Apple Silicon MPS (float32)"
        return RuntimeDevice(device=device, mode="mps", use_amp=False, amp_dtype=torch.float32, description=desc)

    if req == "cpu":
        device = torch.device("cpu")
        desc = f"CPU ({torch.get_num_threads()} threads, float32)"
        return RuntimeDevice(device=device, mode="cpu", use_amp=False, amp_dtype=torch.float32, description=desc)

    # auto mode: cuda -> mps -> cpu
    if torch.cuda.is_available():
        return resolve_device("cuda", use_amp=use_amp)
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return resolve_device("mps", use_amp=False)
    return resolve_device("cpu", use_amp=False)


@contextlib.contextmanager
def autocast_context(runtime: RuntimeDevice) -> Iterator[None]:
    """Automatic Mixed Precision context manager (active on CUDA when --amp is enabled)."""
    if runtime.use_amp and runtime.mode == "cuda":
        with torch.amp.autocast(device_type="cuda", dtype=runtime.amp_dtype):
            yield
    else:
        yield
