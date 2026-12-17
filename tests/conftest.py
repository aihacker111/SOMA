from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import Callable, List, Sequence

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from soma.core import SOMAConfig, SOMAOrganism  # noqa: E402
from soma.corpus.prepare import load_tokenizer, prepare_smoke_dataset  # noqa: E402
from soma.utils import resolve_device, set_seed  # noqa: E402


@pytest.fixture(autouse=True)
def _seeded() -> None:
    set_seed(7)


@pytest.fixture
def rng() -> random.Random:
    return random.Random(7)


@pytest.fixture(scope="session")
def cpu():
    return resolve_device("cpu")


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("corpus")
    prepare_smoke_dataset(path, vocab_size=600, max_seq_len=160)
    return path


@pytest.fixture(scope="session")
def tokenizer(data_dir):
    return load_tokenizer(data_dir)


def tiny_config(**overrides) -> SOMAConfig:
    values = dict(
        vocab_size=256, d_model=64, thalamus_dim=32, n_columns=4, tract_rank=8, ffn_tract_rank=8,
        n_heads=4, n_kv_heads=2, motor_mlp=128,
        mem_heads=4, mem_slots=4, mem_slot_dim=32, mem_chunk_size=8,
        ep_capacity=16, ep_chunk_size=8,
        core_layers=3, core_arch="all_fox", core_mlp=128, core_memories=192,
        ffn_type="parallel_mh", dam_mode="hybrid",
        niche_memories=64, lens_rank=8, morph_dim=16,
        max_cells=4, branch_loops=2, max_seq_len=160,
        default_loops=4, min_train_loops=2, max_train_loops=4, bptt_loops=4, param_cap=0,
    )
    return SOMAConfig(**{**values, **overrides})


def awake_organism(**overrides) -> SOMAOrganism:
    """An organism whose zero-initialized paths are switched on, so tests exercise every connection."""
    model = SOMAOrganism(tiny_config(**overrides)).eval()
    with torch.no_grad():
        for name in ("d_q_up", "d_v_up", "d_niche_gate", "d_persona"):
            getattr(model, name).normal_(0.0, 0.05)
        model.epigenetic_genes.normal_(0.0, 0.15)
        model.engine.perc_up.weight.normal_(0.0, 0.05)
        if model.engine.energy_vote_scale is not None:
            model.engine.energy_vote_scale.fill_(0.2)
        if model.exit_head is not None:
            model.exit_head.weight.normal_(0.0, 0.05)
        for layer in model.core_layers:
            if layer.delta is not None:
                layer.delta.alpha_proj.weight.normal_(0.0, 0.3)
                layer.delta.beta_proj.weight.normal_(0.0, 0.3)
            if layer.f_proj is not None:
                layer.f_proj.weight.normal_(0.0, 0.3)
        if model.memory.fast is not None:
            model.memory.fast.alpha_proj.weight.normal_(0.0, 0.3)
            model.memory.fast.beta_proj.weight.normal_(0.0, 0.3)
    return model


def random_ids(batch: int, length: int, vocab: int = 256) -> torch.Tensor:
    return torch.randint(12, vocab, (batch, length))


def script_model(model: SOMAOrganism, prompt_len: int, scripts: Sequence[List[int]], filler: int) -> None:
    """Make `model` predict `scripts[row]` token by token; the runner-up is always `filler`."""
    real: Callable = model.forward

    def forward(input_ids, **kwargs):
        out = real(input_ids, **kwargs)
        out.logits = torch.full_like(out.logits, -20.0)
        out.logits[..., filler] = 0.0
        for row in range(input_ids.shape[0]):
            for pos, token in enumerate(scripts[min(row, len(scripts) - 1)]):
                if prompt_len - 1 + pos < input_ids.shape[1]:
                    out.logits[row, prompt_len - 1 + pos, token] = 20.0
        return out

    model.forward = forward
