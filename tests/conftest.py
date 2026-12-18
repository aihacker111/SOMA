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
from soma.core.workspace import make_orthogonal_keys  # noqa: E402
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
        use_engram=True, engram_table_size=127, engram_heads=2, engram_dim_per_head=16, engram_dropout=0.0,
        mem_heads=4, mem_slots=4, mem_slot_dim=32, mem_chunk_size=8,
        ep_capacity=16, ep_chunk_size=8, ep_mode="sparsemax",
        ep_temporal=True, ep_heads=4, ep_write_source="post_cortex", ep_encode_loops=0,
        core_layers=3, core_arch="all_fox", core_mlp=128, core_memories=32,
        ffn_type="parallel_dist_dam", dam_target_sparsity=0.20, dam_sparsity_weight=0.01,
        use_shared_kv=True, use_infiloop=True, fprm_res_scale=0.70,
        use_stochastic_loops=True, langevin_rank=4, langevin_max_sigma=0.08,
        stochastic_kl_weight=0.01, dsm_weight=0.05, dsm_noise_std=0.15,
        eqprop_weight=0.05, eqprop_beta=0.15, eqprop_steps=2, eq_bptt_mode="full",
        use_workspace=True, ws_slots=4, ws_dim=16, rim_top_k=2, cell_rank=4,
        max_cells=6, init_cells=1, gng_max_age=10, max_seq_len=160,
        default_loops=4, min_train_loops=2, max_train_loops=4, bptt_loops=4, param_cap=0,
    )
    return SOMAConfig(**{**values, **overrides})


def awake_organism(**overrides) -> SOMAOrganism:
    """An organism whose zero-initialized paths are switched on, so tests exercise every connection."""
    model = SOMAOrganism(tiny_config(**overrides)).eval()
    with torch.no_grad():
        model.cell_key.copy_(make_orthogonal_keys(model.num_cells, model.cfg.ws_dim, seed=41))
        model.cell_bias.normal_(0.0, 0.05)
        model.cell_down.normal_(0.0, 0.08)
        model.cell_up.normal_(0.0, 0.05)
        model.cell_ws_proj.normal_(0.0, 0.05)
        model.epigenetic_genes.normal_(0.0, 0.15)
        if model.workspace is not None:
            model.workspace.ws_to_tok.weight.normal_(0.0, 0.05)
            model.workspace.input_gate.weight.normal_(0.0, 0.05)
            model.workspace.forget_gate.weight.normal_(0.0, 0.05)
        if model.infiloop_q is not None:
            model.infiloop_q.normal_(0.0, 0.15)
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
