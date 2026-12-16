"""The recurrent cortex: parameter budget, causality, document isolation, losses and gradient checkpointing."""

import copy
from collections import deque
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
import yaml
from conftest import ROOT, awake_organism, random_ids, tiny_config

from soma.core import SOMAConfig, SOMAOrganism, load_checkpoint, save_checkpoint
from soma.core.cortex import RelationalAttention
from soma.core.graph import build_cortical_graph
from soma.core.losses import differentiation_loss
from soma.core.morphogenesis import bud_cell
from soma.core.primitives import build_rope_cache
from soma.evaluation import TransformerBaseline


def shipped_config() -> dict:
    return yaml.safe_load((ROOT / "configs/soma_v5_5m.yaml").read_text())["model"]


def test_shipped_config_has_the_documented_size():
    model = SOMAOrganism(SOMAConfig.from_dict(shipped_config()))
    assert model.count_parameters() == 4_457_559
    assert model.projected_parameters_at(4) == 4_853_190
    while model.num_cells < 4:
        bud_cell(model)
    parts = model.parameter_breakdown()
    assert model.count_parameters() == 4_853_190 == sum(list(parts.values())[:6])
    reference = TransformerBaseline.matching(model.cfg, model.count_parameters())
    assert abs(reference.count_parameters() / model.count_parameters() - 1) < 0.01


def test_config_mistakes_are_errors():
    with pytest.raises(ValueError, match="v4.5"):
        SOMAConfig.from_dict({"emb_dim": 128})
    with pytest.raises(ValueError, match="param_cap"):
        SOMAOrganism(SOMAConfig.from_dict({**shipped_config(), "vocab_size": 8192}))


def test_cortical_graph_is_symmetric_and_compact():
    for k in range(2, 9):
        for degree in (3, 4):
            idx, mask = build_cortical_graph(k, degree)
            edges = {i: {int(j) for j, real in zip(idx[i], mask[i]) if real} for i in range(k)}
            assert all(i not in nbs for i, nbs in edges.items())
            if k <= degree + 1 or degree == 4:
                assert all(i in edges[j] for i in edges for j in edges[i]), f"K={k} degree={degree}"
            dist, queue = {0: 0}, deque([0])
            while queue:
                u = queue.popleft()
                for v in edges[u] - dist.keys():
                    dist[v] = dist[u] + 1
                    queue.append(v)
            assert len(dist) == k
            if k <= degree + 1:
                assert max(dist.values()) == 1


@torch.no_grad()
@pytest.mark.parametrize("cells", [1, 4])
@pytest.mark.parametrize("tol", [0.0, 0.05])
def test_no_token_sees_the_future(cells, tol):
    model = awake_organism(init_cells=cells, early_exit_tol=tol)
    x = random_ids(2, 40)
    changed = x.clone()
    changed[:, 23:] = random_ids(2, 17)
    state = model.encode_memory(random_ids(2, 15))
    a, b = (model(ids, mem_state=state).logits[:, :23] for ids in (x, changed))
    assert torch.allclose(a, b, atol=1e-4)


@torch.no_grad()
def test_packed_documents_do_not_influence_each_other():
    model = awake_organism(init_cells=3)
    second = torch.cat([torch.ones(1, 1, dtype=torch.long), random_ids(1, 20)], dim=1)
    logits = []
    for _ in range(2):
        first = torch.cat([torch.ones(1, 1, dtype=torch.long), random_ids(1, 12)], dim=1)
        logits.append(model(torch.cat([first, second], dim=1), use_doc_mask=True).logits[:, 13:])
    assert torch.allclose(*logits, atol=1e-4)


@torch.no_grad()
def test_padding_changes_nothing():
    model = awake_organism(init_cells=3)
    x = random_ids(2, 20)
    a, b = model(x, target_ids=x), model(F.pad(x, (0, 11)), target_ids=F.pad(x, (0, 11)))
    assert torch.allclose(a.logits, b.logits[:, :20], atol=1e-4)
    for name in ("lm_loss", "final_lm_loss", "eq_loss", "diff_loss", "exit_ent_loss"):
        assert torch.allclose(getattr(a, name), getattr(b, name), atol=1e-4), name
    assert a.fp_residual == pytest.approx(b.fp_residual, abs=1e-4)


def test_relational_branch_can_focus_on_one_match():
    """Regression: unit-length queries and keys kept this attention within 1.4x of uniform."""
    branch = RelationalAttention(d_model=32, rel_heads=1, head_dim=32)
    with torch.no_grad():
        branch.q_proj.weight.copy_(torch.eye(32))
        branch.k_proj.weight.copy_(torch.eye(32))
        branch.o_proj.weight.copy_(torch.eye(32))
        branch.role_proj.weight.copy_(torch.eye(32))
        branch.gate.fill_(100.0)
        h = F.one_hot(torch.arange(24) % 24, 32).float()[None] * 5.0
        h[:, -1] = h[:, 6]  # the last token repeats token 6
        cos, sin = build_rope_cache(24, 32, h.device, h.dtype, base=1e9)
        cos, sin = torch.ones_like(cos), torch.zeros_like(sin)  # no rotation: isolate content matching
        position = torch.eye(24, 32)
        roles = (cos, sin)
        branch.role_proj.forward = lambda _: position[None]
        out = branch(h, *roles, None)[0, -1]
    assert out[6] + out[23] > 0.9, out


@torch.no_grad()
def test_all_components_can_be_switched_off():
    x = random_ids(2, 20)
    full = SOMAOrganism(tiny_config()).count_parameters()
    for switch in ("use_fast_weights", "use_slots", "use_relational", "use_ctm"):
        model = awake_organism(init_cells=2, **{switch: False})
        assert model.count_parameters() < full + 2 * full
        assert torch.isfinite(model(x, target_ids=x).lm_loss), switch


def test_gradient_checkpointing_is_exact():
    plain = awake_organism(
        init_cells=3, grad_checkpoint=False, eq_noise_std=0.0, async_fire_prob=1.0, knockout_prob=0.0
    ).train()
    ckpt = copy.deepcopy(plain)
    ckpt.cfg.grad_checkpoint = True
    x = random_ids(2, 20)
    for model in (plain, ckpt):
        out = model(x, target_ids=x)
        (out.lm_loss + out.eq_loss + out.diff_loss + out.exit_ent_loss).backward()
    for (name, a), b in zip(plain.named_parameters(), ckpt.parameters()):
        assert (a.grad is None) == (b.grad is None), name
        if a.grad is not None:
            assert torch.allclose(a.grad, b.grad, atol=1e-5), name


@pytest.mark.parametrize("cache", [True, False])
def test_checkpointing_works_under_autocast(cache):
    model = awake_organism(init_cells=3).train()
    x = random_ids(2, 20)
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=cache):
        out = model(x, target_ids=x)
    out.lm_loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_every_parameter_is_trained():
    model = awake_organism(init_cells=3).train()
    x = random_ids(4, 40)
    out = model(x, target_ids=x, mem_state=model.encode_memory(random_ids(4, 20)))
    (out.lm_loss + out.eq_loss + out.diff_loss + out.exit_ent_loss).backward()
    silent = [n for n, p in model.named_parameters() if p.grad is None or not p.grad.abs().sum() > 0]
    assert silent == []


def test_differentiation_loss_punishes_collapse():
    y, valid = torch.randn(2, 4, 10, 8), torch.ones(2, 10)
    dead = torch.tensor([0.5, 1e-5, 0.5, 1e-5]).view(1, 4, 1).expand(2, 4, 10)
    specialized = F.one_hot(torch.arange(20).view(2, 10) % 4, 4).float().transpose(1, 2) * 0.96 + 0.01
    bad, _ = differentiation_loss(dead, y, valid)
    good, information = differentiation_loss(specialized, y, valid)
    assert bad > good + 1.0 and information > 1.0


@torch.no_grad()
def test_lesioned_cell_gets_no_vote():
    model = awake_organism(init_cells=4)
    out = model(random_ids(2, 15), ablate_cells=[2], ablate_at_step=1)
    assert out.alive_weights[:, 2].max() < 1e-6
    assert model(random_ids(2, 15), forced_cell=1).alive_weights[:, 1].min() == 1.0


@torch.no_grad()
def test_checkpoint_round_trip(tmp_path: Path):
    model = awake_organism(init_cells=3)
    model.cell_labels[2] = "renamed"
    save_checkpoint(model, tmp_path, meta={"step": 3})
    loaded, meta = load_checkpoint(tmp_path)
    x = random_ids(1, 12)
    assert meta == {"step": 3} and loaded.cell_labels == model.cell_labels
    assert torch.equal(model(x).logits, loaded.eval()(x).logits)
    torch.save({"format": "soma_v4.5"}, tmp_path / "organism.pt")
    with pytest.raises(ValueError, match="train Stage 1 again"):
        load_checkpoint(tmp_path)
