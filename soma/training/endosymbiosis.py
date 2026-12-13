"""Endosymbiotic Assimilation Engine ("Thôn phệ Nội cộng sinh" — SOMA v3.0).

Biologically inspired by eukaryotic endosymbiosis (where an ancient host cell absorbed specialist
symbionts into compact mitochondrial organelles while transferring ~99% of their genes to the nucleus):
  1. Computes diagonal Fisher Information on Mother Cell 0's native `language` distribution (EWC Guard)
     so absorbing Math/Code/Science daughters NEVER erases English fluency.
  2. Extracts a ~5.2K-param `MitochondrialPlasmid` (domain sensing key + epigenetic FiLM chromatin gate
     + exact SVD rank-r weight delta) from each specialist daughter cell (`744K -> 5.2K` = ~140x smaller!).
  3. Freezes the mature multi-cell Colony as an internal zero-external-teacher guide and distills its
     multi-domain output distribution (`T^2 * KL` strictly masked on non-PAD response tokens) into the
     single Mother cell + its newly embedded Epigenetic Plasmids.
  4. Preserves all Tier-3 Episodic Spores (`0` params) & Hippocampus memories (Stigmergy) and commits
     ONLY if an atomic held-out validation gate confirms language preservation!
"""

from __future__ import annotations

import copy
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from soma.core.checkpoint import save_organism_checkpoint
from soma.core.device import RuntimeDevice, autocast_context
from soma.core.genome import extract_mitochondrial_plasmid
from soma.core.organism import EvoOrganism
from soma.env.universe import ScientificUniverse
from soma.interface.live_telemetry import SolarStageTelemetry
from .evolution import _LiveProgressBar
from .muon import build_hybrid_muon_optimizer, set_hybrid_muon_lr


@dataclass
class AssimilationReport:
    committed: bool
    cells_before: int
    cells_after: int
    plasmids_absorbed: int
    params_before: int
    params_after: int
    param_reduction_pct: float
    colony_val_by_epoch: Dict[str, float]
    mother_before_by_epoch: Dict[str, float]
    mother_after_by_epoch: Dict[str, float]
    steps_trained: int
    note: str = ""


def _infer_epoch_from_specialty(specialty: str, available_epochs: Sequence[str]) -> str:
    low = (specialty or "").lower()
    for ep in ("math", "cs", "code", "physics", "biology", "proof", "language"):
        if ep in low:
            mapped = "cs" if ep == "code" else ep
            if mapped in available_epochs:
                return mapped
    return available_epochs[0] if available_epochs else "language"


def compute_mother_fisher(
    organism: EvoOrganism,
    universe: ScientificUniverse,
    tokenizer: Any,
    runtime: RuntimeDevice,
    rng: random.Random,
    num_batches: int = 6,
    batch_size: int = 8,
    loops: Optional[int] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """
    Estimate diagonal Fisher Information Matrix on Mother Cell 0 + shared language backbone
    over `language` batches so Endosymbiotic Assimilation preserves English fluency (EWC Guard).
    """
    was_train = organism.training
    organism.eval()
    tracked_names: List[Tuple[str, nn.Parameter]] = [
        (n, p)
        for n, p in organism.named_parameters()
        if p.requires_grad and (n.startswith(("cells.0.", "token_emb.", "prelude.", "coda.", "hnet_router.")))
    ]
    fisher: Dict[str, torch.Tensor] = {n: torch.zeros_like(p, dtype=torch.float32) for n, p in tracked_names}
    anchor: Dict[str, torch.Tensor] = {n: p.detach().clone() for n, p in tracked_names}

    n_done = 0
    for _ in range(max(1, num_batches)):
        batch = universe.sample_batch(
            epoch="language",
            batch_size=batch_size,
            tokenizer=tokenizer,
            max_seq_len=organism.max_seq_len,
            rng=rng,
            latent_steps=int(getattr(organism, "train_latent_steps", 0)),
        )
        organism.zero_grad(set_to_none=True)
        out = organism(
            batch["images"].to(runtime.device),
            batch["input_ids"].to(runtime.device),
            loops=loops,
            forced_cell_idx=0,
            prompt_lens=batch["prompt_lens"].to(runtime.device),
        )
        tgt = batch["target_ids"].to(runtime.device)
        nll = F.cross_entropy(out.logits.reshape(-1, out.logits.size(-1)), tgt.reshape(-1), ignore_index=-100)
        nll.backward()
        for n, p in tracked_names:
            if p.grad is not None:
                fisher[n].add_(p.grad.detach().float().pow(2))
        n_done += 1

    organism.zero_grad(set_to_none=True)
    # Normalize Fisher so EWC lambda is scale-invariant across model sizes
    mean_scale = 0.0
    count_el = 0
    for n in fisher:
        fisher[n].div_(max(n_done, 1))
        mean_scale += float(fisher[n].sum().item())
        count_el += fisher[n].numel()
    norm_factor = max(mean_scale / max(count_el, 1), 1e-8)
    for n in fisher:
        fisher[n].div_(norm_factor).clamp_(max=25.0)

    if was_train:
        organism.train()
    return fisher, anchor


@torch.no_grad()
def _estimate_domain_key(
    organism: EvoOrganism,
    epoch: str,
    universe: ScientificUniverse,
    tokenizer: Any,
    runtime: RuntimeDevice,
    rng: random.Random,
    batch_size: int = 8,
) -> torch.Tensor:
    """Compute average normalized routing representation for `epoch` to seed a MitochondrialPlasmid's domain key."""
    organism.eval()
    batch = universe.sample_batch(
        epoch=epoch,
        batch_size=batch_size,
        tokenizer=tokenizer,
        max_seq_len=organism.max_seq_len,
        rng=rng,
    )
    imgs = batch["images"].to(runtime.device)
    inp = batch["input_ids"].to(runtime.device)
    plens = batch["prompt_lens"].to(runtime.device)

    vis = organism.vision_encoder(imgs)
    jepa_cur = vis.mean(dim=1)
    base_txt = organism.token_emb(inp)
    h_byte = organism._run_shell_blocks(organism.prelude, base_txt + organism.engram_ram(inp, base_txt), attn_mask=None)
    vm = (inp != 0)
    vm[:, 0] = True
    if organism.use_hnet:
        pack = organism.hnet_router.chunk(h_byte, valid_mask=vm)
        core_txt = pack.chunks
        p_end_b = (plens.long() - 1).clamp(min=0, max=inp.shape[1] - 1)
        p_end_c = pack.chunk_idx.gather(1, p_end_b.unsqueeze(1)).squeeze(1).clamp(min=0, max=core_txt.shape[1] - 1)
    else:
        core_txt = h_byte
        p_end_c = (plens.long() - 1).clamp(min=0, max=core_txt.shape[1] - 1)

    pos = torch.arange(core_txt.shape[1], device=runtime.device).unsqueeze(0)
    pm = (pos <= p_end_c.unsqueeze(1)).to(core_txt.dtype).unsqueeze(-1)
    p_mean = (core_txt * pm).sum(dim=1) / pm.sum(dim=1).clamp(min=1.0)
    route_feat = 0.25 * jepa_cur + 0.75 * p_mean
    return F.normalize(route_feat.float().mean(dim=0), dim=-1)


@torch.no_grad()
def _eval_validation_pool(
    organism: EvoOrganism,
    val_pool: Dict[str, List[Dict[str, Any]]],
    runtime: RuntimeDevice,
    loops: Optional[int],
    forced_cell_idx: Optional[int] = None,
) -> Dict[str, float]:
    organism.eval()
    results: Dict[str, float] = {}
    for ep, batches in val_pool.items():
        tot = 0.0
        for vb in batches:
            out = organism(
                vb["images"].to(runtime.device),
                vb["input_ids"].to(runtime.device),
                loops=loops,
                forced_cell_idx=forced_cell_idx,
                prompt_lens=vb["prompt_lens"].to(runtime.device),
            )
            tgt = vb["target_ids"].to(runtime.device)
            tot += float(F.cross_entropy(out.logits.reshape(-1, out.logits.size(-1)), tgt.reshape(-1), ignore_index=-100).item())
        results[ep] = round(tot / max(len(batches), 1), 4)
    return results


def run_endosymbiotic_assimilation(
    organism: EvoOrganism,
    tokenizer: Any,
    universe: ScientificUniverse,
    runtime: RuntimeDevice,
    run_dir: Path,
    epochs: Sequence[str] = ("language", "math", "cs"),
    steps: int = 400,
    batch_size: int = 16,
    loops: Optional[int] = None,
    plasmid_rank: int = 12,
    lr: float = 8.0e-4,
    ewc_lambda: float = 0.08,
    kl_temp: float = 2.0,
    kl_weight: float = 0.55,
    max_lang_degrade: float = 0.12,
    force_commit: bool = False,
    seed: int = 42,
) -> AssimilationReport:
    """
    Absorb all specialist daughter cells (`cells[1:]`) into Mother Cell 0 (`cells[0]`) + compact
    Epigenetic Mitochondrial Plasmids (`~5.2K` params each) via zero-external-teacher Colony Self-Distillation!
    """
    rng = random.Random(seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    eff_epochs = list(dict.fromkeys(["language"] + [e for e in epochs if e]))
    eff_loops = loops if loops is not None else organism.default_loops

    cells_before = organism.num_cells
    params_before = organism.parameter_breakdown()["organism_total"]
    if cells_before <= 1:
        return AssimilationReport(
            committed=False,
            cells_before=cells_before,
            cells_after=cells_before,
            plasmids_absorbed=len(organism.plasmids),
            params_before=params_before,
            params_after=params_before,
            param_reduction_pct=0.0,
            colony_val_by_epoch={},
            mother_before_by_epoch={},
            mother_after_by_epoch={},
            steps_trained=0,
            note="Organism already has only 1 cell; nothing to assimilate.",
        )

    # Fixed held-out validation pool across language + specialist epochs
    val_pool: Dict[str, List[Dict[str, Any]]] = {
        ep: [
            universe.sample_batch(
                epoch=ep,
                batch_size=max(4, min(batch_size, 12)),
                tokenizer=tokenizer,
                max_seq_len=organism.max_seq_len,
                rng=rng,
                latent_steps=int(getattr(organism, "train_latent_steps", 0)),
            )
            for _ in range(2)
        ]
        for ep in eff_epochs
    }

    colony_val = _eval_validation_pool(organism, val_pool, runtime, loops=eff_loops, forced_cell_idx=None)
    mother_before_val = _eval_validation_pool(organism, val_pool, runtime, loops=eff_loops, forced_cell_idx=0)

    # Freeze mature Colony snapshot as zero-external-teacher guide (also serves as atomic rollback backup!)
    teacher_colony = copy.deepcopy(organism).to(runtime.device).eval()
    for p in teacher_colony.parameters():
        p.requires_grad_(False)

    print(
        f"\n[SOMA v3.0 Endosymbiotic Assimilation] Absorbing {cells_before - 1} daughter cell(s) into Mother Cell 0...\n"
        f"  Colony val_lm        : {colony_val}\n"
        f"  Mother BEFORE val_lm : {mother_before_val}",
        flush=True,
    )

    # 1. Estimate Fisher Information on Mother Cell 0 (protects native English fluency via EWC!)
    fisher_diag, theta_anchor = compute_mother_fisher(
        organism,
        universe,
        tokenizer,
        runtime,
        rng,
        num_batches=4,
        batch_size=max(4, min(batch_size, 12)),
        loops=eff_loops,
    )

    # 2. Extract compact Epigenetic Mitochondrial Plasmids (~5.2K params each) for every daughter cell
    mother_cell = organism.cells[0]
    absorbed_count = 0
    for d_idx in range(1, cells_before):
        daughter = organism.cells[d_idx]
        d_epoch = _infer_epoch_from_specialty(daughter.specialty, eff_epochs)
        dom_key = _estimate_domain_key(
            teacher_colony,
            d_epoch,
            universe,
            tokenizer,
            runtime,
            rng,
            batch_size=max(4, min(batch_size, 8)),
        )
        plasmid = extract_mitochondrial_plasmid(mother_cell, daughter, dom_key, rank=plasmid_rank)
        organism.plasmids.add_plasmid(plasmid)
        absorbed_count += 1

    # 3. Dissolve daughter bodies -> organism shrinks immediately from ~4.73M down to ~1.78M!
    del organism.cells[1:]
    # Inherit slight extra recurrent depth on Mother (trading spatial params for temporal loop depth!)
    organism.cells[0].default_loops = min(organism.max_loops, max(organism.cells[0].default_loops, eff_loops))
    params_after = organism.parameter_breakdown()["organism_total"]
    reduction_pct = round(100.0 * (params_before - params_after) / max(params_before, 1), 2)
    print(
        f"  [Organelles Formed] Retained {absorbed_count} Mitochondrial Plasmid(s) (~{organism.parameter_breakdown()['epigenetic_plasmids']:,} params) | "
        f"Total Params: {params_before:,} -> {params_after:,} (-{reduction_pct:.1f}%!)",
        flush=True,
    )

    # 4. Colony-to-Mother Endosymbiotic Self-Distillation (0 external teachers!)
    # Give Plasmids 2.5x faster LR while keeping Mother's core weights gently guided by Fisher EWC!
    plasmid_ids = {id(p) for p in organism.plasmids.parameters()}
    group_scales = {id(p): (2.5 if id(p) in plasmid_ids else 1.0) for p in organism.parameters() if p.requires_grad}
    surgeon_ids = {id(p) for p in organism.meta_surgeon.parameters()}
    named = [(n, p) for n, p in organism.named_parameters() if id(p) not in surgeon_ids and p.requires_grad]
    opt = build_hybrid_muon_optimizer(named, base_lr=lr, muon_lr_mult=0.5, weight_decay=0.01, group_lr_scales=group_scales)
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(runtime.use_amp and runtime.mode == "cuda" and runtime.amp_dtype == torch.float16),
    )

    name_to_param = dict(organism.named_parameters())
    bar = _LiveProgressBar("ASSIMILATE", total=max(1, steps), width=20, min_interval=0.25)
    telemetry = SolarStageTelemetry(run_dir, stage="assimilate", min_interval_s=1.2)
    telemetry.emit_event(
        0,
        "birth",
        f"Endosymbiosis started: absorbing {cells_before - 1} daughter(s) into Mother + {len(organism.plasmids)} Plasmid(s)",
        slot_id=0,
        monster_id=1,
        planet_idx=0,
    )

    for step in range(1, max(1, steps) + 1):
        prog = step / max(steps, 1)
        cur_lr = lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        set_hybrid_muon_lr(opt, cur_lr)

        # Balanced multi-domain replay (always includes language anchor!)
        ep = eff_epochs[(step - 1) % len(eff_epochs)]
        batch = universe.sample_batch(
            epoch=ep,
            batch_size=batch_size,
            tokenizer=tokenizer,
            max_seq_len=organism.max_seq_len,
            rng=rng,
            latent_steps=int(getattr(organism, "train_latent_steps", 0)),
        )
        imgs = batch["images"].to(runtime.device)
        nxts = batch["next_images"].to(runtime.device)
        inp = batch["input_ids"].to(runtime.device)
        tgt = batch["target_ids"].to(runtime.device)
        plens = batch["prompt_lens"].to(runtime.device)

        with torch.no_grad():
            with autocast_context(runtime):
                t_out = teacher_colony(imgs, inp, next_images=nxts, loops=eff_loops, prompt_lens=plens)
                t_logits = t_out.logits.detach().float()

        organism.train()
        opt.zero_grad(set_to_none=True)
        with autocast_context(runtime):
            s_out = organism(imgs, inp, next_images=nxts, loops=eff_loops, prompt_lens=plens)
            ce_loss = F.cross_entropy(s_out.logits.reshape(-1, s_out.logits.size(-1)), tgt.reshape(-1), ignore_index=-100)

            # PAD-masked temperature-scaled KL distillation strictly over active response tokens!
            valid_mask = (tgt != -100).float()
            s_log_p = F.log_softmax(s_out.logits.float() / kl_temp, dim=-1)
            t_p = F.softmax(t_logits / kl_temp, dim=-1)
            kl_per_tok = F.kl_div(s_log_p, t_p, reduction="none").sum(dim=-1)  # (B, T)
            kl_loss = (kl_temp * kl_temp) * (kl_per_tok * valid_mask).sum() / valid_mask.sum().clamp(min=1.0)

            # Fisher EWC anchor on Mother's native language weights
            ewc_loss = torch.zeros((), device=runtime.device, dtype=torch.float32)
            for n, f_w in fisher_diag.items():
                p = name_to_param.get(n)
                if p is not None:
                    ewc_loss = ewc_loss + (f_w * (p.float() - theta_anchor[n].float()).pow(2)).mean()
            ewc_loss = 0.5 * ewc_loss / max(len(fisher_diag), 1)

            total_loss = (1.0 - kl_weight) * ce_loss + kl_weight * kl_loss + ewc_lambda * ewc_loss

        scaler.scale(total_loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(organism.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        bar.update(step, info=f"ep={ep:<8} ce={ce_loss.item():.3f} kl={kl_loss.item():.3f} ewc={ewc_loss.item():.4f}")
        telemetry.publish(
            organism=organism,
            step=step,
            lm_loss=float(ce_loss.item()),
            epoch=ep,
            extra_diag=f"OK [assimilate] kl={kl_loss.item():.3f} ewc={ewc_loss.item():.4f} plasmids={len(organism.plasmids)}",
            force=(step == 1 or step == max(1, steps)),
        )

    bar.close(keep_final=False)

    # 5. Atomic Verification Gate on held-out multi-domain validation pool
    mother_after_val = _eval_validation_pool(organism, val_pool, runtime, loops=eff_loops, forced_cell_idx=0)
    lang_before = mother_before_val.get("language", 999.0)
    lang_after = mother_after_val.get("language", 999.0)
    lang_preserved = lang_after <= (lang_before * (1.0 + max_lang_degrade))
    committed = bool(lang_preserved or force_commit)

    if not committed:
        # Rollback cleanly to untouched multi-cell Colony!
        organism.cells = copy.deepcopy(teacher_colony.cells)
        organism.plasmids = copy.deepcopy(teacher_colony.plasmids)
        organism.load_state_dict(teacher_colony.state_dict())
        note = f"ROLLED BACK: Mother language val_lm degraded {lang_before:.4f} -> {lang_after:.4f} (> +{max_lang_degrade*100:.0f}%). Pass --force-assimilate to override."
        final_cells = organism.num_cells
        final_params = organism.parameter_breakdown()["organism_total"]
        final_red = 0.0
    else:
        note = (
            f"ASSIMILATED: 1 Mother Cell + {len(organism.plasmids)} Mitochondrial Plasmid(s) | "
            f"Params {params_before:,} -> {params_after:,} (-{reduction_pct:.1f}%) | "
            f"Language val_lm {lang_before:.4f} -> {lang_after:.4f}"
        )
        final_cells = organism.num_cells
        final_params = params_after
        final_red = reduction_pct
        save_organism_checkpoint(organism, run_dir, tokenizer=tokenizer, backup=False)
        organism.spore_bank.save(run_dir / "episodic_spores.pt")

    report = AssimilationReport(
        committed=committed,
        cells_before=cells_before,
        cells_after=final_cells,
        plasmids_absorbed=len(organism.plasmids),
        params_before=params_before,
        params_after=final_params,
        param_reduction_pct=final_red,
        colony_val_by_epoch=colony_val,
        mother_before_by_epoch=mother_before_val,
        mother_after_by_epoch=mother_after_val,
        steps_trained=steps,
        note=note,
    )
    (run_dir / "assimilation_report.json").write_text(
        json.dumps(asdict(report), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"  [Endosymbiosis Result] {note}", flush=True)
    print(f"  Mother AFTER  val_lm : {mother_after_val}\n", flush=True)
    return report
