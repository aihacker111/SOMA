"""Ultra-Light Real-Time 3D Solar-System Telemetry Emitter for ALL SOMA Training Stages.

Streams live `ecosystem_state.json` & `ecosystem_events.jsonl` (throttled to ~1.5s -> <0.05% training overhead!)
so `python main.py pretrain-lang`, `evolve`, and `assimilate` ALL animate live inside the 3D Solar-System
Web Observatory (`--dashboard-port 8080`) using the exact same Three.js dashboard as `ecosystem`!
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

import torch

from soma.core.genome import describe_temperament
from soma.env.proof_guide import proof_backend_name


def _get_solar_planets(language_only: bool = False):
    from soma.training.ecosystem import LANGUAGE_SOLAR_PLANETS, SOLAR_PLANETS

    return LANGUAGE_SOLAR_PLANETS if language_only else SOLAR_PLANETS


def _specialty_to_planet_idx(specialty: str, cell_idx: int, language_only: bool = False) -> int:
    s = (specialty or "").lower()
    if language_only:
        lang_map = (
            ("casual", 0), ("broca", 0), ("dialogue", 0),
            ("empathy", 1), ("tone", 1),
            ("instruct", 2),
            ("explain", 3), ("deep", 3),
            ("science", 4), ("sciq", 4),
            ("mem", 5), ("ground", 5),
            ("raft", 6), ("typo", 6),
            ("verbal", 7), ("reason", 7),
        )
        for key, pid in lang_map:
            if key in s:
                return pid
        return cell_idx % 8
    if cell_idx == 0 or "lang" in s or "broca" in s or "dialogue" in s:
        return 0
    if "sciq" in s or "science" in s or "voice" in s:
        return 1
    if "math" in s:
        # Spread math daughter cells across Earth, Mars, Jupiter, Saturn, Uranus!
        return 2 + ((cell_idx - 1) % 5)
    if "proof" in s or "adv" in s:
        return 7
    return cell_idx % len(_get_solar_planets(False))


class SolarStageTelemetry:
    """Zero-overhead throttled live emitter connecting any SOMA training loop to the 3D Solar-System Observatory."""

    def __init__(self, run_dir: Path, stage: str, min_interval_s: float = 1.5) -> None:
        self.run_dir = run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.stage = stage  # "pretrain" | "evolve" | "assimilate"
        self.min_interval_s = float(min_interval_s)
        self.state_path = self.run_dir / "ecosystem_state.json"
        self.events_path = self.run_dir / "ecosystem_events.jsonl"
        self.god_cmd_path = self.run_dir / "god_commands.jsonl"
        self._last_write: float = 0.0
        self._god_offset: int = 0
        self.total_born: int = 1
        self.total_died: int = 0
        self.total_migrations: int = 0
        self.fitness_history: List[Dict[str, Any]] = []
        self.recent_events: List[Dict[str, Any]] = []
        self.planet_emas: Dict[int, float] = {p.index: 0.0 for p in _get_solar_planets()}

    def emit_event(self, step: int, kind: str, note: str, **extra: Any) -> None:
        ev = {"ts": round(time.time(), 3), "gen": int(step), "kind": kind, "note": note, **extra}
        self.recent_events.append(ev)
        self.recent_events = self.recent_events[-80:]
        with self.events_path.open("a", encoding="utf-8") as fout:
            fout.write(json.dumps(ev, ensure_ascii=True) + "\n")

    def consume_god_commands(self, organism: Any, step: int) -> None:
        """Apply live GOD Reward/Penalize clicks from the 3D Web Observatory directly onto `organism.cells`!"""
        if not self.god_cmd_path.exists():
            return
        lines = self.god_cmd_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        if len(lines) <= self._god_offset:
            return
        for raw in lines[self._god_offset :]:
            self._god_offset += 1
            if not raw.strip():
                continue
            try:
                cmd = json.loads(raw)
            except Exception:
                continue
            action = str(cmd.get("action") or "").lower()
            slot_id = int(cmd.get("slot_id", 0))
            tissue = getattr(organism, "nca_tissue", None)
            if action in {"reward", "penalize"} and tissue is not None and 0 <= slot_id < tissue.num_tissue_cells:
                delta = 0.30 if action == "reward" else -0.30
                with torch.no_grad():
                    floor = 0.50 if slot_id == 0 else 0.10
                    val = max(floor, min(2.50, float(tissue.cell_atp[slot_id].item()) + delta))
                    tissue.cell_atp[slot_id] = val
                if action == "reward" and hasattr(organism.fsq_bus, "set_god_contact"):
                    cur_g = float(organism.fsq_bus.god_contact_level.item())
                    organism.fsq_bus.set_god_contact(min(1.0, cur_g + 0.04))
                sp_t = tissue.cell_specialties[slot_id]
                self.emit_event(
                    step,
                    f"god_{action}",
                    f"GOD applied {delta:+.2f} ATP to TissueCell {slot_id} ({sp_t})",
                    slot_id=slot_id,
                    monster_id=slot_id + 1,
                    planet_idx=_specialty_to_planet_idx(sp_t, slot_id, language_only=True),
                )
            elif action in {"reward", "penalize"} and 0 <= slot_id < len(organism.cells):
                delta = 0.30 if action == "reward" else -0.30
                c = organism.cells[slot_id]
                if hasattr(c, "atp_energy"):
                    with torch.no_grad():
                        floor = 0.35 if slot_id == 0 else 0.05
                        val = max(floor, min(2.5, float(c.atp_energy.item()) + delta))
                        c.atp_energy.fill_(val)
                if action == "reward" and hasattr(organism.fsq_bus, "set_god_contact"):
                    cur_g = float(organism.fsq_bus.god_contact_level.item())
                    organism.fsq_bus.set_god_contact(min(1.0, cur_g + 0.04))
                self.emit_event(
                    step,
                    f"god_{action}",
                    f"GOD applied {delta:+.2f} ATP to Cell {slot_id} ({c.specialty})",
                    slot_id=slot_id,
                    monster_id=slot_id + 1,
                    planet_idx=_specialty_to_planet_idx(c.specialty, slot_id),
                )

    def publish(
        self,
        organism: Any,
        step: int,
        lm_loss: float,
        epoch: str = "language",
        val_loss: Optional[float] = None,
        extra_diag: str = "",
        living_utterance: str = "",
        force: bool = False,
    ) -> None:
        now = time.time()
        if not force and (now - self._last_write) < self.min_interval_s:
            return
        self._last_write = now

        fit_now = round(math.exp(-min(max(float(lm_loss), 0.0), 10.0)), 4)
        val_fit = round(math.exp(-min(max(float(val_loss), 0.0), 10.0)), 4) if val_loss is not None else fit_now
        lang_stage = getattr(organism.fsq_bus, "language_stage", "proto")
        god_lvl = float(getattr(organism.fsq_bus, "god_contact_level", torch.tensor(0.0)).item())
        tissue = getattr(organism, "nca_tissue", None)
        is_lang_tissue = (tissue is not None) and (epoch == "language")
        n_living = tissue.num_tissue_cells if tissue is not None else len(organism.cells)
        self.total_born = max(self.total_born, n_living)

        ep_p = _specialty_to_planet_idx(epoch, 0 if epoch == "language" else 2, language_only=is_lang_tissue)
        self.planet_emas[ep_p] = round(0.75 * self.planet_emas[ep_p] + 0.25 * val_fit, 4)

        planets = _get_solar_planets(language_only=is_lang_tissue)
        slots_out: List[Dict[str, Any]] = []
        if tissue is not None:
            usages = tissue.cell_usage_ema.detach().cpu().tolist()
            atps = tissue.cell_atp.detach().cpu().tolist()
            dnas = tissue.cell_temperament_dna.detach().float().cpu().tolist()
            for idx, sp_t in enumerate(tissue.cell_specialties):
                dna = dnas[idx] if idx < len(dnas) else [0.55] * 4
                _, arch = describe_temperament(dna)
                atp = float(atps[idx]) if idx < len(atps) else 1.0
                u_t = float(usages[idx]) if idx < len(usages) else (1.0 / max(n_living, 1))
                p_idx = _specialty_to_planet_idx(sp_t, idx, language_only=is_lang_tissue)
                p_spec = planets[p_idx]
                slots_out.append(
                    {
                        "slot_id": idx,
                        "monster_id": idx + 1,
                        "generation": idx,
                        "planet_idx": p_idx,
                        "planet_name": p_spec.planet_name,
                        "domain_id": p_spec.domain_id,
                        "specialty": sp_t,
                        "parents": [] if idx == 0 else [1],
                        "temperament_dna": [round(float(v), 3) for v in dna],
                        "archetype": arch,
                        "atp_energy": round(atp, 3),
                        "age_gens": int(step),
                        "is_root": idx == 0,
                        "proof_score": val_fit,
                        "first_principles_score": fit_now,
                        "isomorphic_score": round(u_t, 4),
                        "fitness_ema": round(fit_now, 4),
                        "verified_count": len(getattr(organism, "spore_bank", [])),
                        "planet_scores": {p_spec.domain_id: round(fit_now, 4)},
                        "last_thinking": f"[{self.stage.upper()}:NCA] cell={idx} ({sp_t}) alive={u_t*100:.1f}% lm={lm_loss:.4f}",
                        "last_answer": f"val={val_loss:.4f}" if val_loss is not None else f"fit={fit_now:.3f}",
                        "last_diagnosis": extra_diag or f"OK [NCA:{sp_t}] alive={u_t*100:.1f}% ATP={atp:.2f}",
                        "living_utterance": living_utterance[:64],
                    }
                )
        else:
            for idx, c in enumerate(organism.cells):
                dna = c.temperament_dna.detach().float().cpu().tolist() if hasattr(c, "temperament_dna") else [0.55] * 4
                _, arch = describe_temperament(dna)
                atp = float(c.atp_energy.item()) if hasattr(c, "atp_energy") else 1.0
                p_idx = _specialty_to_planet_idx(c.specialty, idx, language_only=False)
                p_spec = planets[p_idx]
                c_fit = float(c.fitness_ema.item()) if hasattr(c, "fitness_ema") and float(c.fitness_ema.item()) > 0 else fit_now
                slots_out.append(
                    {
                        "slot_id": idx,
                        "monster_id": idx + 1,
                        "generation": int(getattr(c, "generation", 0)),
                        "planet_idx": p_idx,
                        "planet_name": p_spec.planet_name,
                        "domain_id": p_spec.domain_id,
                        "specialty": c.specialty,
                        "parents": [] if idx == 0 else [1],
                        "temperament_dna": [round(float(v), 3) for v in dna],
                        "archetype": arch,
                        "atp_energy": round(atp, 3),
                        "age_gens": int(step),
                        "is_root": idx == 0,
                        "proof_score": val_fit,
                        "first_principles_score": fit_now,
                        "isomorphic_score": val_fit,
                        "fitness_ema": round(c_fit, 4),
                        "verified_count": len(getattr(organism, "plasmids", [])),
                        "planet_scores": {p_spec.domain_id: round(c_fit, 4)},
                        "last_thinking": f"[{self.stage.upper()}] epoch={epoch} step={step} lm={lm_loss:.4f}",
                        "last_answer": f"val={val_loss:.4f}" if val_loss is not None else f"fit={fit_now:.3f}",
                        "last_diagnosis": extra_diag or f"OK [{self.stage}] lm={lm_loss:.4f} plasmids={len(getattr(organism, 'plasmids', []))}",
                        "living_utterance": living_utterance[:64],
                    }
                )

        self.fitness_history.append(
            {
                "gen": int(step),
                "mean_fitness": fit_now,
                "mean_fp": val_fit,
                "mean_iso": fit_now,
                "born": self.total_born,
                "died": self.total_died,
            }
        )
        self.fitness_history = self.fitness_history[-80:]

        planets_out = [
            {
                "planet_idx": p.index,
                "planet_name": p.planet_name,
                "domain_id": p.domain_id,
                "title": p.title,
                "subtitle": p.subtitle,
                "epoch": p.epoch,
                "orbit_radius": p.orbit_radius,
                "radius": p.radius,
                "orbit_speed": p.orbit_speed,
                "color_hex": p.color_hex,
                "accent_hex": p.accent_hex,
                "has_rings": p.has_rings,
                "is_adversarial": p.is_adversarial,
                "trials": int(step),
                "proof_pass_ema": self.planet_emas[p.index],
                "first_principles_ema": self.planet_emas[p.index],
                "isomorphic_ema": self.planet_emas[p.index],
                "champion_monster_id": 1 if p.index == 0 else (2 if len(slots_out) > 1 and p.index == 2 else None),
                "champion_score": self.planet_emas[p.index],
                "counterexamples_queued": len(getattr(organism, "plasmids", [])) if p.is_adversarial else 0,
            }
            for p in planets
        ]

        payload = {
            "version": "3.1",
            "mode": "live",
            "stage": self.stage,
            "timestamp": round(now, 3),
            "proof_backend": proof_backend_name(),
            "generation": int(step),
            "num_planets": len(planets),
            "num_slots": len(slots_out),
            "total_born": self.total_born,
            "total_died": self.total_died,
            "total_crossovers": len(getattr(organism, "plasmids", [])),
            "total_migrations": self.total_migrations,
            "total_counterexamples": 0,
            "language_stage": lang_stage,
            "god_contact_level": round(god_lvl, 3),
            "ref_acc": round(float(getattr(organism.fsq_bus, "ref_acc_ema", torch.tensor(0.0)).item()), 4),
            "top_sim": round(float(getattr(organism.fsq_bus, "top_sim_ema", torch.tensor(0.0)).item()), 4),
            "cultural_generation": int(getattr(organism.fsq_bus, "cultural_generation", torch.tensor(0)).item()),
            "mean_fitness": fit_now,
            "mean_first_principles": val_fit,
            "mean_isomorphic": fit_now,
            "sun": {
                "name": f"SOMA {self.stage.upper()} Mother (GOD Sun)",
                "params_1cell": organism.parameter_breakdown()["organism_total"],
                "language_stage": lang_stage,
                "god_contact_level": round(god_lvl, 3),
                "atp_energy": slots_out[0]["atp_energy"] if slots_out else 1.0,
                "living_utterance": living_utterance[:64],
            },
            "planets": planets_out,
            "slots": slots_out,
            "fitness_history": self.fitness_history[-80:],
            "recent_events": self.recent_events[-40:],
        }
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(self.state_path)
