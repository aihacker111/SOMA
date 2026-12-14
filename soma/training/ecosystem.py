"""SOMA v3.1 First-Principles Proof-Guided Evolutionary Ecosystem (8 Planets x K Fixed Slots).

Implements the full Island-Model Biological Evolution paradigm on top of a Backprop Base Organism:
  - 8 Solar-System Ecological Planets (Language Mother Core + 6 Math Axiom Niches + Planet 8 Adversarial Counterexamples)
  - K Fixed Monster Slots (default 10 slots ~ 30 MB RAM): monsters are continuously BORN, CROSSED OVER (TIES/SLERP),
    DIRECTED-MUTATED via Proof-Verified DPO + Counterexamples, MIGRATED across planets, and KILLED (Apoptosis / Slot Replacement)!
  - Guided by Formal Proof Tools (`soma.env.proof_guide.verify_first_principles`):
      * Exact SymPy symbolic equivalence + stepwise equality conservation + back-substitution + boundary invariants
      * Isomorphic Perturbation Anti-Memorization Test (same First-Principles law, fresh numbers/variables!)
      * Monotonic Verified Ratchet + Counterexample Crucible on Planet 8 (Neptune)
  - Emits real-time atomic telemetry (`ecosystem_state.json` + `ecosystem_events.jsonl`) for the 3D Solar-System Observatory
    and listens to interactive GOD actions (`god_commands.jsonl`) live from the browser!
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from soma.core.checkpoint import save_organism_checkpoint
from soma.core.device import RuntimeDevice, autocast_context
from soma.core.genome import describe_temperament, mutate_cell_genome
from soma.core.organism import EvoOrganism
from soma.env.proof_guide import (
    ProofDiagnosis,
    generate_isomorphic_perturbation,
    proof_backend_name,
    verify_first_principles,
)
from soma.env.universe import ScientificSample, ScientificUniverse
from soma.training.baldwin_e3 import (
    PlasticityGenome,
    baldwin_assimilate_crossover,
    crossover_plasticity_genome,
    mutate_plasticity_genome,
    run_be3_lifetime_adaptation,
    run_be3_tissue_adaptation,
)


@dataclass(frozen=True)
class PlanetSpec:
    index: int
    planet_name: str
    domain_id: str
    title: str
    subtitle: str
    epoch: str
    orbit_radius: float
    radius: float
    orbit_speed: float
    color_hex: str
    accent_hex: str
    has_rings: bool = False
    math_pools: Tuple[str, ...] = ()
    pot_templates: Tuple[str, ...] = ()
    is_adversarial: bool = False


SOLAR_PLANETS: Tuple[PlanetSpec, ...] = (
    PlanetSpec(
        index=0, planet_name="Mercury", domain_id="dialogue_core",
        title="Dialogue & GOD Speech", subtitle="Everyday fluency & proto->English evolution",
        epoch="language", orbit_radius=9.5, radius=1.05, orbit_speed=0.72,
        color_hex="#94a3b8", accent_hex="#38bdf8",
    ),
    PlanetSpec(
        index=1, planet_name="Venus", domain_id="science_logic",
        title="Science & Verbal Logic", subtitle="SciQ reasoning & RAFT memory immunity",
        epoch="language", orbit_radius=13.5, radius=1.35, orbit_speed=0.56,
        color_hex="#f59e0b", accent_hex="#fde68a",
    ),
    PlanetSpec(
        index=2, planet_name="Earth", domain_id="arithmetic_pot",
        title="Arithmetic & PoT <PY>", subtitle="GSM8K, SVAMP/ASDiv & executable Python",
        epoch="math", orbit_radius=18.2, radius=1.55, orbit_speed=0.45,
        color_hex="#2563eb", accent_hex="#34d399",
        math_pools=("gsm8k", "svamp_asdiv"),
        pot_templates=("rows", "shop", "speed", "split", "discount"),
    ),
    PlanetSpec(
        index=3, planet_name="Mars", domain_id="algebra_axioms",
        title="Algebra & Equality Axioms", subtitle="Linear eq, 2x2 systems & back-substitution",
        epoch="math", orbit_radius=23.2, radius=1.30, orbit_speed=0.37,
        color_hex="#ef4444", accent_hex="#fb923c",
        math_pools=("metamath",),
        pot_templates=("linear_eq", "system_2x2"),
    ),
    PlanetSpec(
        index=4, planet_name="Jupiter", domain_id="word_problems",
        title="Multi-Step Word Problems", subtitle="Orca-Math & deep multi-hop chains",
        epoch="math", orbit_radius=29.5, radius=2.35, orbit_speed=0.28,
        color_hex="#d97706", accent_hex="#fed7aa",
        math_pools=("orca_math", "gsm8k"),
        pot_templates=("rows", "shop", "speed", "split"),
    ),
    PlanetSpec(
        index=5, planet_name="Saturn", domain_id="geometry_ratios",
        title="Geometry, Ratios & Series", subtitle="Pythagoras, areas, work rates & sequences",
        epoch="math", orbit_radius=36.8, radius=2.00, orbit_speed=0.22,
        color_hex="#eab308", accent_hex="#fef08a", has_rings=True,
        math_pools=("metamath", "hendrycks_math"),
        pot_templates=("geometry_area", "ratio_prop", "arithmetic_seq", "fractions_work"),
    ),
    PlanetSpec(
        index=6, planet_name="Uranus", domain_id="competition_math",
        title="Competition MATH & Comb.", subtitle="Hendrycks-MATH Train & NuminaMath-TIR",
        epoch="math", orbit_radius=43.8, radius=1.65, orbit_speed=0.17,
        color_hex="#06b6d4", accent_hex="#a5f3fc",
        math_pools=("hendrycks_math", "numina_math"),
        pot_templates=("combinatorics_mod", "arithmetic_seq"),
    ),
    PlanetSpec(
        index=7, planet_name="Neptune", domain_id="adversarial_first_principles",
        title="Adversarial Crucible", subtitle="Proof Counterexamples & Isomorphic Tests",
        epoch="math", orbit_radius=50.5, radius=1.62, orbit_speed=0.13,
        color_hex="#4f46e5", accent_hex="#c084fc",
        math_pools=("numina_math", "hendrycks_math", "gsm8k"),
        pot_templates=("linear_eq", "system_2x2", "geometry_area", "fractions_work", "combinatorics_mod"),
        is_adversarial=True,
    ),
)

LANGUAGE_SOLAR_PLANETS: Tuple[PlanetSpec, ...] = (
    PlanetSpec(
        index=0, planet_name="Mercury", domain_id="casual_dialogue",
        title="Casual Dialogue & Greetings", subtitle="Natural everyday chat (DailyDialog + EverydayChat)",
        epoch="language", orbit_radius=9.5, radius=1.05, orbit_speed=0.72,
        color_hex="#94a3b8", accent_hex="#38bdf8",
    ),
    PlanetSpec(
        index=1, planet_name="Venus", domain_id="empathy_tone",
        title="Empathy & Social Tone", subtitle="Warm emotional intelligence (Empathetic + OASST2)",
        epoch="language", orbit_radius=13.5, radius=1.35, orbit_speed=0.56,
        color_hex="#f59e0b", accent_hex="#fde68a",
    ),
    PlanetSpec(
        index=2, planet_name="Earth", domain_id="instruction_follow",
        title="Instruction Following", subtitle="Clear helpful answers (NoRobots + SmolTalk)",
        epoch="language", orbit_radius=18.2, radius=1.55, orbit_speed=0.45,
        color_hex="#2563eb", accent_hex="#34d399",
    ),
    PlanetSpec(
        index=3, planet_name="Mars", domain_id="deep_explanation",
        title="Deep Structured Explanations", subtitle="Multi-sentence clarity (Dolly15k + OASST2)",
        epoch="language", orbit_radius=23.2, radius=1.30, orbit_speed=0.37,
        color_hex="#ef4444", accent_hex="#fb923c",
    ),
    PlanetSpec(
        index=4, planet_name="Jupiter", domain_id="science_knowledge",
        title="Science & Factual QA", subtitle="Concise scientific reasoning (SciQ-AllenAI)",
        epoch="language", orbit_radius=29.5, radius=2.35, orbit_speed=0.28,
        color_hex="#d97706", accent_hex="#fed7aa",
    ),
    PlanetSpec(
        index=5, planet_name="Saturn", domain_id="mem_grounding",
        title="<MEM> Grounding & Recall", subtitle="Faithful reading from external 0-param memory",
        epoch="language", orbit_radius=36.8, radius=2.00, orbit_speed=0.22,
        color_hex="#eab308", accent_hex="#fef08a", has_rings=True,
    ),
    PlanetSpec(
        index=6, planet_name="Uranus", domain_id="raft_immunity",
        title="RAFT Immunity & Typo Fix", subtitle="Rejecting distracting <MEM> + neural typo repair",
        epoch="language", orbit_radius=43.8, radius=1.65, orbit_speed=0.17,
        color_hex="#06b6d4", accent_hex="#a5f3fc",
    ),
    PlanetSpec(
        index=7, planet_name="Neptune", domain_id="verbal_reasoning",
        title="Verbal Reasoning Crucible", subtitle="Multi-step verbal logic & language counterexamples",
        epoch="language", orbit_radius=50.5, radius=1.62, orbit_speed=0.13,
        color_hex="#4f46e5", accent_hex="#c084fc",
        is_adversarial=True,
    ),
)


@dataclass
class MonsterSlot:
    """One fixed carrying-capacity slot (`0..K-1`) holding a living cell monster that can breed, migrate, or die."""

    slot_id: int
    monster_id: int
    generation: int
    planet_idx: int
    specialty: str
    parents: List[int]
    cell_state_cpu: Dict[str, torch.Tensor]
    temperament_dna: List[float]
    archetype: str
    atp_energy: float = 1.0
    age_gens: int = 0
    is_root: bool = False
    proof_score: float = 0.0
    first_principles_score: float = 0.0
    isomorphic_score: float = 0.0
    fitness_ema: float = 0.1
    planet_scores: Dict[str, float] = field(default_factory=dict)
    verified_hashes: List[str] = field(default_factory=list)
    last_thinking: str = ""
    last_answer: str = ""
    last_diagnosis: str = "awaiting first proof trial"
    living_utterance: str = ""
    plasticity_dna: Dict[str, float] = field(default_factory=lambda: PlasticityGenome().to_dict())
    innate_state_cpu: Optional[Dict[str, torch.Tensor]] = None

    def to_public_dict(self, planets: Sequence[PlanetSpec] = SOLAR_PLANETS) -> Dict[str, Any]:
        p = planets[self.planet_idx % len(planets)]
        pg = PlasticityGenome.from_dict(self.plasticity_dna)
        return {
            "slot_id": self.slot_id,
            "monster_id": self.monster_id,
            "generation": self.generation,
            "planet_idx": self.planet_idx,
            "planet_name": p.planet_name,
            "domain_id": p.domain_id,
            "specialty": self.specialty,
            "parents": list(self.parents),
            "temperament_dna": [round(float(v), 3) for v in self.temperament_dna],
            "plasticity_dna": pg.to_dict(),
            "archetype": self.archetype,
            "atp_energy": round(float(self.atp_energy), 3),
            "age_gens": int(self.age_gens),
            "is_root": bool(self.is_root),
            "proof_score": round(float(self.proof_score), 4),
            "first_principles_score": round(float(self.first_principles_score), 4),
            "isomorphic_score": round(float(self.isomorphic_score), 4),
            "fitness_ema": round(float(self.fitness_ema), 4),
            "verified_count": len(self.verified_hashes),
            "planet_scores": {k: round(float(v), 4) for k, v in self.planet_scores.items()},
            "last_thinking": self.last_thinking[:140],
            "last_answer": self.last_answer[:80],
            "last_diagnosis": self.last_diagnosis[:140],
            "living_utterance": self.living_utterance[:64],
        }


def _clone_state_cpu(module: nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def _sample_hash(sample: ScientificSample) -> str:
    return hashlib.sha1(f"{sample.epoch}:{sample.prompt[:120]}".encode("utf-8", errors="ignore")).hexdigest()[:10]


def crossover_cell_states(
    base_state: Dict[str, torch.Tensor],
    parent_a: Dict[str, torch.Tensor],
    parent_b: Dict[str, torch.Tensor],
    alpha: float = 0.55,
    mutation_std: float = 0.008,
    rng_seed: Optional[int] = None,
) -> Dict[str, torch.Tensor]:
    """
    Directed TIES + Spherical Delta Crossover in Weight Space (NOT naive destructive averaging!):
      - Computes specialist task deltas `da = A - Base`, `db = B - Base`.
      - Where `da` and `db` agree in sign: blends cleanly with magnitude preservation.
      - Where `da` and `db` disagree: resolves conflict toward the stronger parent (`alpha >= 0.5` -> A)
        so specialist circuits survive sexual recombination intact!
    """
    gen = torch.Generator()
    if rng_seed is not None:
        gen.manual_seed(int(rng_seed))
    child: Dict[str, torch.Tensor] = {}
    for k, b_t in base_state.items():
        ta = parent_a.get(k, b_t)
        tb = parent_b.get(k, b_t)
        if not torch.is_floating_point(b_t):
            child[k] = ta.clone()
            continue
        if k in (
            "temperament_dna",
            "atp_energy",
            "swiglu_plasticity_mask",
            "mem_mix_bias",
            "fitness_ema",
            "usage_ema",
            "cell_temperament_dna",
            "cell_atp",
            "cell_usage_ema",
            "last_residual_ema",
        ):
            # Evolutionary genome/vitality buffers blended cleanly without 2D weight-matrix noise!
            child[k] = (alpha * ta + (1.0 - alpha) * tb).clone()
            continue
        da = ta.float() - b_t.float()
        db = tb.float() - b_t.float()
        agree = (da * db) >= 0.0
        blended_delta = torch.where(
            agree,
            alpha * da + (1.0 - alpha) * db,
            (alpha * da) if alpha >= 0.5 else ((1.0 - alpha) * db),
        )
        out = b_t.float() + blended_delta
        if mutation_std > 0.0:
            if out.dim() >= 2:
                noise = torch.randn(out.shape, generator=gen, dtype=torch.float32) * float(mutation_std)
                out = out + noise
            elif k in ("alive_bias", "bus_broadcast_gate") or k.endswith(".alive_bias") or k.endswith(".bus_broadcast_gate"):
                # Allow gentle evolutionary exploration of 1D NCA control gates & alive biases!
                noise = torch.randn(out.shape, generator=gen, dtype=torch.float32) * (0.5 * float(mutation_std))
                out = out + noise
        child[k] = out.to(b_t.dtype)
    return child


class ProofGuidedEcosystem:
    """
    8-Planet x K-Slot Continuous Evolutionary Ecosystem with First-Principles Formal Proof Guidance & DPO!
    Each monster slot consumes ~3 MB RAM (`LoopedCell` state_dict on CPU) and mounts dynamically onto
    the shared `EvoOrganism` workspace during GPU evaluation & directed DPO/counterexample adaptation.
    """

    def __init__(
        self,
        organism: EvoOrganism,
        tokenizer: Any,
        universe: ScientificUniverse,
        runtime: RuntimeDevice,
        run_dir: Path,
        num_slots: int = 10,
        loops: Optional[int] = None,
        batch_size: int = 32,
        rollouts_per_trial: int = 2,
        dpo_beta: float = 0.15,
        adapt_lr: float = 8.0e-4,
        mutation_std: float = 0.008,
        migrate_every: int = 3,
        max_slot_age: int = 18,
        evo_mode: str = "be3",
        es_pairs: int = 8,
        be3_steps: Optional[int] = None,
        domain: str = "lang_math",
        resume_ecosystem_dir: Optional[Path] = None,
        seed: int = 42,
    ) -> None:
        self.organism = organism.to(runtime.device)
        self.tokenizer = tokenizer
        self.universe = universe
        self.runtime = runtime
        self.run_dir = run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.domain: str = "language" if str(domain or "lang_math").strip().lower() in {"language", "lang", "language_only"} else "lang_math"
        self.planets: Tuple[PlanetSpec, ...] = LANGUAGE_SOLAR_PLANETS if self.domain == "language" else SOLAR_PLANETS
        self._tissue_mode: bool = getattr(self.organism, "nca_tissue", None) is not None
        self.num_slots = max(4, min(int(num_slots), 24))
        self.loops = loops if loops is not None else self.organism.default_loops
        self.batch_size = max(2, int(batch_size))
        self.rollouts_per_trial = max(1, min(int(rollouts_per_trial), 8))
        self.dpo_beta = float(dpo_beta)
        self.adapt_lr = float(adapt_lr)
        self.mutation_std = float(mutation_std)
        self.migrate_every = max(1, int(migrate_every))
        self.max_slot_age = max(2, int(max_slot_age))
        mode_clean = str(evo_mode or "be3").strip().lower()
        if mode_clean not in {"be3", "hybrid", "dpo"}:
            raise ValueError(f"Unknown evo_mode='{evo_mode}'. Expected one of: be3, hybrid, dpo.")
        self.evo_mode: str = mode_clean
        self.es_pairs: int = max(2, min(int(es_pairs), 32))
        self.be3_steps: Optional[int] = int(be3_steps) if (be3_steps is not None and int(be3_steps) > 0) else None
        self.rng = random.Random(seed)
        self.seed = int(seed)
        self.last_be3_reward: float = 0.0
        self.last_be3_loops_credited: float = float(self.loops)

        # In NCA Tissue mode, each slot evolves the entire K-cell `nca_tissue` while Mother Cell 0 stays frozen-safe!
        # In Classic Colony mode, each slot evolves a `LoopedCell` mounted into worker slot `cells[1]`.
        if self._tissue_mode:
            assert self.organism.nca_tissue is not None
            self.base_mother_state = _clone_state_cpu(self.organism.nca_tissue)
            self._worker_idx = 0
        else:
            self.base_mother_state = _clone_state_cpu(self.organism.cells[0])
            if self.organism.num_cells < 2:
                worker = copy.deepcopy(self.organism.cells[0])
                worker.specialty = "eco_worker"
                self.organism.cells.append(worker)
            self._worker_idx = 1

        self.generation: int = 0
        self.next_monster_id: int = 1
        self.total_born: int = 0
        self.total_died: int = 0
        self.total_migrations: int = 0
        self.total_crossovers: int = 0
        self.total_counterexamples: int = 0

        # Planet 8 (Neptune) live adversarial counterexample memory + planet telemetry
        self.neptune_counterexamples: List[Tuple[ScientificSample, str]] = []
        self.planet_stats: Dict[int, Dict[str, Any]] = {
            p.index: {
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
                "trials": 0,
                "proof_pass_ema": 0.0,
                "first_principles_ema": 0.0,
                "isomorphic_ema": 0.0,
                "champion_monster_id": None,
                "champion_score": 0.0,
                "counterexamples_queued": 0,
            }
            for p in self.planets
        }
        self.fitness_history: List[Dict[str, Any]] = []
        self.recent_events: List[Dict[str, Any]] = []
        self._god_cmd_offset: int = 0

        self.state_path = self.run_dir / "ecosystem_state.json"
        self.events_path = self.run_dir / "ecosystem_events.jsonl"
        self.god_cmd_path = self.run_dir / "god_commands.jsonl"
        self.ckpt_path = self.run_dir / "ecosystem_ckpt.pt"

        self.slots: List[MonsterSlot] = []
        if resume_ecosystem_dir is not None and (Path(resume_ecosystem_dir) / "ecosystem_ckpt.pt").exists():
            self.load_ecosystem_checkpoint(Path(resume_ecosystem_dir))
        else:
            self._init_population()
        self._write_telemetry_snapshot()

    def save_ecosystem_checkpoint(self) -> Path:
        """Atomically persist all K Monster Slots + evolutionary lineage so 500-1000+ gen runs resume cleanly!"""
        payload = {
            "version": "3.2",
            "evo_mode": self.evo_mode,
            "generation": self.generation,
            "next_monster_id": self.next_monster_id,
            "total_born": self.total_born,
            "total_died": self.total_died,
            "total_migrations": self.total_migrations,
            "total_crossovers": self.total_crossovers,
            "total_counterexamples": self.total_counterexamples,
            "base_mother_state": self.base_mother_state,
            "planet_stats": self.planet_stats,
            "fitness_history": self.fitness_history[-120:],
            "slots": [
                {
                    "slot_id": s.slot_id,
                    "monster_id": s.monster_id,
                    "generation": s.generation,
                    "planet_idx": s.planet_idx,
                    "specialty": s.specialty,
                    "parents": list(s.parents),
                    "cell_state_cpu": s.cell_state_cpu,
                    "innate_state_cpu": s.innate_state_cpu if s.innate_state_cpu is not None else s.cell_state_cpu,
                    "temperament_dna": list(s.temperament_dna),
                    "plasticity_dna": dict(s.plasticity_dna),
                    "archetype": s.archetype,
                    "atp_energy": float(s.atp_energy),
                    "age_gens": int(s.age_gens),
                    "is_root": bool(s.is_root),
                    "proof_score": float(s.proof_score),
                    "first_principles_score": float(s.first_principles_score),
                    "isomorphic_score": float(s.isomorphic_score),
                    "fitness_ema": float(s.fitness_ema),
                    "planet_scores": dict(s.planet_scores),
                    "verified_hashes": list(s.verified_hashes[-64:]),
                    "last_thinking": s.last_thinking,
                    "last_answer": s.last_answer,
                    "last_diagnosis": s.last_diagnosis,
                    "living_utterance": s.living_utterance,
                }
                for s in self.slots
            ],
        }
        tmp = self.ckpt_path.with_suffix(".pt.tmp")
        torch.save(payload, tmp)
        tmp.replace(self.ckpt_path)
        # Keep `organism.pt` in sync so `--resume-ecosystem` alone always reloads exact shared weights!
        save_organism_checkpoint(self.organism, self.run_dir, tokenizer=self.tokenizer, backup=False)
        return self.ckpt_path

    def load_ecosystem_checkpoint(self, src_dir: Path) -> None:
        """Restore exact 8-Planet x K-Slot state using `weights_only=True` safe loading."""
        ckpt_file = src_dir / "ecosystem_ckpt.pt"
        data = torch.load(ckpt_file, map_location="cpu", weights_only=True)
        self.generation = int(data["generation"])
        self.next_monster_id = int(data["next_monster_id"])
        self.total_born = int(data["total_born"])
        self.total_died = int(data["total_died"])
        self.total_migrations = int(data["total_migrations"])
        self.total_crossovers = int(data["total_crossovers"])
        self.total_counterexamples = int(data["total_counterexamples"])
        self.base_mother_state = {k: v.clone() for k, v in data["base_mother_state"].items()}
        self.planet_stats = {int(k): dict(v) for k, v in data["planet_stats"].items()}
        self.fitness_history = list(data.get("fitness_history", []))
        restored: List[MonsterSlot] = []
        for sd in data["slots"]:
            sd_clean = dict(sd)
            if "plasticity_dna" not in sd_clean:
                sd_clean["plasticity_dna"] = PlasticityGenome().to_dict()
            if "innate_state_cpu" not in sd_clean:
                sd_clean["innate_state_cpu"] = sd_clean["cell_state_cpu"]
            restored.append(MonsterSlot(**sd_clean))
        self.slots = restored
        self.num_slots = len(self.slots)
        # Sync Root Slot 0 back into live GPU module!
        if self.slots:
            if self._tissue_mode and self.organism.nca_tissue is not None:
                self.organism.nca_tissue.load_state_dict(
                    {k: v.to(self.runtime.device) for k, v in self.slots[0].cell_state_cpu.items()}, strict=True
                )
            else:
                self.organism.cells[0].load_state_dict(
                    {k: v.to(self.runtime.device) for k, v in self.slots[0].cell_state_cpu.items()}, strict=True
                )
        print(
            f"[SOMA v3.2 Ecosystem] Resumed Gen {self.generation} (mode={self.evo_mode} | {self.num_slots} slots | "
            f"born={self.total_born} died={self.total_died}) from {ckpt_file.resolve()}",
            flush=True,
        )

    def _emit_event(self, kind: str, **payload: Any) -> Dict[str, Any]:
        ev = {
            "ts": round(time.time(), 3),
            "gen": self.generation,
            "kind": kind,
            **payload,
        }
        self.recent_events.append(ev)
        self.recent_events = self.recent_events[-120:]
        with self.events_path.open("a", encoding="utf-8") as fout:
            fout.write(json.dumps(ev, ensure_ascii=True) + "\n")
        return ev

    def _init_population(self) -> None:
        """Seed the K fixed slots across all 8 planets starting from the Base Organism cells (or NCA Tissue!)."""
        existing_n = self.organism.num_cells
        for slot_id in range(self.num_slots):
            planet_idx = slot_id % len(self.planets)
            p_spec = self.planets[planet_idx]
            is_root = slot_id == 0
            if self._tissue_mode and self.organism.nca_tissue is not None:
                tmp_mod = copy.deepcopy(self.organism.nca_tissue).cpu()
                if not is_root:
                    with torch.no_grad():
                        for p in tmp_mod.parameters():
                            if p.dim() >= 2:
                                p.add_(torch.randn_like(p) * (self.mutation_std * 1.1))
                dna = [round(max(0.15, min(0.95, 0.55 + self.rng.uniform(-0.22, 0.22))), 3) for _ in range(4)]
                _, arch = describe_temperament(dna)
                init_state = _clone_state_cpu(tmp_mod)
            else:
                src_cell = self.organism.cells[min(slot_id, existing_n - 1)]
                tmp_cell = copy.deepcopy(src_cell).cpu()
                if not is_root:
                    with torch.no_grad():
                        for p in tmp_cell.parameters():
                            if p.dim() >= 2:
                                p.add_(torch.randn_like(p) * (self.mutation_std * 1.4))
                    mutate_cell_genome(tmp_cell, rng_std=0.14)
                dna = tmp_cell.temperament_dna.detach().float().cpu().tolist()
                _, arch = describe_temperament(dna)
                init_state = _clone_state_cpu(tmp_cell)
            mid = self.next_monster_id
            self.next_monster_id += 1
            self.total_born += 1
            pg_init = PlasticityGenome(
                gamma_trace=0.95 if planet_idx < 2 else (0.97 + 0.004 * min(planet_idx - 2, 5)),
                noise_sigma=0.020,
                lr_attn=self.adapt_lr * 1.4,
                lr_mlp=self.adapt_lr * 2.0,
                lr_ctrl=self.adapt_lr * 1.2,
                baldwin_beta=0.55,
            ).clamped()
            if not is_root:
                pg_init = mutate_plasticity_genome(pg_init, self.rng, scale=0.14)
            slot = MonsterSlot(
                slot_id=slot_id,
                monster_id=mid,
                generation=0,
                planet_idx=0 if is_root else planet_idx,
                specialty="mother_language" if is_root else p_spec.domain_id,
                parents=[],
                cell_state_cpu=init_state,
                innate_state_cpu={k: v.clone() for k, v in init_state.items()},
                temperament_dna=dna,
                plasticity_dna=pg_init.to_dict(),
                archetype=arch,
                atp_energy=1.35 if is_root else round(self.rng.uniform(0.85, 1.15), 3),
                is_root=is_root,
                fitness_ema=0.30 if is_root else 0.15,
            )
            self.slots.append(slot)
            self._emit_event(
                "birth",
                slot_id=slot_id,
                monster_id=mid,
                planet_idx=slot.planet_idx,
                planet_name=self.planets[slot.planet_idx].planet_name,
                archetype=arch,
                parents=[],
                note="Genesis seed from Base Organism" + (" (NCA Tissue)" if self._tissue_mode else ""),
            )

    def _mount_slot(self, slot: MonsterSlot) -> Optional[int]:
        """Mount a monster slot's CPU weights into the live GPU worker cell or NCA Tissue (~0.2ms!)."""
        if self._tissue_mode and self.organism.nca_tissue is not None:
            self.organism.nca_tissue.load_state_dict(
                {k: v.to(self.runtime.device) for k, v in slot.cell_state_cpu.items()}, strict=True
            )
            return None  # `forced_cell_idx=None` dispatches through the full K-cell NCA Tissue!
        if slot.is_root:
            self.organism.cells[0].load_state_dict(
                {k: v.to(self.runtime.device) for k, v in slot.cell_state_cpu.items()}, strict=True
            )
            return 0
        self.organism.cells[self._worker_idx].load_state_dict(
            {k: v.to(self.runtime.device) for k, v in slot.cell_state_cpu.items()}, strict=True
        )
        return self._worker_idx

    def _sample_planet_task(self, planet_idx: int) -> Tuple[ScientificSample, str]:
        """Draw a specialized task belonging to Planet `planet_idx` (including Neptune counterexamples!)."""
        p = self.planets[planet_idx]
        hub = self.universe.real_hub

        # Planet 8 (Neptune): Prioritize REAL Counterexamples caught earlier by Proof Guide!
        if p.is_adversarial and self.neptune_counterexamples and self.rng.random() < 0.65:
            ce_sample, ce_hint = self.rng.choice(self.neptune_counterexamples)
            return ce_sample, ce_hint

        if p.epoch == "language":
            lang_niche = p.domain_id if self.domain == "language" else None
            return self.universe.sample_one("language", self.rng, niche=lang_niche), ""

        # Specialized Math Planets: pull from that planet's exact real math pools or PoT axiom families!
        if hub is not None:
            avail_pools = [hub.math_pools[name] for name in p.math_pools if hub.math_pools.get(name)]
            if avail_pools and self.rng.random() < 0.55:
                pool = self.rng.choice(avail_pools)
                rec = self.rng.choice(pool)
                from soma.env.datasets import render_text_structure_32

                think = f"py: {rec.pot} -> {rec.answer}" if rec.pot else rec.steps[:220]
                img = render_text_structure_32(rec.question, accent_channel=0, size=self.organism.image_size)
                nxt = render_text_structure_32(rec.answer, accent_channel=1, size=self.organism.image_size)
                return (
                    ScientificSample(
                        epoch="math",
                        prompt=f"<MATH>{rec.question}|",
                        thinking_trace=think,
                        target_expr=rec.answer,
                        image=torch.from_numpy(img),
                        next_image=torch.from_numpy(nxt),
                        ood_x=[],
                        ood_y=[],
                        concept_tags=("math", p.domain_id, "first_principles"),
                        exact_label_target=rec.answer,
                        source_dataset=f"Planet-{p.planet_name}-{rec.category}",
                    ),
                    "",
                )
            if p.pot_templates and hasattr(hub, "_sample_procedural_pot_math"):
                tpl = self.rng.choice(p.pot_templates)
                return hub._sample_procedural_pot_math(self.rng, forced_template=tpl), ""

        return self.universe.sample_one("math", self.rng), ""

    @torch.no_grad()
    def _evaluate_slot_on_planet(
        self,
        slot: MonsterSlot,
        planet_idx: int,
        num_trials: int = 2,
        max_new_tokens: int = 64,
        run_isomorphic: bool = True,
    ) -> Dict[str, Any]:
        """Evaluate a monster slot with First-Principles Formal Proof Guide + Isomorphic Anti-Memorization Test."""
        cell_idx = self._mount_slot(slot)
        p = self.planets[planet_idx]
        self.organism.eval()

        proof_scores: List[float] = []
        fp_scores: List[float] = []
        iso_scores: List[float] = []
        dpo_pairs: List[Tuple[ScientificSample, str, str]] = []
        ce_items: List[Tuple[ScientificSample, str]] = []
        last_think = ""
        last_ans = ""
        last_diag = ""
        last_utt = ""
        solved_now: List[str] = []

        for _ in range(max(1, num_trials)):
            sample, _ = self._sample_planet_task(planet_idx)
            # Use batched GPU parallel rollouts when rollouts_per_trial > 1 -> uncovers TRUE on-policy (winner, loser) DPO pairs!
            if self.rollouts_per_trial > 1:
                temps = [0.0] + [round(0.25 + 0.45 * i / max(self.rollouts_per_trial - 1, 1), 3) for i in range(1, self.rollouts_per_trial)]
                rollouts = self.organism.generate_batch_rollouts(
                    image=sample.image,
                    prompt=sample.prompt,
                    tokenizer=self.tokenizer,
                    num_rollouts=self.rollouts_per_trial,
                    max_new_tokens=max_new_tokens,
                    loops=self.loops,
                    temps=temps,
                    forced_cell_idx=cell_idx,
                )
            else:
                rollouts = [
                    self.organism.generate_with_reasoning(
                        image=sample.image,
                        prompt=sample.prompt,
                        tokenizer=self.tokenizer,
                        max_new_tokens=max_new_tokens,
                        loops=self.loops,
                        forced_cell_idx=cell_idx,
                        include_broca=False,
                        temperature=0.0,
                    )
                ]

            scored_r: List[Tuple[ProofDiagnosis, Dict[str, Any]]] = []
            for r_gen in rollouts:
                r_diag = verify_first_principles(
                    prompt=sample.prompt,
                    thinking=str(r_gen.get("thinking") or ""),
                    answer=str(r_gen.get("answer") or ""),
                    gold_answer=sample.target_expr,
                    epoch=p.epoch,
                )
                scored_r.append((r_diag, r_gen))
            scored_r.sort(key=lambda pair: (1 if pair[0].answer_equivalent else 0, pair[0].first_principles_score), reverse=True)
            diag, gen = scored_r[0]
            worst_diag, worst_gen = scored_r[-1]

            think_s = str(gen.get("thinking") or "")
            ans_s = str(gen.get("answer") or "")
            raw_s = str(gen.get("raw") or "")
            last_think = think_s
            last_ans = ans_s
            if gen.get("living_utterance"):
                last_utt = str(gen.get("living_utterance") or "")

            proof_scores.append(1.0 if diag.answer_equivalent else 0.0)
            fp_scores.append(diag.first_principles_score)
            last_diag = (
                f"OK [{diag.used_backend}] fp={diag.first_principles_score:.2f}"
                if diag.answer_equivalent and not diag.axiom_violations
                else f"ERR: {diag.counterexample_hint}"
            )

            if diag.answer_equivalent:
                solved_now.append(_sample_hash(sample))
                # If another rollout in the same batch failed -> TRUE on-policy Proof-Verified DPO pair!
                if (not worst_diag.answer_equivalent) and str(worst_gen.get("raw") or "").strip() != raw_s.strip():
                    dpo_pairs.append((sample, raw_s, str(worst_gen.get("raw") or "")))
                # First-Principles Anti-Memorization: test axiom-isomorphic perturbation with fresh numbers!
                if run_isomorphic and p.epoch == "math":
                    iso_s = generate_isomorphic_perturbation(sample, self.universe.real_hub, self.rng)
                    if iso_s is not None:
                        iso_gen = self.organism.generate_with_reasoning(
                            image=iso_s.image,
                            prompt=iso_s.prompt,
                            tokenizer=self.tokenizer,
                            max_new_tokens=max_new_tokens,
                            loops=self.loops,
                            forced_cell_idx=cell_idx,
                            include_broca=False,
                            temperature=0.0,
                        )
                        iso_diag = verify_first_principles(
                            prompt=iso_s.prompt,
                            thinking=str(iso_gen.get("thinking") or ""),
                            answer=str(iso_gen.get("answer") or ""),
                            gold_answer=iso_s.target_expr,
                            epoch="math",
                        )
                        iso_scores.append(iso_diag.first_principles_score)
                        if not iso_diag.answer_equivalent:
                            ce_items.append((iso_s, f"isomorphic_memorization_fail: {iso_diag.counterexample_hint}"))
            else:
                # Collect real Proof-Verified DPO preference pair (gold First-Principles trajectory vs failed output!)
                gold_raw = sample.full_target
                if raw_s.strip() and raw_s.strip() != gold_raw.strip():
                    dpo_pairs.append((sample, gold_raw, raw_s))
                else:
                    dpo_pairs.append((sample, gold_raw, f"<THINK>guess</THINK><ANS>{ans_s or '0'}</ANS>"))
                ce_items.append((sample, diag.counterexample_hint))

        mean_proof = sum(proof_scores) / max(len(proof_scores), 1)
        mean_fp = sum(fp_scores) / max(len(fp_scores), 1)
        mean_iso = (sum(iso_scores) / len(iso_scores)) if iso_scores else (0.5 * mean_fp)

        # Measure exact cross-entropy fitness on scaled planet validation batch (uses configurable batch_size!)
        eval_bsz = max(2, min(self.batch_size, 16))
        lang_niche = p.domain_id if (self.domain == "language" and p.epoch == "language") else None
        vb = self.universe.sample_batch(
            epoch=p.epoch,
            batch_size=eval_bsz,
            tokenizer=self.tokenizer,
            max_seq_len=min(self.organism.max_seq_len, 256),
            rng=self.rng,
            latent_steps=int(getattr(self.organism, "train_latent_steps", 0)),
            niche=lang_niche,
        )
        with autocast_context(self.runtime):
            vo = self.organism(
                vb["images"].to(self.runtime.device),
                vb["input_ids"].to(self.runtime.device),
                loops=self.loops,
                forced_cell_idx=cell_idx,
                prompt_lens=vb["prompt_lens"].to(self.runtime.device),
            )
            val_lm = float(
                F.cross_entropy(
                    vo.logits.float().reshape(-1, vo.logits.size(-1)),
                    vb["target_ids"].to(self.runtime.device).reshape(-1),
                    ignore_index=-100,
                ).item()
            )
        lm_fit = math.exp(-min(max(val_lm, 0.0), 10.0))
        combined_fit = round(0.45 * mean_fp + 0.25 * mean_iso + 0.30 * lm_fit, 4)

        return {
            "proof_score": mean_proof,
            "first_principles_score": mean_fp,
            "isomorphic_score": mean_iso,
            "lm_fitness": lm_fit,
            "combined_fitness": combined_fit,
            "solved_hashes": solved_now,
            "dpo_pairs": dpo_pairs,
            "counterexamples": ce_items,
            "last_thinking": last_think,
            "last_answer": last_ans,
            "last_diagnosis": last_diag,
            "living_utterance": last_utt,
        }

    def _encode_prompt_and_response(self, prompt: str, resp: str, max_len: int) -> Tuple[torch.Tensor, int]:
        p_ids = [t for t in self.tokenizer.encode(prompt, max_len=max_len - 24, add_bos=True, add_eos=False) if t != self.tokenizer.PAD_ID]
        lat_n = int(getattr(self.organism, "train_latent_steps", 0))
        lat_id = getattr(self.tokenizer, "latent_id", None)
        if lat_n > 0 and lat_id is not None:
            p_ids.extend([int(lat_id)] * lat_n)
        r_ids = [t for t in self.tokenizer.encode(resp, max_len=max(16, max_len - len(p_ids)), add_bos=False, add_eos=True) if t != self.tokenizer.PAD_ID]
        full = (p_ids + r_ids)[:max_len]
        return torch.tensor([full], dtype=torch.long, device=self.runtime.device), len(p_ids)

    def _seq_response_logprob(self, img: torch.Tensor, full_ids: torch.Tensor, p_len: int, cell_idx: Optional[int]) -> torch.Tensor:
        inp = full_ids[:, :-1]
        tgt = full_ids[:, 1:]
        out = self.organism(
            img.unsqueeze(0).to(self.runtime.device),
            inp,
            loops=self.loops,
            forced_cell_idx=cell_idx,
            prompt_lens=torch.tensor([p_len], dtype=torch.long, device=self.runtime.device),
        )
        log_p = F.log_softmax(out.logits.float(), dim=-1)
        tok_lp = log_p.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        pos = torch.arange(tgt.shape[1], device=tgt.device).unsqueeze(0)
        mask = ((pos >= max(p_len - 1, 0)) & (tgt != self.tokenizer.PAD_ID)).float()
        return (tok_lp * mask).sum() / mask.sum().clamp(min=1.0)

    def _proof_guided_dpo_adapt(
        self,
        cell_state: Dict[str, torch.Tensor],
        planet_idx: int,
        dpo_pairs: List[Tuple[ScientificSample, str, str]],
        counterexamples: List[Tuple[ScientificSample, str]],
        steps: int = 2,
    ) -> Tuple[Dict[str, torch.Tensor], float]:
        """
        Directed Proof-Verified DPO + Counterexample Adaptation (replaces blind unguided mutation!):
          - Freezes shared organism parameters and adapts ONLY the candidate monster cell!
          - Optimizes exact DPO loss `-log sigmoid(beta * ((log pi(y_w) - log pi_ref(y_w)) - (log pi(y_l) - log pi_ref(y_l))))`
            stabilized with First-Principles gold NLL (`+0.35 * NLL(y_w)`) and targeted Counterexample correction!
        """
        if self._tissue_mode and self.organism.nca_tissue is not None:
            worker: nn.Module = self.organism.nca_tissue
            eval_cidx: Optional[int] = None
        else:
            worker = self.organism.cells[self._worker_idx]
            eval_cidx = self._worker_idx
        worker.load_state_dict({k: v.to(self.runtime.device) for k, v in cell_state.items()}, strict=True)

        # Freeze everything except worker cell (or NCA tissue)!
        prev_reqs = [(p, p.requires_grad) for p in self.organism.parameters()]
        for p, _ in prev_reqs:
            p.requires_grad_(False)
        for p in worker.parameters():
            p.requires_grad_(True)

        opt = torch.optim.AdamW(worker.parameters(), lr=self.adapt_lr, weight_decay=0.01)
        max_len = min(self.organism.max_seq_len, 224)
        mean_loss = 0.0

        try:
            # Precompute frozen reference log-probs across ALL collected DPO pairs (up to 16 per generation!)
            ref_cache: List[Tuple[ScientificSample, torch.Tensor, int, torch.Tensor, int, float, float]] = []
            self.organism.eval()
            with torch.no_grad():
                for samp, win_txt, lose_txt in dpo_pairs[:16]:
                    w_ids, p_len = self._encode_prompt_and_response(samp.prompt, win_txt, max_len)
                    l_ids, _ = self._encode_prompt_and_response(samp.prompt, lose_txt, max_len)
                    if w_ids.shape[1] >= 4 and l_ids.shape[1] >= 4:
                        ref_w = float(self._seq_response_logprob(samp.image, w_ids, p_len, eval_cidx).item())
                        ref_l = float(self._seq_response_logprob(samp.image, l_ids, p_len, eval_cidx).item())
                        ref_cache.append((samp, w_ids, p_len, l_ids, p_len, ref_w, ref_l))

            self.organism.train()
            p_spec = self.planets[planet_idx]
            p_epoch = p_spec.epoch
            p_niche = p_spec.domain_id if (self.domain == "language" and p_epoch == "language") else None
            for step_i in range(max(1, steps)):
                opt.zero_grad(set_to_none=True)
                loss_acc = torch.zeros((), device=self.runtime.device)
                terms = 0

                # 1. Proof-Verified DPO term on verified (winner, loser) trajectories
                if ref_cache:
                    samp, w_ids, p_len, l_ids, _, ref_w, ref_l = ref_cache[step_i % len(ref_cache)]
                    with autocast_context(self.runtime):
                        pi_w = self._seq_response_logprob(samp.image, w_ids, p_len, eval_cidx)
                        pi_l = self._seq_response_logprob(samp.image, l_ids, p_len, eval_cidx)
                        margin = self.dpo_beta * ((pi_w - ref_w) - (pi_l - ref_l))
                        dpo_loss = -F.logsigmoid(margin) - 0.35 * pi_w
                    loss_acc = loss_acc + dpo_loss
                    terms += 1

                # 2. Counterexample-Guided Correction (if Proof Guide caught a concrete axiom violation!)
                if counterexamples:
                    ce_samp, ce_hint = counterexamples[step_i % len(counterexamples)]
                    ce_prompt = f"<ERR>{ce_hint[:48]}</ERR>{ce_samp.prompt}" if (ce_hint and step_i % 2 == 0) else ce_samp.prompt
                    ce_ids, ce_plen = self._encode_prompt_and_response(ce_prompt, ce_samp.full_target, max_len)
                    if ce_ids.shape[1] >= 4:
                        with autocast_context(self.runtime):
                            ce_lp = self._seq_response_logprob(ce_samp.image, ce_ids, ce_plen, eval_cidx)
                        loss_acc = loss_acc + (-ce_lp)
                        terms += 1

                # 3. Full H200-Scale Home-Planet Mini-Batch Grounding (uses configurable `self.batch_size`!)
                tb = self.universe.sample_batch(
                    epoch=p_epoch,
                    batch_size=self.batch_size,
                    tokenizer=self.tokenizer,
                    max_seq_len=max_len,
                    rng=self.rng,
                    latent_steps=int(getattr(self.organism, "train_latent_steps", 0)),
                    niche=p_niche,
                )
                with autocast_context(self.runtime):
                    out = self.organism(
                        tb["images"].to(self.runtime.device),
                        tb["input_ids"].to(self.runtime.device),
                        loops=self.loops,
                        forced_cell_idx=eval_cidx,
                        prompt_lens=tb["prompt_lens"].to(self.runtime.device),
                    )
                    lm = F.cross_entropy(
                        out.logits.reshape(-1, out.logits.size(-1)),
                        tb["target_ids"].to(self.runtime.device).reshape(-1),
                        ignore_index=-100,
                    )
                loss_acc = loss_acc + 0.50 * lm
                terms += 1

                total_l = loss_acc / max(terms, 1)
                total_l.backward()
                nn.utils.clip_grad_norm_(worker.parameters(), 1.0)
                opt.step()
                mean_loss += float(total_l.item())

            return _clone_state_cpu(worker), round(mean_loss / max(steps, 1), 4)
        finally:
            for p, req in prev_reqs:
                p.requires_grad_(req)

    def _consume_god_commands(self) -> None:
        """Process live interactive GOD commands sent from the 3D Solar-System Web Observatory!"""
        if not self.god_cmd_path.exists():
            return
        lines = self.god_cmd_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        if len(lines) <= self._god_cmd_offset:
            return
        for raw in lines[self._god_cmd_offset :]:
            self._god_cmd_offset += 1
            if not raw.strip():
                continue
            try:
                cmd = json.loads(raw)
            except Exception:
                continue
            action = str(cmd.get("action") or "").lower()
            slot_id = cmd.get("slot_id")
            if action in {"reward", "penalize"} and isinstance(slot_id, int) and 0 <= slot_id < len(self.slots):
                delta = 0.35 if action == "reward" else -0.35
                s = self.slots[slot_id]
                floor = 0.45 if s.is_root else 0.05
                s.atp_energy = round(max(floor, min(2.5, s.atp_energy + delta)), 3)
                if action == "reward" and hasattr(self.organism.fsq_bus, "set_god_contact"):
                    cur_g = float(self.organism.fsq_bus.god_contact_level.item())
                    self.organism.fsq_bus.set_god_contact(min(1.0, cur_g + 0.04))
                self._emit_event(
                    f"god_{action}",
                    slot_id=slot_id,
                    monster_id=s.monster_id,
                    planet_idx=s.planet_idx,
                    atp_energy=s.atp_energy,
                    note=f"GOD applied {delta:+.2f} ATP to Monster #{s.monster_id}",
                )
            elif action == "migrate" and isinstance(slot_id, int) and 0 <= slot_id < len(self.slots):
                dst = int(cmd.get("planet_idx", (self.slots[slot_id].planet_idx + 1) % len(self.planets))) % len(self.planets)
                s = self.slots[slot_id]
                if not s.is_root and s.planet_idx != dst:
                    src_p = s.planet_idx
                    s.planet_idx = dst
                    s.specialty = self.planets[dst].domain_id
                    self.total_migrations += 1
                    self._emit_event(
                        "migration",
                        slot_id=slot_id,
                        monster_id=s.monster_id,
                        from_planet=src_p,
                        to_planet=dst,
                        note=f"GOD migrated Monster #{s.monster_id}: {self.planets[src_p].planet_name} -> {self.planets[dst].planet_name}",
                    )

    def _update_planet_metrics(self, slot: MonsterSlot, ev: Dict[str, Any]) -> None:
        ps = self.planet_stats[slot.planet_idx]
        ps["trials"] += 1
        ps["proof_pass_ema"] = round(0.75 * ps["proof_pass_ema"] + 0.25 * ev["proof_score"], 4)
        ps["first_principles_ema"] = round(0.75 * ps["first_principles_ema"] + 0.25 * ev["first_principles_score"], 4)
        ps["isomorphic_ema"] = round(0.75 * ps["isomorphic_ema"] + 0.25 * ev["isomorphic_score"], 4)
        if ev["combined_fitness"] >= ps["champion_score"]:
            ps["champion_score"] = round(ev["combined_fitness"], 4)
            ps["champion_monster_id"] = slot.monster_id
        self.planet_stats[7]["counterexamples_queued"] = len(self.neptune_counterexamples)

    def _write_telemetry_snapshot(self) -> None:
        """Atomically write live cosmological telemetry for the 3D Solar-System Web Observatory."""
        lang_stage = getattr(self.organism.fsq_bus, "language_stage", "proto")
        god_lvl = float(getattr(self.organism.fsq_bus, "god_contact_level", torch.tensor(0.0)).item())
        mean_fit = sum(s.fitness_ema for s in self.slots) / max(len(self.slots), 1)
        mean_fp = sum(s.first_principles_score for s in self.slots) / max(len(self.slots), 1)
        mean_iso = sum(s.isomorphic_score for s in self.slots) / max(len(self.slots), 1)
        mean_gamma = sum(PlasticityGenome.from_dict(s.plasticity_dna).gamma_trace for s in self.slots) / max(len(self.slots), 1)
        mean_beta = sum(PlasticityGenome.from_dict(s.plasticity_dna).baldwin_beta for s in self.slots) / max(len(self.slots), 1)
        payload = {
            "version": "3.2",
            "mode": "live",
            "stage": "ecosystem",
            "evo_mode": self.evo_mode,
            "zero_bptt": self.evo_mode == "be3",
            "timestamp": round(time.time(), 3),
            "proof_backend": proof_backend_name(),
            "generation": self.generation,
            "batch_size": self.batch_size,
            "rollouts_per_trial": self.rollouts_per_trial,
            "es_pairs": self.es_pairs,
            "mean_gamma_trace": round(mean_gamma, 4),
            "mean_baldwin_beta": round(mean_beta, 4),
            "last_be3_reward": round(self.last_be3_reward, 4),
            "loops_credited": round(self.last_be3_loops_credited, 1),
            "num_planets": len(self.planets),
            "domain": self.domain,
            "nca_tissue_mode": self._tissue_mode,
            "num_slots": self.num_slots,
            "total_born": self.total_born,
            "total_died": self.total_died,
            "total_crossovers": self.total_crossovers,
            "total_migrations": self.total_migrations,
            "total_counterexamples": self.total_counterexamples,
            "language_stage": lang_stage,
            "god_contact_level": round(god_lvl, 3),
            "mean_fitness": round(mean_fit, 4),
            "mean_first_principles": round(mean_fp, 4),
            "mean_isomorphic": round(mean_iso, 4),
            "sun": {
                "name": "SOMA Language Mother (GOD Sun)",
                "params_1cell": self.organism.parameter_breakdown()["per_cell"],
                "language_stage": lang_stage,
                "god_contact_level": round(god_lvl, 3),
                "atp_energy": self.slots[0].atp_energy if self.slots else 1.0,
                "living_utterance": self.slots[0].living_utterance if self.slots else "",
            },
            "planets": [self.planet_stats[i] for i in range(len(self.planets))],
            "slots": [s.to_public_dict(self.planets) for s in self.slots],
            "fitness_history": self.fitness_history[-80:],
            "recent_events": self.recent_events[-40:],
        }
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(self.state_path)

    def _build_be3_pref_tensors(
        self,
        dpo_pairs: List[Tuple[ScientificSample, str, str]],
        max_len: int = 224,
        max_pairs: int = 4,
    ) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Pack SymPy Proof-Verified `(winner, loser)` trajectories into batched `(img, w_inp, w_tgt, plen, l_inp, l_tgt)` tensors."""
        out_batches: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        pad_id = self.tokenizer.PAD_ID
        for samp, win_txt, lose_txt in dpo_pairs[:max_pairs]:
            w_full, p_len = self._encode_prompt_and_response(samp.prompt, win_txt, max_len)
            l_full, _ = self._encode_prompt_and_response(samp.prompt, lose_txt, max_len)
            if w_full.shape[1] < 4 or l_full.shape[1] < 4:
                continue
            w_inp = w_full[:, :-1].cpu()
            w_tgt_raw = w_full[:, 1:].cpu()
            pos_w = torch.arange(w_tgt_raw.shape[1]).unsqueeze(0)
            w_tgt = torch.where((pos_w >= max(p_len - 1, 0)) & (w_tgt_raw != pad_id), w_tgt_raw, torch.full_like(w_tgt_raw, -100))

            l_inp = l_full[:, :-1].cpu()
            l_tgt_raw = l_full[:, 1:].cpu()
            pos_l = torch.arange(l_tgt_raw.shape[1]).unsqueeze(0)
            l_tgt = torch.where((pos_l >= max(p_len - 1, 0)) & (l_tgt_raw != pad_id), l_tgt_raw, torch.full_like(l_tgt_raw, -100))

            img_b = samp.image.unsqueeze(0).cpu()
            plen_b = torch.tensor([p_len], dtype=torch.long)
            out_batches.append((img_b, w_inp, w_tgt, plen_b, l_inp, l_tgt))
        return out_batches

    def step_generation(
        self,
        eval_trials: int = 2,
        dpo_steps: int = 2,
        max_new_tokens: int = 64,
        eval_slots_per_gen: int = 3,
    ) -> Dict[str, Any]:
        """Execute ONE complete evolutionary generation across the 8-Planet x K-Slot Solar System!"""
        self.generation += 1
        self._consume_god_commands()

        # Ramp GOD language contact smoothly across generations
        if hasattr(self.organism.fsq_bus, "set_god_contact"):
            cur_g = float(self.organism.fsq_bus.god_contact_level.item())
            self.organism.fsq_bus.set_god_contact(min(1.0, max(cur_g, min(1.0, self.generation / 25.0))))

        # 1. Age every living monster & apply basal ATP metabolism
        for s in self.slots:
            s.age_gens += 1
            floor = 0.45 if s.is_root else 0.05
            s.atp_energy = round(max(floor, s.atp_energy - (0.04 if not s.is_root else 0.01)), 3)

        # 2. Evaluate rotating active slots with Formal Proof Guide + Isomorphic Perturbation
        n_eval = max(2, min(eval_slots_per_gen, len(self.slots)))
        eval_idxs = [((self.generation * n_eval + k) % len(self.slots)) for k in range(n_eval)]
        # Strictly partition Proof preference pairs & counterexamples by planet epoch (never mix Lang into Math!)
        dpo_by_epoch: Dict[str, List[Tuple[ScientificSample, str, str]]] = {"language": [], "math": []}
        ce_by_epoch: Dict[str, List[Tuple[ScientificSample, str]]] = {"language": [], "math": []}

        for idx in eval_idxs:
            slot = self.slots[idx]
            p_ep = self.planets[slot.planet_idx].epoch
            ev = self._evaluate_slot_on_planet(
                slot,
                planet_idx=slot.planet_idx,
                num_trials=eval_trials,
                max_new_tokens=max_new_tokens,
                run_isomorphic=True,
            )
            slot.proof_score = ev["proof_score"]
            slot.first_principles_score = ev["first_principles_score"]
            slot.isomorphic_score = ev["isomorphic_score"]
            slot.fitness_ema = round(0.65 * slot.fitness_ema + 0.35 * ev["combined_fitness"], 4)
            p_dom = self.planets[slot.planet_idx].domain_id
            slot.planet_scores[p_dom] = max(slot.planet_scores.get(p_dom, 0.0), ev["combined_fitness"])
            slot.last_thinking = ev["last_thinking"]
            slot.last_answer = ev["last_answer"]
            slot.last_diagnosis = ev["last_diagnosis"]
            if ev["living_utterance"]:
                slot.living_utterance = ev["living_utterance"]
            for h in ev["solved_hashes"]:
                if h not in slot.verified_hashes:
                    slot.verified_hashes.append(h)

            # Earn ATP proportional to First-Principles Proof + Isomorphic generalization!
            atp_gain = 0.06 + 0.30 * ev["first_principles_score"] + 0.25 * ev["isomorphic_score"]
            slot.atp_energy = round(min(2.5, slot.atp_energy + atp_gain), 3)
            self._update_planet_metrics(slot, ev)

            dpo_by_epoch.setdefault(p_ep, []).extend(ev["dpo_pairs"])
            for ce_samp, ce_hint in ev["counterexamples"]:
                ce_by_epoch.setdefault(p_ep, []).append((ce_samp, ce_hint))
                if p_ep == "math" or self.domain == "language":
                    self.neptune_counterexamples.append((ce_samp, ce_hint))
                    self.neptune_counterexamples = self.neptune_counterexamples[-64:]
                self.total_counterexamples += 1
                self._emit_event(
                    "counterexample",
                    slot_id=slot.slot_id,
                    monster_id=slot.monster_id,
                    from_planet=slot.planet_idx,
                    to_planet=7,
                    hint=ce_hint[:96],
                    note=f"Proof Guide sent counterexample from {self.planets[slot.planet_idx].planet_name} -> Neptune",
                )

        # 3. Sexual Crossover (Baldwinian Assimilation or TIES) + Lifetime Adaptation (100% Backprop-Free B-E3 / Hybrid / DPO)!
        ranked = sorted(self.slots, key=lambda s: s.fitness_ema + 0.15 * s.atp_energy, reverse=True)
        parent_a = ranked[0]
        # Prefer second parent from a DIFFERENT planet to maximize hybrid vigor!
        diff_planet = [s for s in ranked[1:] if s.planet_idx != parent_a.planet_idx]
        parent_b = diff_planet[0] if diff_planet else ranked[min(1, len(ranked) - 1)]

        # Target planet: prefer under-represented planet or parent_b's planet
        target_planet = parent_b.planet_idx if parent_b.planet_idx != 0 else self.rng.randint(1, len(self.planets) - 1)
        target_ep = self.planets[target_planet].epoch
        target_niche = self.planets[target_planet].domain_id if (self.domain == "language" and target_ep == "language") else None
        matched_dpo = dpo_by_epoch.get(target_ep) or (dpo_by_epoch["math"] + dpo_by_epoch["language"])
        matched_ce = ce_by_epoch.get(target_ep) or (self.neptune_counterexamples[-4:] if (target_ep == "math" or self.domain == "language") else [])

        pg_a = PlasticityGenome.from_dict(parent_a.plasticity_dna)
        pg_b = PlasticityGenome.from_dict(parent_b.plasticity_dna)
        child_pg = crossover_plasticity_genome(pg_a, pg_b, alpha=0.58, rng=self.rng)

        if self.evo_mode in {"be3", "hybrid"}:
            # Pillar 3: Baldwinian Genetic Assimilation (partially inherits parents' lifetime-learned synaptic deltas!)
            innate_state = baldwin_assimilate_crossover(
                base_state=self.base_mother_state,
                innate_a=parent_a.innate_state_cpu if parent_a.innate_state_cpu is not None else parent_a.cell_state_cpu,
                learned_a=parent_a.cell_state_cpu,
                beta_a=pg_a.baldwin_beta,
                innate_b=parent_b.innate_state_cpu if parent_b.innate_state_cpu is not None else parent_b.cell_state_cpu,
                learned_b=parent_b.cell_state_cpu,
                beta_b=pg_b.baldwin_beta,
                alpha=0.58,
                mutation_std=self.mutation_std * 0.75,
                rng_seed=self.seed + self.generation * 31,
            )
            eff_be3_steps = self.be3_steps if self.be3_steps is not None else max(1, min(int(dpo_steps), 12))
            pref_tensors = self._build_be3_pref_tensors(matched_dpo, max_len=min(self.organism.max_seq_len, 224), max_pairs=4)
            # Pillars 1 + 2 + 4: 100% Backprop-Free B-E3 (for NCA Language Tissue OR Classic LoopedCell!)
            if self._tissue_mode and self.organism.nca_tissue is not None:
                child_state, be3_stats = run_be3_tissue_adaptation(
                    organism=self.organism,
                    tissue_state_cpu=innate_state,
                    innate_ref_state=innate_state,
                    pg=child_pg,
                    universe=self.universe,
                    tokenizer=self.tokenizer,
                    runtime=self.runtime,
                    planet_epoch=target_ep,
                    planet_niche=target_niche,
                    loops=self.loops,
                    steps=eff_be3_steps,
                    num_pairs=self.es_pairs,
                    mini_batch_size=max(2, min(self.batch_size // 8, 6)),
                    pref_tensors=pref_tensors,
                    rng=self.rng,
                    seed=self.seed + self.generation * 101,
                )
            else:
                child_state, be3_stats = run_be3_lifetime_adaptation(
                    organism=self.organism,
                    cell_idx=self._worker_idx,
                    cell_state_cpu=innate_state,
                    innate_ref_state=innate_state,
                    pg=child_pg,
                    universe=self.universe,
                    tokenizer=self.tokenizer,
                    runtime=self.runtime,
                    planet_epoch=target_ep,
                    loops=self.loops,
                    steps=eff_be3_steps,
                    num_pairs=self.es_pairs,
                    mini_batch_size=max(2, min(self.batch_size // 8, 6)),
                    pref_tensors=pref_tensors,
                    rng=self.rng,
                    seed=self.seed + self.generation * 101,
                )
            self.last_be3_reward = float(be3_stats["mean_reward"])
            self.last_be3_loops_credited = float(be3_stats["loops_credited"])
            dpo_loss = float(-be3_stats["mean_reward"])
            if self.evo_mode == "hybrid" and dpo_steps > 0:
                child_state, dpo_loss = self._proof_guided_dpo_adapt(
                    cell_state=child_state,
                    planet_idx=target_planet,
                    dpo_pairs=matched_dpo,
                    counterexamples=matched_ce,
                    steps=max(1, dpo_steps // 3),
                )
        else:
            innate_state = crossover_cell_states(
                base_state=self.base_mother_state,
                parent_a=parent_a.cell_state_cpu,
                parent_b=parent_b.cell_state_cpu,
                alpha=0.58,
                mutation_std=self.mutation_std,
                rng_seed=self.seed + self.generation * 31,
            )
            child_state, dpo_loss = self._proof_guided_dpo_adapt(
                cell_state=innate_state,
                planet_idx=target_planet,
                dpo_pairs=matched_dpo,
                counterexamples=matched_ce,
                steps=dpo_steps,
            )
        self.total_crossovers += 1

        # Mutate offspring's 4D Temperament DNA & morphology cleanly
        if self._tissue_mode:
            if "cell_temperament_dna" in child_state:
                t_dna = child_state["cell_temperament_dna"].float().clone()
                if t_dna.shape[0] > 1:
                    t_dna[1:].add_(torch.randn_like(t_dna[1:]) * 0.08).clamp_(0.15, 1.45)
                child_state["cell_temperament_dna"] = t_dna
                child_dna = [round(float(v), 3) for v in t_dna.mean(dim=0).tolist()]
            else:
                child_dna = [
                    round(max(0.15, min(1.45, 0.58 * a + 0.42 * b + self.rng.gauss(0.0, 0.06))), 3)
                    for a, b in zip(parent_a.temperament_dna, parent_b.temperament_dna)
                ]
            _, child_arch = describe_temperament(child_dna)
        else:
            tmp_cell = copy.deepcopy(self.organism.cells[self._worker_idx]).cpu()
            tmp_cell.load_state_dict(child_state, strict=True)
            mutate_cell_genome(tmp_cell, rng_std=0.12)
            child_state = _clone_state_cpu(tmp_cell)
            child_dna = tmp_cell.temperament_dna.detach().float().cpu().tolist()
            _, child_arch = describe_temperament(child_dna)

        # Pick replacement candidate slot (weakest / oldest / starving non-root monster!)
        non_root = [s for s in self.slots if not s.is_root]
        victim = min(
            non_root,
            key=lambda s: s.fitness_ema + 0.25 * s.atp_energy - (0.35 if s.age_gens >= self.max_slot_age else 0.0),
        )
        newborn_id = self.next_monster_id
        self.next_monster_id += 1
        candidate = MonsterSlot(
            slot_id=victim.slot_id,
            monster_id=newborn_id,
            generation=self.generation,
            planet_idx=target_planet,
            specialty=self.planets[target_planet].domain_id,
            parents=[parent_a.monster_id, parent_b.monster_id],
            cell_state_cpu=child_state,
            innate_state_cpu=innate_state,
            temperament_dna=child_dna,
            plasticity_dna=child_pg.to_dict(),
            archetype=child_arch,
            atp_energy=1.05,
            is_root=False,
        )
        newborn_trials = max(1, min(eval_trials, 3)) if eval_trials <= 1 else max(2, min(eval_trials, 3))
        c_ev = self._evaluate_slot_on_planet(
            candidate, planet_idx=target_planet, num_trials=newborn_trials, max_new_tokens=max_new_tokens, run_isomorphic=True
        )
        candidate.proof_score = c_ev["proof_score"]
        candidate.first_principles_score = c_ev["first_principles_score"]
        candidate.isomorphic_score = c_ev["isomorphic_score"]
        candidate.fitness_ema = c_ev["combined_fitness"]
        candidate.planet_scores[self.planets[target_planet].domain_id] = c_ev["combined_fitness"]
        candidate.last_thinking = c_ev["last_thinking"]
        candidate.last_answer = c_ev["last_answer"]
        candidate.last_diagnosis = c_ev["last_diagnosis"]
        candidate.living_utterance = c_ev["living_utterance"]
        candidate.verified_hashes = list(c_ev["solved_hashes"])

        # Verified Monotonic Ratchet + Natural Turnover:
        # Replace victim if offspring is fitter (or matches within tolerance while victim is starving/aged out!)
        ratchet_ok = (candidate.fitness_ema >= victim.fitness_ema * 0.95) or (victim.atp_energy <= 0.35) or (victim.age_gens >= self.max_slot_age)
        replaced = False
        if ratchet_ok:
            replaced = True
            self.total_died += 1
            self.total_born += 1
            self._emit_event(
                "death",
                slot_id=victim.slot_id,
                monster_id=victim.monster_id,
                planet_idx=victim.planet_idx,
                planet_name=self.planets[victim.planet_idx].planet_name,
                age_gens=victim.age_gens,
                fitness=victim.fitness_ema,
                note=f"Monster #{victim.monster_id} replaced in Slot {victim.slot_id} (fit={victim.fitness_ema:.3f} -> {candidate.fitness_ema:.3f})",
            )
            self.slots[victim.slot_id] = candidate
            self._update_planet_metrics(candidate, c_ev)
            self._emit_event(
                "birth",
                slot_id=candidate.slot_id,
                monster_id=candidate.monster_id,
                planet_idx=candidate.planet_idx,
                planet_name=self.planets[candidate.planet_idx].planet_name,
                parents=candidate.parents,
                archetype=candidate.archetype,
                fitness=candidate.fitness_ema,
                dpo_loss=dpo_loss,
                note=(
                    f"Monster #{candidate.monster_id} ({candidate.archetype}) born via #{parent_a.monster_id} x #{parent_b.monster_id} "
                    f"on {self.planets[target_planet].planet_name} (fit={candidate.fitness_ema:.3f})"
                ),
            )
        else:
            self._emit_event(
                "ratchet_reject",
                monster_id=candidate.monster_id,
                planet_idx=target_planet,
                fitness=candidate.fitness_ema,
                victim_fitness=victim.fitness_ema,
                note=f"Monotonic Ratchet rejected offspring #{candidate.monster_id} ({candidate.fitness_ema:.3f} < {victim.fitness_ema:.3f})",
            )

        # 4. Periodic Inter-Planet Island Migration!
        if (self.generation % self.migrate_every == 0) and non_root:
            migrant = max(non_root, key=lambda s: s.fitness_ema + 0.2 * s.temperament_dna[0])
            src_p = migrant.planet_idx
            # Migrate to a different planet to cross-pollinate First Principles!
            dst_choices = [i for i in range(1, len(self.planets)) if i != src_p]
            dst_p = self.rng.choice(dst_choices)
            migrant.planet_idx = dst_p
            migrant.specialty = self.planets[dst_p].domain_id
            self.total_migrations += 1
            self._emit_event(
                "migration",
                slot_id=migrant.slot_id,
                monster_id=migrant.monster_id,
                from_planet=src_p,
                to_planet=dst_p,
                from_name=self.planets[src_p].planet_name,
                to_name=self.planets[dst_p].planet_name,
                note=f"Monster #{migrant.monster_id} migrated {self.planets[src_p].planet_name} -> {self.planets[dst_p].planet_name}",
            )

        mean_fit = round(sum(s.fitness_ema for s in self.slots) / max(len(self.slots), 1), 4)
        mean_fp = round(sum(s.first_principles_score for s in self.slots) / max(len(self.slots), 1), 4)
        mean_iso = round(sum(s.isomorphic_score for s in self.slots) / max(len(self.slots), 1), 4)
        self.fitness_history.append(
            {
                "gen": self.generation,
                "mean_fitness": mean_fit,
                "mean_fp": mean_fp,
                "mean_iso": mean_iso,
                "born": self.total_born,
                "died": self.total_died,
            }
        )
        self._write_telemetry_snapshot()
        return {
            "generation": self.generation,
            "mean_fitness": mean_fit,
            "mean_fp": mean_fp,
            "mean_iso": mean_iso,
            "dpo_loss": dpo_loss,
            "replaced": replaced,
            "total_born": self.total_born,
            "total_died": self.total_died,
            "total_migrations": self.total_migrations,
        }

    def harvest_colony_organism(self) -> EvoOrganism:
        """
        Harvest the strongest evolved organism cleanly (<= 5M params, strictly reloadable!):
          - In NCA Tissue mode: TIES-merges the top 2 diverse planetary Tissue Champions (preserving Mother Cell 0!)
            directly into `organism.nca_tissue` (zero extra bloat!).
          - In Classic Colony mode: harvests Mother Root (Slot 0) + Top (max_cells - 1) diverse planetary Champions
            and recalibrates the Sparse Router.
        """
        if self._tissue_mode and self.organism.nca_tissue is not None:
            ranked_all = sorted(self.slots, key=lambda s: s.fitness_ema, reverse=True)
            champ_a = ranked_all[0]
            diff_p = [s for s in ranked_all[1:] if s.planet_idx != champ_a.planet_idx]
            if diff_p and diff_p[0].fitness_ema >= champ_a.fitness_ema * 0.85:
                merged = crossover_cell_states(
                    base_state=self.base_mother_state,
                    parent_a=champ_a.cell_state_cpu,
                    parent_b=diff_p[0].cell_state_cpu,
                    alpha=0.68,
                    mutation_std=0.0,
                )
            else:
                merged = {k: v.clone() for k, v in champ_a.cell_state_cpu.items()}

            # Per-Planet Daughter Specialist Grafting:
            # Combine ALL 8 planetary specialists into ONE unified 8-cell NCA Tissue by grafting each planet
            # p = 1..min(7, K-1)'s champion daughter slice (0.75 planet specialist + 0.25 shared trunk blend)!
            k_cells = int(self.organism.nca_tissue.num_tissue_cells)
            daughter_keys = (
                "d_norm_w", "d_w_gate", "d_w_up", "d_w_down",
                "d_in_down", "d_in_up", "d_out_gate", "d_persona",
            )
            cell_row_keys = ("morphogen_dna", "alive_bias", "cell_temperament_dna", "cell_atp")
            for p_idx in range(1, min(len(self.planets), k_cells)):
                p_cands = sorted(
                    [s for s in self.slots if s.planet_idx == p_idx],
                    key=lambda s: s.fitness_ema,
                    reverse=True,
                )
                if not p_cands or p_cands[0].fitness_ema < champ_a.fitness_ema * 0.70:
                    continue
                p_sd = p_cands[0].cell_state_cpu
                d_i = p_idx - 1
                for dk in daughter_keys:
                    if dk in merged and dk in p_sd and merged[dk].shape == p_sd[dk].shape and d_i < merged[dk].shape[0]:
                        merged[dk] = merged[dk].clone()
                        merged[dk][d_i] = (0.75 * p_sd[dk][d_i].float() + 0.25 * merged[dk][d_i].float()).to(merged[dk].dtype)
                for ck in cell_row_keys:
                    if ck in merged and ck in p_sd and merged[ck].shape == p_sd[ck].shape and p_idx < merged[ck].shape[0]:
                        merged[ck] = merged[ck].clone()
                        merged[ck][p_idx] = (0.75 * p_sd[ck][p_idx].float() + 0.25 * merged[ck][p_idx].float()).to(merged[ck].dtype)

            self.organism.nca_tissue.load_state_dict(
                {k: v.to(self.runtime.device) for k, v in merged.items()}, strict=True
            )
            save_organism_checkpoint(self.organism, self.run_dir, tokenizer=self.tokenizer, backup=False)
            self._write_telemetry_snapshot()
            return self.organism

        max_c = self.organism.max_cells
        root_slot = self.slots[0]
        # Select diverse champions across distinct planets first, then top overall fitness
        non_root = sorted([s for s in self.slots if not s.is_root], key=lambda s: s.fitness_ema, reverse=True)
        chosen: List[MonsterSlot] = [root_slot]
        seen_planets = {root_slot.planet_idx}
        for s in non_root:
            if len(chosen) >= max_c:
                break
            if s.planet_idx not in seen_planets:
                chosen.append(s)
                seen_planets.add(s.planet_idx)
        for s in non_root:
            if len(chosen) >= max_c:
                break
            if s not in chosen:
                chosen.append(s)

        new_cells = nn.ModuleList()
        template_cell = self.organism.cells[0]
        for idx, slot in enumerate(chosen):
            c = copy.deepcopy(template_cell).to(self.runtime.device)
            c.load_state_dict({k: v.to(self.runtime.device) for k, v in slot.cell_state_cpu.items()}, strict=True)
            c.specialty = slot.specialty
            c.generation = slot.generation
            with torch.no_grad():
                c.atp_energy.fill_(slot.atp_energy)
                c.fitness_ema.fill_(slot.fitness_ema)
            new_cells.append(c)
        self.organism.cells = new_cells

        # Align router head rows and calibrate Sparse Router cleanly so casual `<LANG>` chat (`hi`, `hello`)
        # routes strictly to Mother Language Cell 0 while `<MATH>` problems route to Super-Math Daughters!
        r_out = self.organism.router[-1]
        if isinstance(r_out, nn.Linear):
            with torch.no_grad():
                for c_i in range(1, len(new_cells)):
                    r_out.weight.data[c_i].copy_(r_out.weight.data[0] + 0.02 * torch.randn_like(r_out.weight.data[0]))
                    if r_out.bias is not None:
                        r_out.bias.data[c_i] = r_out.bias.data[0] - 0.10
        self._calibrate_harvested_router(chosen, steps=32)

        save_organism_checkpoint(self.organism, self.run_dir, tokenizer=self.tokenizer, backup=False)
        self._write_telemetry_snapshot()
        return self.organism

    def _calibrate_harvested_router(self, chosen_slots: List[MonsterSlot], steps: int = 40) -> None:
        """
        Fast (~0.5s) organic router-only calibration keeping ALL cell weights frozen!
        Trains `organism.router` purely on paired `language` vs `math` batches sampled directly from
        `self.universe` (ZERO hardcoded prompt lists!) with 50% visual modality dropout so the router
        learns true prompt semantics without taking image-color shortcuts.
        """
        n_c = self.organism.num_cells
        if n_c <= 1:
            return
        lang_indices = [i for i, sl in enumerate(chosen_slots) if self.planets[sl.planet_idx].epoch == "language"] or [0]
        math_indices = [i for i, sl in enumerate(chosen_slots) if self.planets[sl.planet_idx].epoch == "math"] or [n_c - 1]

        lang_tgt = torch.zeros(n_c, device=self.runtime.device, dtype=torch.float32)
        for cid in lang_indices:
            lang_tgt[cid] = 1.0 / float(len(lang_indices))
        math_tgt = torch.zeros(n_c, device=self.runtime.device, dtype=torch.float32)
        for cid in math_indices:
            math_tgt[cid] = 1.0 / float(len(math_indices))

        def _extract_route_feat(imgs_t: torch.Tensor, inp_t: torch.Tensor, plens_t: torch.Tensor) -> torch.Tensor:
            with torch.no_grad():
                vis, has_vis = self.organism._encode_retinal_tokens(imgs_t)
                jepa_cur = vis.mean(dim=1)
                base_txt = self.organism.token_emb(inp_t)
                h_byte = self.organism._run_shell_blocks(
                    self.organism.prelude, base_txt + self.organism.engram_ram(inp_t, base_txt), attn_mask=None
                )
                vm = (inp_t != 0)
                vm[:, 0] = True
                p_end_b = (plens_t.long() - 1).clamp(min=0, max=inp_t.shape[1] - 1)
                byte_pos = torch.arange(inp_t.shape[1], device=self.runtime.device).unsqueeze(0)
                pm = ((byte_pos <= p_end_b.unsqueeze(1)) & vm).to(h_byte.dtype).unsqueeze(-1)
                p_mean = (h_byte * pm).sum(dim=1) / pm.sum(dim=1).clamp(min=1.0)
                vis_rw = 0.25 * has_vis.to(h_byte.dtype).unsqueeze(-1)
                return (vis_rw * jepa_cur + (1.0 - vis_rw) * p_mean).detach()

        prev_reqs = [(p, p.requires_grad) for p in self.organism.parameters()]
        for p, _ in prev_reqs:
            p.requires_grad_(False)
        for p in self.organism.router.parameters():
            p.requires_grad_(True)

        opt_r = torch.optim.AdamW(self.organism.router.parameters(), lr=8.0e-3)
        self.organism.eval()
        self.organism.router.train()
        try:
            for _ in range(max(1, steps)):
                tb_l = self.universe.sample_batch(
                    epoch="language", batch_size=6, tokenizer=self.tokenizer,
                    max_seq_len=min(self.organism.max_seq_len, 160), rng=self.rng,
                )
                tb_m = self.universe.sample_batch(
                    epoch="math", batch_size=6, tokenizer=self.tokenizer,
                    max_seq_len=min(self.organism.max_seq_len, 160), rng=self.rng,
                )
                # 50% visual modality dropout prevents the router from taking synthetic-color shortcuts!
                img_l = tb_l["images"].to(self.runtime.device)
                img_m = tb_m["images"].to(self.runtime.device)
                img_l[::2] = 0.0
                img_m[::2] = 0.0

                rf_l = _extract_route_feat(img_l, tb_l["input_ids"].to(self.runtime.device), tb_l["prompt_lens"].to(self.runtime.device))
                rf_m = _extract_route_feat(img_m, tb_m["input_ids"].to(self.runtime.device), tb_m["prompt_lens"].to(self.runtime.device))

                rf_all = torch.cat([rf_l, rf_m], dim=0)
                tgt_all = torch.cat(
                    [lang_tgt.unsqueeze(0).expand(rf_l.shape[0], -1), math_tgt.unsqueeze(0).expand(rf_m.shape[0], -1)],
                    dim=0,
                )
                opt_r.zero_grad(set_to_none=True)
                logits_r = self.organism.router(rf_all)[:, :n_c].float()
                loss_r = -(tgt_all * F.log_softmax(logits_r, dim=-1)).sum(dim=-1).mean()
                loss_r.backward()
                opt_r.step()
        finally:
            for p, req in prev_reqs:
                p.requires_grad_(req)

    def evolve(
        self,
        generations: int = 20,
        eval_trials: int = 2,
        dpo_steps: int = 2,
        max_new_tokens: int = 64,
        eval_slots_per_gen: int = 3,
        save_every: int = 25,
    ) -> Dict[str, Any]:
        from soma.core.progress import LiveProgressBar

        start_gen = self.generation
        n_gens = max(1, generations)
        target_end = start_gen + n_gens
        mode_tag = (
            f"B-E3 100% BACKPROP-FREE (es_pairs={self.es_pairs}, loops={self.loops} ZERO-BPTT)"
            if self.evo_mode == "be3"
            else (f"HYBRID B-E3+DPO (es_pairs={self.es_pairs}, dpo={dpo_steps})" if self.evo_mode == "hybrid" else f"DPO (steps={dpo_steps})")
        )
        print(
            f"\n[SOMA v3.2 Proof-Guided Ecosystem] 8 Planets x {self.num_slots} Monster Slots | mode={mode_tag} "
            f"| gens={start_gen}->{target_end} | batch={self.batch_size} | rollouts/trial={self.rollouts_per_trial} "
            f"| proof={proof_backend_name()} | device={self.runtime.description}"
        )
        eco_bar = LiveProgressBar("ECOSYSTEM", total=n_gens, width=20, min_interval=0.25, log_every_non_tty=1, unit="gen")
        for step_k in range(1, n_gens + 1):
            st = self.step_generation(
                eval_trials=eval_trials,
                dpo_steps=dpo_steps,
                max_new_tokens=max_new_tokens,
                eval_slots_per_gen=eval_slots_per_gen,
            )
            adapt_lbl = f"be3={-st['dpo_loss']:.3f}" if self.evo_mode == "be3" else f"dpo={st['dpo_loss']:.3f}"
            eco_bar.update(
                step_k,
                info=(
                    f"gen={st['generation']}/{target_end} | fit={st['mean_fitness']:.4f} "
                    f"| fp={st['mean_fp']:.3f} | iso={st['mean_iso']:.3f} | {adapt_lbl} "
                    f"| born={st['total_born']} died={st['total_died']} mig={st['total_migrations']}"
                ),
                force=(step_k == 1 or step_k == n_gens or (save_every > 0 and step_k % save_every == 0)),
            )
            if save_every > 0 and (step_k % save_every == 0 or step_k == n_gens):
                self.save_ecosystem_checkpoint()
        eco_bar.close(keep_final=True)
        self.harvest_colony_organism()
        self.save_ecosystem_checkpoint()
        stats = self.organism.parameter_breakdown()
        print(
            f"\n[SOMA v3.1 Ecosystem Harvested] {stats['num_cells']} Champion Cells -> {stats['organism_total']:,} params "
            f"| saved to: {self.run_dir.resolve()}\n"
        )
        return {
            "generations": self.generation,
            "total_born": self.total_born,
            "total_died": self.total_died,
            "total_migrations": self.total_migrations,
            "total_crossovers": self.total_crossovers,
            "total_counterexamples": self.total_counterexamples,
            "harvested_cells": self.organism.num_cells,
            "harvested_params": stats["organism_total"],
            "state_path": str(self.state_path),
            "ckpt_path": str(self.ckpt_path),
        }
