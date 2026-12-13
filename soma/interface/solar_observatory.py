"""Real-Time 3D Solar-System Web Observatory Server for SOMA v3.1 (Zero external web deps!).

Serves an interactive Three.js 3D Solar-System visualization of the 8-Planet x 10-Slot Proof-Guided Ecosystem:
  - LIVE mode: streams real `ecosystem_state.json` & `ecosystem_events.jsonl` via SSE (`/api/stream`) while
    `python main.py ecosystem` runs on CUDA/CPU, and forwards browser GOD actions to `god_commands.jsonl`!
  - DEMO / SIMULATOR mode: runs a realistic built-in real-time evolutionary solar-system simulation whenever
    no active `ecosystem_state.json` exists yet (or `--demo` is passed), supporting Play/Pause/GOD actions!
"""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import random
import threading
import time
from typing import Any, Dict, List, Optional

from soma.core.genome import describe_temperament
from soma.env.proof_guide import proof_backend_name
from soma.training.ecosystem import SOLAR_PLANETS


_STATIC_HTML = Path(__file__).resolve().parent / "static" / "solar_observatory.html"


class _DemoSolarSimulator:
    """Interactive real-time physics/biology simulator used when `--demo` is enabled or no live run exists yet."""

    _UTTERANCES = {
        "proto": ("vok-thi · sai-du", "zoul-ra · thi-ka", "pel-nu · da-da", "shor-li · mi-ko"),
        "pidgin": ("solve x · step eq", "sum two · py ans", "area tri · base h", "check left · right"),
        "creole": ("given a*x+b=c -> isolate x", "compute total = rows * cols", "back-sub x into equation", "prove ratio a:b holds"),
        "english": ("Isolate x by subtracting b from both sides.", "Verify equality conservation via SymPy.", "Test isomorphic perturbation to rule out memorization.", "Confirm back-substitution gives zero residual."),
    }

    _SAMPLE_THOUGHTS = [
        ("py: total = 12 * 8; reserved = 3 * 8; ans = total - reserved -> 72", "72", "OK [sympy] fp=0.96 | isomorphic PASS"),
        ("3x + 7 = 28 => 3x = 21 => x = 7; check: 3(7)+7 = 28", "7", "OK [sympy] back_sub_ok(x=7) fp=1.00"),
        ("sq = 6**2 + 8**2; ans = int(sq**0.5) -> 10", "10", "OK [sympy] Pythagoras invariant fp=0.95"),
        ("2x + 4 = 10 => 2x = 14 => x = 7", "7", "ERR: step_2: equality_broken (2x+4=10 => 2x=14; sol [3] -> [7])"),
        ("py: ans = (12 * 4) // (12 + 4) -> 3", "3", "OK [sympy] combined rate fp=0.94"),
        ("py: ans = (9 * 8) // 2 -> 36", "36", "OK [sympy] combinatorics C(9,2) fp=0.98"),
    ]

    def __init__(self, num_slots: int = 10, seed: int = 42) -> None:
        self.rng = random.Random(seed)
        self.num_slots = num_slots
        self.paused = False
        self.lock = threading.Lock()
        self.generation = 1
        self.next_monster_id = 1
        self.total_born = 0
        self.total_died = 0
        self.total_crossovers = 0
        self.total_migrations = 0
        self.total_counterexamples = 0
        self.god_contact = 0.08
        self.last_tick = time.time()

        self.planets: List[Dict[str, Any]] = [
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
                "trials": 3,
                "proof_pass_ema": round(0.18 + 0.03 * (7 - p.index), 4),
                "first_principles_ema": round(0.22 + 0.02 * (7 - p.index), 4),
                "isomorphic_ema": 0.16,
                "champion_monster_id": None,
                "champion_score": 0.25,
                "counterexamples_queued": 2 if p.is_adversarial else 0,
            }
            for p in SOLAR_PLANETS
        ]

        self.slots: List[Dict[str, Any]] = []
        self.events: List[Dict[str, Any]] = []
        self.history: List[Dict[str, Any]] = []

        for sid in range(num_slots):
            p_idx = 0 if sid == 0 else (sid % len(SOLAR_PLANETS))
            dna = [round(self.rng.uniform(0.32, 0.92), 3) for _ in range(4)]
            _, arch = describe_temperament(dna)
            mid = self.next_monster_id
            self.next_monster_id += 1
            self.total_born += 1
            p = SOLAR_PLANETS[p_idx]
            th, ans, diag = self._SAMPLE_THOUGHTS[sid % len(self._SAMPLE_THOUGHTS)]
            self.slots.append(
                {
                    "slot_id": sid,
                    "monster_id": mid,
                    "generation": 0,
                    "planet_idx": p_idx,
                    "planet_name": p.planet_name,
                    "domain_id": p.domain_id,
                    "specialty": "mother_language" if sid == 0 else p.domain_id,
                    "parents": [],
                    "temperament_dna": dna,
                    "archetype": arch,
                    "atp_energy": 1.45 if sid == 0 else round(self.rng.uniform(0.75, 1.30), 3),
                    "age_gens": 0,
                    "is_root": sid == 0,
                    "proof_score": round(self.rng.uniform(0.20, 0.45), 4),
                    "first_principles_score": round(self.rng.uniform(0.25, 0.50), 4),
                    "isomorphic_score": round(self.rng.uniform(0.15, 0.40), 4),
                    "fitness_ema": round(0.35 if sid == 0 else self.rng.uniform(0.22, 0.42), 4),
                    "verified_count": self.rng.randint(2, 8),
                    "planet_scores": {p.domain_id: round(self.rng.uniform(0.25, 0.45), 4)},
                    "last_thinking": th,
                    "last_answer": ans,
                    "last_diagnosis": diag,
                    "living_utterance": self.rng.choice(self._UTTERANCES["proto"]),
                }
            )
            self.planets[p_idx]["champion_monster_id"] = mid

        self.events.append(
            {
                "ts": round(time.time(), 3),
                "gen": 1,
                "kind": "birth",
                "slot_id": 0,
                "monster_id": 1,
                "planet_idx": 0,
                "note": "Solar System Initialized: 8 Planets x 10 Monster Slots (First-Principles Proof Guide active)",
            }
        )
        self.history.append({"gen": 1, "mean_fitness": 0.31, "mean_fp": 0.34, "mean_iso": 0.25, "born": 10, "died": 0})

    def _stage(self) -> str:
        if self.god_contact < 0.15:
            return "proto"
        if self.god_contact < 0.45:
            return "pidgin"
        if self.god_contact < 0.80:
            return "creole"
        return "english"

    def maybe_step(self, min_interval: float = 1.6) -> None:
        with self.lock:
            now = time.time()
            if self.paused or (now - self.last_tick) < min_interval:
                return
            self.last_tick = now
            self.generation += 1
            self.god_contact = min(1.0, self.god_contact + 0.022)
            stage = self._stage()
            progress = 1.0 - math.exp(-self.generation / 28.0)

            # Update slots with realistic proof-guided progression
            for s in self.slots:
                s["age_gens"] += 1
                s["atp_energy"] = round(max(0.45 if s["is_root"] else 0.12, min(2.4, s["atp_energy"] + self.rng.uniform(-0.12, 0.16))), 3)
                target_fp = min(0.96, 0.28 + 0.62 * progress + self.rng.uniform(-0.08, 0.08))
                target_iso = min(0.93, 0.18 + 0.66 * progress + self.rng.uniform(-0.08, 0.08))
                s["first_principles_score"] = round(0.70 * s["first_principles_score"] + 0.30 * max(0.05, target_fp), 4)
                s["isomorphic_score"] = round(0.70 * s["isomorphic_score"] + 0.30 * max(0.05, target_iso), 4)
                s["proof_score"] = round(min(1.0, 0.55 * s["first_principles_score"] + 0.45 * s["isomorphic_score"]), 4)
                s["fitness_ema"] = round(0.65 * s["fitness_ema"] + 0.35 * (0.55 * s["first_principles_score"] + 0.45 * s["isomorphic_score"]), 4)
                s["living_utterance"] = self.rng.choice(self._UTTERANCES[stage])

                ps = self.planets[s["planet_idx"]]
                ps["trials"] += 1
                ps["proof_pass_ema"] = round(0.80 * ps["proof_pass_ema"] + 0.20 * s["proof_score"], 4)
                ps["first_principles_ema"] = round(0.80 * ps["first_principles_ema"] + 0.20 * s["first_principles_score"], 4)
                ps["isomorphic_ema"] = round(0.80 * ps["isomorphic_ema"] + 0.20 * s["isomorphic_score"], 4)
                if s["fitness_ema"] >= ps["champion_score"]:
                    ps["champion_score"] = s["fitness_ema"]
                    ps["champion_monster_id"] = s["monster_id"]

            # Birth/Death turnover via Sexual Crossover + Counterexample guidance
            non_root = [s for s in self.slots if not s["is_root"]]
            parents = sorted(self.slots, key=lambda x: x["fitness_ema"], reverse=True)
            pa, pb = parents[0], parents[min(2, len(parents) - 1)]
            victim = min(non_root, key=lambda x: x["fitness_ema"] + 0.2 * x["atp_energy"] - (0.3 if x["age_gens"] > 10 else 0.0))

            if self.generation % 2 == 0:
                self.total_died += 1
                self.total_born += 1
                self.total_crossovers += 1
                old_id = victim["monster_id"]
                old_p = victim["planet_idx"]
                new_id = self.next_monster_id
                self.next_monster_id += 1
                dst_p = self.rng.randint(1, len(SOLAR_PLANETS) - 1)
                new_dna = [round(max(0.15, min(1.4, 0.5 * (pa["temperament_dna"][k] + pb["temperament_dna"][k]) + self.rng.uniform(-0.14, 0.14))), 3) for k in range(4)]
                _, new_arch = describe_temperament(new_dna)
                th, ans, diag = self.rng.choice(self._SAMPLE_THOUGHTS)
                self.events.append(
                    {
                        "ts": round(now, 3),
                        "gen": self.generation,
                        "kind": "death",
                        "slot_id": victim["slot_id"],
                        "monster_id": old_id,
                        "planet_idx": old_p,
                        "note": f"Monster #{old_id} retired from Slot {victim['slot_id']} on {SOLAR_PLANETS[old_p].planet_name}",
                    }
                )
                victim.update(
                    {
                        "monster_id": new_id,
                        "generation": self.generation,
                        "planet_idx": dst_p,
                        "planet_name": SOLAR_PLANETS[dst_p].planet_name,
                        "domain_id": SOLAR_PLANETS[dst_p].domain_id,
                        "specialty": SOLAR_PLANETS[dst_p].domain_id,
                        "parents": [pa["monster_id"], pb["monster_id"]],
                        "temperament_dna": new_dna,
                        "archetype": new_arch,
                        "atp_energy": 1.15,
                        "age_gens": 0,
                        "fitness_ema": round(min(0.97, max(pa["fitness_ema"], pb["fitness_ema"]) * self.rng.uniform(0.96, 1.05)), 4),
                        "verified_count": max(3, int(pa["verified_count"]) + 1),
                        "last_thinking": th,
                        "last_answer": ans,
                        "last_diagnosis": diag,
                        "living_utterance": self.rng.choice(self._UTTERANCES[stage]),
                    }
                )
                self.events.append(
                    {
                        "ts": round(now, 3),
                        "gen": self.generation,
                        "kind": "birth",
                        "slot_id": victim["slot_id"],
                        "monster_id": new_id,
                        "planet_idx": dst_p,
                        "parents": [pa["monster_id"], pb["monster_id"]],
                        "archetype": new_arch,
                        "note": f"Monster #{new_id} ({new_arch}) born via #{pa['monster_id']} x #{pb['monster_id']} on {SOLAR_PLANETS[dst_p].planet_name}",
                    }
                )

            # Periodic inter-planet migration
            if self.generation % 3 == 0:
                mig = self.rng.choice(non_root)
                src_p = mig["planet_idx"]
                dst_p = self.rng.choice([i for i in range(1, len(SOLAR_PLANETS)) if i != src_p])
                mig["planet_idx"] = dst_p
                mig["planet_name"] = SOLAR_PLANETS[dst_p].planet_name
                mig["domain_id"] = SOLAR_PLANETS[dst_p].domain_id
                mig["specialty"] = SOLAR_PLANETS[dst_p].domain_id
                self.total_migrations += 1
                self.events.append(
                    {
                        "ts": round(now, 3),
                        "gen": self.generation,
                        "kind": "migration",
                        "slot_id": mig["slot_id"],
                        "monster_id": mig["monster_id"],
                        "from_planet": src_p,
                        "to_planet": dst_p,
                        "note": f"Monster #{mig['monster_id']} migrated {SOLAR_PLANETS[src_p].planet_name} -> {SOLAR_PLANETS[dst_p].planet_name}",
                    }
                )

            # Periodic Proof Counterexample firing toward Neptune (Planet 8)
            if self.generation % 3 == 1:
                src_s = self.rng.choice(non_root)
                self.total_counterexamples += 1
                self.planets[7]["counterexamples_queued"] = min(64, int(self.planets[7]["counterexamples_queued"]) + 1)
                ce_hint = self.rng.choice(
                    [
                        "step_2: equality_broken (2x+4=10 => 2x=14)",
                        "back_substitution_failed (3*7+5=26 != 20)",
                        "isomorphic_memorization_fail on perturbed linear_eq",
                        "boundary_violation: negative_quantity (-12)",
                    ]
                )
                src_s["last_diagnosis"] = f"ERR: {ce_hint}"
                self.events.append(
                    {
                        "ts": round(now, 3),
                        "gen": self.generation,
                        "kind": "counterexample",
                        "slot_id": src_s["slot_id"],
                        "monster_id": src_s["monster_id"],
                        "from_planet": src_s["planet_idx"],
                        "to_planet": 7,
                        "hint": ce_hint,
                        "note": f"Proof Guide caught [{ce_hint[:42]}] on {SOLAR_PLANETS[src_s['planet_idx']].planet_name} -> Neptune",
                    }
                )

            mean_fit = round(sum(s["fitness_ema"] for s in self.slots) / len(self.slots), 4)
            mean_fp = round(sum(s["first_principles_score"] for s in self.slots) / len(self.slots), 4)
            mean_iso = round(sum(s["isomorphic_score"] for s in self.slots) / len(self.slots), 4)
            self.history.append(
                {
                    "gen": self.generation,
                    "mean_fitness": mean_fit,
                    "mean_fp": mean_fp,
                    "mean_iso": mean_iso,
                    "born": self.total_born,
                    "died": self.total_died,
                }
            )
            self.history = self.history[-80:]
            self.events = self.events[-80:]

    def apply_god_action(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        with self.lock:
            action = str(payload.get("action") or "").lower()
            now = round(time.time(), 3)
            if action == "toggle_pause":
                self.paused = not self.paused
                return {"ok": True, "paused": self.paused}
            slot_id = int(payload.get("slot_id", 0))
            slot_id = max(0, min(len(self.slots) - 1, slot_id))
            s = self.slots[slot_id]
            if action in {"reward", "penalize"}:
                delta = 0.40 if action == "reward" else -0.40
                floor = 0.45 if s["is_root"] else 0.08
                s["atp_energy"] = round(max(floor, min(2.5, s["atp_energy"] + delta)), 3)
                if action == "reward":
                    self.god_contact = min(1.0, self.god_contact + 0.08)
                self.events.append(
                    {
                        "ts": now,
                        "gen": self.generation,
                        "kind": f"god_{action}",
                        "slot_id": slot_id,
                        "monster_id": s["monster_id"],
                        "planet_idx": s["planet_idx"],
                        "note": f"GOD applied {delta:+.2f} ATP to Monster #{s['monster_id']} on {s['planet_name']}",
                    }
                )
                return {"ok": True, "atp_energy": s["atp_energy"]}
            if action == "migrate":
                dst = int(payload.get("planet_idx", (s["planet_idx"] + 1) % len(SOLAR_PLANETS))) % len(SOLAR_PLANETS)
                if not s["is_root"] and dst != s["planet_idx"]:
                    src_p = s["planet_idx"]
                    s["planet_idx"] = dst
                    s["planet_name"] = SOLAR_PLANETS[dst].planet_name
                    s["domain_id"] = SOLAR_PLANETS[dst].domain_id
                    s["specialty"] = SOLAR_PLANETS[dst].domain_id
                    self.total_migrations += 1
                    self.events.append(
                        {
                            "ts": now,
                            "gen": self.generation,
                            "kind": "migration",
                            "slot_id": slot_id,
                            "monster_id": s["monster_id"],
                            "from_planet": src_p,
                            "to_planet": dst,
                            "note": f"GOD migrated Monster #{s['monster_id']}: {SOLAR_PLANETS[src_p].planet_name} -> {SOLAR_PLANETS[dst].planet_name}",
                        }
                    )
                return {"ok": True, "planet_idx": s["planet_idx"]}
            if action == "inject_counterexample":
                self.total_counterexamples += 1
                self.planets[7]["counterexamples_queued"] = min(64, int(self.planets[7]["counterexamples_queued"]) + 1)
                self.events.append(
                    {
                        "ts": now,
                        "gen": self.generation,
                        "kind": "counterexample",
                        "slot_id": slot_id,
                        "monster_id": s["monster_id"],
                        "from_planet": s["planet_idx"],
                        "to_planet": 7,
                        "hint": "GOD injected adversarial First-Principles counterexample",
                        "note": f"GOD fired adversarial counterexample from {s['planet_name']} -> Neptune!",
                    }
                )
                return {"ok": True}
            return {"ok": False, "error": f"unknown action '{action}'"}

    def get_state(self) -> Dict[str, Any]:
        self.maybe_step()
        with self.lock:
            stage = self._stage()
            mean_fit = round(sum(s["fitness_ema"] for s in self.slots) / len(self.slots), 4)
            mean_fp = round(sum(s["first_principles_score"] for s in self.slots) / len(self.slots), 4)
            mean_iso = round(sum(s["isomorphic_score"] for s in self.slots) / len(self.slots), 4)
            return {
                "version": "3.1",
                "mode": "demo_sim",
                "paused": self.paused,
                "timestamp": round(time.time(), 3),
                "proof_backend": proof_backend_name(),
                "generation": self.generation,
                "num_planets": len(SOLAR_PLANETS),
                "num_slots": self.num_slots,
                "total_born": self.total_born,
                "total_died": self.total_died,
                "total_crossovers": self.total_crossovers,
                "total_migrations": self.total_migrations,
                "total_counterexamples": self.total_counterexamples,
                "language_stage": stage,
                "god_contact_level": round(self.god_contact, 3),
                "mean_fitness": mean_fit,
                "mean_first_principles": mean_fp,
                "mean_isomorphic": mean_iso,
                "sun": {
                    "name": "SOMA Language Mother (GOD Sun)",
                    "params_1cell": 744385,
                    "language_stage": stage,
                    "god_contact_level": round(self.god_contact, 3),
                    "atp_energy": self.slots[0]["atp_energy"],
                    "living_utterance": self.slots[0]["living_utterance"],
                },
                "planets": self.planets,
                "slots": self.slots,
                "fitness_history": self.history[-80:],
                "recent_events": self.events[-40:],
            }


class SolarObservatoryServer:
    """Thread-safe HTTP + SSE server exposing the 3D Solar-System Web Observatory."""

    def __init__(
        self,
        run_dir: Optional[Path] = None,
        host: str = "127.0.0.1",
        port: int = 8080,
        demo_mode: bool = False,
    ) -> None:
        self.run_dir = run_dir
        self.host = host
        self.port = int(port)
        self.demo_mode = bool(demo_mode)
        self.demo_sim = _DemoSolarSimulator(num_slots=10)
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def _read_current_state(self) -> Dict[str, Any]:
        if (not self.demo_mode) and self.run_dir is not None:
            st_path = self.run_dir / "ecosystem_state.json"
            if st_path.exists():
                try:
                    return json.loads(st_path.read_text(encoding="utf-8"))
                except Exception:
                    pass
        return self.demo_sim.get_state()

    def _handle_god_action(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if (not self.demo_mode) and self.run_dir is not None and (self.run_dir / "ecosystem_state.json").exists():
            cmd_path = self.run_dir / "god_commands.jsonl"
            self.run_dir.mkdir(parents=True, exist_ok=True)
            with cmd_path.open("a", encoding="utf-8") as fout:
                fout.write(json.dumps({"ts": round(time.time(), 3), **payload}, ensure_ascii=True) + "\n")
            return {"ok": True, "queued_live": True}
        return self.demo_sim.apply_god_action(payload)

    def _build_handler(self):
        obs = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return  # Keep terminal logs clean during training!

            def _send_json(self, data: Dict[str, Any], code: int = 200) -> None:
                raw = json.dumps(data, ensure_ascii=True).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                if path in {"/", "/index.html"}:
                    html_bytes = _STATIC_HTML.read_bytes()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(html_bytes)))
                    self.end_headers()
                    self.wfile.write(html_bytes)
                    return

                if path == "/api/state":
                    self._send_json(obs._read_current_state())
                    return

                if path == "/api/stream":
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "keep-alive")
                    self.end_headers()
                    try:
                        for _ in range(3600):
                            st = obs._read_current_state()
                            msg = f"data: {json.dumps(st, ensure_ascii=True)}\n\n".encode("utf-8")
                            self.wfile.write(msg)
                            self.wfile.flush()
                            time.sleep(0.55)
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        return
                    return

                self.send_error(HTTPStatus.NOT_FOUND, "Not found")

            def do_POST(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                if path == "/api/god_action":
                    length = int(self.headers.get("Content-Length", "0") or "0")
                    body = self.rfile.read(min(length, 65536)) if length > 0 else b"{}"
                    try:
                        payload = json.loads(body.decode("utf-8", errors="ignore"))
                    except Exception:
                        payload = {}
                    res = obs._handle_god_action(payload if isinstance(payload, dict) else {})
                    self._send_json(res)
                    return
                self.send_error(HTTPStatus.NOT_FOUND, "Not found")

        return _Handler

    def start(self, background: bool = False) -> str:
        class _ReusableServer(ThreadingHTTPServer):
            allow_reuse_address = True

        handler = self._build_handler()
        requested_port = int(self.port)
        httpd: Optional[ThreadingHTTPServer] = None
        if requested_port == 0:
            httpd = _ReusableServer((self.host, 0), handler)
        else:
            candidates = [requested_port + offset for offset in range(25)] + [0]
            last_err: Optional[OSError] = None
            for cand_port in candidates:
                try:
                    httpd = _ReusableServer((self.host, cand_port), handler)
                    if cand_port != requested_port:
                        actual = int(httpd.server_address[1])
                        print(
                            f"  [SOMA Observatory] Port {requested_port} already in use -> auto-switched to port {actual}",
                            flush=True,
                        )
                    break
                except OSError as exc:
                    last_err = exc
                    continue
            if httpd is None:
                raise last_err if last_err is not None else OSError("Could not bind Solar Observatory HTTP port")

        self._httpd = httpd
        actual_port = int(self._httpd.server_address[1])
        self.port = actual_port
        url = f"http://{self.host}:{actual_port}"
        if background:
            self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
            self._thread.start()
            return url
        print(f"\n[SOMA v3.1 3D Solar-System Observatory] Live at: {url}")
        print(f"  Mode    : {'DEMO 3D SIMULATOR' if self.demo_mode else f'LIVE WATCH ({self.run_dir})'}")
        print("  Tip     : Drag to orbit 3D Solar System, scroll to zoom, click any Planet or Monster to inspect!")
        print("  Press Ctrl+C to stop.\n", flush=True)
        try:
            self._httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n[SOMA Observatory] Shutting down cleanly.")
        finally:
            self.stop()
        return url

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
