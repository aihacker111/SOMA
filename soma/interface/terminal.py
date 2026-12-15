"""Terminal chat: shows the thought first, then types the answer as it is generated."""

from __future__ import annotations

import sys
import time
from typing import Callable, Dict, List, Optional

from ..core import SOMAOrganism
from ..core.config import LoopTraceStep
from ..core.generation import THINK_MODES, Telemetry
from ..corpus.tokenizer import SingleDigitBPETokenizer
from .session import ChatSession, ChatSettings, MessageTooLong, Reply

CYAN, GREEN, YELLOW, MAGENTA = "\033[96m", "\033[92m", "\033[93m", "\033[95m"
DIM, BOLD, RESET = "\033[2m", "\033[1m", "\033[0m"


def _format_trace(trace: List[LoopTraceStep], eff_loops: float) -> str:
    shown = trace if len(trace) <= 5 else [trace[0], trace[1], trace[len(trace) // 2], trace[-1]]
    steps = " -> ".join(f"L{s.loop_idx}({s.state_delta:.2f})" for s in shown)
    return f"{steps}  [{len(trace)} loops, eff={eff_loops}]"


def _format_synapses(model: SOMAOrganism, affinity: Optional[List[List[float]]], top_k: int = 4) -> str:
    if affinity is None:
        return "(single cell)"
    neighbors, mask = model.neighbor_idx.tolist(), model.neighbor_mask.tolist()
    edges = [
        (weight, source, cell)
        for cell, row in enumerate(affinity)
        for weight, source, real in zip(row, neighbors[cell], mask[cell])
        if real
    ]
    return ", ".join(f"C{s}->C{c}({w:.2f})" for w, s, c in sorted(edges, reverse=True)[:top_k])


class ReplyPrinter:
    """Receives tokens and types them: header, then `Thinking`, then `SOMA Says`."""

    def __init__(self, session: ChatSession, type_delay: float) -> None:
        self.session = session
        self.type_delay = type_delay
        self._tok = session.tokenizer
        self._ids: List[int] = []
        self._shown = ""
        self._section: Optional[str] = None
        self._header_done = False
        self._thinking = False

    def on_token(self, token: int, telemetry: Telemetry) -> None:
        if not self._header_done and telemetry.loop_trace:
            self._print_header(telemetry)
        if token in (self._tok.THINK_ID, self._tok.END_THINK_ID):
            self._thinking = token == self._tok.THINK_ID
            self._ids, self._shown = [], ""
            return
        self._ids.append(token)
        # Decode the whole section again: a character split over several tokens appears once it is complete
        text = self._tok.decode(self._ids).lstrip().rstrip("�")
        new, self._shown = text[len(self._shown) :], text
        if new:
            self._open("think" if self._thinking else "answer")
            self._type(new)

    def _print_header(self, t: Telemetry) -> None:
        self._header_done = True
        s = self.session
        shares = " ".join(f"C{i}:{v:.0%}" for i, v in enumerate(t.alive_shares))
        rows = [
            ("Loops", f"{DIM}{_format_trace(t.loop_trace, t.eff_loops)}{RESET}"),
            ("Cells", f"{shares} | {MAGENTA}{_format_synapses(s.model, t.synaptic_affinity)}{RESET}"),
            (
                "Memory",
                f"{s.memorized_turns} older turns memorized | {len(s.window) // 2} in window | "
                f"write={t.surprise_lr:.2f} slots={t.slot_write:.2f}",
            ),
        ]
        if s.context:
            rows.append(("Context", f"{DIM}{s.context[:80]}{RESET}"))
        print(f"\n{CYAN}┌─ SOMA v5 | K={s.model.num_cells} | breadth={s.settings.breadth}{RESET}")
        for name, value in rows:
            print(f"{CYAN}│{RESET}  {name:9s}: {value}")
        sys.stdout.flush()

    def _open(self, section: str) -> None:
        if self._section == section:
            return
        if self._section is not None:
            sys.stdout.write(f"{RESET}\n")
        self._section = section
        label = f"{CYAN}│{RESET}  Thinking : {DIM}" if section == "think" else f"{GREEN}└─ SOMA Says :{RESET} {BOLD}"
        sys.stdout.write(label)

    def _type(self, text: str) -> None:
        for ch in text:
            if ch == "\n" and self._section == "think":
                ch = f"{RESET}\n{CYAN}│{RESET}             {DIM}"
            sys.stdout.write(ch)
            sys.stdout.flush()
            if self.type_delay > 0:
                time.sleep(self.type_delay)

    def finish(self, note: str = "") -> None:
        if self._section != "answer":
            self._open("answer")
            sys.stdout.write("...")
        sys.stdout.write(f"{RESET}{f' {DIM}[{note}]{RESET}' if note else ''}\n\n")
        sys.stdout.flush()


class TerminalChat:
    def __init__(self, session: ChatSession, type_delay: float = 0.012) -> None:
        self.session = session
        self.type_delay = type_delay
        self.commands: Dict[str, Callable[[str], None]] = {
            "/talk": self._cmd_talk,
            "/loops": lambda a: self._set_int("loops", a, 1, 128),
            "/breadth": lambda a: self._set_int("breadth", a, 1, 8),
            "/think": self._cmd_think,
            "/ctx": self._cmd_ctx,
            "/clear": self._cmd_clear,
            "/stats": self._cmd_stats,
            "/help": lambda a: self._help(),
        }

    @staticmethod
    def _note(text: str) -> None:
        print(f"  {YELLOW}{text}{RESET}")

    def _help(self) -> None:
        last = self.session.model.num_cells - 1
        print(
            f"  /talk <0..{last}|all>   /loops <n>   /breadth <n>   /think <auto|on|off>\n"
            "  /ctx <text|clear>   /clear   /stats   /help   /quit      Ctrl+C stops a reply"
        )

    def _set_int(self, name: str, arg: str, low: int, high: int) -> None:
        if not arg.isdigit():
            self._note(f"Usage: /{name} <{low}..{high}>")
            return
        setattr(self.session.settings, name, max(low, min(high, int(arg))))
        self._note(f"{name} = {getattr(self.session.settings, name)}")

    def _cmd_talk(self, arg: str) -> None:
        model = self.session.model
        if arg in ("", "all"):
            self.session.settings.forced_cell = None
            self._note("All cells vote.")
        elif arg.isdigit() and int(arg) < model.num_cells:
            self.session.settings.forced_cell = int(arg)
            self._note(f"Talking to C{arg} ({model.cell_labels[int(arg)]}) only.")
        else:
            self._note(f"Usage: /talk <0..{model.num_cells - 1}|all>")

    def _cmd_think(self, arg: str) -> None:
        if arg not in THINK_MODES:
            self._note("Usage: /think <auto|on|off>")
            return
        self.session.settings.think_mode = arg
        self._note(f"think = {arg}")

    def _cmd_ctx(self, arg: str) -> None:
        self.session.context = "" if arg.lower() == "clear" else arg
        self._note(f"Context set ({len(self.session.context)} characters)." if self.session.context else "Context cleared.")

    def _cmd_clear(self, arg: str) -> None:
        self.session.clear()
        self._note("Conversation and memory cleared.")

    def _cmd_stats(self, arg: str) -> None:
        s, m = self.session, self.session.model
        genes = [[round(v, 2) for v in row] for row in m.epigenetic_genes.tolist()]
        print(
            f"  {m.count_parameters():,} params | K={m.num_cells} {m.cell_labels}\n"
            f"  settings: {s.settings}\n"
            f"  memory: {s.memorized_turns} turns memorized, {len(s.window) // 2} in window\n"
            f"  alive={[round(v, 3) for v in m.cell_alive_ema.tolist()]} atp={[round(v, 2) for v in m.cell_atp.tolist()]}\n"
            f"  genes [lens, niche, diffusion, sync] = {genes}"
        )

    def answer(self, text: str) -> Optional[Reply]:
        printer = ReplyPrinter(self.session, self.type_delay)
        try:
            reply = self.session.reply(text, on_token=printer.on_token)
        except KeyboardInterrupt:
            printer.finish("stopped")
            return None
        except MessageTooLong as exc:
            self._note(str(exc))
            return None
        printer.finish("" if reply.generation.ended_naturally else "length limit")
        return reply

    def run(self) -> None:
        print(f"\n{BOLD}SOMA v5{RESET} | {self.session.model.count_parameters():,} params | {self.session.model.num_cells} cells")
        self._help()
        while True:
            cell = self.session.settings.forced_cell
            try:
                text = input(f"\n{BOLD}You{'' if cell is None else f' [C{cell}]'}> {RESET}").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nBye!")
                return
            if not text:
                continue
            if text.lower() in ("/quit", "/exit", "quit", "exit"):
                print("Bye!")
                return
            if text.startswith("/"):
                name, _, arg = text.partition(" ")
                self.commands.get(name.lower(), lambda a: self._note(f"Unknown command {name}. Try /help."))(arg.strip())
                continue
            self.answer(text)


def run_terminal_chat(
    model: SOMAOrganism, tokenizer: SingleDigitBPETokenizer, settings: ChatSettings, type_delay: float = 0.012
) -> None:
    TerminalChat(ChatSession(model, tokenizer, settings), type_delay).run()
