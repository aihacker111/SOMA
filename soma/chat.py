"""Streaming Multi-Turn ChatML Terminal UI for SOMA v4: live `<THINK>` trace, then the answer, typed as generated."""

from __future__ import annotations

import sys
import time
from typing import Any, Dict, List, Optional, Tuple

from .device import RuntimeDevice
from .model import SOMAOrganism
from .tokenizer import SingleDigitBPETokenizer

_CYAN = "\033[96m"
_GREEN = "\033[92m"
_YELLOW = "\033[93m"
_MAGENTA = "\033[95m"
_DIM = "\033[2m"
_BOLD = "\033[1m"
_RESET = "\033[0m"


def _format_top_synapses(model: SOMAOrganism, aff: Optional[List[List[float]]], top_k: int = 4) -> str:
    if aff is None or model.num_cells < 2:
        return "(single-cell embryo)"
    nb_idx = model.neighbor_idx.detach().cpu().tolist()
    nb_mask = model.neighbor_mask.detach().cpu().tolist()
    edges = []
    for k_i, row in enumerate(aff):
        for s_i, w in enumerate(row):
            if s_i < len(nb_mask[k_i]) and nb_mask[k_i][s_i]:
                edges.append((float(w), k_i, int(nb_idx[k_i][s_i])))
    edges.sort(reverse=True)
    return ", ".join(f"C{j}->C{i}({w:.2f})" for w, i, j in edges[:top_k])


def _format_loop_trace(traces: List[Any], eff_loops: Any) -> str:
    if len(traces) <= 6:
        return " -> ".join(f"L{s.loop_idx}(dH={s.state_delta:.2f})" for s in traces)
    a, b, c, d = traces[0], traces[1], traces[len(traces) // 2], traces[-1]
    return (
        f"L{a.loop_idx}(dH={a.state_delta:.2f}) -> L{b.loop_idx}(dH={b.state_delta:.2f}) -> ... -> "
        f"L{c.loop_idx}(dH={c.state_delta:.2f}) -> ... -> L{d.loop_idx}(dH={d.state_delta:.2f}) "
        f"[{len(traces)} loops, eff={eff_loops}]"
    )


class _StreamPrinter:
    """Types a reply live: telemetry header -> `Thinking` trace -> `SOMA Says`, one character at a time."""

    def __init__(self, model: SOMAOrganism, tokenizer: SingleDigitBPETokenizer, breadth: int, context: str, type_delay: float) -> None:
        self.model = model
        self.tok = tokenizer
        self.breadth = breadth
        self.context = context
        self.type_delay = max(0.0, float(type_delay))
        self.thinking = False
        self._header_done = False
        self._section: Optional[str] = None
        self._ids: Dict[str, List[int]] = {"think": [], "answer": []}
        self._shown: Dict[str, str] = {"think": "", "answer": ""}

    def text(self, section: str) -> str:
        return self._shown[section].strip()

    def on_token(self, tid: int, meta: Dict[str, Any]) -> None:
        if not self._header_done:
            self._print_header(meta)
        if tid == self.tok.THINK_ID:
            if not self._ids["answer"]:
                self.thinking = True
            return
        sec = "think" if self.thinking else "answer"
        self._ids[sec].append(tid)
        # Re-decode the whole section so multi-token UTF-8 characters only appear once they are complete.
        full = self.tok.decode(self._ids[sec], skip_special=True).lstrip()
        while full.endswith("\ufffd"):
            full = full[:-1]
        new = full[len(self._shown[sec]) :]
        if not new:
            return
        self._open(sec)
        self._shown[sec] = full
        self._type(new, sec)

    def _print_header(self, meta: Dict[str, Any]) -> None:
        self._header_done = True
        shares = ", ".join(f"C{i}:{v*100:.0f}%" for i, v in enumerate(meta.get("alive_shares") or [1.0]))
        print(f"\n{_CYAN}┌─ [SOMA v4 | Cortical Sheet K={self.model.num_cells} | Breadth={self.breadth}]{_RESET}")
        if self.context:
            print(f"{_CYAN}│{_RESET}  Grounded <CTX> : {_DIM}{self.context[:80]}{'...' if len(self.context) > 80 else ''}{_RESET}")
        print(f"{_CYAN}│{_RESET}  EqR Loops      : {_DIM}{_format_loop_trace(meta.get('loop_trace') or [], meta.get('eff_loops'))}{_RESET}")
        print(f"{_CYAN}│{_RESET}  Cortical Sheet : residual={meta.get('fp_residual', 0.0):.4f} | Alive=[{shares}]")
        print(f"{_CYAN}│{_RESET}  Top Synapses   : {_MAGENTA}{_format_top_synapses(self.model, meta.get('synaptic_affinity'))}{_RESET}", flush=True)

    def _open(self, sec: str) -> None:
        if self._section == sec:
            return
        if self._section is not None:
            sys.stdout.write(f"{_RESET}\n")
        self._section = sec
        sys.stdout.write(
            f"{_CYAN}│{_RESET}  Thinking       : {_DIM}" if sec == "think" else f"{_GREEN}└─ SOMA Says      :{_RESET} {_BOLD}"
        )

    def _type(self, text: str, sec: str) -> None:
        for ch in text:
            sys.stdout.write(f"{_RESET}\n{_CYAN}│{_RESET}                   {_DIM}" if ch == "\n" and sec == "think" else ch)
            sys.stdout.flush()
            if self.type_delay > 0.0:
                time.sleep(self.type_delay)

    def finish(self, note: str = "") -> None:
        if self._section != "answer":
            self._open("answer")
            sys.stdout.write("(empty)")
        sys.stdout.write(f"{_RESET}{f' {_DIM}[{note}]{_RESET}' if note else ''}\n\n")
        sys.stdout.flush()


def stream_reply(
    model: SOMAOrganism,
    tokenizer: SingleDigitBPETokenizer,
    prompt_ids: List[int],
    printer: _StreamPrinter,
    think_mode: str = "auto",
    max_new_tokens: int = 192,
    **gen_kw: Any,
) -> Tuple[str, str]:
    """
    Stream one reply and return `(thinking, answer)`.
      - `auto`: the model itself decides whether to open `<THINK>`.  `on`: `<THINK>` is forced.  `off`: banned.
      - If thinking ends (`</THINK>`) or exhausts its budget, `</THINK>` is closed and the answer follows.
    """
    tk = tokenizer
    tags = (tk.THINK_ID, tk.END_THINK_ID)
    ends = (tk.EOS_ID, tk.END_ID)
    ids = list(prompt_ids)
    budget = int(max_new_tokens)
    note = ""
    try:
        stop: Optional[int] = tk.END_THINK_ID
        if think_mode != "off":
            first_budget = budget
            if think_mode == "on":
                ids.append(tk.THINK_ID)
                printer.thinking = True
                first_budget = max(1, budget // 2)
            out = model.generate(ids, max_new_tokens=first_budget, stop_ids=ends + (tk.END_THINK_ID,), on_token=printer.on_token, **gen_kw)
            ids, stop = list(out["full_ids"]), out["stop_id"]
            budget -= len(out["gen_ids"])
        if printer.thinking or stop == tk.END_THINK_ID:
            if printer.thinking:
                ids.append(tk.END_THINK_ID)
                printer.thinking = False
            budget = max(32, budget)
            out = model.generate(ids, max_new_tokens=budget, stop_ids=ends, ban_ids=tags, on_token=printer.on_token, **gen_kw)
            stop = out["stop_id"]
        if stop is None:
            note = f"cut at {max_new_tokens} tokens"
    except KeyboardInterrupt:
        note = "stopped"
    printer.finish(note)
    return printer.text("think"), printer.text("answer")


def run_chat_session(
    model: SOMAOrganism,
    tokenizer: SingleDigitBPETokenizer,
    runtime: RuntimeDevice,
    loops: int = 16,
    breadth: int = 1,
    temperature: float = 0.65,
    top_p: float = 0.90,
    max_new_tokens: int = 192,
    think: str = "auto",
    type_delay: float = 0.012,
) -> None:
    model.to(runtime.device).eval()
    pb = model.parameter_breakdown()
    history: List[Dict[str, str]] = []
    active_ctx = ""
    forced_cell: Optional[int] = None
    cur_loops = int(loops)
    cur_breadth = int(breadth)
    cur_temp = float(temperature)
    think_mode = think if think in ("auto", "on", "off") else "auto"

    print(
        f"\n{_CYAN}╔══════════════════════════════════════════════════════════════════════╗{_RESET}\n"
        f"{_CYAN}║{_RESET}  {_BOLD}SOMA v4 — Cortical Morphogenesis Chat{_RESET}  "
        f"({pb['total_params']:,} params | {model.num_cells} cells | {runtime.mode.upper()})\n"
        f"{_CYAN}║{_RESET}  Commands: /talk <0..{model.num_cells-1}|all>  /loops <N>  /breadth <B>  /ctx <text|clear>  /think <auto|on|off>  /clear  /stats  /quit\n"
        f"{_CYAN}║{_RESET}  Ctrl+C while SOMA is replying stops that reply.\n"
        f"{_CYAN}╚══════════════════════════════════════════════════════════════════════╝{_RESET}\n"
    )

    while True:
        try:
            prompt_tag = f"You [C{forced_cell}]> " if forced_cell is not None else "You> "
            user_text = input(f"{_BOLD}{prompt_tag}{_RESET}").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not user_text:
            continue

        low = user_text.lower()
        if low in ("/quit", "/exit", "quit", "exit"):
            print("Bye!")
            break
        if low == "/clear":
            history.clear()
            print(f"  {_DIM}[Cleared multi-turn chat history]{_RESET}")
            continue
        if low == "/stats":
            atps = [round(float(v), 2) for v in model.cell_atp.detach().cpu().tolist()]
            emas = [round(float(v), 3) for v in model.cell_alive_ema.detach().cpu().tolist()]
            print(f"  Params={pb['total_params']:,} | Cells={model.num_cells} | Loops={cur_loops} | Breadth={cur_breadth} | Temp={cur_temp} | Think={think_mode}")
            print(f"  Labels={model.cell_labels}")
            print(f"  ATP   ={atps} | AliveEMA={emas}")
            continue
        if low.startswith("/talk"):
            parts = user_text.split()
            if len(parts) < 2 or parts[1].lower() == "all":
                forced_cell = None
                print(f"  {_YELLOW}[Cortical Mode] Full {model.num_cells}-cell consensus active.{_RESET}")
            elif parts[1].isdigit() and 0 <= int(parts[1]) < model.num_cells:
                forced_cell = int(parts[1])
                print(f"  {_YELLOW}[Direct Cell Mode] Talking directly to Cell C{forced_cell} ({model.cell_labels[forced_cell]}).{_RESET}")
            else:
                print(f"  Usage: /talk <0..{model.num_cells - 1}> or /talk all")
            continue
        if low.startswith("/loops"):
            parts = user_text.split()
            if len(parts) >= 2 and parts[1].isdigit():
                cur_loops = max(2, min(128, int(parts[1])))
                print(f"  {_YELLOW}[Test-Time Depth] loops={cur_loops}{_RESET}")
            continue
        if low.startswith("/breadth"):
            parts = user_text.split()
            if len(parts) >= 2 and parts[1].isdigit():
                cur_breadth = max(1, min(8, int(parts[1])))
                print(f"  {_YELLOW}[Test-Time Breadth] breadth={cur_breadth}{_RESET}")
            continue
        if low.startswith("/think"):
            parts = low.split()
            if len(parts) >= 2 and parts[1] in ("auto", "on", "off"):
                think_mode = parts[1]
                print(f"  {_YELLOW}[Thinking] {think_mode}{_RESET}")
            else:
                print("  Usage: /think <auto|on|off>")
            continue
        if low.startswith("/ctx"):
            body = user_text[4:].strip()
            if not body or body.lower() == "clear":
                active_ctx = ""
                print(f"  {_DIM}[Cleared grounded <CTX> context]{_RESET}")
            else:
                active_ctx = body
                print(f"  {_YELLOW}[Grounded <CTX> set] ({len(active_ctx)} chars){_RESET}")
            continue

        history.append({"role": "user", "content": user_text})
        p_ids = tokenizer.format_chat_prompt(
            history,
            context=active_ctx,
            max_prompt_tokens=max(64, model.cfg.max_seq_len - max_new_tokens),
        )
        printer = _StreamPrinter(model, tokenizer, cur_breadth, active_ctx, type_delay)
        _, answer = stream_reply(
            model,
            tokenizer,
            p_ids,
            printer,
            think_mode=think_mode,
            max_new_tokens=max_new_tokens,
            loops=cur_loops,
            breadth=cur_breadth,
            temperature=cur_temp,
            top_p=top_p,
            forced_cell=forced_cell,
            pad_id=tokenizer.PAD_ID,
        )
        if answer:
            history.append({"role": "assistant", "content": answer})
        else:
            history.pop()  # Nothing was answered: drop the question so history keeps alternating turns
