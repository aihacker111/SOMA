"""Interactive Multi-Turn ChatML Terminal UI for SOMA v4.5 with Engram & Cortical Inspector."""

from __future__ import annotations

from typing import Dict, List, Optional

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


def run_chat_session(
    model: SOMAOrganism,
    tokenizer: SingleDigitBPETokenizer,
    runtime: RuntimeDevice,
    loops: int = 12,
    breadth: int = 1,
    temperature: float = 0.65,
    top_p: float = 0.90,
    max_new_tokens: int = 192,
    think_mode: str = "auto",
) -> None:
    model.to(runtime.device).eval()
    pb = model.parameter_breakdown()
    history: List[Dict[str, str]] = []
    active_ctx = ""
    forced_cell: Optional[int] = None
    cur_loops = int(loops)
    cur_breadth = int(breadth)
    cur_temp = float(temperature)
    cur_think = think_mode if think_mode in ("auto", "on", "off") else "auto"

    print(
        f"\n{_CYAN}╔══════════════════════════════════════════════════════════════════════════╗{_RESET}\n"
        f"{_CYAN}║{_RESET}  {_BOLD}SOMA v4.5 — Cortical Engram Chat{_RESET}  "
        f"({pb['total_params']:,} params | {model.num_cells} cells | {runtime.mode.upper()})\n"
        f"{_CYAN}║{_RESET}  Commands: /talk <0..{model.num_cells - 1}|all>  /loops <N>  /breadth <B>  "
        f"/ctx <text|clear>  /think <auto|on|off>  /clear  /stats  /quit\n"
        f"{_CYAN}║{_RESET}  Ctrl+C while SOMA is replying cancels that reply cleanly.\n"
        f"{_CYAN}╚══════════════════════════════════════════════════════════════════════════╝{_RESET}\n"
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
            genes = [[round(float(x), 2) for x in row] for row in model.epigenetic_genes.detach().cpu().tolist()]
            print(
                f"  Params={pb['total_params']:,} (Engram={pb['deepseek_engram_memory']:,}) | "
                f"Cells={model.num_cells} | Loops={cur_loops} | Breadth={cur_breadth} | Think={cur_think} | Temp={cur_temp}"
            )
            print(f"  Labels   = {model.cell_labels}")
            print(f"  ATP      = {atps} | AliveEMA={emas}")
            print(f"  4D Genes = {genes}  [lens, niche, diff, engram]")
            continue
        if low.startswith("/talk"):
            parts = user_text.split()
            if len(parts) < 2 or parts[1].lower() == "all":
                forced_cell = None
                print(f"  {_YELLOW}[Cortical Mode] Full {model.num_cells}-cell consensus active.{_RESET}")
            elif parts[1].isdigit() and 0 <= int(parts[1]) < model.num_cells:
                forced_cell = int(parts[1])
                print(f"  {_YELLOW}[Direct Cell Mode] Talking directly to C{forced_cell} ({model.cell_labels[forced_cell]}).{_RESET}")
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
            parts = user_text.split()
            if len(parts) >= 2 and parts[1].lower() in ("auto", "on", "off"):
                cur_think = parts[1].lower()
                print(f"  {_YELLOW}[Hybrid Thinking Mode] think={cur_think}{_RESET}")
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
            strip_history_think=True,
        )
        try:
            gen = model.generate(
                prompt_ids=p_ids,
                max_new_tokens=max_new_tokens,
                loops=cur_loops,
                breadth=cur_breadth,
                temperature=cur_temp,
                top_p=top_p,
                forced_cell=forced_cell,
                think_mode=cur_think,
                stop_ids=(tokenizer.EOS_ID, tokenizer.END_ID),
                pad_id=tokenizer.PAD_ID,
            )
        except KeyboardInterrupt:
            history.pop()
            print(f"\n  {_DIM}[Reply stopped by user]{_RESET}\n")
            continue

        raw_out = tokenizer.decode(gen["gen_ids"], skip_special=False)
        think_txt, clean_ans = tokenizer.split_think_and_answer(raw_out)
        for sp in ("<END>", "<EOS>", "<BOS>", "<PAD>", "<ASST>", "<USER>", "<SYS>", "<CTX>", "</CTX>", "<THINK>", "</THINK>"):
            clean_ans = clean_ans.replace(sp, "")
        clean_ans = clean_ans.strip()
        history.append({"role": "assistant", "content": clean_ans})

        traces = gen.get("loop_trace") or []
        if len(traces) > 6:
            mid = len(traces) // 2
            shown = [traces[0], traces[1], traces[mid], traces[-1]]
            t_str = (
                f"L{shown[0].loop_idx}(dH={shown[0].state_delta:.2f}) -> "
                f"L{shown[1].loop_idx}(dH={shown[1].state_delta:.2f}) -> ... -> "
                f"L{shown[2].loop_idx}(dH={shown[2].state_delta:.2f}) -> ... -> "
                f"L{shown[3].loop_idx}(dH={shown[3].state_delta:.2f}) [{len(traces)} loops, eff={gen.get('eff_loops')}]"
            )
        else:
            t_str = " -> ".join(f"L{s.loop_idx}(dH={s.state_delta:.2f})" for s in traces)

        shares = gen.get("alive_shares") or [1.0]
        sh_str = ", ".join(f"C{i}:{v * 100:.0f}%" for i, v in enumerate(shares))
        syn_str = _format_top_synapses(model, gen.get("synaptic_affinity"))

        print(f"\n{_CYAN}┌─ [SOMA v4.5 | K={model.num_cells} | Breadth={cur_breadth} | Think={cur_think}]{_RESET}")
        if active_ctx:
            print(f"{_CYAN}│{_RESET}  Grounded <CTX> : {_DIM}{active_ctx[:80]}{'...' if len(active_ctx) > 80 else ''}{_RESET}")
        print(f"{_CYAN}│{_RESET}  EqR Loops      : {_DIM}{t_str}{_RESET}")
        print(
            f"{_CYAN}│{_RESET}  Cortical Sheet : residual={gen.get('fp_residual', 0.0):.4f} | "
            f"engram_a={gen.get('engram_gate', 0.0):.3f} | Alive=[{sh_str}]"
        )
        print(f"{_CYAN}│{_RESET}  Top Synapses   : {_MAGENTA}{syn_str}{_RESET}")
        if think_txt:
            print(f"{_CYAN}│{_RESET}  Thinking       : {_DIM}{think_txt}{_RESET}")
        print(f"{_GREEN}└─ SOMA Says      :{_RESET} {_BOLD}{clean_ans or '(empty)'}{_RESET}\n")