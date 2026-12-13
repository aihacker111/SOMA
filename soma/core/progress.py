"""Zero-dependency Live ANSI Progress Bar with Speed & ETA (TTY + Non-TTY safe)."""

from __future__ import annotations

import sys
import time
from typing import Optional


def format_duration(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    if s < 60:
        return f"{s}s"
    m, sec = divmod(s, 60)
    if m < 60:
        return f"{m}m{sec:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m"


class LiveProgressBar:
    """Zero-dependency live ANSI progress bar with ETA; auto-falls back to clean periodic logs on non-TTY."""

    def __init__(
        self,
        label: str,
        total: int,
        width: int = 20,
        min_interval: float = 0.25,
        log_every_non_tty: Optional[int] = None,
        unit: str = "st",
    ) -> None:
        self.label = label
        self.total = max(1, int(total))
        self.width = max(8, int(width))
        self.min_interval = float(min_interval)
        self.unit = unit
        self.is_tty = bool(getattr(sys.stdout, "isatty", lambda: False)())
        self.log_every = (
            max(1, int(log_every_non_tty))
            if log_every_non_tty is not None
            else max(1, min(25, self.total // 10 if self.total >= 10 else 1))
        )
        self.t0 = time.perf_counter()
        self._last_draw = 0.0
        self._active = False

    def _format_line(self, done: int, info: str) -> str:
        frac = min(1.0, max(0.0, done / self.total))
        filled = int(round(frac * self.width))
        bar = "█" * filled + "░" * (self.width - filled)
        elapsed = max(time.perf_counter() - self.t0, 1e-6)
        sec_per_unit = elapsed / max(done, 1)
        eta = sec_per_unit * max(0, self.total - done)
        speed_str = (
            f"{sec_per_unit:.2f}s/{self.unit}"
            if sec_per_unit >= 0.1
            else f"{1.0 / sec_per_unit:.1f}{self.unit}/s"
        )
        suffix = f" | {info}" if info else ""
        return (
            f"  [{self.label}] [{bar}] {done:4d}/{self.total:<4d} ({frac * 100:5.1f}%)"
            f"{suffix} | {speed_str} | ETA {format_duration(eta)}"
        )

    def update(self, done: int, info: str = "", force: bool = False) -> None:
        now = time.perf_counter()
        if self.is_tty:
            if not force and done < self.total and done > 1 and (now - self._last_draw) < self.min_interval:
                return
            self._last_draw = now
            sys.stdout.write(f"\r\033[K{self._format_line(done, info)}")
            sys.stdout.flush()
            self._active = True
        else:
            if force or done == 1 or done == self.total or (done % self.log_every == 0):
                print(self._format_line(done, info), flush=True)

    def clear(self) -> None:
        if self.is_tty and self._active:
            sys.stdout.write("\r\033[K")
            sys.stdout.flush()
            self._active = False

    def close(self, keep_final: bool = False) -> None:
        if self.is_tty and self._active:
            if keep_final:
                sys.stdout.write("\n")
            else:
                sys.stdout.write("\r\033[K")
            sys.stdout.flush()
            self._active = False
