"""Live training progress: a status line redrawn about once a second, with a finish estimate."""

from __future__ import annotations

import sys
import time
from collections import deque
from pathlib import Path


def duration(seconds: float) -> str:
    m = int(max(seconds, 0) // 60)
    d, h, m = m // 1440, m // 60 % 24, m % 60
    return f"{d}d {h}h {m:02d}m" if d else f"{h}h {m:02d}m" if h else f"{m}m"


class Progress:
    """Permanent lines go to the screen and to `log_file`; the live line only to a terminal.

    The estimate is by pixels, not steps: curriculum batches are much smaller than later ones, so
    time per step rises as training goes on. `pixels_left(step)` gives the expected pixels still to do.
    """

    def __init__(self, log_file: Path, total_steps: int, eval_every: int, pixels_left, start_step: int = 0):
        self.log_file, self.total, self.eval_every, self.pixels_left = log_file, total_steps, eval_every, pixels_left
        self.live = sys.stdout.isatty()
        self.started = self.last_draw = time.time()
        self.window = deque(maxlen=1000)  # (seconds, pixels) of recent steps, accuracy checks excluded
        self.sum_s = self.sum_px = 0.0
        self.eval_seconds = None
        self.mark = None  # end of the previous step; None: don't time the next one (it includes start-up)
        self.loss = None
        self.step_no = start_step

    def step(self, step: int, pixels: int, loss: float) -> None:
        now = time.time()
        self.step_no = step
        self.loss = loss if self.loss is None else 0.98 * self.loss + 0.02 * loss
        if self.mark is not None:
            if len(self.window) == self.window.maxlen:
                s, px = self.window[0]
                self.sum_s, self.sum_px = self.sum_s - s, self.sum_px - px
            self.window.append((now - self.mark, pixels))
            self.sum_s, self.sum_px = self.sum_s + now - self.mark, self.sum_px + pixels
        self.mark = now
        if self.live and now - self.last_draw >= 1:
            self.last_draw = now
            self._draw(self.status())

    def remaining(self) -> float | None:
        if len(self.window) < 50:
            return None
        checks = -(-self.total // self.eval_every) - self.step_no // self.eval_every
        return self.pixels_left(self.step_no) * self.sum_s / self.sum_px + checks * (self.eval_seconds or 0)

    def eta(self) -> str:
        left = self.remaining()
        if left is None:
            return "left: estimating..."
        return f"left ~{duration(left)}  finish ~{time.strftime('%a %d %b %H:%M', time.localtime(time.time() + left))}"

    def status(self) -> str:
        rate = f"{len(self.window) / self.sum_s:.1f} steps/s  " if self.sum_s else ""
        return (f"{self.step_no / self.total:6.2%}  step {self.step_no:,}/{self.total:,}  loss {self.loss:.3f}  {rate}"
                f"elapsed {duration(time.time() - self.started)}  {self.eta()}")

    def evaluating(self) -> float:
        if self.live:
            self._draw(f"step {self.step_no:,}: checking accuracy on the validation lines...")
        return time.time()

    def evaluated(self, since: float) -> None:
        self.eval_seconds = time.time() - since
        self.mark = None

    def log(self, text: str) -> None:
        """A line that stays on screen and in the log file."""
        if self.live:
            sys.stdout.write("\r\x1b[K")
        print(text, flush=True)
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {text}\n")

    def _draw(self, text: str) -> None:
        import shutil
        sys.stdout.write("\r\x1b[K" + text[: shutil.get_terminal_size((120, 24)).columns - 1])
        sys.stdout.flush()


def short(seconds: float) -> str:
    return f"{int(seconds)}s" if seconds < 60 else duration(seconds)


class Bar:
    """Live progress for a counted job (pages, lines, batches): done/total, rate, time left, finish.

    Redrawn about once a second on a terminal; otherwise one line every `plain_every` seconds.
    """

    def __init__(self, title: str, total: int, unit: str, plain_every: float = 30.0):
        self.title, self.total, self.unit, self.plain_every = title, max(1, total), unit, plain_every
        self.live = sys.stdout.isatty()
        self.started = self.last = time.time()
        self.done, self.extra = 0, ""

    def update(self, done: int, extra: str = "") -> None:
        self.done, self.extra = done, extra
        now = time.time()
        if now - self.last >= (1 if self.live else self.plain_every):
            self.last = now
            self._show(self.status())

    def status(self) -> str:
        el = time.time() - self.started
        pct = self.done / self.total
        if self.done and el > 2:
            left = el / self.done * (self.total - self.done)
            eta = f"left ~{short(left)}  finish ~{time.strftime('%H:%M', time.localtime(time.time() + left))}"
        else:
            eta = "left: estimating..."
        extra = f"  {self.extra}" if self.extra else ""
        return f"{self.title}: {pct:6.1%}  {self.done:,}/{self.total:,} {self.unit}{extra}  elapsed {short(el)}  {eta}"

    def finish(self, text: str) -> None:
        if self.live:
            sys.stdout.write("\r\x1b[K")
        print(f"{self.title}: done in {short(time.time() - self.started)}. {text}", flush=True)

    def _show(self, text: str) -> None:
        if self.live:
            import shutil
            sys.stdout.write("\r\x1b[K" + text[: shutil.get_terminal_size((120, 24)).columns - 1])
            sys.stdout.flush()
        else:
            print(text, flush=True)
