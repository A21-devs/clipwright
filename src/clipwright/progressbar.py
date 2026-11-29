"""One-line progress bar with a time estimate for the CLI.

The pipeline reports progress(stage, fraction) per stage (see pipeline.Progress), so the bar
shows the current stage and estimates the time left in it from how fast it has moved so far.
A whole-run estimate would need to know how long whisper takes against the encode on this
machine, which differs by 10x between a GPU and a CPU, so it isn't attempted.

The bar lives on the last line of a terminal and is redrawn with \\r. Log lines go through
`log`, which clears the bar, prints the line and draws the bar again under it.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import TextIO

WIDTH = 24          # characters in the bar itself
MIN_REDRAW = 0.1    # seconds between redraws, whisper reports every segment
ETA_AFTER = 1.0     # seconds into a stage before guessing how long is left
ETA_MIN_FRACTION = 0.03


def format_eta(seconds: float) -> str:
    seconds = max(0, round(seconds))
    if seconds < 60:
        return f"{seconds}s"
    minutes, s = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes}m{s:02d}s"
    hours, m = divmod(minutes, 60)
    return f"{hours}h{m:02d}m"


def render_line(stage: str, fraction: float, eta: float | None) -> str:
    fraction = min(1.0, max(0.0, fraction))
    filled = int(fraction * WIDTH)
    bar = "#" * filled + "-" * (WIDTH - filled)
    left = f"  ~{format_eta(eta)} left" if eta is not None else ""
    return f"{stage:<10} [{bar}] {fraction:4.0%}{left}"


class Bar:
    def __init__(self, stream: TextIO, clock: Callable[[], float] = time.monotonic) -> None:
        self.stream, self.clock = stream, clock
        self.stage: str | None = None
        self.fraction = 0.0
        self.started = 0.0      # when the current stage first moved past 0
        self.from_fraction = 0.0  # and where it was then
        self.shown = ""         # what's on the line now, so it can be blanked out
        self.last_draw = -MIN_REDRAW

    def eta(self) -> float | None:
        moved = self.fraction - self.from_fraction
        if not self.started or moved < ETA_MIN_FRACTION or self.fraction >= 1.0:
            return None
        spent = self.clock() - self.started
        if spent < ETA_AFTER:
            return None
        return spent * (1 - self.fraction) / moved

    def progress(self, stage: str, fraction: float) -> None:
        if stage != self.stage:
            self.stage, self.fraction, self.started = stage, 0.0, 0.0
        if fraction > 0 and not self.started:
            # timed from the first report, not the 0.0, so a slow start (loading a model) isn't
            # counted as if it were the same speed as the rest. The speed is what moved since then.
            self.started, self.from_fraction = self.clock(), fraction
        self.fraction = fraction
        if stage == "done":
            self.clear()
            return
        now = self.clock()
        if now - self.last_draw >= MIN_REDRAW or fraction >= 1.0:
            self.draw()

    def draw(self) -> None:
        if self.stage is None or self.stage == "done":
            return
        line = render_line(self.stage, self.fraction, self.eta())
        # pad over the old line instead of an ANSI erase, which older Windows consoles print as text
        self.stream.write("\r" + line + " " * max(0, len(self.shown) - len(line)))
        self.stream.flush()
        self.shown = line
        self.last_draw = self.clock()

    def clear(self) -> None:
        if self.shown:
            self.stream.write("\r" + " " * len(self.shown) + "\r")
            self.stream.flush()
            self.shown = ""

    def finish(self) -> None:
        """Takes the bar down until the next progress report, so log lines after a failed run
        don't draw the dead run's bar under them again."""
        self.clear()
        self.stage = None

    def wrap_log(self, log: Callable[[str], None]) -> Callable[[str], None]:
        """`log` with the bar taken off the line first and put back after."""
        def wrapped(msg: str) -> None:
            had = bool(self.shown)
            self.clear()
            log(msg)
            if had:
                self.draw()
        return wrapped
