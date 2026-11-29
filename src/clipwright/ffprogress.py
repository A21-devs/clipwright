"""Run ffmpeg and report how far it got while it runs.

ffmpeg's `-progress pipe:1` writes key=value blocks to stdout about twice a second, ending each
one with `progress=continue` (or `progress=end`). `out_time_us` is the output time reached so far,
which against the expected output length gives a fraction. stderr is drained on a thread at the
same time, both because callers parse it (scene scores) and so a full stderr pipe can't block
ffmpeg.
"""

from __future__ import annotations

import subprocess
import threading
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

Fraction = Callable[[float], None]

# stderr lines kept for the error message when `keep` filters the rest out
TAIL = 20


def parse_out_time(line: str) -> float | None:
    """Seconds from an `out_time_us=` (or the older, misnamed `out_time_ms=`, also microseconds)
    line, None for any other line or for N/A, which ffmpeg prints before the first frame."""
    key, _, value = line.strip().partition("=")
    if key not in ("out_time_us", "out_time_ms"):
        return None
    try:
        us = int(value)
    except ValueError:
        return None
    return max(0.0, us / 1_000_000)


def fractions(lines: Iterable[str], duration: float) -> Iterable[float]:
    """Fractions of `duration` reached, one per progress block, clamped to [0, 1]. Only rising
    values come out, a repeated or smaller time is skipped."""
    best = 0.0
    seen: float | None = None
    for line in lines:
        t = parse_out_time(line)
        if t is not None:
            seen = t
            continue
        if line.startswith("progress=") and seen is not None and duration > 0:
            f = min(1.0, seen / duration)
            if f > best:
                best = f
                yield f


def run(cmd: Sequence[str], duration: float, on_progress: Fraction | None = None,
        cwd: Path | None = None, keep: Callable[[str], bool] | None = None) -> subprocess.CompletedProcess[str]:
    """subprocess.run(cmd, capture_output=True, text=True) with progress. `cmd` must not already
    write to stdout (the usual `-f null -` or a file output is fine); `-progress pipe:1 -nostats`
    is added right after the executable when there's an `on_progress`. stdout in the result is
    empty.

    keep: only stderr lines it returns True for are held and returned, for commands that print a
    line per frame. If ffmpeg fails, the last TAIL lines are added after them anyway so the
    error message still has something to show."""
    if on_progress is None and keep is None:
        return subprocess.run(list(cmd), cwd=cwd, capture_output=True, text=True, errors="replace")
    full = list(cmd)
    if on_progress is not None:
        extra = ["-progress", "pipe:1"] + ([] if "-nostats" in cmd else ["-nostats"])
        full = [cmd[0], *extra, *cmd[1:]]
    proc = subprocess.Popen(full, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, errors="replace")
    assert proc.stdout is not None and proc.stderr is not None
    kept: list[str] = []
    tail: deque[str] = deque(maxlen=TAIL)
    err_pipe = proc.stderr

    def read_stderr() -> None:
        for line in err_pipe:
            if keep is None or keep(line):
                kept.append(line)
            tail.append(line)

    drain = threading.Thread(target=read_stderr, daemon=True)
    drain.start()
    try:
        for f in fractions(proc.stdout, duration):
            if on_progress is not None:
                on_progress(f)
    except BaseException:
        # the callback raised (or Ctrl+C): don't leave ffmpeg running behind us
        proc.kill()
        raise
    finally:
        proc.stdout.close()
        returncode = proc.wait()
        drain.join()
    if returncode != 0 and keep is not None:
        kept.extend(tail)
    return subprocess.CompletedProcess(full, returncode, "", "".join(kept))
