"""Scene cut detection with ffmpeg's scene score.

Runs on a tiny low-fps copy of the video so a 15 minute recording takes seconds. `scan` gets the
cuts and the whole video's motion (motion.py) out of that same decode.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from . import ffprogress
from .motion import Motion, read_pipe, small_size
from .probe import require

_PTS = re.compile(r"pts_time:([0-9.]+)")
_SCORE = re.compile(r"lavfi\.scene_score=([0-9.]+)")

# defaults for scan, also the key the analysis cache saves cuts and motion under
THRESHOLD = 0.35
FPS = 5


def frame_scores(stderr: str) -> list[tuple[float, float]]:
    """(time, scene score) per frame from ffmpeg's `metadata=mode=print` output (a
    `frame:N pts:... pts_time:T` line, then the score)."""
    out: list[tuple[float, float]] = []
    at: float | None = None
    for line in stderr.splitlines():
        if "Parsed_metadata" not in line:
            continue
        if (m := _PTS.search(line)) is not None:
            at = float(m.group(1))
        elif (s := _SCORE.search(line)) is not None and at is not None:
            out.append((at, float(s.group(1))))
            at = None
    return out


def parse_scores(stderr: str, threshold: float) -> list[float]:
    """Times of the frames whose scene score is above `threshold`, from ffmpeg's
    `metadata=mode=print` output."""
    return [t for t, score in frame_scores(stderr) if score > threshold]


def refine(path: Path, video_stream: int, at: float, fps: float, span: float = 1.0 / FPS,
           threshold: float = THRESHOLD) -> float:
    """A cut `scan` found at `at`, moved to the real frame.

    `scan` looks at a FPS copy, so its times sit on a 1/FPS grid and can be off by half a step
    either way. This scores every source frame within `span` of `at` and returns the time halfway
    between the last frame before the cut and the first one after it (their real timestamps, so
    variable frame rate is fine), so a `gte(t, ...)` step on it changes exactly with the picture.
    `fps` is only used when the cut is the first frame in the window. If no frame
    in the window scores over `threshold` (a fade, not a cut) `at` comes back unchanged.
    """
    lo = max(0.0, at - span)
    cmd = [require("ffmpeg"), "-hide_banner", "-nostats", "-nostdin", "-ss", f"{lo:.3f}", "-t", f"{2 * span:.3f}",
           "-i", str(path), "-filter_complex",
           f"[0:{video_stream}]scale=192:-2,select='gte(scene,0)',metadata=mode=print:key=lavfi.scene_score",
           "-an", "-f", "null", "-"]
    proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    scores = frame_scores(proc.stderr) if proc.returncode == 0 else []
    if not scores:
        return at
    i = max(range(len(scores)), key=lambda k: scores[k][1])
    t, best = scores[i]
    if best <= threshold:
        return at
    # halfway to the frame before it, from the real timestamps: game recordings are variable
    # frame rate (14-69 ms apart), so half the average interval can land past the old frame
    before = scores[i - 1][0] if i > 0 else t - 1.0 / fps
    return round(lo + (before + t) / 2, 3)


def scan(path: Path, video_stream: int, width: int, height: int, threshold: float = THRESHOLD,
         fps: int = FPS, duration: float = 0.0,
         on_progress: ffprogress.Fraction | None = None) -> tuple[list[float], Motion]:
    """Scene cuts and the whole video's motion at `fps`, from one decode. The Motion has one
    column (the per-frame mean, see motion.read_pipe), so `energy` works and `focus` doesn't.

    Decoding is the slow part of both, so the 5 fps stream is split. One branch goes through the
    scene score: every frame passes select (which only computes the score) and the metadata
    filter prints the ones over `threshold` to stderr. The other is scaled to motion's tiny gray
    frames and read from stdout. stdout carries the frames, so progress comes from the number of
    frames read instead of ffmpeg's -progress."""
    w, h = small_size(width, height)
    graph = (f"[0:{video_stream}]fps={fps},split[a][b];"
             f"[a]scale=192:-2,select='gte(scene,0)',"
             f"metadata=mode=print:key=lavfi.scene_score:value={threshold}:function=greater[s];"
             f"[b]scale={w}:{h}:flags=area,format=gray[m]")
    cmd = [require("ffmpeg"), "-hide_banner", "-nostats", "-nostdin", "-i", str(path),
           "-filter_complex", graph,
           "-map", "[m]", "-f", "rawvideo", "-",
           "-map", "[s]", "-f", "null", "-"]
    expected = duration * fps
    report = None
    if on_progress is not None and expected > 0:
        # one call per frame is 54,000 calls on a 3 hour video, and serve and the MCP server pass
        # each one on. Report in 0.5% steps, about as often as ffmpeg's -progress would.
        step = max(1, int(expected / 200))

        def report(n: int) -> None:
            if n % step == 0:
                on_progress(min(1.0, n / expected))
    motion, stderr = read_pipe(cmd, w, h, float(fps), f"scene detection failed for {path.name}", report,
                               columns=False)
    return parse_scores(stderr, threshold), motion
