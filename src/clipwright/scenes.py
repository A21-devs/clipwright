"""Scene cut detection with ffmpeg's scene score.

Runs on a tiny low-fps copy of the video so a 15 minute recording takes seconds. `scan` gets the
cuts and the whole video's motion (motion.py) out of that same decode.
"""

from __future__ import annotations

import re
from pathlib import Path

from . import ffprogress
from .motion import Motion, read_pipe, small_size
from .probe import require

_PTS = re.compile(r"pts_time:([0-9.]+)")
_SCORE = re.compile(r"lavfi\.scene_score=([0-9.]+)")

# defaults for scan, also the key the analysis cache saves cuts and motion under
THRESHOLD = 0.35
FPS = 5


def parse_scores(stderr: str, threshold: float) -> list[float]:
    """Times of the frames whose scene score is above `threshold`, from ffmpeg's
    `metadata=mode=print` output (a `frame:N pts:... pts_time:T` line, then the score)."""
    cuts: list[float] = []
    at: float | None = None
    for line in stderr.splitlines():
        if "Parsed_metadata" not in line:
            continue
        if (m := _PTS.search(line)) is not None:
            at = float(m.group(1))
        elif (s := _SCORE.search(line)) is not None and at is not None:
            if float(s.group(1)) > threshold:
                cuts.append(at)
            at = None
    return cuts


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
