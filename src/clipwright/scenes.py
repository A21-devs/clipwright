"""Scene cut detection with ffmpeg's scene score.

Runs on a tiny low-fps copy of the video so a 15 minute recording takes seconds.
"""

from __future__ import annotations

import re
from pathlib import Path

from . import ffprogress
from .probe import require

_PTS = re.compile(r"pts_time:([0-9.]+)")
_SCORE = re.compile(r"lavfi\.scene_score=([0-9.]+)")

# defaults for detect_cuts, also the key the analysis cache saves cuts under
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


def detect_cuts(path: Path, video_stream: int = 0, threshold: float = THRESHOLD, fps: int = FPS,
                duration: float = 0.0, on_progress: ffprogress.Fraction | None = None) -> list[float]:
    """Times of scene cuts. With `duration` (the video's length) and `on_progress`, reports the
    fraction of the video scanned while ffmpeg runs, which is minutes on a long VOD."""
    # Every frame goes through (select only computes the score) and the metadata filter prints
    # the ones over the threshold. `select='gt(scene,T)'` would be the same cuts, but it drops
    # the other frames and ffmpeg's progress follows the output, so the bar would only move at a
    # cut (never, without any).
    vf = (f"fps={fps},scale=192:-2,select='gte(scene,0)',"
          f"metadata=mode=print:key=lavfi.scene_score:value={threshold}:function=greater")
    proc = ffprogress.run(
        [require("ffmpeg"), "-hide_banner", "-nostats", "-i", str(path), "-map", f"0:{video_stream}",
         "-an", "-vf", vf, "-f", "null", "-"],
        duration, on_progress if duration > 0 else None,
        # ffmpeg's own log lines are dropped, the stream info alone is a few KB per run
        keep=lambda line: "Parsed_metadata" in line,
    )
    if proc.returncode != 0:
        tail = "\n".join(proc.stderr.strip().splitlines()[-5:])
        raise RuntimeError(f"scene detection failed for {path.name}:\n{tail}")
    return parse_scores(proc.stderr, threshold)
