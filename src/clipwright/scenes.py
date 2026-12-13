"""Scene cut detection with ffmpeg's scene score.

Runs on a tiny low-fps copy of the video so a 15 minute recording takes seconds. `scan` gets the
cuts and the whole video's motion (motion.py) out of that same decode.
"""

from __future__ import annotations

import os
import re
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path

from . import ffprogress
from .motion import Motion, frame_progress, read_pipe, small_size
from .probe import require

_PTS = re.compile(r"pts_time:([0-9.]+)")
_SCORE = re.compile(r"lavfi\.scene_score=([0-9.]+)")

# defaults for scan, also the key the analysis cache saves cuts and motion under
THRESHOLD = 0.35
FPS = 5


def frame_scores(stderr: str, name: str = "Parsed_metadata") -> list[tuple[float, float]]:
    """(time, scene score) per frame from ffmpeg's `metadata=mode=print` output (a
    `frame:N pts:... pts_time:T` line, then the score). `name` picks one metadata filter's lines
    when the graph has several: an instance named `metadata@x` logs as `[metadata@x @ 0x...]`."""
    out: list[tuple[float, float]] = []
    at: float | None = None
    for line in stderr.splitlines():
        if name not in line:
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


# Two cut windows closer than this are scored from one decode instead of two seeks. A seek
# decodes from the keyframe before it (up to several seconds of frames), decoding through a
# gap at 192 px wide costs about 25 ms per second of 1080p video.
GROUP_GAP = 5.0
# inputs (groups) per ffmpeg run. A clip with cuts spread over minutes is a few runs instead of
# one ffmpeg decoding dozens of inputs at once (48 took 2.1 GB and 1700 threads).
MAX_INPUTS = 8


def refine(path: Path, video_stream: int, at: float, fps: float, span: float = 1.0 / FPS,
           threshold: float = THRESHOLD) -> float:
    """One cut, see refine_all."""
    return refine_all(path, video_stream, [at], fps, span, threshold)[0]


def refine_all(path: Path, video_stream: int, cuts: Sequence[float], fps: float, span: float = 1.0 / FPS,
               threshold: float = THRESHOLD, on_fail: Callable[[int], None] | None = None) -> list[float]:
    """Cuts `scan` found, each moved to the real frame, in the same order. One ffmpeg run for up
    to MAX_INPUTS groups of cuts (see below).

    `scan` looks at a FPS copy, so its times sit on a 1/FPS grid and can be off by half a step
    either way. This scores every source frame within `span` of each cut and returns the time
    halfway between the last frame before the cut and the first one after it (their real
    timestamps, so variable frame rate is fine), so a `gte(t, ...)` step on it changes exactly with
    the picture. `fps` is only used when the cut is the first frame in its window. If no frame in
    a cut's window scores over `threshold` (a fade, not a cut) that cut comes back unchanged.

    Cuts within GROUP_GAP of each other share an input that decodes straight through their
    windows, with a select that only scores frames inside the windows. Each group is its own `-ss`
    input, up to MAX_INPUTS of them per ffmpeg run, so most clips are one run and a clip with
    cuts spread over minutes is a few.

    A cut that couldn't be looked at keeps its 5 fps time, and `on_fail` gets how many there were
    (once per ffmpeg run that had any): every cut of a run that failed, and any cut whose window
    decoded no frames at all, which is how a truncated or damaged file shows up (ffmpeg still
    exits 0 on those). A window with frames that don't score is a fade, not a failure.
    """
    if not cuts:
        return []
    windows = [(max(0.0, c - span), max(0.0, c - span) + 2 * span) for c in cuts]
    groups: list[list[int]] = []
    for k in sorted(range(len(cuts)), key=lambda k: cuts[k]):
        if groups and windows[k][0] - windows[groups[-1][-1]][1] <= GROUP_GAP:
            groups[-1].append(k)
        else:
            groups.append([k])
    out = list(cuts)
    for b in range(0, len(groups), MAX_INPUTS):
        missed = _refine_groups(path, video_stream, cuts, windows, groups[b:b + MAX_INPUTS], fps, threshold, out)
        if missed and on_fail:
            on_fail(missed)
    return out


def _refine_groups(path: Path, video_stream: int, cuts: Sequence[float], windows: list[tuple[float, float]],
                   groups: list[list[int]], fps: float, threshold: float, out: list[float]) -> int:
    """refine_all for some of the groups, one ffmpeg with an input per group. Fills in `out`, and
    returns how many of the cuts it couldn't place (see refine_all)."""
    # ffmpeg decodes all inputs at once, each with a frame-threaded decoder of about as many
    # threads as cores by default. Splitting the cores between them keeps 8 inputs at a third of
    # the memory (134 MB instead of 371 MB on a 1940x1226 recording) at the same speed. One input
    # keeps ffmpeg's own choice, which uses less memory than asking for every core.
    threads = ["-threads", str(max(1, (os.cpu_count() or 4) // len(groups)))] if len(groups) > 1 else []
    cmd = [require("ffmpeg"), "-hide_banner", "-nostats", "-nostdin"]
    chains: list[str] = []
    starts: list[float] = []
    for g, members in enumerate(groups):
        lo = windows[members[0]][0]
        hi = max(windows[k][1] for k in members)
        starts.append(lo)
        cmd += [*threads, "-ss", f"{lo:.3f}", "-t", f"{hi - lo:.3f}", "-i", str(path)]
        inside = "+".join(f"gte(t,{windows[k][0] - lo:.3f})*lt(t,{windows[k][1] - lo:.3f})" for k in members)
        chains.append(f"[{g}:{video_stream}]scale=192:-2,select='gte(scene,0)*({inside})',"
                      f"metadata@g{g}=mode=print:key=lavfi.scene_score[s{g}]")
    cmd += ["-filter_complex", ";".join(chains)]
    for g in range(len(groups)):
        cmd += ["-map", f"[s{g}]", "-f", "null", "-"]
    proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    if proc.returncode != 0:
        return sum(len(members) for members in groups)  # these cuts keep their times
    missed = 0
    for g, members in enumerate(groups):
        # back on the source's clock, from the time since this input's seek
        scores = [(starts[g] + t, v) for t, v in frame_scores(proc.stderr, f"metadata@g{g} ")]
        for k in members:
            lo, hi = windows[k]
            # what a seek to lo with -t 2*span would have decoded
            mine = [(t, v) for t, v in scores if lo - 1e-6 <= t < hi - 1e-6]
            if not mine:
                missed += 1  # nothing decoded there, so it keeps its time
                continue
            out[k] = _between_frames(mine, cuts[k], fps, threshold)
    return missed


def _between_frames(scores: list[tuple[float, float]], at: float, fps: float, threshold: float) -> float:
    """The time halfway between the frame that scores highest and the one before it, or `at` when
    nothing scores over `threshold`."""
    if not scores:
        return at
    i = max(range(len(scores)), key=lambda k: scores[k][1])
    t, best = scores[i]
    if best <= threshold:
        return at
    # halfway to the frame before it, from the real timestamps: game recordings are variable
    # frame rate (14-69 ms apart), so half the average interval can land past the old frame
    before = scores[i - 1][0] if i > 0 else t - 1.0 / fps
    return round((before + t) / 2, 3)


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
    report = frame_progress(on_progress, duration * fps)
    motion, stderr = read_pipe(cmd, w, h, float(fps), f"scene detection failed for {path.name}", report,
                               columns=False)
    return parse_scores(stderr, threshold), motion
