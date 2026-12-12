"""Where things move in the frame.

Decodes a tiny grayscale copy of the video (a few fps, about 96 px wide) through an ffmpeg pipe
and measures how much each column changes from one frame to the next. That says how much is
happening (the mean over columns) and where it's happening (which columns light up).

Frames are read one at a time and only the per-column differences are kept, so memory stays at
`frames x 96` floats even for a 2 hour video.
"""

from __future__ import annotations

import subprocess
import tempfile
from array import array
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from .probe import require

FloatArray = npt.NDArray[np.float32]

STILL = 1.0  # mean abs difference (0-255) below which a window counts as "nothing moving"


@dataclass(frozen=True)
class Motion:
    fps: float
    # (frames, width): mean absolute difference from the previous frame, per column, 0-255.
    # Row i is frame i at t = i / fps. Row 0 is all zeros (nothing to compare it with).
    columns: FloatArray

    @property
    def energy(self) -> FloatArray:
        """How much changes in each frame, averaged over the whole picture."""
        if self.columns.size == 0:
            return np.zeros(0, dtype=np.float32)
        return self.columns.mean(axis=1)

    @property
    def duration(self) -> float:
        return len(self.columns) / self.fps



def per_hop(energy_per_frame: npt.ArrayLike, fps: float, hop: float, n: int) -> npt.NDArray[np.float64]:
    """Motion energy (Motion.energy, one value per frame at `fps`) averaged into `n` bins of `hop`
    seconds, the timeline segment.Signals uses. Bins past the end of the motion are 0."""
    energy = np.array(energy_per_frame, dtype=np.float64)
    if len(energy) > 1:
        energy[0] = energy[1]  # row 0 is the placeholder, not "nothing moved"
    out = np.zeros(n, dtype=np.float64)
    if len(energy) == 0 or n == 0:
        return out
    bins = (np.arange(len(energy)) / fps / hop).astype(np.int64)
    keep = bins < n
    sums = np.bincount(bins[keep], weights=energy[keep], minlength=n)
    counts = np.bincount(bins[keep], minlength=n)
    np.divide(sums, counts, out=out, where=counts > 0)
    return out

def small_size(width: int, height: int, target: int = 96) -> tuple[int, int]:
    """Downscaled size with the source aspect ratio, height rounded to an even number."""
    if width <= 0 or height <= 0:
        raise ValueError(f"bad video size {width}x{height}")
    return target, max(2, round(target * height / width / 2) * 2)


def frame_progress(on_progress: Callable[[float], None] | None,
                   expected: float) -> Callable[[int], None] | None:
    """on_frame callback for a rawvideo reader that expects about `expected` frames, passing the
    fraction read on to on_progress. One call per frame is 54,000 calls on a 3 hour video, and
    serve and the MCP server pass each one on, so it reports in 0.5% steps, about as often as
    ffmpeg's -progress would. None when there's nothing to report to or no frame count."""
    if on_progress is None or expected <= 0:
        return None
    step = max(1, int(expected / 200))

    def report(n: int) -> None:
        if n % step == 0:
            on_progress(min(1.0, n / expected))
    return report


def read_motion(path: Path, video_stream: int, width: int, height: int, start: float | None = None,
                duration: float | None = None, fps: float = 5.0, size: int = 96,
                on_progress: Callable[[float], None] | None = None) -> Motion:
    """Motion of [start, start + duration) (the whole video by default) sampled at `fps`.
    on_progress gets the fraction of frames read when `duration` is given."""
    w, h = small_size(width, height, size)
    cmd = [require("ffmpeg"), "-v", "error", "-nostdin"]
    if start is not None:
        cmd += ["-ss", f"{start:.3f}"]
    if duration is not None:
        cmd += ["-t", f"{duration:.3f}"]
    cmd += ["-i", str(path), "-map", f"0:{video_stream}", "-an",
            "-vf", f"fps={fps:g},scale={w}:{h}:flags=area,format=gray", "-f", "rawvideo", "-"]
    report = frame_progress(on_progress, duration * fps if duration is not None else 0.0)
    return read_pipe(cmd, w, h, fps, f"motion analysis failed for {path.name}", report)[0]


def read_pipe(cmd: list[str], w: int, h: int, fps: float, error: str,
              on_frame: Callable[[int], None] | None = None,
              columns: bool = True) -> tuple[Motion, str]:
    """Runs `cmd`, which must write w x h gray frames to stdout, and measures motion from them.
    Returns the Motion and ffmpeg's stderr, for callers that parse it (scene scores).
    on_frame(n) is called with the number of frames read so far, for progress. `error` starts
    the RuntimeError message when ffmpeg fails.

    columns=False keeps only each frame's mean, a one-column Motion with the same `energy`.
    That's 4 bytes a frame instead of about 1 KB (57 MB for 3 hours at 5 fps), for callers that
    don't need `focus`."""
    frame_bytes = w * h
    width = w if columns else 1
    rows: list[FloatArray] = [np.zeros(w, dtype=np.float32)]
    means = array("f", [0.0])  # columns=False: no array object per frame
    # stderr goes to a file: a broken input can print more than a pipe buffer holds, and nothing
    # reads stderr until stdout is done, which would deadlock
    with tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err)
        assert proc.stdout is not None
        prev: npt.NDArray[np.int16] | None = None
        finished = False
        frames = 0
        try:
            while True:
                buf = proc.stdout.read(frame_bytes)
                if len(buf) < frame_bytes:
                    break
                cur = np.frombuffer(buf, dtype=np.uint8).reshape(h, w).astype(np.int16)
                if prev is not None:
                    diff = np.abs(cur - prev).mean(axis=0)
                    if columns:
                        rows.append(diff.astype(np.float32))
                    else:
                        means.append(float(diff.mean()))
                prev = cur
                frames += 1
                if on_frame is not None:
                    on_frame(frames)
            finished = True
        finally:
            # an exception mid-read (Ctrl+C, a failed job in `serve`) must not leave ffmpeg
            # decoding the rest of the video in the background
            proc.stdout.close()
            if not finished:
                proc.kill()
            code = proc.wait()
        err.seek(0)
        stderr = err.read().decode(errors="replace")
        if code != 0:
            tail = "\n".join(stderr.strip().splitlines()[-5:])
            raise RuntimeError(f"{error}:\n{tail}")
    if prev is None:  # no frames at all (e.g. start past the end)
        return Motion(fps, np.zeros((0, width), dtype=np.float32)), stderr
    if not columns:
        return Motion(fps, np.frombuffer(means, dtype=np.float32).reshape(-1, 1).copy()), stderr
    return Motion(fps, np.vstack(rows)), stderr


def focus(motion: Motion, window: float = 1.0, still: float = STILL) -> FloatArray:
    """Horizontal position of the action per `window` seconds, 0 = left edge, 1 = right edge.

    The per-frame median column is subtracted first, so motion spread over the whole picture
    (a camera pan, a fade) cancels out, then only columns with at least half the strongest
    column's motion pull the centre. Windows where nothing stands out are NaN, meaning
    "no opinion, stay put".
    """
    cols = motion.columns
    per = max(1, int(round(window * motion.fps)))
    n = len(cols) // per + (1 if len(cols) % per else 0)
    out = np.full(n, np.nan, dtype=np.float32)
    if cols.size == 0:
        return out
    excess = np.clip(cols - np.median(cols, axis=1, keepdims=True), 0, None)
    x = (np.arange(cols.shape[1], dtype=np.float32) + 0.5) / cols.shape[1]
    for i in range(n):
        # row 0 is the placeholder (no previous frame), it would drag the first window down
        lo, hi = max(1, i * per), (i + 1) * per
        if lo >= min(hi, len(cols)) or float(cols[lo:hi].mean()) < still:
            continue
        weights = excess[lo:hi].sum(axis=0)
        # only the strongest motion counts: with two things moving, a plain centroid lands
        # between them where nothing is happening
        weights = np.where(weights >= 0.5 * float(weights.max()), weights, 0)
        total = float(weights.sum())
        if total > 0:
            out[i] = float((weights * x).sum() / total)
    return out
