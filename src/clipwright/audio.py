"""Audio loudness analysis.

Decodes the audio track to 16 kHz mono PCM through ffmpeg (no temp files) and turns it
into a loudness curve: one value per `hop` seconds, in dBFS.
"""

from __future__ import annotations

import subprocess
import threading
from collections import deque
from collections.abc import Callable, Generator, Iterable, Iterator, Sequence
from contextlib import closing
from pathlib import Path

import numpy as np
import numpy.typing as npt

from .probe import require

SAMPLE_RATE = 16_000
SILENCE_DB = -50.0

FloatArray = npt.NDArray[np.float64]


# how much audio is read from ffmpeg at a time: 30 s is ~1 MB of int16 at 16 kHz
CHUNK_SECONDS = 30.0

Int16Array = npt.NDArray[np.int16]
Float32Array = npt.NDArray[np.float32]


def _pcm_chunks(path: Path, sample_rate: int, start: float | None,
                duration: float | None) -> Generator[Int16Array, None, None]:
    """The first audio track as 16-bit mono at `sample_rate`, CHUNK_SECONDS at a time, straight from
    ffmpeg's stdout so the whole track is never in memory at once."""
    seek = ["-ss", f"{start:.3f}"] if start is not None else []
    if duration is not None:
        seek += ["-t", f"{duration:.3f}"]
    proc = subprocess.Popen(
        [require("ffmpeg"), "-v", "error", *seek, "-i", str(path), "-map", "0:a:0", "-vn",
         "-ac", "1", "-ar", str(sample_rate), "-f", "s16le", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    assert proc.stdout is not None and proc.stderr is not None
    # drained on a thread: a damaged file can print an error per packet and fill the pipe
    tail: deque[bytes] = deque(maxlen=5)
    err_pipe = proc.stderr
    drain = threading.Thread(target=lambda: tail.extend(err_pipe), daemon=True)
    drain.start()
    size = max(2, int(sample_rate * CHUNK_SECONDS) * 2)
    odd = b""
    try:
        while data := proc.stdout.read(size):
            data = odd + data
            cut = len(data) - len(data) % 2
            odd = data[cut:]
            if cut:
                yield np.frombuffer(data[:cut], dtype=np.int16)
    finally:
        if proc.poll() is None:
            proc.kill()  # the caller stopped reading early
        proc.stdout.close()
        returncode = proc.wait()
        drain.join()
    if returncode != 0:
        msg = "\n".join(b.decode(errors="replace").rstrip() for b in tail)
        raise RuntimeError(f"ffmpeg could not read the audio of {path.name}:\n{msg}")


class _Samples:
    """float32 samples in [-1, 1], appended a chunk at a time into one buffer sized from the
    expected length (and grown if that was short), so there's no list of chunks to join at the end."""

    def __init__(self, expected: int) -> None:
        self.buf: Float32Array = np.empty(max(expected, 0), dtype=np.float32)
        self.n = 0

    def add(self, chunk: Int16Array) -> None:
        end = self.n + len(chunk)
        if end > len(self.buf):
            grown = np.empty(max(end, int(len(self.buf) * 1.25)), dtype=np.float32)
            grown[: self.n] = self.buf[: self.n]
            self.buf = grown
        np.multiply(chunk, np.float32(1 / 32768), out=self.buf[self.n:end], casting="unsafe")
        self.n = end

    def result(self) -> Float32Array:
        if self.n < len(self.buf) * 0.9:
            return self.buf[: self.n].copy()  # the estimate was far off, don't keep the slack
        return self.buf[: self.n]


class _Meter:
    """loudness_curve() over samples that arrive in pieces. Each window is the same `win` samples
    reduced the same way, so the curve matches loudness_curve() on the whole track exactly."""

    def __init__(self, sample_rate: int, hop: float) -> None:
        self.win = max(1, int(sample_rate * hop))
        self.left: Int16Array = np.zeros(0, dtype=np.int16)
        self.rms: list[FloatArray] = []

    def add(self, chunk: Int16Array) -> None:
        data = np.concatenate([self.left, chunk]) if len(self.left) else chunk
        n = len(data) // self.win
        if n:
            frames = data[: n * self.win].reshape(n, self.win).astype(np.float32) / np.float32(32768)
            self.rms.append(np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1)))
        self.left = data[n * self.win:].copy()

    def result(self) -> FloatArray:
        if not self.rms:
            return np.zeros(0)
        with np.errstate(divide="ignore"):
            db = 20.0 * np.log10(np.concatenate(self.rms))
        return np.maximum(db, SILENCE_DB)


def _reporting(chunks: Iterable[Int16Array], total: int, on_progress: Callable[[float], None] | None,
               ) -> Iterator[Int16Array]:
    """Passes the chunks through, calling on_progress with the share of `total` samples read so far
    (rising, below 1: the caller reports 1 when it's done)."""
    if on_progress is None or total <= 0:
        yield from chunks
        return
    read, last = 0, 0.0
    for chunk in chunks:
        yield chunk
        read += len(chunk)
        f = min(read / total, 0.99)  # the audio can run past the probed duration
        if f > last:
            on_progress(f)
            last = f


def _seconds(path: Path) -> float:
    """The container's duration from ffprobe, 0 if it can't tell. Only used to size the sample
    buffer when the caller didn't say how long the audio is."""
    proc = subprocess.run(
        [require("ffprobe"), "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True,
    )
    try:
        return max(0.0, float(proc.stdout.strip()))
    except ValueError:
        return 0.0


def decode_pcm(path: Path, sample_rate: int = SAMPLE_RATE, start: float | None = None,
               duration: float | None = None, expected: float | None = None,
               on_progress: Callable[[float], None] | None = None) -> Float32Array:
    """Returns the first audio track (or [start, start + duration) of it) as float32 mono in [-1, 1].

    expected: about how many seconds there are (the probed duration), to size the buffer once.
    Without it or `duration`, ffprobe is asked. on_progress gets the share of that read so far."""
    if expected is None:
        expected = duration if duration is not None else max(0.0, _seconds(path) - (start or 0.0))
    samples = _Samples(int(expected * sample_rate))
    # closed here, not when the frame is freed: an exception from on_progress has to stop ffmpeg
    # even while something holds the traceback
    with closing(_pcm_chunks(path, sample_rate, start, duration)) as chunks:
        for chunk in _reporting(chunks, len(samples.buf), on_progress):
            samples.add(chunk)
    return samples.result()


def read_loudness(path: Path, hop: float = 0.5, keep_samples: bool = False, expected: float | None = None,
                  sample_rate: int = SAMPLE_RATE, on_progress: Callable[[float], None] | None = None,
                  ) -> tuple[FloatArray, Float32Array | None]:
    """loudness_curve(decode_pcm(path)) in one streaming pass, plus the samples when keep_samples
    (for whisper). Without them only a chunk of audio is in memory at a time.

    expected: the probed duration in seconds, to size the sample buffer (ffprobe is asked when
    samples are kept and it isn't given). on_progress gets the share of `expected` read so far,
    and isn't called without an estimate."""
    curves, samples = read_curves(path, (hop,), keep_samples=keep_samples, expected=expected,
                                  sample_rate=sample_rate, on_progress=on_progress)
    return curves[0], samples


def read_curves(path: Path, hops: Sequence[float], keep_samples: bool = False, expected: float | None = None,
                sample_rate: int = SAMPLE_RATE, on_progress: Callable[[float], None] | None = None,
                ) -> tuple[list[FloatArray], Float32Array | None]:
    """read_loudness with one curve per hop in `hops`, all from the same decode. --jumpcut uses it
    to get its 50 ms curve alongside the 0.5 s analysis one without reading the track twice."""
    meters = [_Meter(sample_rate, h) for h in hops]
    samples = None
    if keep_samples:
        if expected is None:
            expected = _seconds(path)
        samples = _Samples(int(expected * sample_rate))
    total = int((expected or 0.0) * sample_rate)
    with closing(_pcm_chunks(path, sample_rate, None, None)) as chunks:
        for chunk in _reporting(chunks, total, on_progress):
            for meter in meters:
                meter.add(chunk)
            if samples is not None:
                samples.add(chunk)
    return [m.result() for m in meters], samples.result() if samples is not None else None


def loudness_curve(samples: npt.NDArray[np.float32], sample_rate: int = SAMPLE_RATE, hop: float = 0.5) -> FloatArray:
    """RMS loudness per window in dBFS. Silent windows are clamped to SILENCE_DB."""
    win = max(1, int(sample_rate * hop))
    n = len(samples) // win
    if n == 0:
        return np.zeros(0)
    frames = samples[: n * win].reshape(n, win).astype(np.float64)
    rms = np.sqrt(np.mean(frames**2, axis=1))
    with np.errstate(divide="ignore"):
        db = 20.0 * np.log10(rms)
    return np.maximum(db, SILENCE_DB)


def zscore(x: FloatArray) -> FloatArray:
    """Standardize so loud/quiet is relative to this video, not absolute levels."""
    if len(x) == 0:
        return x
    std = float(np.std(x))
    return (x - float(np.mean(x))) / std if std > 1e-9 else np.zeros_like(x)


def quiet_threshold(db: FloatArray, floor_db: float = -40.0, percentile: float = 10.0) -> float:
    """What counts as "quiet" for this video.

    Real silence (-40 dB) when the video has it. Gameplay with constant music never gets that
    quiet, so fall back to its own quietest 10% so there are still cut points.
    """
    if len(db) == 0 or bool(np.any(db < floor_db)):
        return floor_db
    return float(np.percentile(db, percentile))


def silences(
    db: FloatArray, hop: float, threshold_db: float | None = None, min_len: float = 0.4
) -> list[tuple[float, float]]:
    """Stretches quieter than threshold_db (default: quiet_threshold) lasting min_len+ seconds, as (start, end)."""
    if threshold_db is None:
        threshold_db = quiet_threshold(db)
    out: list[tuple[float, float]] = []
    start: int | None = None
    for i, v in enumerate(db):
        if v < threshold_db:
            if start is None:
                start = i
        elif start is not None:
            if (i - start) * hop >= min_len:
                out.append((start * hop, i * hop))
            start = None
    if start is not None and (len(db) - start) * hop >= min_len:
        out.append((start * hop, len(db) * hop))
    return out
