"""Speech to text with word timestamps (faster-whisper, optional)."""

from __future__ import annotations

import ast
import contextlib
import functools
import importlib.util
import json
import logging
import os
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

# whisper takes raw samples at 16 kHz, which is what audio.decode_pcm produces
from .audio import SAMPLE_RATE, SILENCE_DB


@dataclass(frozen=True)
class Word:
    start: float
    end: float
    text: str


def available() -> bool:
    try:
        import faster_whisper  # noqa: F401
    except ImportError:
        return False
    return True


@functools.cache
def _add_cuda_dll_dirs() -> None:
    """The `gpu` extra installs cuBLAS/cuDNN as pip wheels (nvidia-*). On Windows their DLLs
    live in site-packages/nvidia/<lib>/bin, which isn't on the DLL search path by default."""
    if sys.platform != "win32":
        return
    for base in map(Path, sys.path):
        nvidia = base / "nvidia"
        if nvidia.is_dir():
            for bin_dir in nvidia.glob("*/bin"):
                os.add_dll_directory(str(bin_dir))
                os.environ["PATH"] = f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"


def _is_cuda_error(err: Exception) -> bool:
    msg = str(err).lower()
    return any(k in msg for k in ("cublas", "cudnn", "cuda", "libcudart"))


Fraction = Callable[[float], None]


# rough download sizes of faster-whisper's models, for the "downloading" log line
MODEL_MB = {"tiny": 75, "tiny.en": 75, "base": 145, "base.en": 145, "small": 485, "small.en": 485,
            "medium": 1530, "medium.en": 1530, "large-v1": 3090, "large-v2": 3090, "large-v3": 3090,
            "large": 3090, "turbo": 1620, "large-v3-turbo": 1620}

# the models the CLI help, the review page, the terminal menu and the MCP tool offer. Any other
# name faster-whisper knows still works with --model. turbo is large-v3 with 4 decoder layers
# instead of 32, a 1.6 GB download: on a 240s English talk (RTX 5070 Ti) the whole analysis took
# 21.8s with it, 22.5s with small and 75.8s with large-v3, with the same words as small
OFFERED = ("tiny", "base", "small", "medium", "large-v3", "turbo")


@functools.cache
def _whisper_list(module: str, name: str) -> tuple[str, ...] | None:
    """A literal list (or a dict's keys) from faster-whisper's source: `_MODELS` in utils.py
    (what available_models() returns) and `_LANGUAGE_CODES` in tokenizer.py. Read with ast
    instead of imported: importing any of faster-whisper loads all of it, ctranslate2 and PyAV
    included, about 1.2s, which a run whose transcript is cached never needs. None when
    faster-whisper isn't installed or the name isn't a plain literal there any more."""
    loaded = sys.modules.get(f"faster_whisper.{module}")
    if loaded is not None and isinstance(value := getattr(loaded, name, None), dict | tuple | list):
        return tuple(str(v) for v in value)
    try:
        spec = importlib.util.find_spec("faster_whisper")
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.submodule_search_locations:
        return None
    try:
        tree = ast.parse((Path(next(iter(spec.submodule_search_locations))) / f"{module}.py")
                         .read_text(encoding="utf-8"))
    except (OSError, SyntaxError, ValueError):
        return None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            try:
                value = ast.literal_eval(node.value)
            except ValueError:
                return None
            if isinstance(value, dict | tuple | list) and all(isinstance(v, str) for v in value):
                return tuple(value)
            return None
    return None


def check_model(name: str, paths: bool = True) -> str | None:
    """Why faster-whisper wouldn't load `name`, or None when it would: one of its model sizes, a
    local model folder, or a Hugging Face repo id ("org/model", which it downloads). Also None
    when its list can't be read (faster-whisper missing: the run reports that on its own). For
    checking before a run, whisper itself only says so once the audio is decoded and the scenes
    are scanned. paths=False only takes the sizes (the review page and the MCP tool, which don't
    take a folder or repo id)."""
    sizes = _whisper_list("utils", "_MODELS")
    if sizes is None or name in sizes or (paths and ("/" in name or Path(name).is_dir())):
        return None
    other = ", a model folder or a Hugging Face repo id" if paths else ""
    return f"{name!r} isn't a whisper model (one of {', '.join(sizes)}{other})"


def check_language(code: str) -> str:
    """`code` the way whisper takes it, lowercase (it refuses "EN"), or ValueError when whisper
    doesn't know it. Unchecked when its list can't be read."""
    codes = _whisper_list("tokenizer", "_LANGUAGE_CODES")
    if codes is None:
        return code
    low = code.strip().lower()
    if low in codes:
        return low
    raise ValueError(f"{code!r} isn't a language code whisper knows (one of {', '.join(codes)})")


def ensure_model(model_size: str, log: Callable[[str], None]) -> str:
    """Downloads the model first if it isn't in the Hugging Face cache yet, with a log line,
    since faster-whisper does it silently (about 485 MB for small) and the run looks frozen.
    Returns what to pass to WhisperModel: the local model folder, or model_size unchanged when
    it's a folder already or the check can't be done (faster-whisper then reports any problem
    itself)."""
    if Path(model_size).is_dir():
        return model_size
    try:
        from faster_whisper.utils import download_model
    except ImportError:
        return model_size
    _no_symlink_warning()
    try:
        return str(download_model(model_size, local_files_only=True))
    except ValueError:  # not a known size or a repo id
        return model_size
    except Exception:  # noqa: BLE001 - huggingface_hub's "not in the cache" errors vary by version
        pass
    if _offline():
        raise RuntimeError(f"whisper {model_size} isn't downloaded yet and HF_HUB_OFFLINE is set, so it can't be "
                           "fetched. Run once with internet access, or use a --model that's already downloaded.")
    mb = MODEL_MB.get(model_size)
    log(f"downloading whisper {model_size}" + (f" (about {mb} MB)" if mb else "") + ", only needed once")
    t = time.perf_counter()
    with _no_token_notice():
        path = str(download_model(model_size))
    log(f"downloaded whisper {model_size} in {time.perf_counter() - t:.0f}s")
    return path


SYMLINKS_WARNING = "HF_HUB_DISABLE_SYMLINKS_WARNING"


def _no_symlink_warning() -> None:
    """Turns off huggingface_hub's "your machine does not support symlinks" warning, unless the
    user set HF_HUB_DISABLE_SYMLINKS_WARNING themselves. Windows without developer mode never has
    symlinks and the cache works without them, so there's nothing for the user to do about it.
    huggingface_hub reads the variable once on import, so its constant is set too in case it's
    already loaded."""
    if SYMLINKS_WARNING in os.environ:
        return
    os.environ[SYMLINKS_WARNING] = "1"
    constants = sys.modules.get("huggingface_hub.constants")
    if constants is not None:
        constants.HF_HUB_DISABLE_SYMLINKS_WARNING = True  # type: ignore[attr-defined]


class _DropTokenNotice(logging.Filter):
    """The Hub answers anonymous downloads with an X-HF-Warning header asking for an HF_TOKEN,
    which huggingface_hub logs as a warning. The whisper models are public, so it's noise."""

    def filter(self, record: logging.LogRecord) -> bool:
        return "unauthenticated requests" not in record.getMessage()


@contextlib.contextmanager
def _no_token_notice() -> Iterator[None]:
    """Drops only that notice from huggingface_hub's HTTP logger while the download runs. Any
    other warning, and every error (those are raised), still gets through."""
    logger = logging.getLogger("huggingface_hub.utils._http")
    notice = _DropTokenNotice()
    logger.addFilter(notice)
    try:
        yield
    finally:
        logger.removeFilter(notice)


def _offline() -> bool:
    try:
        from huggingface_hub import constants
    except ImportError:
        return False
    return bool(constants.HF_HUB_OFFLINE)


# Long audio goes to whisper in windows of about this many seconds, so only one window is in
# memory at a time. What decides the size is faster-whisper's feature extraction, which peaks at
# about 1 MB per second of audio it's given (587 MB for 10 minutes, 117 MB for 2; the samples
# themselves are 64 kB a second). Whisper reads 30 s at a time anyway, so a cut at a quiet point
# every 2 minutes costs little.
WINDOW_SECONDS = 120.0
# each cut is moved to the quietest hop within this many seconds of the planned point,
# so it falls between words instead of in the middle of one
CUT_SEARCH = 20.0

Reader = Callable[[float, float], npt.NDArray[np.float32]]


def plan_windows(db: npt.NDArray[np.float64], hop: float, duration: float,
                 length: float = WINDOW_SECONDS, search: float = CUT_SEARCH) -> list[tuple[float, float]]:
    """Splits [0, duration] into back-to-back (start, end) windows of about `length` seconds.

    db is the loudness curve (one value per `hop`). Each cut goes to the middle of the quietest
    hop within `search` seconds of where it would fall (on a tie, the one closest to that). A last
    piece shorter than `search` is merged into the window before it, so there's never a tiny
    window at the end."""
    if duration <= 0:
        return []
    windows: list[tuple[float, float]] = []
    start = 0.0
    while duration - start > length + search:
        target = start + length
        lo = max(int((target - search) / hop), int(start / hop) + 1)
        hi = min(int((target + search) / hop) + 1, len(db))
        if hi > lo:
            quietest = lo + np.flatnonzero(db[lo:hi] == np.min(db[lo:hi]))
            cut = (int(quietest[np.argmin(np.abs((quietest + 0.5) * hop - target))]) + 0.5) * hop
        else:  # the curve is shorter than the probed duration, cut on the plan
            cut = target
        windows.append((start, cut))
        start = cut
    windows.append((start, duration))
    return windows


# The first word whisper hears in its input comes back timed at the start of the speech chunk
# its VAD found, and that chunk is padded by 400 ms, so the word starts up to 0.4 s before it's
# said (its caption shows up early). It's moved to where the sound actually starts, read off a
# fine loudness curve of the window: the first ONSET_HOP frame in the word's span that is
# ONSET_ABOVE_FLOOR dB over the window's noise floor and within ONSET_BELOW_PEAK dB of the word's
# loudest frame.
ONSET_HOP = 0.01
ONSET_ABOVE_FLOOR = 12.0
ONSET_BELOW_PEAK = 25.0
# an onset that would leave the word shorter than this is more likely the next word's sound
# inside whisper's span than this word's, so the word is left alone, unless the caller says
# where the next word starts (see snap_first_word's `limit`)
ONSET_MIN_WORD = 0.1
# with a `limit`, the shortest a snapped word may be when the next word starts right after it
ONSET_MIN_SQUEEZED = 0.05
# a word that starts this long after the one before it is snapped like a window's first word:
# whisper's VAD pads every speech chunk by 400 ms, not just the first, and times the word after
# a pause early the same way (#258)
SNAP_AFTER_GAP = 0.3
# rows of ONSET_HOP frames squared at a time, so the curve never holds a float64 copy of the
# whole window (36 MB for 140 s)
_ONSET_ROWS = 2000


def onset_curve(audio: npt.NDArray[np.float32]) -> npt.NDArray[np.float64]:
    """ONSET_HOP loudness of a window: 100 values a second, so it can be kept after the samples
    are dropped. Same values as audio.loudness_curve at that hop, worked out in float32 a few
    seconds at a time instead of on a float64 copy of the window."""
    win = int(round(SAMPLE_RATE * ONSET_HOP))
    n = len(audio) // win
    frames = np.asarray(audio[: n * win], dtype=np.float32).reshape(n, win)
    out = np.empty(n)
    for i in range(0, n, _ONSET_ROWS):
        block = frames[i:i + _ONSET_ROWS]
        out[i:i + len(block)] = np.einsum("ij,ij->i", block, block) / win
    with np.errstate(divide="ignore"):
        db = 10.0 * np.log10(out)
    return np.maximum(db, SILENCE_DB)


def snap_first_word(word: Word, curve: npt.NDArray[np.float64], offset: float,
                    limit: float | None = None) -> Word:
    """word with its start moved later to where its sound starts, if that's later than whisper
    said. For the first word of a window and every word after a pause (see snap_after_pauses).
    curve is onset_curve() of the window that starts at `offset` on the video's timeline.
    Never moves a start earlier, and leaves the word alone when its span has no clear onset
    (silence, steady noise, or a span off the end of the curve).

    An onset less than ONSET_MIN_WORD before the word's end is only taken with a `limit` (where
    the next word starts): that's the word whisper put almost all inside the pause before it
    (#258). The word then ends ONSET_MIN_WORD after its onset or at `limit`, whichever is first,
    and is only moved if that leaves it ONSET_MIN_SQUEEZED. Sound in the last few frames before
    the next word is more likely that word's, and the word is left alone."""
    lo = max(0, int((word.start - offset) / ONSET_HOP))
    hi = min(len(curve), int(np.ceil((word.end - offset) / ONSET_HOP)))
    if hi - lo < 2:
        return word
    floor = float(np.percentile(curve, 10))
    span = curve[lo:hi]
    threshold = max(floor + ONSET_ABOVE_FLOOR, float(span.max()) - ONSET_BELOW_PEAK)
    loud = np.flatnonzero(span >= threshold)
    if len(loud) == 0:
        return word
    start = offset + (lo + int(loud[0])) * ONSET_HOP
    if start <= word.start:
        return word
    # start is a sum of ONSET_HOP steps, so an onset exactly ONSET_MIN_WORD before the end comes
    # out as 0.0999... and was refused before
    if word.end - start >= ONSET_MIN_WORD - 1e-6:
        return Word(round(start, 3), word.end, word.text)
    if limit is None:
        return word
    end = max(word.end, min(start + ONSET_MIN_WORD, limit))
    if end - start < ONSET_MIN_SQUEEZED - 1e-6:
        return word
    return Word(round(start, 3), round(end, 3), word.text)


def snap_after_pauses(words: list[Word], curve: npt.NDArray[np.float64], offset: float) -> list[Word]:
    """snap_first_word on the first of `words` (one window's, in order) and on each word that
    starts more than SNAP_AFTER_GAP after the one before it. The gap is measured from whisper's
    times before any snapping. A snap never makes a word end later than the next word's start
    (whisper's, which a snap only moves later) or the end of the window, unless whisper already
    had it end there, so it adds no overlap."""
    out: list[Word] = []
    curve_end = offset + len(curve) * ONSET_HOP
    for i, w in enumerate(words):
        if i == 0 or w.start - words[i - 1].end > SNAP_AFTER_GAP:
            limit = words[i + 1].start if i + 1 < len(words) else curve_end
            w = snap_first_word(w, curve, offset, limit=limit)
        out.append(w)
    return out


def _load(model_size: str, device: str, log: Callable[[str], None]) -> object:
    from faster_whisper import WhisperModel

    log(f"loading whisper {model_size} on {'the GPU' if device == 'cuda' else 'the CPU'}")
    path = ensure_model(model_size, log)
    t = time.perf_counter()  # after a first-run download, so this is only the load
    model = WhisperModel(path, device=device, compute_type="float16" if device == "cuda" else "int8")
    log(f"whisper ready in {time.perf_counter() - t:.1f}s")
    return model


def _run(read: Reader, windows: list[tuple[float, float]], model_size: str, device: str,
         language: str | None, on_progress: Fraction | None = None,
         log: Callable[[str], None] = print) -> list[Word]:
    model: Any = _load(model_size, device, log)
    words: list[Word] = []
    total = windows[-1][1] if windows else 0.0
    for start, end in windows:
        audio = read(start, end - start)
        segments, info = model.transcribe(audio, word_timestamps=True, vad_filter=True, language=language)
        curve = onset_curve(audio)  # 100 values a second, for snap_first_word below
        del audio  # whisper keeps its own features, the samples aren't needed while it runs
        before = len(words)
        # segments is a lazy generator, the actual GPU work happens while iterating
        for seg in segments:
            for w in seg.words or []:
                text = w.word.strip()
                if text:
                    words.append(Word(start + float(w.start), start + float(w.end), text))
            if on_progress and total > 0:
                on_progress((start + float(seg.end)) / total)
        words[before:] = snap_after_pauses(words[before:], curve, start)
        del curve
        if language is None and len(words) > before and len(windows) > 1:
            # whisper detects the language per call. Keep the one from the first window with speech
            # for the rest: a window of music or a few shouted words is where it guesses wrong.
            language = info.language
            log(f"language: {language} (detected at {start:.0f}s, used for the rest)")
        # a window with no speech yields no segments, so say it's done here
        if on_progress and total > 0:
            on_progress(end / total)
    return words


def monotonic(cb: Fraction | None) -> Fraction | None:
    """Clamps to [0, 1] and never reports a smaller value than before (the CPU retry after a
    CUDA failure starts over from 0)."""
    if cb is None:
        return None
    best = 0.0

    def report(f: float) -> None:
        nonlocal best
        f = min(1.0, max(0.0, f))
        if f > best:
            best = f
            cb(f)

    return report


def transcribe(
    audio: npt.NDArray[np.float32],
    model_size: str = "small",
    device: str = "auto",
    language: str | None = None,
    log: Callable[[str], None] = print,
    on_progress: Fraction | None = None,
) -> list[Word]:
    """audio: 16 kHz mono float32, all of it in one call to whisper.

    Passing samples instead of a path skips faster-whisper's own PyAV decoding (a second full
    decode, and it breaks with some PyAV versions).

    device="auto" tries CUDA first and falls back to CPU if the CUDA libraries are missing,
    which faster-whisper only reports once decoding starts.

    on_progress gets the fraction of the audio transcribed so far, after each whisper segment.
    """
    return transcribe_windows(lambda _start, _duration: audio, [(0.0, len(audio) / SAMPLE_RATE)],
                              model_size, device, language, log, on_progress)


def transcribe_windows(
    read: Reader,
    windows: list[tuple[float, float]],
    model_size: str = "small",
    device: str = "auto",
    language: str | None = None,
    log: Callable[[str], None] = print,
    on_progress: Fraction | None = None,
) -> list[Word]:
    """Transcribes back-to-back windows (from plan_windows) one at a time with one loaded model.

    read(start, duration) returns that stretch as 16 kHz mono float32; it's called once per
    window, right before whisper needs it, so only one window is in memory. Word times are on
    the whole video's timeline. Whisper doesn't carry context across a cut, which is why the
    cuts should be at quiet points.

    Same device fallback as transcribe(): a CUDA failure starts all windows over on the CPU."""
    progress = monotonic(on_progress)
    if not windows:
        return []
    if device == "cpu":
        return _run(read, windows, model_size, "cpu", language, progress, log)
    _add_cuda_dll_dirs()
    try:
        return _run(read, windows, model_size, "cuda", language, progress, log)
    except (RuntimeError, ValueError, OSError) as err:
        if device == "cuda" or not _is_cuda_error(err):
            raise
        log(f"GPU transcription unavailable ({err}), using CPU. `pip install clipwright[gpu]` fixes this.")
        return _run(read, windows, model_size, "cpu", language, progress, log)


def save_words(words: list[Word], path: Path) -> None:
    """[[start, end, text], ...] so captions can be rebuilt later without running whisper again."""
    path.write_text(json.dumps([[w.start, w.end, w.text] for w in words], ensure_ascii=False), encoding="utf-8")


def load_words(path: Path) -> list[Word]:
    return [Word(float(a), float(b), str(t)) for a, b, t in json.loads(path.read_text(encoding="utf-8"))]


def speech_density(words: list[Word], duration: float, hop: float) -> npt.NDArray[np.float64]:
    """Words per second on the same timeline as the loudness curve."""
    n = int(duration / hop)
    out = np.zeros(n)
    for w in words:
        i = int(((w.start + w.end) / 2) / hop)
        if 0 <= i < n:
            out[i] += 1.0 / hop
    return out


def sentence_ends(words: list[Word]) -> list[float]:
    """Times right after a word that ends a sentence, or before a long pause."""
    ends: list[float] = []
    for i, w in enumerate(words):
        nxt = words[i + 1] if i + 1 < len(words) else None
        if w.text.endswith((".", "!", "?")) or (nxt is not None and nxt.start - w.end > 0.7):
            ends.append(round(w.end + 0.15, 2))
    return ends
