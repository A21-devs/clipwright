"""Jump cuts: find the dead air inside a clip and work out what to keep.

Everything here works on clip-relative seconds (0 = clip start) and is pure, so the render step
only has to turn `Ranges` into trim/concat filters and the captions only have to be retimed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import numpy.typing as npt

from . import audio
from .transcribe import Word

Ranges = list[tuple[float, float]]

HOP = 0.05           # 50 ms loudness resolution, fine enough to cut between words
MIN_SILENCE = 0.5    # pauses shorter than this are part of normal speech rhythm
PAD = 0.1            # audio kept on each side of a cut so words aren't clipped
MIN_KEEP = 0.2       # a kept piece shorter than this is a click or a breath, drop it
RANGE_DB = 25.0      # "silent" = this far below the clip's loud parts
SPEECH_OVER_FLOOR = 6.0  # windows this far over the noise floor are the ones that set the speech level
MIN_SPLIT_DB = 8.0   # speech needs to stand this far over the floor before the floor is used at all
FLOOR_MARGIN = 3.0   # the fixed RANGE_DB threshold is fine as long as it's this far over the floor
SPLIT = 0.4          # with a raised floor, cut below floor + SPLIT * (speech - floor)
STEADY_DB = 3.0      # a background is steady when its quietest 2% and 10% are this close


def noise_floor(sound: npt.NDArray[np.float64]) -> float | None:
    """The clip's steady background level, or None when it doesn't have one.

    The quietest 10% of the windows that aren't digital silence (the caller leaves those out:
    they're under any threshold anyway, and a clip with a muted second or two would otherwise
    get the clamp as its floor). That's only a background when it's flat. Hiss, hum and music
    sit within a dB or so between their 2nd and 10th percentile, while the quiet end of clean
    speech is word tails spread over 10 dB, and using those as a floor cuts comma pauses.
    """
    p2, p10 = np.percentile(sound, [2, 10])
    return float(p10) if p10 - p2 <= STEADY_DB else None


def dead_air_threshold(db: npt.NDArray[np.float64]) -> float:
    """Level below which a stretch counts as dead air, relative to this clip's own speech level.

    An absolute -40 dB misses pauses over room noise or quiet music, and the 10th percentile
    (audio.quiet_threshold) always finds "silence" even in a clip with constant game sound.
    25 dB under the loud parts (90th percentile) catches real pauses and leaves music alone.

    That fixed 25 dB fails when the pauses aren't quiet enough: speech over a noise floor 14 dB
    down never gets 25 dB under itself. So the noise floor is measured too, and when the fixed
    threshold would sit under it (or barely over it) the threshold goes between the two instead.
    Without a steady floor (clean speech, pauses of digital silence) it's the fixed rule.
    That only happens when the speech stands at least MIN_SPLIT_DB over the floor, so a clip of
    steady music with small dips still has no dead air.

    The speech level only looks at windows clearly over the floor (and never at the
    digital-silence clamp), otherwise a clip that's mostly waiting or room hiss with a few
    seconds of talk gets the waiting as its "loud" level. The result stays above the clamp,
    since silences() needs windows strictly below it.
    """
    clamp = audio.SILENCE_DB + 1.0
    sound = db[db > clamp]
    if len(sound) == 0:
        return clamp
    floor = noise_floor(sound)
    if floor is None:
        return max(clamp, float(np.percentile(sound, 90)) - RANGE_DB)
    loud = sound[sound >= floor + SPEECH_OVER_FLOOR]
    speech = float(np.percentile(loud if len(loud) else sound, 90))
    fixed = speech - RANGE_DB
    if fixed >= floor + FLOOR_MARGIN or speech - floor < MIN_SPLIT_DB:
        return max(clamp, fixed)
    return max(clamp, floor + SPLIT * (speech - floor))


def dead_air(samples: npt.NDArray[np.float32], sample_rate: int = audio.SAMPLE_RATE,
             min_silence: float = MIN_SILENCE) -> Ranges:
    """Pauses of min_silence+ seconds in a clip's audio, as clip-relative (start, end)."""
    db = audio.loudness_curve(samples, sample_rate, hop=HOP)
    return audio.silences(db, HOP, dead_air_threshold(db), min_len=min_silence)


def keep_ranges(length: float, pauses: Sequence[tuple[float, float]], pad: float = PAD,
                min_keep: float = MIN_KEEP) -> Ranges:
    """Parts of [0, length] to keep after cutting out each pause (minus `pad` on both sides).

    A pause touching the start or end of the clip is trimmed without padding on that side,
    there's no word there to protect.
    """
    keep: Ranges = []
    pos = 0.0
    for a, b in sorted(pauses):
        a, b = max(0.0, a), min(length, b)
        cut_a = a if a <= 0 else a + pad
        cut_b = b if b >= length else b - pad
        if cut_b - cut_a <= 0 or cut_b <= pos:
            continue
        if cut_a > pos:
            keep.append((pos, cut_a))
        pos = max(pos, cut_b)
    if pos < length:
        keep.append((pos, length))
    kept = [(round(a, 3), round(b, 3)) for a, b in keep if b - a >= min_keep]
    return kept


def kept_duration(ranges: Ranges) -> float:
    return sum(b - a for a, b in ranges)


def retime(t: float, ranges: Ranges) -> float:
    """Clip time -> output time. A time inside a removed part maps to the cut point."""
    out = 0.0
    for a, b in ranges:
        if t < a:
            return out
        if t <= b:
            return out + (t - a)
        out += b - a
    return out


def source_time(t: float, ranges: Ranges) -> float:
    """Output time -> clip time, the inverse of `retime`.

    The output frame at t comes from the kept piece playing at that moment. A time exactly on a
    join belongs to the piece that starts there (that's the frame shown after the cut). Times past
    the end clamp to the end of the last piece, negative times to the start of the first.
    """
    if not ranges:
        return max(0.0, t)
    out = 0.0
    for a, b in ranges:
        if t < out + (b - a):
            return a + max(0.0, t - out)
        out += b - a
    return ranges[-1][1]


def retime_words(words: Sequence[Word], clip_start: float, ranges: Ranges) -> list[Word]:
    """Words (absolute times) -> words on the jump-cut output timeline (0 = first kept frame).

    Words that fall entirely inside a removed part are dropped: their audio is gone, and a
    zero-length word would still show up (unhighlighted) in its caption line.
    """
    out = []
    for w in words:
        a = retime(w.start - clip_start, ranges)
        b = retime(w.end - clip_start, ranges)
        if b - a > 1e-6 or w.end <= w.start:
            out.append(replace(w, start=round(a, 3), end=round(b, 3)))
    return out
