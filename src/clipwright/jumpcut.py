"""Jump cuts: find the dead air inside a clip and work out what to keep.

Everything here works on clip-relative seconds (0 = clip start) and is pure, so the render step
only has to turn `Ranges` into trim/concat filters and the captions only have to be retimed.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Callable, Sequence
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
EXTEND_TRIES = 5     # re-plans when a clip is lengthened to make up for its cut pauses
MIN_RATE = 0.25      # grow at most 4x what's missing in one step, even if the last part was all pause
RANGE_DB = 25.0      # "silent" = this far below the clip's loud parts
SPEECH_OVER_FLOOR = 6.0  # windows this far over the noise floor are the ones that set the speech level
MIN_SPLIT_DB = 8.0   # speech needs to stand this far over the floor before the floor is used at all
FLOOR_MARGIN = 3.0   # the fixed RANGE_DB threshold is fine as long as it's this far over the floor
SPLIT = 0.4          # with a raised floor, cut below floor + SPLIT * (speech - floor)
STEADY_DB = 3.0      # a background is steady when its quietest 2% and 10% are this close
# Bumped when the pause rules above or in track_dead_air change, so pauses saved in the analysis
# cache by an older version are found again instead of reused.
REVISION = 1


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
    That only happens when the speech stands at least MIN_SPLIT_DB over the floor, so a clip of
    steady music with small dips still has no dead air.
    Without a steady floor (clean speech, pauses of digital silence) it's the fixed rule.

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


def track_dead_air(db: npt.NDArray[np.float64], window: float, hop: float = HOP,
                   min_silence: float = MIN_SILENCE) -> Ranges:
    """Pauses of min_silence+ seconds over a whole track, from its `hop` loudness curve, in seconds
    from the start of the track.

    dead_air() sets its threshold from one clip's audio. Over a whole video a single threshold
    would let one quiet or noisy section decide for everything, so the track is split into
    windows of `window` seconds (about a clip's length, --max) that overlap by half, each gets
    dead_air_threshold of its own audio, and every hop uses the threshold of the window whose
    centre is nearest. That stays close to what dead_air() finds on the clips picked from it.
    """
    n = len(db)
    if n == 0:
        return []
    w = max(1, int(round(window / hop)))
    if n <= w:
        threshold = np.full(n, dead_air_threshold(db))
    else:
        step = max(1, w // 2)
        starts = list(range(0, n - w + 1, step))
        if starts[-1] != n - w:
            starts.append(n - w)  # the end of the track gets a window of its own
        levels = np.array([dead_air_threshold(db[s:s + w]) for s in starts])
        centres = np.array(starts, dtype=np.float64) + w / 2
        # the hop belongs to the window after the midpoint between two centres it has passed
        nearest = np.searchsorted((centres[:-1] + centres[1:]) / 2, np.arange(n) + 0.5)
        threshold = levels[nearest]
    below = np.concatenate(([False], db < threshold, [False]))
    edges = np.diff(below.astype(np.int8))
    begins, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return [(round(a * hop, 3), round(b * hop, 3)) for a, b in zip(begins.tolist(), ends.tolist(), strict=True)
            if (b - a) * hop >= min_silence]


def track_pauses_key(window: float) -> str:
    """What track_dead_air's result depends on besides the audio, for the analysis cache."""
    return f"{HOP:g}|{MIN_SILENCE:g}|{window:g}|r{REVISION}"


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


def kept_length(pauses: Sequence[tuple[float, float]], ends: Sequence[float], start: float, end: float,
                min_silence: float = MIN_SILENCE, pad: float = PAD, min_keep: float = MIN_KEEP) -> float:
    """How long [start, end] of a video would render with --jumpcut, from the video's pauses
    (track_dead_air, sorted) and their end times (`ends`, to find the first one quickly).

    Mirrors pipeline.plan_cuts: the pauses are clipped to the range, a clipped piece shorter than
    min_silence wouldn't be found in the clip's own audio, the rest is kept_duration(keep_ranges())
    (to within keep_ranges' rounding to 1 ms), and a range that would lose everything renders as
    it is. Written out instead of calling keep_ranges because segment.candidates calls it a few
    times per window, about 200k times for a 3 h video.
    """
    length = end - start
    pos = kept = 0.0
    cut = False
    for i in range(bisect_right(ends, start), len(pauses)):  # not a slice: that copies the rest
        a, b = pauses[i]
        if a >= end:
            break
        a, b = max(a, start) - start, min(b, end) - start
        if b - a < min_silence:
            continue
        cut_a = a if a <= 0 else a + pad
        cut_b = b if b >= length else b - pad
        if cut_b - cut_a <= 0 or cut_b <= pos:
            continue
        cut = True
        if cut_a - pos >= min_keep:
            kept += cut_a - pos
        pos = max(pos, cut_b)
    if not cut:
        return length
    if length - pos >= min_keep:
        kept += length - pos
    return kept if kept > 0 else length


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


def extend_to_min(start: float, end: float, min_len: float, max_len: float, lo: float, hi: float,
                  plan: Callable[[float, float], Ranges | None], boundaries: Sequence[float] = (),
                  snap: float = 2.5, tries: int = EXTEND_TRIES) -> tuple[float, float, Ranges | None]:
    """Grows [start, end] until what's left after cutting its pauses is at least min_len.

    Clips are picked by range length and the pauses are cut afterwards, so a picked range can
    render far under --min. `plan(start, end)` gives the clip-relative ranges to keep (None: no
    cuts). The end moves forward first, up to `hi` (the next clip or the end of the video), then
    the start moves back down to `lo`. New edges go to the next boundary (a pause or sentence
    end, sorted) within `snap` seconds outward, so a clip doesn't end mid-word.

    The added audio can have pauses of its own, so it plans again, up to `tries` times. The first
    step adds what's missing, later ones scale that by how much of the last added stretch was
    kept, so footage that's half pauses doesn't take a step per halving. That can overshoot
    min_len, but never adds more than max_len minus what's kept, so the result stays a length
    the clip was allowed to be. When there's no room left it returns what it has, still short.

    Returns the new range and its keep ranges.
    """
    keep = plan(start, end)
    kept = kept_duration(keep) if keep else end - start
    rate = 1.0  # how much of the last added stretch survived the cuts
    for _ in range(tries):
        short = min_len - kept
        if short <= 0.01:
            break
        grow = min(short / max(rate, MIN_RATE), max_len - kept)
        new_end = min(hi, end + grow)
        new_start = max(lo, start - (grow - (new_end - end)))
        if new_end > end:
            i = bisect_left(boundaries, new_end)
            if i < len(boundaries) and boundaries[i] <= min(hi, new_end + snap):
                new_end = boundaries[i]
        if new_start < start:
            i = bisect_right(boundaries, new_start)
            if i > 0 and boundaries[i - 1] >= max(lo, new_start - snap):
                new_start = boundaries[i - 1]
        new_start, new_end = round(new_start, 2), round(new_end, 2)
        if new_start >= start and new_end <= end:
            break  # boxed in by the neighbours or the video's ends
        added = (start - min(start, new_start)) + (max(end, new_end) - end)
        start, end = min(start, new_start), max(end, new_end)
        keep = plan(start, end)
        now = kept_duration(keep) if keep else end - start
        rate, kept = max(0.0, now - kept) / added, now
    return start, end, keep
