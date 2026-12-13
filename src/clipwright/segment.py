"""Picks the best clip windows from per-second signals.

Everything here is pure (numbers in, numbers out) so it's easy to test.

Signals, all on a timeline of `hop` seconds:
- loudness: z-scored dB, how loud this moment is compared to the rest of the video
- speech: words per second from the transcript (0 if no transcript)
- cuts: scene cut timestamps (scored by density relative to the whole video's cut rate)
- keywords: when and which --keywords phrases were said
- motion: how much the picture changes, z-scored like loudness (see motion_signal)
- still: which hops have (almost) nothing moving on screen, from the raw motion

A window where the picture is frozen, nobody talks and nothing is louder than average isn't a
candidate at all (see is_dead), so a video with little going on gets fewer clips instead of
clips of a still frame.

A window's score rewards sustained energy, a strong peak (something happens), talking,
movement on screen, and a good first few seconds (the hook). Clips are then snapped to quiet moments or
sentence ends so they don't start or stop mid-word, and picked greedily without overlap.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np
import numpy.typing as npt

from . import jumpcut
from .audio import zscore

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class Clip:
    start: float
    end: float
    score: float
    reasons: tuple[str, ...] = field(default_factory=tuple)

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass(frozen=True)
class Signals:
    hop: float
    loudness: FloatArray            # z-scored
    speech: FloatArray | None = None  # words/sec per hop
    cuts: tuple[float, ...] = ()
    boundaries: tuple[float, ...] = ()  # good cut points: silence midpoints, sentence ends
    # --keywords hits: (time the phrase starts, phrase), see keywords.find
    keywords: tuple[tuple[float, str], ...] = ()
    # z-scored motion per hop (motion_signal), None when it wasn't measured
    motion: FloatArray | None = None
    # per hop: True where the raw motion is under motion.STILL. None when it wasn't measured,
    # and then no window counts as dead (is_dead)
    still: npt.NDArray[np.bool_] | None = None
    # --jumpcut: the video's pauses (jumpcut.track_dead_air), in seconds. None without --jumpcut
    pauses: tuple[tuple[float, float], ...] | None = None
    # the audio track is there but pure silence (Roblox recordings, muted OBS tracks): render()
    # has nothing to normalize, so the run skips the loudness passes
    silent_audio: bool = False

    @property
    def duration(self) -> float:
        return len(self.loudness) * self.hop

    @property
    def cut_rate(self) -> float:
        """Average scene cuts per minute over the whole video."""
        return len(self.cuts) / (self.duration / 60) if self.duration > 0 else 0.0

    def __post_init__(self) -> None:
        # the scoring uses bisect on these, so they have to be sorted
        object.__setattr__(self, "cuts", tuple(sorted(self.cuts)))
        object.__setattr__(self, "boundaries", tuple(sorted(self.boundaries)))
        object.__setattr__(self, "keywords", tuple(sorted(self.keywords)))
        if self.pauses is not None:
            object.__setattr__(self, "pauses", tuple(sorted(self.pauses)))


@dataclass(frozen=True)
class Options:
    count: int = 6
    min_len: float = 20.0
    max_len: float = 55.0
    min_gap: float = 5.0          # seconds between picked clips
    hook_len: float = 3.0
    snap: float = 2.5             # how far a boundary may move a start/end


# Each --keywords hit inside a window adds this much, for at most KEYWORD_CAP hits. A 20s stretch
# two standard deviations louder than the rest of the video scores about 4 and steady talking adds
# up to 1.5, so two hits outrank that loud stretch with no keyword, while a single hit only wins
# over quieter moments.
KEYWORD_WEIGHT = 2.5
KEYWORD_CAP = 3
KEYWORD_TAIL = 1.0  # seconds at the end of a window where a hit doesn't count

# Motion counts less than loudness: with sound, a stretch two standard deviations louder still
# beats one moving that much more. With a silent track (Roblox's recorder) it's what decides.
MOTION_WEIGHT = 0.4
MOTION_HEAD_WEIGHT = 0.2

# Scene cuts: the bonus grows from 0 at the video's average cut rate to CUT_WEIGHT at CUT_FULL
# times it. On real gameplay recordings (6-7 cuts/min) about 1 in 10 windows cuts at twice the
# average and 1 in 100 at three times. The floor keeps a video with one or two cuts in an hour
# from making any single cut huge.
CUT_WEIGHT = 0.3
CUT_FULL = 3.0
# The bonus measures density over at least this many seconds. In a 20s window three cuts are
# already 9/min, so without it the shortest allowed clip would win on a couple of lucky cuts.
CUT_SPAN = 40.0
CUT_RATE_FLOOR = 0.5  # cuts per minute
CUT_FLICKER = 20.0    # cuts per minute above which it's flicker, not action


PEAK_Q = 0.95


def _mean(x: FloatArray) -> float:
    """np.mean for a non-empty 1-D slice: the same sum and divide, without its checks."""
    return float(x.sum() / len(x))


def _peak(seg: FloatArray) -> float:
    """np.percentile(seg, 95), bit for bit, without numpy's generic quantile setup.

    candidates scores ~32k windows on a 3 hour video and np.percentile was half of that time,
    almost all of it argument handling around a 40-110 value slice. This partitions for the two
    neighbouring values and interpolates the way numpy's "linear" method does, including its
    index formula and its two-sided lerp, so the picks don't move."""
    n = len(seg)
    virtual = (n - 1) * PEAK_Q  # numpy's index for the linear method
    lo = int(virtual)
    hi = min(lo + 1, n - 1)
    part = np.partition(seg, (lo, hi))
    # numpy scalars, so a float32 slice is interpolated in float32 like numpy does it
    below, above = part[lo], part[hi]
    t = virtual - lo
    diff = above - below
    # numpy lerps from the nearer end to keep it monotonic
    return float(above - diff * (1 - t) if t >= 0.5 else below + diff * t)


def _window_score(sig: Signals, a: int, b: int, hook: int,
                  span: tuple[float, float] | None = None) -> tuple[float, list[str]]:
    """Score of the hop range [a, b). `span` is the clip's exact (start, end) in seconds when it's
    known; a and b are floored to the hop, so they can start up to a hop before the clip does."""
    seg = sig.loudness[a:b]
    if len(seg) == 0:
        return float("-inf"), []
    mean = _mean(seg)
    peak = _peak(seg)
    head = _mean(sig.loudness[a:a + hook]) if hook > 0 else 0.0
    score = 1.0 * mean + 0.6 * peak + 0.4 * head
    reasons: list[str] = []
    if peak > 1.5:
        reasons.append("loud moment")
    if head > 0.8:
        reasons.append("strong start")
    if sig.speech is not None:
        talk = _mean(sig.speech[a:b])
        score += 0.5 * min(talk, 3.0)
        if talk > 1.5:
            reasons.append("lots of talking")
    if sig.motion is not None:
        moving = _mean(sig.motion[a:b]) if b > a else 0.0
        start = _mean(sig.motion[a:a + hook]) if hook > 0 else 0.0
        score += MOTION_WEIGHT * moving + MOTION_HEAD_WEIGHT * start
        if moving > 0.8:
            reasons.append("lots of movement")
    t0, t1 = a * sig.hop, b * sig.hop
    n_cuts = bisect_left(sig.cuts, t1) - bisect_left(sig.cuts, t0)
    if n_cuts:
        per_min = n_cuts / ((t1 - t0) / 60)
        # Cut density counts relative to the video's own rate, like loudness is z-scored.
        # Gameplay cuts 6+ times a minute everywhere (camera snaps, UI popups), so an absolute
        # scale would be maxed in every window.
        dense = n_cuts / (max(t1 - t0, CUT_SPAN) / 60)
        ratio = dense / max(sig.cut_rate, CUT_RATE_FLOOR)
        lift = min(max((ratio - 1.0) / (CUT_FULL - 1.0), 0.0), 1.0)
        score += CUT_WEIGHT * lift
        # a ton of cuts = menu flicker / loading screens
        if per_min > CUT_FLICKER:
            score -= 0.5
        elif per_min >= 2 and lift >= 0.5:
            reasons.append("scene changes")
    if sig.keywords:
        # a phrase in the last second would be cut off mid-word, or right after it's said
        k0, k1 = span or (t0, t1)  # a hit before the real start would be cut off
        hits = sig.keywords[bisect_left(sig.keywords, (k0, "")):bisect_left(sig.keywords, (k1 - KEYWORD_TAIL, ""))]
        if hits:
            score += KEYWORD_WEIGHT * min(len(hits), KEYWORD_CAP)
            said = list(dict.fromkeys(p for _, p in hits))
            reasons.append("said " + ", ".join(f'"{p}"' for p in said))
    return score, reasons


# A window is dead when at least this share of its hops are still, it has no words and at most
# DEAD_LOUD_SHARE of its hops are louder than the video's average (so its loudest 5% isn't).
# On the 14 min Roblox recording from #142 the two padding clips were 100% still, the four
# with action 28-72%.
DEAD_STILL_SHARE = 0.9
DEAD_LOUD_SHARE = 0.05


@dataclass(frozen=True)
class _Counts:
    """Running counts for is_dead, worked out once per candidates call so each window costs two
    lookups instead of a pass over its hops: still[i] is the number of still hops before hop i,
    loud[i] the number louder than average, words[i] the number with speech."""
    still: npt.NDArray[np.int64]
    loud: npt.NDArray[np.int64]
    words: npt.NDArray[np.int64] | None


def _counts(sig: Signals) -> _Counts | None:
    if sig.still is None:
        return None
    def running(flags: npt.NDArray[np.bool_]) -> npt.NDArray[np.int64]:
        return np.concatenate(([0], np.cumsum(flags, dtype=np.int64)))
    return _Counts(running(np.asarray(sig.still, dtype=bool)), running(np.asarray(sig.loudness) > 0),
                   None if sig.speech is None else running(np.asarray(sig.speech) > 0))


def is_dead(sig: Signals, a: int, b: int, counts: _Counts | None = None) -> bool:
    """Nothing happens in the hop range [a, b): the picture is frozen, nobody talks and nothing is
    loud. A slideshow with narration isn't dead (speech), nor is a still screen with loud game
    audio. Without the still signal nothing is dead, there's no way to tell, and the same goes for
    a range that runs past the end of it. `counts` is _counts(sig), to save working it out again."""
    if sig.still is None or b <= a or b > min(len(sig.still), len(sig.loudness)):
        return False
    c = counts or _counts(sig)
    if c is None or c.still[b] - c.still[a] < DEAD_STILL_SHARE * (b - a):
        return False
    if c.words is not None:
        last = len(c.words) - 1
        if c.words[min(b, last)] - c.words[min(a, last)] > 0:
            return False
    return bool(c.loud[b] - c.loud[a] <= DEAD_LOUD_SHARE * (b - a))


def dead_starts(sig: Signals, length: float) -> npt.NDArray[np.bool_]:
    """Per hop: is_dead for the window of `length` seconds starting there, for every start at
    once. False where the window would run past the end of the still signal, or without it. For
    the --explain report, which marks where no clip can start because nothing happens."""
    n = int(length / sig.hop)
    out = np.zeros(len(sig.loudness), dtype=bool)
    c = _counts(sig)
    limit = min(len(sig.still), len(sig.loudness)) if sig.still is not None else 0
    if c is None or n <= 0 or limit < n:
        return out
    a = np.arange(limit - n + 1)
    b = a + n
    dead = (c.still[b] - c.still[a] >= DEAD_STILL_SHARE * n) & (c.loud[b] - c.loud[a] <= DEAD_LOUD_SHARE * n)
    if c.words is not None:
        last = len(c.words) - 1
        dead &= c.words[np.minimum(b, last)] - c.words[np.minimum(a, last)] <= 0
    out[:len(a)] = dead
    return out


def motion_signal(energy: FloatArray) -> FloatArray:
    """Per-hop motion energy (motion.per_hop) as a score signal. Frame differences are heavy
    tailed: a still screen is ~0, normal play a few units, and a cut or a flash 50+ for a frame.
    log1p squashes the spikes before z-scoring, so one cut doesn't set the scale for the rest."""
    return zscore(np.log1p(np.clip(np.asarray(energy, dtype=np.float64), 0, None)))


def _snap(t: float, points: tuple[float, ...], limit: float) -> float:
    """Nearest point within `limit` of t (points must be sorted), or t itself."""
    i = bisect_left(points, t)
    best, dist = t, limit
    for p in points[max(0, i - 1): i + 1]:
        d = abs(p - t)
        if d <= dist:
            best, dist = p, d
    return best


GROW_TRIES = 8  # --jumpcut: steps to lengthen a window until its kept length reaches the target
# --jumpcut: a window's range stops growing at this many times its target length. One that's more
# pause than sound would join bits of talk minutes apart across a long silence.
MAX_GROWTH = 2.0


def candidates(sig: Signals, opt: Options, step: float = 1.0) -> list[Clip]:
    """Windows of --min, the middle and --max seconds starting every `step` seconds, with their
    edges snapped to boundaries, scored.

    With --jumpcut (sig.pauses set) those lengths are what's left after the pauses are cut, so a
    window's range runs past its length by however much of it is pauses, and a window that can't
    keep --min seconds within MAX_GROWTH times its length, or before the end of the video, isn't a
    candidate (unless none can, then it's the ranges as without it). Scores stay per second of
    range, so pauses don't make a window score higher. Without it the range is the length.
    """
    total = sig.duration
    if total < opt.min_len:
        return [Clip(0.0, total, 0.0, ("whole video is shorter than one clip",))] if total > 0 else []
    lengths = sorted({opt.min_len, (opt.min_len + opt.max_len) / 2, opt.max_len})
    hook = int(round(opt.hook_len / sig.hop))
    counts = _counts(sig)
    pauses = sig.pauses
    ends = [b for _, b in pauses] if pauses else []

    def kept(a: float, b: float) -> float:
        return jumpcut.kept_length(pauses, ends, a, b) if pauses else b - a

    out: list[Clip] = []
    t = 0.0
    while t + opt.min_len <= total:
        for length in lengths:
            if t + length > total:
                break
            raw_end = t + length
            if pauses:
                for _ in range(GROW_TRIES):
                    short = length - kept(t, raw_end)
                    if short <= 0.01 or raw_end >= min(total, t + MAX_GROWTH * length):
                        break
                    raw_end = min(total, t + MAX_GROWTH * length, raw_end + short)
            start = _snap(t, sig.boundaries, opt.snap)
            end = _snap(raw_end, sig.boundaries, opt.snap)
            end = min(end, total)
            size = kept(start, end)
            if not (opt.min_len <= size <= opt.max_len) or start < 0:
                start, end = t, raw_end
                size = kept(start, end)
                if pauses and not (opt.min_len - 0.01 <= size <= opt.max_len + 0.01):
                    continue  # not enough sound left before the end of the video
            a, b = int(start / sig.hop), int(end / sig.hop)
            if counts is not None and is_dead(sig, a, b, counts):
                continue
            score, reasons = _window_score(sig, a, b, hook, span=(start, end))
            # tiny preference for longer clips when scores tie
            out.append(Clip(round(start, 2), round(end, 2), score + 0.01 * size / opt.max_len, tuple(reasons)))
        t += step
    if pauses and not out:
        # not one window keeps --min seconds of sound: pick by range like without --jumpcut,
        # and the render warns that the clip came out short
        return candidates(replace(sig, pauses=None), opt, step)
    return out


def pick(cands: list[Clip], opt: Options) -> list[Clip]:
    """Greedy best-first selection with no overlaps (plus min_gap), returned in time order.

    Greedy can come up short of `count` when a pick in the middle of a short video blocks the room
    on both sides (#209). Then the most clips that fit, up to `count`, are picked instead, keeping
    as many of greedy's best picks as still allows that many (see _fill)."""
    chosen = greedy_pick(cands, opt)
    if len(chosen) < opt.count:
        chosen = _fill(cands, chosen, opt)
    return sorted(chosen, key=lambda c: c.start)


def greedy_pick(cands: Sequence[Clip], opt: Options) -> list[Clip]:
    """The best-first pick alone, in score order: the best separate windows, which is what the
    --pick shortlist wants (it isn't trying to make `count` clips, so it has no use for _fill)."""
    chosen: list[Clip] = []
    for c in sorted(cands, key=lambda c: c.score, reverse=True):
        if len(chosen) >= opt.count:
            break
        if _apart(c, chosen, opt.min_gap):
            chosen.append(c)
    return chosen


def _apart(c: Clip, others: Sequence[Clip], gap: float) -> bool:
    return all(c.end + gap <= o.start or c.start >= o.end + gap for o in others)


def _fill(cands: list[Clip], greedy: list[Clip], opt: Options) -> list[Clip]:
    """More clips than greedy's, if more fit: the most that fit (up to opt.count), keeping
    greedy's top k picks for the largest k that still leaves room for that many, with the rest
    the best total score around them. So the best window stays whenever it can, and is only given
    up when the clips can't all fit with it (the 39s case in #209). greedy is in score order."""
    unconstrained = _most_that_fit(cands, opt.count, opt.min_gap)
    most = len(unconstrained)
    if most <= len(greedy):
        return greedy

    def keeping(k: int) -> list[Clip] | None:
        kept = greedy[:k]
        rest = _most_that_fit([c for c in cands if _apart(c, kept, opt.min_gap)], most - k, opt.min_gap)
        return kept + rest if k + len(rest) == most else None

    # keeping more of greedy's picks only takes room away, so if k works every smaller k does:
    # binary search for the largest k (a few DP passes, not one per pick)
    found, lo, hi = unconstrained, 0, len(greedy)  # k = 0 is the unconstrained fit
    while lo < hi:
        k = (lo + hi + 1) // 2
        if (attempt := keeping(k)) is not None:
            found, lo = attempt, k
        else:
            hi = k - 1
    return found


def _most_that_fit(cands: list[Clip], count: int, gap: float) -> list[Clip]:
    """The most candidates, up to `count`, that fit with no overlaps and `gap` seconds between
    them, and of those the set with the highest total score.

    Weighted interval scheduling with a cap on the number picked. Sorted by end, `best[k][i]` is
    the highest total of k clips taken from the first i candidates: either candidate i-1 isn't in
    it (best[k][i-1]) or it is, after k-1 clips that end `gap` before it starts. That's a running
    max over the candidates, so each k is one numpy pass: about 50 ms for count 6 on a 3 hour
    video's 32,000 candidates."""
    if count <= 0 or not cands:
        return []
    order = sorted(cands, key=lambda c: c.end)
    ends = [c.end for c in order]
    scores = np.array([c.score for c in order])
    # how many candidates end early enough to go before each one (the same test greedy uses,
    # with a hair of slack so a clip ending exactly `gap` before another isn't lost to rounding)
    before = np.array([bisect_right(ends, c.start - gap + 1e-9) for c in order])
    n = len(order)
    prev = np.zeros(n + 1)  # k = 0: nothing picked, total 0
    levels: list[npt.NDArray[np.float64]] = []
    for _ in range(count):
        take = prev[before] + scores  # candidate j last, after the best k-1 that end before it
        cur = np.empty(n + 1)
        cur[0] = -np.inf
        np.maximum.accumulate(take, out=cur[1:])
        if not np.isfinite(cur[n]):
            break  # no room for one more
        levels.append(take)
        prev = cur
    # walk back from the most clips that fit: the last candidate of the best set among the first
    # i is the one whose `take` is that running max, then the rest end before it
    picked: list[Clip] = []
    i = n
    for take in reversed(levels):
        j = int(np.argmax(take[:i]))
        picked.append(order[j])
        i = int(before[j])
    return picked


def find_clips(sig: Signals, opt: Options) -> list[Clip]:
    return pick(candidates(sig, opt), opt)
