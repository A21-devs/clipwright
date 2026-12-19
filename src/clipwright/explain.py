"""--explain: a small HTML report of why clips were (or weren't) picked.

One page, no scripts or external files, so it opens from disk and can be attached to an issue.
Each signal the scorer uses gets a lane on a shared timeline:

- score: the best candidate score for a clip starting at each second
- loudness and motion (z-scores), speech (words per second)
- scene cuts as ticks, --keywords hits as labelled marks
- hatched in the score lane: stretches where no clip starts because nothing happens there (a
  still screen, no speech, nothing louder than average), so a gap in the score line has a reason
- a lighter band at the end of the score lane, after a dashed line: the start times where no
  clip of --min seconds (with --jumpcut, of --min seconds of sound) fits before the end (#266)
- with --jumpcut, shaded in the loudness lane: the pauses it cuts out (darker where more of the
  stretch is pause), so a long picked range with a short kept length, or a loud stretch with no
  clip because too much of it is pause, has a reason

The picked clips are shaded across every lane and listed with their score and reasons below.
Long videos are binned down to at most MAX_POINTS points per lane, so a 3 hour VOD is still a
page of a few hundred KB. A binned lane keeps each bin's min and max and is drawn as a band
between them with the max line on top, so a short dip (a pause, a still moment) shows as well as
a short peak (#218).

The binned lanes, cuts and keyword hits (a Timeline) are also saved as <video>_explain.json, so a
clip re-timed on the review page can be shaded at its new range without analysing the video again.
"""

from __future__ import annotations

import html
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from . import jumpcut
from .segment import Clip, Options, Signals, dead_starts

FloatArray = npt.NDArray[np.float64]

MAX_POINTS = 1500
WIDTH = 1000          # SVG user units, the page scales it to the window
LANE_H = 70
GAP = 14
LABEL_W = 120
# lanes whose values are z-scores get a line at 0, the video's average
ZSCORE_LANES = frozenset({"loudness", "motion"})


@dataclass(frozen=True)
class Lane:
    name: str
    values: FloatArray    # on the hop timeline, each bin's max once binned
    hop: float
    note: str = ""
    # each bin's min, when the lane was binned (None: `values` are the samples themselves)
    low: FloatArray | None = None


def best_start_scores(cands: Sequence[Clip], duration: float) -> FloatArray:
    """Highest candidate score per whole second of start time, NaN where no clip starts."""
    out = np.full(max(1, math.ceil(duration)), np.nan)
    for c in cands:
        i = int(c.start)
        if 0 <= i < len(out) and not (c.score <= out[i]):  # NaN compares False, so it's replaced
            out[i] = c.score
    return out


Spans = tuple[tuple[float, float], ...]


def dead_spans(sig: Signals, opt: Options, scores: FloatArray) -> Spans:
    """Seconds of start time where no candidate starts (NaN in `scores`, best_start_scores) and
    the shortest window from there is dead (segment.is_dead), merged into (start, end) spans.
    Gaps shorter than one SVG unit between spans are closed when no clip starts in them either,
    so a 3 hour VOD that flickers between still and not doesn't draw thousands of slivers, and a
    span never covers a second that has a score."""
    dead = dead_starts(sig, opt.min_len)
    if not dead.any():
        return ()
    hops = np.minimum((np.arange(len(scores)) / sig.hop).astype(np.int64), len(dead) - 1)
    empty = np.isnan(scores)
    marked = empty & dead[hops]
    # seconds with a score so far, to tell whether a gap between two spans has one
    scored = np.concatenate(([0], np.cumsum(~empty)))
    close = sig.duration / (WIDTH - LABEL_W)
    spans: list[list[int]] = []
    for i in np.flatnonzero(marked).tolist():
        if spans and i - spans[-1][1] <= close and scored[i] == scored[spans[-1][1]]:
            spans[-1][1] = i + 1
        else:
            spans.append([i, i + 1])
    return tuple((float(a), min(float(b), sig.duration)) for a, b in spans)


Tail = tuple[float, str]


def tail_span(sig: Signals, opt: Options, scores: FloatArray) -> Tail | None:
    """Where the score lane's tail starts, and why: from that whole second on, no clip of
    --min seconds fits before the end of the video (with --jumpcut: no window keeps --min seconds
    of sound before the end), so segment.candidates starts none there. It's on the same
    one-second grid as candidates and never before a second that has a score (best_start_scores).
    None when the video is shorter than --min (it's one clip) or there's no tail."""
    total = sig.duration
    if total < opt.min_len or len(scores) == 0:
        return None
    pauses = sig.pauses
    ends = [b for _, b in pauses] if pauses else []
    last = math.floor(total - opt.min_len)  # the last whole second a range of --min fits after
    t = last
    if pauses and jumpcut.kept_length(pauses, ends, 0.0, total) < opt.min_len - 0.01:
        # not one window keeps --min: candidates goes by the ranges, so does the tail. Checked
        # first, a walk back to 0 would take seconds on a long video (#266 review)
        pauses = None
    if pauses:
        # kept_length only shrinks as the start moves later, give or take a pause clipped below
        # --jumpcut's minimum, so the first start from the end that keeps enough is the edge
        while t >= 0 and jumpcut.kept_length(pauses, ends, t, total) < opt.min_len - 0.01:
            t -= 1
        if t < 0:  # kept_length isn't quite monotonic, so this can still happen
            t, pauses = last, None
    start = t + 1
    scored = np.flatnonzero(~np.isnan(scores))
    if len(scored):
        start = max(start, int(scored[-1]) + 1)
    if start >= total:
        return None
    reason = (f"no clip keeps {opt.min_len:g}s of sound before the end of the video" if pauses
              else f"no clip of {opt.min_len:g}s fits before the end of the video")
    return float(start), reason


PAUSE_BINS = WIDTH - LABEL_W  # one per SVG unit of the plot


def pause_share(pauses: Spans | None, duration: float) -> tuple[float, ...]:
    """--jumpcut's pauses (Signals.pauses) for drawing: the share of each of PAUSE_BINS equal
    stretches of the video that's pause, 0-1, to 2 decimals. A bin is one SVG unit, so a 3 hour
    VOD's thousands of pauses become at most PAUSE_BINS shades, and a bin of mostly talk with a
    pause in it stays light instead of being drawn as all pause. Empty without --jumpcut."""
    if not pauses or duration <= 0:
        return ()
    starts = np.array([a for a, _ in pauses])
    lens = np.array([max(0.0, min(b, duration) - a) for a, b in pauses])
    before = np.concatenate(([0.0], np.cumsum(lens)))  # pause time in the pauses before the k-th
    edges = np.linspace(0.0, duration, PAUSE_BINS + 1)
    # pause time up to each edge: the pauses that start before it, the last one only up to the edge
    k = np.searchsorted(starts, edges, side="right")
    last = np.maximum(k - 1, 0)
    upto = np.where(k > 0, before[last] + np.clip(edges - starts[last], 0.0, lens[last]), 0.0)
    share = np.clip(np.diff(upto) / np.diff(edges), 0.0, 1.0)
    return tuple(round(float(v), 2) for v in share)


def downsample(values: FloatArray, max_points: int = MAX_POINTS) -> FloatArray:
    """At most max_points values, each the max of its bin, so short peaks survive."""
    return bin_range(values, max_points)[1]


def bin_range(values: FloatArray, max_points: int = MAX_POINTS) -> tuple[FloatArray, FloatArray]:
    """(min, max) of each of at most max_points bins, ignoring NaN (a bin of only NaN is NaN).
    Short enough lanes come back as they are, twice."""
    if len(values) <= max_points:
        return values, values
    # more values than bins, so every bin has at least one and the edges strictly increase
    starts = np.linspace(0, len(values), max_points + 1).astype(int)[:-1]
    return np.fmin.reduceat(values, starts), np.fmax.reduceat(values, starts)


def _x(t: float, duration: float) -> float:
    return LABEL_W + (WIDTH - LABEL_W) * (t / duration if duration > 0 else 0.0)


def _span(values: FloatArray, low: FloatArray | None = None) -> tuple[float, float] | None:
    """A lane's (min, max) over its finite values (and its bin minimums when it has them), None
    when it has none."""
    finite = values[np.isfinite(values)]
    if len(finite) == 0:
        return None
    lo, hi = float(finite.min()), float(finite.max())
    if low is not None and np.isfinite(low).any():
        lo = min(lo, float(np.nanmin(low)))
    return lo, hi


def _y(v: float, lo: float, hi: float, y0: float) -> float:
    """Where value v sits in a lane scaled to lo..hi. A flat lane sits at the bottom."""
    span = hi - lo if hi - lo > 1e-9 else 1.0
    return y0 + LANE_H - 4 - (v - lo) / span * (LANE_H - 8)


def _path(values: FloatArray, step: float, duration: float, y0: float,
          span: tuple[float, float] | None = None) -> str:
    """SVG path for a lane: scaled to `span` (default the lane's own range), gaps (NaN) break the
    line."""
    span = span or _span(values)
    if span is None:
        return ""
    lo, hi = span
    parts: list[str] = []
    pen_up = True
    for i, v in enumerate(values):
        if not math.isfinite(float(v)):
            pen_up = True
            continue
        x = _x(i * step, duration)
        parts.append(f"{'M' if pen_up else 'L'}{x:.1f},{_y(float(v), lo, hi, y0):.1f}")
        pen_up = False
    return " ".join(parts)


def _band(low: FloatArray, high: FloatArray, step: float, duration: float, y0: float,
          span: tuple[float, float]) -> str:
    """SVG path filling between each bin's min and max: one closed shape per run of finite bins,
    along the maxima and back along the minima."""
    lo, hi = span
    ok = np.isfinite(low) & np.isfinite(high)
    parts: list[str] = []
    i, n = 0, len(high)
    while i < n:
        if not ok[i]:
            i += 1
            continue
        j = i
        while j < n and ok[j]:
            j += 1
        top = [f"{_x(k * step, duration):.1f},{_y(float(high[k]), lo, hi, y0):.1f}" for k in range(i, j)]
        bottom = [f"{_x(k * step, duration):.1f},{_y(float(low[k]), lo, hi, y0):.1f}" for k in range(j - 1, i - 1, -1)]
        parts.append("M" + " L".join(top + bottom) + " Z")
        i = j
    return " ".join(parts)


def _value(v: float) -> str:
    """A lane's min or max for its label: 3 significant digits (whole numbers from 100 up, never
    1e+03), no -0."""
    text = f"{v:.0f}" if abs(v) >= 100 else f"{v:.3g}"
    return "0" if text in ("-0", "0") else text


def _scale(values: FloatArray, y0: float, zero_line: bool, low: FloatArray | None = None) -> list[str]:
    """SVG for a lane's scale: its max next to the top of the plot and its min next to the bottom,
    and for z-scores a faint line at 0 (the video's average) when 0 is inside the range."""
    span = _span(values, low)
    if span is None:
        return []
    lo, hi = span
    out: list[str] = []
    if zero_line and lo < 0 < hi:
        y = _y(0.0, lo, hi, y0)
        out.append(f'<line class="zero" x1="{LABEL_W}" x2="{WIDTH}" y1="{y:.1f}" y2="{y:.1f}"/>')
    # right-aligned just left of the plot: inside it they'd sit on the line, which is at the
    # bottom at the lane's minimum
    x = LABEL_W - 4
    if hi - lo > 1e-9:
        out.append(f'<text class="scale" x="{x}" y="{y0 + 11}">{_value(hi)}</text>')
    # a flat lane's line is drawn at the bottom, so its one value goes there too
    out.append(f'<text class="scale" x="{x}" y="{y0 + LANE_H - 4}">{_value(lo)}</text>')
    return out


def _clock(t: float) -> str:
    m, s = divmod(int(round(t)), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _length(span: float, rendered: float) -> str:
    if span - rendered > 0.5:
        return f"{rendered:.0f}s after cutting pauses, {span:.0f}s range"
    return f"{span:.0f}s"


def _wrap(text: str, width: int) -> list[str]:
    lines: list[str] = []
    for word in text.split():
        if lines and len(lines[-1]) + 1 + len(word) <= width:
            lines[-1] += " " + word
        else:
            lines.append(word)
    return lines


def lanes(sig: Signals, cands: Sequence[Clip]) -> list[Lane]:
    """`cands` is segment.candidates' list, the one the clips were picked from. Scoring every
    window again here would double the cost of picking (about 3s on a 3 hour video)."""
    duration = sig.duration
    out = [Lane("score", best_start_scores(cands, duration), 1.0,
                "best clip starting at each second")]
    if np.any(sig.loudness):
        out.append(Lane("loudness", np.asarray(sig.loudness, dtype=np.float64), sig.hop, "z-score"))
    if sig.motion is not None and np.any(sig.motion):
        out.append(Lane("motion", np.asarray(sig.motion, dtype=np.float64), sig.hop, "z-score"))
    if sig.speech is not None:
        out.append(Lane("speech", np.asarray(sig.speech, dtype=np.float64), sig.hop, "words per second"))
    return out


@dataclass(frozen=True)
class Timeline:
    """Everything the report draws except the picked clips: the lanes binned to at most
    MAX_POINTS values (each lane's hop is the binned step), the cuts, the keyword hits and the
    settings line."""
    duration: float
    lanes: tuple[Lane, ...]
    cuts: tuple[float, ...]
    keywords: tuple[tuple[float, str], ...]
    settings: str
    # start times where no clip starts because nothing happens there (dead_spans)
    dead: Spans = ()
    # --jumpcut's pauses: the share of each of PAUSE_BINS stretches that's pause (pause_share),
    # and their total in seconds. Empty and 0 without --jumpcut
    pauses: tuple[float, ...] = ()
    paused: float = 0.0
    # the start time from which no clip fits before the end, with the reason (tail_span)
    tail: Tail | None = None


def timeline(sig: Signals, opt: Options, cands: Sequence[Clip]) -> Timeline:
    binned: list[Lane] = []
    rows = lanes(sig, cands)
    dead = dead_spans(sig, opt, rows[0].values)
    tail = tail_span(sig, opt, rows[0].values)
    if tail is not None:
        # the tail has its own reason; a still stretch running into it stops where it starts
        dead = tuple((a, min(b, tail[0])) for a, b in dead if a < tail[0])
    for lane in rows:
        low, values = bin_range(lane.values)
        step = lane.hop * len(lane.values) / len(values) if len(values) else lane.hop
        binned.append(Lane(lane.name, values, step, lane.note, low if len(values) < len(lane.values) else None))
    settings = (f"{opt.count} clips, {opt.min_len:g}-{opt.max_len:g}s, "
                f"at least {opt.min_gap:g}s apart, {_clock(sig.duration)} of video")
    if sig.pauses is not None:
        settings += ", --jumpcut"
    paused = sum(max(0.0, min(b, sig.duration) - a) for a, b in sig.pauses or ())
    return Timeline(sig.duration, tuple(binned), tuple(sig.cuts), tuple(sig.keywords), settings, dead,
                    pause_share(sig.pauses, sig.duration), round(paused, 2), tail)


def save_timeline(tl: Timeline, path: Path) -> None:
    def finite(values: FloatArray) -> list[float | None]:  # JSON has no NaN
        return [float(v) if math.isfinite(float(v)) else None for v in values]

    data = {"version": 3, "duration": tl.duration, "settings": tl.settings, "cuts": list(tl.cuts),
            "keywords": [[t, p] for t, p in tl.keywords], "dead": [[a, b] for a, b in tl.dead],
            "pauses": list(tl.pauses), "paused": tl.paused,
            # added within version 3: older readers ignore it, older files have none
            "tail": None if tl.tail is None else [tl.tail[0], tl.tail[1]],
            "lanes": [{"name": ln.name, "hop": ln.hop, "note": ln.note, "values": finite(ln.values),
                       "low": None if ln.low is None else finite(ln.low)}
                      for ln in tl.lanes]}
    path.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")


def load_timeline(path: Path) -> Timeline:
    """Raises OSError if the file can't be read and ValueError if it isn't a saved Timeline."""
    try:
        data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        if data.get("version") not in (1, 2, 3):
            raise ValueError(f"unknown version {data.get('version')!r}")

        def floats(values: list[float | None]) -> FloatArray:
            return np.array([np.nan if v is None else float(v) for v in values])

        # version 1 has no "low": those lanes are drawn as a line only, like they were
        rows = tuple(Lane(str(ln["name"]), floats(ln["values"]), float(ln["hop"]), str(ln["note"]),
                          None if ln.get("low") is None else floats(ln["low"])) for ln in data["lanes"])
        if any(ln.low is not None and len(ln.low) != len(ln.values) for ln in rows):
            raise ValueError("a lane's low and values differ in length")
        # "dead" came after version 1 shipped, older files have none
        dead = tuple((float(a), float(b)) for a, b in data.get("dead", []))
        # and "pauses" with version 3: an older --jumpcut report is redrawn without them
        pauses = tuple(float(v) for v in data.get("pauses", []))
        raw_tail = data.get("tail")
        tail = None if raw_tail is None else (float(raw_tail[0]), str(raw_tail[1]))
        return Timeline(float(data["duration"]), rows, tuple(float(t) for t in data["cuts"]),
                        tuple((float(t), str(p)) for t, p in data["keywords"]), str(data["settings"]), dead,
                        pauses, float(data.get("paused", 0.0)), tail)
    except (KeyError, TypeError, AttributeError) as e:
        raise ValueError(f"not a saved report timeline ({e!r})") from e


def build_html(sig: Signals, opt: Options, cands: Sequence[Clip], picked: Sequence[Clip], title: str,
               lengths: Sequence[float] | None = None) -> str:
    """The report page. `cands` are all the scored windows (segment.candidates), `picked` the
    clips that were rendered (in any order). `lengths` are the rendered lengths in the same order
    as `picked`, when they differ from the ranges (--jumpcut)."""
    return page(timeline(sig, opt, cands), picked, title, lengths)


def page(tl: Timeline, picked: Sequence[Clip], title: str, lengths: Sequence[float] | None = None) -> str:
    """build_html from a Timeline, for drawing the same signals with different clips."""
    duration = tl.duration
    rows = list(tl.lanes)
    # one extra lane for the cut ticks and keyword marks
    height = (len(rows) + 1) * (LANE_H + GAP) + 30
    svg: list[str] = [f'<svg viewBox="0 0 {WIDTH} {height}" role="img" '
                      f'aria-label="signals over time with the picked clips shaded">',
                      '<defs><pattern id="dead" width="6" height="6" patternUnits="userSpaceOnUse" '
                      'patternTransform="rotate(45)"><line class="hatch" x1="0" y1="0" x2="0" y2="6"/>'
                      '</pattern></defs>']
    order = sorted(range(len(picked)), key=lambda i: picked[i].start)
    clips = [picked[i] for i in order]
    rendered = [lengths[i] for i in order] if lengths is not None else [c.duration for c in clips]
    # backgrounds and labels first, then the picks shaded over them, then the lines on top
    for i, lane in enumerate([*rows, Lane("cuts", np.zeros(0), 1.0, f"{len(tl.cuts)} scene cuts")]):
        y0 = i * (LANE_H + GAP)
        svg.append(f'<rect class="lane" x="{LABEL_W}" y="{y0}" width="{WIDTH - LABEL_W}" height="{LANE_H}"/>')
        svg.append(f'<text class="name" x="4" y="{y0 + 20}">{html.escape(lane.name)}</text>')
        for k, line in enumerate(_wrap(lane.note, 20)):
            svg.append(f'<text class="note" x="4" y="{y0 + 36 + 12 * k}">{html.escape(line)}</text>')
    # the score lane is always first
    if tl.tail is not None:
        a, why = tl.tail
        x0, x1 = _x(a, duration), _x(duration, duration)
        svg.append(f'<rect class="tail" x="{x0:.1f}" y="0" width="{max(1.0, x1 - x0):.1f}" height="{LANE_H}">'
                   f'<title>{_clock(a)}-{_clock(duration)}: {html.escape(why)}</title></rect>')
        svg.append(f'<line class="tail-edge" x1="{x0:.1f}" x2="{x0:.1f}" y1="0" y2="{LANE_H}"/>')
    for a, b in tl.dead:
        x0, x1 = _x(a, duration), _x(b, duration)
        svg.append(f'<rect class="dead" x="{x0:.1f}" y="0" width="{max(1.0, x1 - x0):.1f}" height="{LANE_H}">'
                   f'<title>{_clock(a)}-{_clock(b)}: {DEAD_REASON}</title></rect>')
    for n, (c, length) in enumerate(zip(clips, rendered, strict=True), 1):
        x0, x1 = _x(c.start, duration), _x(c.end, duration)
        svg.append(f'<rect class="pick" x="{x0:.1f}" y="0" width="{max(1.0, x1 - x0):.1f}" '
                   f'height="{height - 30}"><title>clip {n}: {_clock(c.start)}-{_clock(c.end)} '
                   f'({_length(c.duration, length)}), score {c.score:.2f}</title></rect>')
        svg.append(f'<text class="num" x="{(x0 + x1) / 2:.1f}" y="{height - 34}">{n}</text>')
    # --jumpcut's pauses over the loudness lane, on top of the picks so they show inside a picked
    # range too (a track with no loudness lane is flat: no pauses)
    loud_row = next((i for i, lane in enumerate(rows) if lane.name == "loudness"), None)
    if loud_row is not None:
        y0 = loud_row * (LANE_H + GAP)
        svg.extend(_pause_rects(tl.pauses, duration, y0))
    for i, lane in enumerate(rows):
        y0 = i * (LANE_H + GAP)
        svg.extend(_scale(lane.values, y0, lane.name in ZSCORE_LANES, lane.low))
        span = _span(lane.values, lane.low)
        if span is None:
            continue
        if lane.low is not None:
            band = _band(lane.low, lane.values, lane.hop, duration, y0, span)
            if band:
                svg.append(f'<path class="band b{i}" d="{band}"/>')
        svg.append(f'<path class="line l{i}" d="{_path(lane.values, lane.hop, duration, y0, span)}"/>')
    y0 = len(rows) * (LANE_H + GAP)
    for t in tl.cuts:
        x = _x(t, duration)
        svg.append(f'<line class="cut" x1="{x:.1f}" x2="{x:.1f}" y1="{y0 + 4}" y2="{y0 + LANE_H / 2}"/>')
    for t, phrase in tl.keywords:
        x = _x(t, duration)
        svg.append(f'<line class="kw" x1="{x:.1f}" x2="{x:.1f}" y1="{y0 + LANE_H / 2}" y2="{y0 + LANE_H - 4}">'
                   f'<title>{_clock(t)} "{html.escape(phrase)}"</title></line>')
    # time axis
    ticks = 6
    for k in range(ticks + 1):
        t = duration * k / ticks
        # the first and last labels are anchored inside the drawing so they aren't cut off
        anchor = "start" if k == 0 else "end" if k == ticks else "middle"
        svg.append(f'<text class="tick" text-anchor="{anchor}" x="{_x(t, duration):.1f}" '
                   f'y="{height - 8}">{_clock(t)}</text>')
    svg.append("</svg>")

    items = "".join(
        f"<li><b>{n}.</b> {_clock(c.start)} - {_clock(c.end)} ({_length(c.duration, length)}), "
        f"score {c.score:.2f}{': ' + html.escape(', '.join(c.reasons)) if c.reasons else ''}</li>"
        for n, (c, length) in enumerate(zip(clips, rendered, strict=True), 1))
    dead_total = sum(b - a for a, b in tl.dead)
    note = (f'<p class="settings">Hatched in the score lane ({_clock(dead_total)} of start times): '
            f'{DEAD_REASON}.</p>' if tl.dead else "")
    if tl.tail is not None:
        note += (f'<p class="settings">Lighter at the end of the score lane, after the dashed line '
                 f'(start times from {_clock(tl.tail[0])} on): {html.escape(tl.tail[1])}.</p>')
    if tl.pauses and loud_row is not None:
        note += (f'<p class="settings">Shaded in the loudness lane ({_clock(tl.paused)} in all): {PAUSE_REASON}, '
                 f'darker where more of it is pause. A clip\'s range runs past its length by the pauses in '
                 f'it, up to twice its length.</p>')
    return _PAGE.format(title=html.escape(title), settings=html.escape(tl.settings), note=note,
                        svg="\n".join(svg), items=items or "<li>no clips</li>")


def _pause_rects(share: Sequence[float], duration: float, y0: float) -> list[str]:
    """One rect per run of bins with the same pause share (to the nearest 10%, and at least 10%
    where there's any pause, so short pauses spread over a long video still show), shaded by it."""
    out: list[str] = []
    step = duration / len(share) if share else 0.0
    levels = [max(0.1, round(v * 10) / 10) if v > 0 else 0.0 for v in share]
    i, n = 0, len(levels)
    while i < n:
        j = i + 1
        while j < n and levels[j] == levels[i]:
            j += 1
        if levels[i] > 0:
            a, b = i * step, j * step
            x0, x1 = _x(a, duration), _x(b, duration)
            what = PAUSE_REASON if levels[i] >= 1 else f"{levels[i]:.0%} {PAUSE_REASON}"
            out.append(f'<rect class="pause" x="{x0:.1f}" y="{y0}" width="{x1 - x0:.1f}" height="{LANE_H}" '
                       f'fill-opacity="{levels[i]:g}"><title>{_clock(a)}-{_clock(b)}: {what}</title></rect>')
        i = j
    return out


DEAD_REASON = "no clip starts here: still screen, no speech, nothing loud"
PAUSE_REASON = "pauses --jumpcut cuts out"


_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>clipwright: {title}</title>
<style>
:root {{ --bg: #fff; --fg: #1d1d1f; --muted: #6e6e73; --lane: #f4f4f6; --pick: rgba(255, 196, 0, .28);
         --cut: #8e8e93; --kw: #d70015; --l0: #0a66c2; --l1: #2e7d32; --l2: #8e24aa; --l3: #ef6c00; }}
@media (prefers-color-scheme: dark) {{
  :root {{ --bg: #161618; --fg: #f2f2f7; --muted: #98989d; --lane: #232326; --pick: rgba(255, 196, 0, .22);
           --cut: #8e8e93; --kw: #ff6961; --l0: #64a8ff; --l1: #7bd389; --l2: #d39bff; --l3: #ffb454; }}
}}
body {{ background: var(--bg); color: var(--fg); font: 15px/1.5 system-ui, sans-serif; margin: 0 auto;
        max-width: 1100px; padding: 16px; }}
h1 {{ font-size: 20px; margin: 0 0 4px; word-break: break-all; }}
p.settings {{ color: var(--muted); margin: 0 0 16px; }}
svg {{ width: 100%; height: auto; display: block; }}
.lane {{ fill: var(--lane); }}
.pick {{ fill: var(--pick); }}
.name {{ fill: var(--fg); font-size: 13px; font-weight: 600; }}
.note, .tick, .scale {{ fill: var(--muted); font-size: 10px; }}
.scale {{ font-variant-numeric: tabular-nums; text-anchor: end; }}
.zero {{ stroke: var(--muted); stroke-width: .6; stroke-dasharray: 3 3; opacity: .6; }}
.num {{ fill: var(--fg); font-size: 12px; font-weight: 700; text-anchor: middle; }}
.line {{ fill: none; stroke-width: 1.2; }}
.l0 {{ stroke: var(--l0); stroke-width: 1.6; }} .l1 {{ stroke: var(--l1); }}
.l2 {{ stroke: var(--l2); }} .l3 {{ stroke: var(--l3); }}
/* the stroke keeps a dip one bin wide (under a pixel) a clear line, the fill is for the wide parts */
.band {{ fill-opacity: .25; stroke-width: .8; stroke-opacity: .5; stroke-linejoin: round; }}
.b0 {{ fill: var(--l0); stroke: var(--l0); }} .b1 {{ fill: var(--l1); stroke: var(--l1); }}
.b2 {{ fill: var(--l2); stroke: var(--l2); }} .b3 {{ fill: var(--l3); stroke: var(--l3); }}
.cut {{ stroke: var(--cut); stroke-width: 1; }}
.kw {{ stroke: var(--kw); stroke-width: 2; }}
.dead {{ fill: url(#dead); }}
.tail {{ fill: var(--muted); opacity: .14; }}
.tail-edge {{ stroke: var(--muted); stroke-width: 1; stroke-dasharray: 3 3; }}
.pause {{ fill: var(--muted); opacity: .35; }}
.hatch {{ stroke: var(--muted); stroke-width: 1.5; opacity: .45; }}
ol {{ padding-left: 0; list-style: none; }}
</style>
</head>
<body>
<h1>{title}</h1>
<p class="settings">{settings}</p>
{note}
{svg}
<h2>Picked clips</h2>
<ol>{items}</ol>
</body>
</html>
"""
