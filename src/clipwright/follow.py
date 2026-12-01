"""Camera path for `--layout follow`: a 9:16 crop window that pans toward the action.

The path is a list of keyframes (time, centre) with the centre as a fraction of the scaled
source width. It starts moving only when the action leaves the middle half of the crop, then
re-centres on it, never faster than `max_speed` widths per second, so it reads as a slow camera
move rather than jitter. At a scene cut in the source it doesn't pan: it jumps to where the action
is in the new shot, like an editor reframing on the cut.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from .motion import FloatArray

Keyframes = list[tuple[float, float]]


def camera_path(focus: FloatArray, step: float, window: float, max_speed: float = 0.12,
                cuts: Sequence[float] = ()) -> Keyframes:
    """Keyframes for the crop centre. `focus[i]` is the action position over [i*step, (i+1)*step)
    (NaN = no opinion), `window` is the crop width as a fraction of the scaled source width.

    `cuts` are scene cut times on the same clock (0 = first window). Window i belongs to the shot
    its middle is in. At a cut the path steps straight to the new shot's first known focus (two
    keyframes at the cut time, which centre_expr turns into a step) instead of panning across the
    new shot, and the smoothing doesn't look across cuts. A window with a cut inside it has no
    opinion, its motion is half one shot and half the other. Several cuts before one window's middle
    are one reframe, at the last of them."""
    if window >= 1.0 or len(focus) == 0:
        return [(0.0, 0.5)]
    half = window / 2

    def reachable(c: float) -> float:
        return min(1.0 - half, max(half, c))

    shots = _shots(len(focus), step, cuts)
    focus = _drop_cut_windows(focus, step, cuts)
    targets = [v for a, b in shots for v in smooth(focus[a:b])]
    first = next((float(v) for v in targets if not math.isnan(v)), 0.5)
    cur = reachable(first)
    keys: Keyframes = [(0.0, cur)]
    moving = False
    limit = max_speed * step
    goal = cur  # last known target, so a still second mid-pan doesn't end the pan
    inside = sorted(c for c in cuts if 0 < c < len(focus) * step)
    next_cut = 0
    shot = 0
    for i, v in enumerate(targets):
        at: float | None = None
        while next_cut < len(inside) and inside[next_cut] <= (i + 0.5) * step:
            at = inside[next_cut]
            next_cut += 1
        if at is not None:
            while shots[shot][1] <= i:
                shot += 1
            seen = next((float(x) for x in targets[i:shots[shot][1]] if not math.isnan(x)), None)
            if seen is not None:
                keys.append((at, cur))
                cur = goal = reachable(seen)
                keys.append((at, cur))
                moving = False
        if not math.isnan(v):
            goal = reachable(float(v))
        target = goal if moving or not math.isnan(v) else cur
        # dead zone with hysteresis: hold still while the action is inside the middle half of the
        # crop, but once a pan starts, keep going until the action is close to the centre again
        # (stopping at the dead zone edge would park every subject a quarter crop off-centre)
        if not moving and abs(target - cur) > window / 4:
            moving = True
        if moving:
            cur += max(-limit, min(limit, target - cur))
            if abs(target - cur) <= window / 16:
                moving = False
        keys.append(((i + 0.5) * step, cur))
    return simplify(keys)


def _shots(n: int, step: float, cuts: Sequence[float]) -> list[tuple[int, int]]:
    """Window index ranges [a, b) of the shots between cuts. A window is in the shot its middle is in."""
    edges = sorted({min(n, max(0, math.ceil(c / step - 0.5))) for c in cuts})
    bounds = [0, *(e for e in edges if 0 < e < n), n]
    return list(zip(bounds, bounds[1:], strict=False))


def _drop_cut_windows(focus: FloatArray, step: float, cuts: Sequence[float]) -> FloatArray:
    """focus with NaN for each window that has a cut strictly inside it. That window's motion is
    part one shot, part the other, plus the cut frame where every pixel changes, so its position
    is somewhere between the two. A short shot has nothing to median it away with."""
    out = np.array(focus, dtype=np.float64)
    for c in cuts:
        i = math.floor(c / step)
        if 0 <= i < len(out) and c - i * step > 1e-6 and (i + 1) * step - c > 1e-6:
            out[i] = math.nan
    return out


def smooth(focus: FloatArray) -> list[float]:
    """Median of each window and its neighbours (ignoring NaN), so one odd window doesn't start a pan.

    At the ends the 3-window span shifts inward instead of shrinking: the median of 2 values is
    their mean, which would start the clip halfway between two spots."""
    out: list[float] = []
    n = len(focus)
    for i in range(n):
        lo = max(0, min(i - 1, n - 3))
        near = [float(v) for v in focus[lo:lo + 3] if not math.isnan(v)]
        if math.isnan(focus[i]):
            out.append(math.nan)
        elif len(near) < 3:
            # the median of 2 is their mean, a spot where nothing may be. With 2 there's no
            # outlier to reject anyway, so trust this window
            out.append(float(focus[i]))
        else:
            out.append(float(np.median(near)))
    return out


def simplify(keys: Keyframes, eps: float = 1e-4) -> Keyframes:
    """Drops keyframes that sit on the line between their neighbours (holds and steady pans)."""
    if len(keys) <= 2:
        return keys
    out = [keys[0]]
    for k in range(1, len(keys) - 1):
        (t0, c0), (t1, c1), (t2, c2) = out[-1], keys[k], keys[k + 1]
        if t2 - t0 < 1e-9:  # both halves of a step at a cut
            out.append(keys[k])
            continue
        expected = c0 + (c2 - c0) * (t1 - t0) / (t2 - t0)
        if abs(c1 - expected) > eps:
            out.append(keys[k])
    out.append(keys[-1])
    return out


def centre_expr(keys: Keyframes) -> str:
    """ffmpeg expression in `t` for the piecewise linear centre: c0 plus one clipped ramp per segment.

    No if/else nesting, so it stays flat however many keyframes there are."""
    expr = f"{keys[0][1]:.4f}"
    for (t0, c0), (t1, c1) in zip(keys, keys[1:], strict=False):
        if abs(c1 - c0) < 1e-6:
            continue
        if t1 - t0 < 1e-3:
            # zero-length segment (a jump cut removed the time in between): a hard step.
            # Skipping it would drop its delta and leave every later position off by that much
            expr += f"{c1 - c0:+.4f}*gte(t,{t0:.3f})"
        else:
            expr += f"{c1 - c0:+.4f}*clip((t-{t0:.3f})/{t1 - t0:.3f},0,1)"
    return expr


def crop_x_expr(keys: Keyframes) -> str:
    """x for ffmpeg's crop filter: the centre in pixels minus half the crop, kept inside the frame."""
    return f"clip(({centre_expr(keys)})*iw-ow/2,0,iw-ow)"
