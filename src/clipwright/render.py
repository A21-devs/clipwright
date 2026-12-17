"""Renders one clip to an MP4 with ffmpeg (1080x1920 by default, or square / 4:5 / landscape)."""

from __future__ import annotations

import functools
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from . import ffprogress, follow, jumpcut, motion, scenes, speaker
from .probe import MediaInfo, require

Layout = Literal["crop", "blur", "fit", "follow", "speaker"]
# every layout, in the order the CLI, the review page and error messages list them (blur is the default)
LAYOUTS: tuple[Layout, ...] = ("blur", "crop", "follow", "speaker", "fit")
PANNED: tuple[Layout, ...] = ("follow", "speaker")  # layouts that move a 9:16 crop window over time

W, H = 1080, 1920
# output frame per --aspect. 9:16 is the shorts default; 16:9 keeps the original landscape shape
# (YouTube, X), 1:1 and 4:5 are what feed posts look best at.
Aspect = Literal["9:16", "1:1", "4:5", "16:9"]
ASPECTS: dict[str, tuple[int, int]] = {"9:16": (W, H), "1:1": (1080, 1080), "4:5": (1080, 1350),
                                       "16:9": (1920, 1080)}


def frame_size(aspect: str) -> tuple[int, int]:
    """(width, height) of the rendered frame. ValueError for an aspect that isn't offered."""
    try:
        return ASPECTS[aspect]
    except KeyError:
        raise ValueError(f"aspect must be one of {', '.join(ASPECTS)}") from None
SAFE_NAME = re.compile(r"[A-Za-z0-9_.-]+")


@dataclass(frozen=True)
class RenderOptions:
    layout: Layout = "blur"
    encoder: str = "auto"           # auto | h264_nvenc | libx264
    quality: int = 21               # CQ for nvenc, CRF for x264 (lower = better)
    max_fps: int = 60
    normalize_audio: bool = True
    jumpcut: bool = False           # cut out pauses inside the clip (needs audio)
    aspect: str = "9:16"            # a key of ASPECTS
    caption_style: str = "bold"     # a key of captions.STYLES
    hook: bool = False              # title at the top for the first seconds


@functools.cache
def has_encoder(name: str) -> bool:
    out = subprocess.run([require("ffmpeg"), "-hide_banner", "-encoders"], capture_output=True, text=True)
    return f" {name} " in out.stdout


# what --encoder takes: the H.264 encoders the command builder knows how to drive
ENCODERS = ("auto", "h264_nvenc", "libx264")


@functools.cache
def encoder_error(name: str) -> str | None:
    """Why `name` can't encode on this machine, or None when it can. Being listed by
    `ffmpeg -encoders` doesn't mean it runs: NVENC is compiled into most Windows builds but fails
    on machines without an NVIDIA GPU or with an older driver. Encode a few frames to find out
    for real."""
    if not has_encoder(name):
        return f"this ffmpeg has no {name} encoder"
    proc = subprocess.run(
        [require("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=256x256:d=0.2",
         "-c:v", name, "-f", "null", "-"],
        capture_output=True, text=True,
    )
    if proc.returncode == 0:
        return None
    # the encoder's own lines say why ("Driver does not support the required nvenc API version...",
    # "No capable devices found"), the rest is ffmpeg's generic fallout from it
    own = [line.split("] ", 1)[1].strip() for line in proc.stderr.splitlines()
           if line.startswith(f"[{name} @") and "] " in line]
    lines = own or [line.strip() for line in proc.stderr.splitlines() if line.strip()]
    return "; ".join(lines[:2]) or f"ffmpeg exited with {proc.returncode}"


def encoder_works(name: str) -> bool:
    return encoder_error(name) is None


def pick_encoder(requested: str) -> str:
    if requested != "auto":
        return requested
    return "h264_nvenc" if encoder_works("h264_nvenc") else "libx264"


def video_filter(layout: Layout, subtitle_file: str | None, fps: float, max_fps: int,
                 crop_x: str | None = None, size: tuple[int, int] = (W, H)) -> str:
    """filter_complex graph from [0:v] to [vout], `size` wide and tall. `crop_x` is the x
    expression for "follow" and "speaker" (without one they behave like "crop")."""
    W, H = size  # noqa: N806 - same names as the module defaults, so the graphs read the same
    if layout == "crop" or (layout in PANNED and not crop_x):
        g = f"[0:v]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},setsar=1[v]"
    elif layout in PANNED:
        g = (f"[0:v]scale={W}:{H}:force_original_aspect_ratio=increase,"
             f"crop=w={W}:h={H}:x='{crop_x}':y='(ih-oh)/2',setsar=1[v]")
    elif layout == "fit":
        g = (f"[0:v]scale={W}:{H}:force_original_aspect_ratio=decrease,"
             f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:black,setsar=1[v]")
    else:  # blur: the video fits the width, a blurred zoomed copy fills the rest
        g = (f"[0:v]split[a][b];"
             f"[a]scale={W // 4}:{H // 4}:force_original_aspect_ratio=increase,crop={W // 4}:{H // 4},"
             f"boxblur=10:2,eq=brightness=-0.12,scale={W}:{H}[bg];"
             f"[b]scale={W}:{H}:force_original_aspect_ratio=decrease[fg];"
             f"[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1[v]")
    last = "v"
    if fps > max_fps:
        g += f";[{last}]fps={max_fps}[vf]"
        last = "vf"
    if subtitle_file:
        g += f";[{last}]ass={subtitle_file}[vout]"
    else:
        g += f";[{last}]null[vout]"
    return g


TARGET_LUFS = -14.0
PEAK_LIMIT = 0.841  # -1.5 dBFS, linear
MAX_GAIN_DB = 24.0


def parse_integrated(stderr: str) -> float | None:
    """input_i from the JSON block loudnorm prints in measuring mode. None for silence."""
    start, end = stderr.rfind("{"), stderr.rfind("}")
    if start < 0 or end < start:
        return None
    try:
        value = json.loads(stderr[start:end + 1]).get("input_i")
        i = float(value)
    except (json.JSONDecodeError, TypeError, ValueError):
        return None
    return i if i > -70 else None  # -inf / near-silent: nothing to normalize


def gain_chain(gain_db: float) -> str:
    """Make-up gain followed by a peak limiter.

    Plain loudnorm can't hit -14 LUFS on peaky speech: it refuses to push true peak past the
    limit and silently drops to its cautious dynamic mode (measured -18 to -19 LUFS on test
    clips). Gain + limiter gets to the target and keeps peaks at -1.5 dBFS.
    """
    return f"volume={gain_db:.2f}dB,alimiter=limit={PEAK_LIMIT}:attack=5:release=50:level=disabled"


def measure(info: MediaInfo, start: float, end: float, chain: str | None = None,
            on_progress: ffprogress.Fraction | None = None) -> float | None:
    af = f"{chain + ',' if chain else ''}loudnorm=I={TARGET_LUFS}:print_format=json"
    cmd = [require("ffmpeg"), "-hide_banner", "-nostats", "-ss", f"{start:.3f}", "-t", f"{end - start:.3f}",
           "-i", str(info.path), "-map", "0:a:0", "-af", af, "-f", "null", "-"]
    proc = ffprogress.run(cmd, end - start, on_progress)
    return parse_integrated(proc.stderr) if proc.returncode == 0 else None


# measure passes after the first one, each through the gain chain
CORRECTIONS = 4
# how close to TARGET_LUFS a measured pass has to land to stop correcting
GAIN_TOLERANCE = 0.5
# lowest dB-of-loudness-per-dB-of-gain a secant step trusts, so one step is at most 4x the error
MIN_SLOPE = 0.25
# the part of a clip's render progress the loudness passes get. On a 28s speech clip all five
# passes (the most it can take) took 4.7s and the x264 encode 4.5s; when the gain converges
# sooner the bar jumps ahead
GAIN_SHARE = 0.4
# the part the follow/speaker analysis gets; the gain passes and the encode split the rest. Measured
# on 28s clips with x264: reading motion took 0.37s of an 11.6s follow render (TTS over gameplay)
# and 0.43s of 3.1s (Roblox, silent track); reading faces 2.8s of 10.9s and 0.69s of 3.2s.
ANALYSIS_SHARE = {"follow": 0.1, "speaker": 0.25}


def clamp_gain(gain: float) -> float:
    return max(-MAX_GAIN_DB, min(MAX_GAIN_DB, gain))


def fit_gain(info: MediaInfo, start: float, end: float,
             on_progress: ffprogress.Fraction | None = None) -> float | None:
    """Gain that lands the clip on TARGET_LUFS after limiting. The limiter eats some loudness
    on peaky audio, so measure once more through the chain and correct.

    Each pass decodes the clip's audio again, 0.4-0.95s on a 28s TTS speech clip from an H.264/AAC
    MP4 (30-70x realtime, it varied between runs); that clip now takes four passes. On a 28s range
    of a Roblox recording the one pass took 2.0s (14x). on_progress gets the fraction
    of the most passes it can take, so it jumps to 1.0 when the gain converges early."""
    def slot(i: int) -> ffprogress.Fraction | None:
        if on_progress is None:
            return None
        return lambda f: on_progress((i + f) / (1 + CORRECTIONS))

    loud = measure(info, start, end, on_progress=slot(0))
    if loud is None:
        return None
    gain = clamp_gain(TARGET_LUFS - loud)
    # the more gain, the more the limiter eats, so adding the remaining error undershoots: on
    # TTS speech each dB of gain only bought about 0.5 dB and four corrections ended at -15.3.
    # Step along the line through the last two measured points instead (secant), starting from
    # the unchained pass as the point at 0 dB.
    prev_gain, prev_loud = 0.0, loud
    for i in range(CORRECTIONS):
        after = measure(info, start, end, gain_chain(gain), on_progress=slot(1 + i))
        if after is None or abs(TARGET_LUFS - after) < GAIN_TOLERANCE:
            break
        step = gain - prev_gain
        slope = (after - prev_loud) / step if step else 1.0
        # gain can't buy more than its own dB of loudness; a flat or negative slope (noise in the
        # measurement, the limiter fully engaged) would send the next guess far off
        slope = max(MIN_SLOPE, min(1.0, slope))
        prev_gain, prev_loud = gain, after
        gain = clamp_gain(gain + (TARGET_LUFS - after) / slope)
        if gain == prev_gain:  # pinned at +-MAX_GAIN_DB, another pass would measure the same
            break
    if on_progress is not None:
        on_progress(1.0)
    return gain


def jumpcut_filter(keep: jumpcut.Ranges, audio: bool, gain: str | None) -> str:
    """Graph that keeps only the `keep` ranges (clip-relative) of [0:v] (and [0:a:0]) and joins
    them, ending in [jv] (and [aout], with the gain chain applied).

    trim + concat rather than select/setpts: select needs setpts=N/FRAME_RATE/TB to close the
    gaps, which drifts against the audio on variable frame rate recordings."""
    n = len(keep)
    g = f"[0:v]split={n}" + "".join(f"[s{i}]" for i in range(n)) + ";"
    if audio:
        g += f"[0:a:0]asplit={n}" + "".join(f"[t{i}]" for i in range(n)) + ";"
    pairs = ""
    for i, (a, b) in enumerate(keep):
        g += f"[s{i}]trim=start={a:.3f}:end={b:.3f},setpts=PTS-STARTPTS[v{i}];"
        if audio:
            g += f"[t{i}]atrim=start={a:.3f}:end={b:.3f},asetpts=PTS-STARTPTS[a{i}];"
        pairs += f"[v{i}][a{i}]" if audio else f"[v{i}]"
    if audio:
        g += f"{pairs}concat=n={n}:v=1:a=1[jv][ja];[ja]{gain or 'anull'}[aout]"
    else:
        g += f"{pairs}concat=n={n}:v=1:a=0[jv]"
    return g


def build_command(info: MediaInfo, start: float, end: float, out: Path, opts: RenderOptions,
                  subtitle_file: str | None = None, gain_db: float | None = None,
                  crop_x: str | None = None, keep: jumpcut.Ranges | None = None) -> list[str]:
    """`keep`: clip-relative ranges to keep (jump cuts). None, or one range covering the whole
    clip, renders it straight through."""
    enc = pick_encoder(opts.encoder)
    gain = gain_chain(gain_db) if info.has_audio and opts.normalize_audio and gain_db is not None else None
    graph = video_filter(opts.layout, subtitle_file, info.fps, opts.max_fps, crop_x, frame_size(opts.aspect))
    cut = keep is not None and len(keep) > 0 and keep != [(0.0, round(end - start, 3))]
    if keep is not None and cut:
        graph = jumpcut_filter(keep, info.has_audio, gain) + ";" + graph.replace("[0:v]", "[jv]", 1)
    # the filter graph reads [0:v], make sure it's the stream we probed (not a cover image)
    graph = graph.replace("[0:v]", f"[0:{info.video_stream}]", 1)
    cmd = [require("ffmpeg"), "-hide_banner", "-y", "-ss", f"{start:.3f}", "-t", f"{end - start:.3f}",
           "-i", str(info.path), "-filter_complex", graph, "-map", "[vout]"]
    if info.has_audio:
        cmd += ["-map", "[aout]" if cut else "0:a:0", "-c:a", "aac", "-b:a", "160k", "-ar", "48000"]
        if gain and not cut:
            cmd += ["-af", gain]
    if enc == "h264_nvenc":
        cmd += ["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", str(opts.quality), "-b:v", "0"]
    else:
        cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(opts.quality)]
    cmd += ["-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
    return cmd


def clip_cuts(cuts: Sequence[float], start: float, end: float) -> list[float]:
    """Source scene cut times inside (start, end), on the clip's clock (0 = start)."""
    return [round(c - start, 3) for c in sorted(cuts) if start < c < end]


def exact_clip_cuts(info: MediaInfo, cuts: Sequence[float], start: float, end: float,
                    log: Callable[[str], None] | None = None) -> list[float]:
    """clip_cuts with each cut moved to its real frame first. The analysis found them on a 5 fps
    copy, and a crop step has to change with the picture, not up to 0.1 s away from it. If that
    ffmpeg run fails the cuts keep their 5 fps times and `log` gets one line saying so."""
    missed = 0

    def failed(n: int) -> None:
        nonlocal missed
        missed += n

    exact = scenes.refine_all(info.path, info.video_stream, [c for c in cuts if start < c < end], info.fps,
                              on_fail=failed)
    if missed and log:
        what = "1 scene cut" if missed == 1 else f"{missed} scene cuts"
        log(f"         couldn't find the exact frames of {what}, the camera may move a few frames off them")
    return clip_cuts(exact, start, end)


def pans(info: MediaInfo, size: tuple[int, int] = (W, H)) -> bool:
    """Whether the follow and speaker crops have room to move: the source scaled to the output's
    height is wider than the output. When it isn't they return None without analysing."""
    W, H = size  # noqa: N806
    return info.width * H / info.height > W + 1


def follow_crop_x(info: MediaInfo, start: float, end: float, keep: jumpcut.Ranges | None = None,
                  size: tuple[int, int] = (W, H), cuts: Sequence[float] = (),
                  on_progress: ffprogress.Fraction | None = None,
                  log: Callable[[str], None] | None = None) -> str | None:
    """crop x expression that pans toward the action in [start, end], or None when the source is
    already as narrow as the output or narrower (nothing to pan). `cuts` are the source's scene
    cut times (absolute), the camera reframes on them instead of panning. With jump cuts the
    keyframes are moved onto the shortened timeline, since crop sees the frames after concat."""
    W, H = size  # noqa: N806
    if not pans(info, size):
        return None
    scaled_w = info.width * H / info.height
    m = motion.read_motion(info.path, info.video_stream, info.width, info.height, start, end - start,
                           on_progress=on_progress)
    keys = follow.camera_path(motion.focus(m, window=1.0), step=1.0, window=W / scaled_w,
                              cuts=exact_clip_cuts(info, cuts, start, end, log))
    if keep:
        keys = [(jumpcut.retime(t, keep), c) for t, c in keys]
    return follow.crop_x_expr(keys)


def speaker_crop_x(info: MediaInfo, start: float, end: float, keep: jumpcut.Ranges | None = None,
                   size: tuple[int, int] = (W, H), cuts: Sequence[float] = (),
                   on_progress: ffprogress.Fraction | None = None,
                   log: Callable[[str], None] | None = None) -> str | None:
    """crop x expression that sits on whoever is talking in [start, end] and cuts between people,
    or None when the source is already as narrow as the output. `cuts` are the source's camera
    cuts (absolute), the crop re-picks on each one. Jump cuts are handled like `follow`: both
    keyframes of a cut map to the same shortened time, so it stays a cut."""
    W, H = size  # noqa: N806
    if not pans(info, size):
        return None
    scaled_w = info.width * H / info.height
    faces = speaker.read_faces(info.path, info.video_stream, info.width, info.height, start, end - start,
                               on_progress=on_progress)
    keys = speaker.speaker_path(faces, window=W / scaled_w, cuts=exact_clip_cuts(info, cuts, start, end, log))
    if keep:
        keys = [(jumpcut.retime(t, keep), c) for t, c in keys]
    return follow.crop_x_expr(keys)


def cover_command(info: MediaInfo, at: float, out: Path, opts: RenderOptions, crop_x: str | None = None,
                  clip_time: float = 0.0, width: int = 720, title_file: str | None = None) -> list[str]:
    """ffmpeg command that writes one frame of the source at `at` seconds as a JPEG, laid out like
    the clip (same layout, aspect and crop) but without the captions. `title_file` is an ASS file
    name (in ffmpeg's working folder) burned in at full frame size before the scale: the hook title.

    `crop_x` is the follow/speaker expression the clip was rendered with. It's a function of the
    clip's own timeline, so the frame is stamped with `clip_time` (where this frame sits in the
    rendered clip) before the crop sees it, and the window lands where it was in the clip."""
    # no subtitles, and max_fps >= fps so there's no fps filter (it can drop the only frame)
    graph = video_filter(opts.layout, None, info.fps, max(1, math.ceil(info.fps)), crop_x,
                         frame_size(opts.aspect))
    graph = graph.replace("[0:v]", f"[0:{info.video_stream}]setpts=PTS-STARTPTS+{clip_time:.3f}/TB,", 1)
    if title_file:
        graph += f";[vout]ass={title_file}[titled];[titled]scale={width}:-2[cover]"
    else:
        graph += f";[vout]scale={width}:-2[cover]"
    return [require("ffmpeg"), "-v", "error", "-y", "-ss", f"{max(0.0, at):.3f}", "-i", str(info.path),
            "-filter_complex", graph, "-map", "[cover]", "-frames:v", "1", "-q:v", "3", str(out)]


def _temp_key(out: Path) -> str:
    """Part of a temp file name that's unique per output file and process: other clips (or another
    process's renders) can be written into the same folder at the same time."""
    return hashlib.sha1(f"{out.resolve()}|{os.getpid()}".encode()).hexdigest()[:16]


def render_cover(info: MediaInfo, at: float, out: Path, opts: RenderOptions, crop_x: str | None = None,
                 clip_time: float = 0.0, width: int = 720, title_ass: str | None = None) -> None:
    """Writes the caption-free cover frame (see cover_command), with the ASS document `title_ass`
    burned in when given. RuntimeError if ffmpeg fails."""
    if title_ass is None:
        proc = subprocess.run(cover_command(info, at, out, opts, crop_x, clip_time, width),
                              capture_output=True, text=True, errors="replace")
    else:
        # same trick as render(): a safe bare name in ffmpeg's working folder, so the filter graph
        # needs no path escaping. Next to the cover, which is a folder we can write to.
        folder = out.resolve().parent
        title = folder / f"_clipwright_cover_{_temp_key(out)}.ass"
        title.write_text(title_ass, encoding="utf-8")
        try:
            cmd = cover_command(replace(info, path=info.path.resolve()), at, out.resolve(), opts, crop_x,
                                clip_time, width, title_file=title.name)
            proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace", cwd=folder)
        finally:
            title.unlink(missing_ok=True)
    if proc.returncode != 0 or not out.is_file():
        tail = "\n".join(proc.stderr.strip().splitlines()[-5:])
        raise RuntimeError(f"couldn't render a cover frame from {info.path.name}:\n{tail}")


def render(info: MediaInfo, start: float, end: float, out: Path, opts: RenderOptions,
           subtitle_file: str | None = None, workdir: Path | None = None,
           keep: jumpcut.Ranges | None = None, on_progress: ffprogress.Fraction | None = None,
           cuts: Sequence[float] = (), log: Callable[[str], None] | None = None) -> str | None:
    """Renders [start, end] of the source to `out`. Returns the crop x expression the follow and
    speaker layouts used (None for the others), so a cover can be cut with the same window.
    on_progress gets the fraction of the clip done so far: the loudness passes first when the
    audio is normalized, then with the follow and speaker layouts the analysis, its
    ANALYSIS_SHARE (its last bit, moving the scene cuts onto their frames, holds at the end of
    it), then the encode. The passes and the encode split what the analysis leaves GAIN_SHARE to
    the rest, so other layouts keep the split they had. `cuts` are the source's scene cut times,
    the follow and speaker layouts reframe on them. `log` gets a line when those cuts couldn't be
    moved onto their real frames."""
    # libass paths on Windows need escaping (C\:/...), running in the subtitle's folder
    # with a bare file name avoids that. The name itself also goes into the filter graph,
    # where , ; ' [ ] and : mean something, so anything unusual gets a safe temp name.
    temp_sub: Path | None = None
    if subtitle_file and not SAFE_NAME.fullmatch(subtitle_file):
        base = workdir or Path.cwd()
        temp_sub = base / f"_clipwright_{_temp_key(out)}.ass"
        shutil.copyfile(base / subtitle_file, temp_sub)
        subtitle_file = temp_sub.name

    def part(lo: float, hi: float) -> ffprogress.Fraction | None:
        if on_progress is None:
            return None
        return lambda f: on_progress(lo + (hi - lo) * f)

    # from here on the temp subtitle is removed whatever fails: the loudness passes and the
    # follow/speaker analysis run ffmpeg (and OpenCV) too, and a cancel lands in their progress
    try:
        normalize = info.has_audio and opts.normalize_audio
        size = frame_size(opts.aspect)
        # a source too narrow to pan has no analysis, so no share for it
        analysis = ANALYSIS_SHARE.get(opts.layout, 0.0) if pans(info, size) else 0.0
        gain_end = GAIN_SHARE * (1 - analysis) if normalize else 0.0
        analysis_end = gain_end + analysis
        gain = fit_gain(info, start, end, part(0.0, gain_end)) if normalize else None
        crop_x: str | None = None
        if opts.layout == "follow":
            crop_x = follow_crop_x(info, start, end, keep, size, cuts, part(gain_end, analysis_end), log)
        elif opts.layout == "speaker":
            crop_x = speaker_crop_x(info, start, end, keep, size, cuts, part(gain_end, analysis_end), log)
        cmd = build_command(info, start, end, out.resolve(), opts, subtitle_file, gain, crop_x, keep)
        length = jumpcut.kept_duration(keep) if keep else end - start
        proc = ffprogress.run(cmd, length, part(analysis_end, 1.0), cwd=workdir)
    finally:
        if temp_sub:
            temp_sub.unlink(missing_ok=True)
    if proc.returncode != 0:
        tail = "\n".join(proc.stderr.strip().splitlines()[-15:])
        raise RuntimeError(f"ffmpeg failed for {out.name}:\n{tail}")
    return crop_x
