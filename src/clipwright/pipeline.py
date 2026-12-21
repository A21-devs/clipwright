"""Long video in, folder of shorts + manifest.json out."""

from __future__ import annotations

import contextlib
import json
import os
import re
import subprocess
import time
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Literal, NamedTuple

import numpy as np
import numpy.typing as npt

from . import (
    aipick,
    audio,
    cache,
    copywriting,
    explain,
    folderlock,
    jumpcut,
    keywords,
    motion,
    platforms,
    scenes,
    segment,
    speaker,
    subtitles,
    thumbnail,
    transcribe,
)
from .captions import STYLES, build_ass, build_srt, hook_text
from .probe import MediaInfo, probe
from .render import LAYOUTS, Layout, RenderOptions, frame_size, render

Log = Callable[[str], None]
# (stage, fraction of that stage done). Stages in order: audio, scenes, transcribe (only with
# captions), pick (only with --pick), render, done. Fractions go from 0 to 1 and never go down
# within a stage. A cancelled MCP call stops at the next call, so the slow parts report before and
# after each step: the --pick request has its own stage, and each clip's render reports before the
# next clip's --copy request.
Progress = Callable[[str, float], None]

MIN_CLIP = 1.0  # shortest range rerender_clip accepts, in seconds


@dataclass
class Job:
    source: Path
    # None: <video name>_shorts next to the video
    out_dir: Path | None = None
    clips: segment.Options = field(default_factory=segment.Options)
    render: RenderOptions = field(default_factory=RenderOptions)
    captions: bool = True
    whisper_model: str = "small"
    language: str | None = None
    hop: float = 0.5
    # existing subtitles to use instead of Whisper (also works when the audio track is silent)
    srt: Path | None = None
    # what the clips are cut for (platforms.PLATFORMS key), recorded in the manifest
    platform: str | None = None
    # the link the source was downloaded from, kept in the manifest
    url: str | None = None
    # write a title, description and hashtags per clip with an AI: a copywriting.BACKENDS name
    copy: str | None = None
    # model name for the ollama and openai backends (None: ollama's default, openai's from the environment)
    copy_model: str | None = None
    # let an AI rate a shortlist of moments by their transcript (aipick.py): a copywriting.BACKENDS name
    pick: str | None = None
    # boost moments where these are said (keywords.parse output: lowercase, no punctuation)
    keywords: list[str] = field(default_factory=list)
    # reuse the loudness curve, scene cuts and whisper transcript saved next to the video (cache.py)
    # and save new ones
    cache: bool = True
    # write <video>_explain.html next to the clips (explain.py)
    explain: bool = False


def _no_progress(_stage: str, _fraction: float) -> None:
    pass


def analyze(info: MediaInfo, job: Job, log: Log,
            progress: Progress = _no_progress) -> tuple[segment.Signals, list[transcribe.Word]]:
    t = time.perf_counter()
    store = cache.AnalysisCache(info.path) if job.cache else None
    pcm = None
    sound = False  # an audio track that isn't pure silence
    silent = False  # an audio track that is
    # --jumpcut's 50 ms curve over the whole track, for its pauses (jumpcut.track_dead_air)
    fine: npt.NDArray[np.float64] | None = None
    pauses: list[tuple[float, float]] | None = [] if job.render.jumpcut else None
    progress("audio", 0.0)
    if info.has_audio:
        saved = store.get_audio(job.hop) if store else None
        # a short video's samples are kept for whisper, so they aren't decoded twice. A long one
        # is decoded again a window at a time when whisper gets to it (_transcribe), so the
        # whole track is never in memory.
        keep = _will_transcribe(job, store) and info.duration <= transcribe.WINDOW_SECONDS + transcribe.CUT_SEARCH

        def on_audio(f: float) -> None:
            progress("audio", f)

        pauses_key = jumpcut.track_pauses_key(job.clips.max_len)
        if saved is not None:
            log("reading audio (loudness from the analysis cache)")
            db, silent = np.asarray(saved[0], dtype=np.float64), saved[1]
            cached_pauses = store.get_pauses(pauses_key) if store and job.render.jumpcut and not silent else None
            if cached_pauses is not None:
                log("--jumpcut pauses from the analysis cache")
                pauses = cached_pauses
            elif job.render.jumpcut and not silent:
                log("reading audio for --jumpcut pauses")
                (fine,), pcm = audio.read_curves(info.path, (jumpcut.HOP,), keep_samples=keep,
                                                 expected=info.duration, on_progress=on_audio)
        else:
            log("reading audio")
            if job.render.jumpcut:
                (db, fine), pcm = audio.read_curves(info.path, (job.hop, jumpcut.HOP), keep_samples=keep,
                                                    expected=info.duration, on_progress=on_audio)
            else:
                db, pcm = audio.read_loudness(info.path, job.hop, keep_samples=keep,
                                              expected=info.duration, on_progress=on_audio)
            silent = bool(len(db)) and float(np.max(db)) <= audio.SILENCE_DB + 1.0
            if store:
                store.put_audio(job.hop, db.tolist(), silent)
        # an audio track that runs on past the last frame (info.duration is the picture's length):
        # nothing after it can be a clip, so the curve stops where the video does
        usable = int(info.duration / job.hop)
        if len(db) > usable:
            if (len(db) - usable) * job.hop > 1.0:
                log(f"the audio runs {(len(db) - usable) * job.hop:.0f}s past the end of the video, "
                    "leaving that part out")
            db = db[:usable]
            if pcm is not None:
                pcm = pcm[:int(info.duration * audio.SAMPLE_RATE)]
        quiet = audio.silences(db, job.hop)
        sound = not silent
        if fine is not None and not silent:
            # cut to the picture's length like the curve above. A silent track has nothing to cut:
            # plan_cuts renders a clip that's all dead air as it is.
            pauses = jumpcut.track_dead_air(fine[:int(info.duration / jumpcut.HOP)], job.clips.max_len)
            if store:
                store.put_pauses(pauses_key, pauses)
        if silent:
            # Roblox's recorder (and muted OBS tracks) write an audio stream of pure silence.
            # Treat it as no audio, otherwise every window ties and it just picks the start.
            log("audio track is silent, picking clips from motion and scene changes only")
            pcm = None
            db = np.zeros(len(db))
            quiet = []
    else:
        db = np.zeros(int(info.duration / job.hop))
        quiet = []
    progress("audio", 1.0)
    progress("scenes", 0.0)
    cached_cuts = store.get_cuts(scenes.THRESHOLD, scenes.FPS) if store else None
    cached_motion = store.get_motion(scenes.FPS) if store else None
    if cached_cuts is not None and cached_motion is not None:
        log("scene cuts and motion from the analysis cache")
        cuts, energy = cached_cuts, cached_motion
    else:
        # a cache from before motion was measured has the cuts but not the motion. Both come
        # from one decode, so it's the same cost to find the cuts again.
        log("finding scene cuts and motion")
        cuts, moved = scenes.scan(info.path, info.video_stream, info.width, info.height,
                                  duration=info.duration, on_progress=lambda f: progress("scenes", f))
        energy = moved.energy.tolist()
        if store:
            store.put_cuts(scenes.THRESHOLD, scenes.FPS, cuts)
            store.put_motion(scenes.FPS, energy)
    progress("scenes", 1.0)
    # saved before whisper, so a crash or Ctrl+C while transcribing doesn't lose the slow decode
    _save_cache(store, log)

    words: list[transcribe.Word] = []
    if job.captions and job.srt is not None:
        words = subtitles.load_srt(job.srt)
        log(f"using subtitles from {job.srt.name} ({len(words)} words), skipping whisper")
        if not words:
            log("warning: no subtitle cues found in that file, so no captions")
        elif words[-1].end > info.duration + 5:
            log(f"warning: the subtitles run to {words[-1].end:.0f}s but the video is {info.duration:.0f}s long, "
                "they may be for a different version of it")
    elif job.captions and sound:
        cached_words = store.get_words(job.whisper_model, job.language) if store else None
        if cached_words is not None:
            # also used when faster-whisper isn't installed here (a copied cache, the Docker image)
            log(f"transcript from the analysis cache (whisper {job.whisper_model}, {len(cached_words)} words)")
            progress("transcribe", 0.0)
            words = cached_words
            progress("transcribe", 1.0)
        elif transcribe.available():
            log(f"transcribing (whisper {job.whisper_model})")
            progress("transcribe", 0.0)
            words = _transcribe(info, job, db, pcm, log, progress)
            if store:
                # an empty transcript is kept too, a video with no speech shouldn't be transcribed every run
                store.put_words(job.whisper_model, job.language, words)
                _save_cache(store, log)
            progress("transcribe", 1.0)
        else:
            log("faster-whisper not installed, skipping captions (pip install clipwright[transcribe])")

    hits = keywords.find(words, job.keywords) if job.keywords else []
    if job.keywords:
        if not words:
            log("warning: no transcript, so --keywords can't find anything")
        else:
            counts = Counter(p for _, p in hits)
            log("keywords: " + ", ".join(f'"{p}" {counts[p]}x' for p in job.keywords))
    boundaries = sorted({round((a + b) / 2, 2) for a, b in quiet} | set(transcribe.sentence_ends(words)))
    raw_motion = motion.per_hop(energy, scenes.FPS, job.hop, len(db))
    sig = segment.Signals(
        hop=job.hop,
        loudness=audio.zscore(db),
        speech=transcribe.speech_density(words, len(db) * job.hop, job.hop) if words else None,
        cuts=tuple(cuts),
        boundaries=tuple(boundaries),
        keywords=tuple(hits),
        motion=segment.motion_signal(raw_motion),
        # per_hop fills the hops past the end of the motion with 0, which isn't "nothing moved",
        # so those are left out and segment.is_dead counts them as unknown
        still=(raw_motion < motion.STILL)[:int(len(energy) / scenes.FPS / job.hop)],
        pauses=None if pauses is None else tuple(pauses),
        silent_audio=silent,
    )
    log(f"analysis done in {time.perf_counter() - t:.1f}s ({len(cuts)} cuts, {len(words)} words)")
    return sig, words


def _transcribe(info: MediaInfo, job: Job, db: npt.NDArray[np.float64], pcm: npt.NDArray[np.float32] | None,
                log: Log, progress: Progress) -> list[transcribe.Word]:
    """Whisper on the kept samples when there are some, otherwise on windows of the track cut at
    quiet points of the loudness curve, each decoded right before whisper needs it."""
    def on_progress(f: float) -> None:
        progress("transcribe", f)

    if pcm is not None:
        return transcribe.transcribe_windows(lambda _start, _duration: pcm, [(0.0, len(pcm) / audio.SAMPLE_RATE)],
                                             job.whisper_model, language=job.language, log=log,
                                             on_progress=on_progress)
    # the curve covers the whole track, which can run past the container's duration
    windows = transcribe.plan_windows(db, job.hop, max(info.duration, len(db) * job.hop),
                                      transcribe.WINDOW_SECONDS, transcribe.CUT_SEARCH)
    if len(windows) > 1:
        log(f"transcribing in {len(windows)} parts of about {transcribe.WINDOW_SECONDS:.0f}s")

    def read(start: float, duration: float) -> npt.NDArray[np.float32]:
        return audio.decode_pcm(info.path, start=start, duration=duration)

    return transcribe.transcribe_windows(read, windows, job.whisper_model, language=job.language, log=log,
                                         on_progress=on_progress)


def _will_transcribe(job: Job, store: cache.AnalysisCache | None) -> bool:
    """Whether analyze() will run whisper (if the track turns out not to be silent)."""
    if not job.captions or job.srt is not None or not transcribe.available():
        return False
    return store is None or store.get_words(job.whisper_model, job.language) is None


def _save_cache(store: cache.AnalysisCache | None, log: Log) -> None:
    """Saves what changed. Warns once if the cache can't be written and doesn't retry after that."""
    if store is None or store.unwritable:
        return
    if not store.save():
        log(f"couldn't write {store.path.name}, the next run will analyze this video again")


def remove_stale_clips(out_dir: Path, stem: str, keep: int) -> int:
    """Deletes <stem>_clipNN.mp4/.ass/.srt/.jpg/.txt with NN > keep. Only touches files that match our own naming."""
    pattern = re.compile(re.escape(stem) + r"_clip(\d{2,})\.(mp4|ass|srt|jpg|txt)")
    removed = 0
    for f in out_dir.iterdir():
        m = pattern.fullmatch(f.name)
        if m and int(m.group(1)) > keep:
            f.unlink()
            removed += 1
    return removed


def plan_cuts(info: MediaInfo, start: float, end: float) -> jumpcut.Ranges | None:
    """Clip-relative ranges to keep for --jumpcut, or None when there's nothing to cut."""
    if not info.has_audio:
        return None
    pcm = audio.decode_pcm(info.path, start=start, duration=end - start)
    keep = jumpcut.keep_ranges(end - start, jumpcut.dead_air(pcm))
    if not keep or keep == [(0.0, round(end - start, 3))]:
        return None  # nothing to cut, or nothing left (all silence): render it as it is
    return keep


def _fit_jumpcut(info: MediaInfo, clip: segment.Clip, clips: list[segment.Clip], opt: segment.Options,
                 boundaries: tuple[float, ...], log: Log) -> tuple[segment.Clip, jumpcut.Ranges | None]:
    """The clip with its range lengthened if cutting its pauses would leave it under --min (#51),
    and its keep ranges. It only grows into the room between it and its neighbours."""
    lo = max((c.end for c in clips if c is not clip and c.end <= clip.start), default=0.0)
    hi = min((c.start for c in clips if c is not clip and c.start >= clip.end), default=info.duration)
    start, end, keep = jumpcut.extend_to_min(clip.start, clip.end, opt.min_len, opt.max_len, lo, hi,
                                             lambda a, b: plan_cuts(info, a, b), boundaries)
    if (start, end) == (clip.start, clip.end):
        return clip, keep
    log(f"         lengthened to {start:.1f}s - {end:.1f}s to make up for the cut pauses")
    return replace(clip, start=start, end=end), keep


class Rendered(NamedTuple):
    file: str
    subtitles: str | None   # .ass burned into the video, None without words
    srt: str | None         # upload subtitles, None when no words fall in the clip
    thumbnail: str | None   # cover .jpg, None if it couldn't be made
    length: float           # seconds, shorter than end - start with jump cuts


def _clip_share(progress: Progress, done: int, total: int) -> Callable[[float], None]:
    """Clip number done+1's encode fraction as "render" progress, moving from done/total to
    (done+1)/total, instead of the stage jumping once per finished clip."""
    return lambda f: progress("render", (done + f) / total)


def _render_one(info: MediaInfo, words: list[transcribe.Word], start: float, end: float, out_dir: Path,
                base: str, opts: RenderOptions, suffix: str = "", log: Log = print,
                hook: str | None = None, on_progress: Callable[[float], None] | None = None,
                keep: jumpcut.Ranges | None | Literal["plan"] = "plan", cuts: Sequence[float] = ()) -> Rendered:
    """Writes <base><suffix>.ass (if there are words or a hook title) and .srt (if any words are in
    this clip), renders <base><suffix>.mp4 and renders its cover <base><suffix>.jpg. on_progress
    gets the fraction of the encode done. `keep` is the --jumpcut plan when the caller already
    made one ("plan": make it here). `cuts` are the source's scene cut times, for the follow and speaker layouts."""
    name = f"{base}{suffix}.mp4"
    if keep == "plan":
        keep = plan_cuts(info, start, end) if opts.jumpcut else None
    length = jumpcut.kept_duration(keep) if keep else end - start
    sub = srt = None
    if words or hook:
        sub = f"{base}{suffix}.ass"
        if keep:
            timed, t0, t1 = jumpcut.retime_words(words, start, keep), 0.0, length
        else:
            timed, t0, t1 = words, start, end
        w, h = frame_size(opts.aspect)
        style = STYLES.get(opts.caption_style, STYLES["bold"]).for_frame(w, h)
        ass = build_ass(timed, t0, t1, style, width=w, height=h, hook=hook)
        (out_dir / sub).write_text(ass, encoding="utf-8")
        srt_text = build_srt(timed, t0, t1)
        if srt_text:  # a 0-byte .srt gets rejected on upload, no file is better
            srt = f"{base}{suffix}.srt"
            (out_dir / srt).write_text(srt_text, encoding="utf-8")
    crop_x = render(info, start, end, out_dir / name, opts, sub, workdir=out_dir, keep=keep, on_progress=on_progress,
                    cuts=cuts, log=log)
    cover = f"{base}{suffix}.jpg"
    thumb: str | None = cover
    try:
        thumbnail.make_cover(out_dir / name, info, start, out_dir / cover, opts, keep, crop_x, title=hook)
    except (RuntimeError, OSError, ValueError, subprocess.CalledProcessError) as e:
        # a missing cover is no reason to throw away a finished clip. CalledProcessError's text is
        # the whole ffprobe command line, which says nothing a person can use
        why = "ffprobe couldn't read it" if isinstance(e, subprocess.CalledProcessError) else str(e).splitlines()[0]
        log(f"         no thumbnail for {name} ({why})")
        thumb = None
    return Rendered(name, sub, srt, thumb, length)


def _post_copy(job: Job, words: list[transcribe.Word], start: float, end: float,
               log: Log) -> tuple[dict[str, Any] | None, bool]:
    """The post text for one clip, and whether it's worth trying the next clip."""
    inside = [w for w in words if w.end > start and w.start < end]
    assert job.copy is not None
    try:
        post = copywriting.write_copy(inside, job.copy, job.platform, job.copy_model)
    except copywriting.CopyError as e:
        log(f"         no title/hashtags: {e}")
        return None, not e.setup
    log(f"         title: {post.title}")
    return post.to_json(), True


def post_text(post: dict[str, Any]) -> str:
    """The text to paste when posting: title, description, then the hashtags on one line. Platforms
    without a title field (TikTok, Reels, X) take the whole thing as the caption."""
    tags = " ".join(f"#{t}" for t in post.get("hashtags") or [])
    parts = (str(post.get("title") or ""), str(post.get("description") or ""), tags)
    return "\n\n".join(p for p in parts if p) + "\n"


def _write_post(path: Path, post: dict[str, Any]) -> str:
    path.write_text(post_text(post), encoding="utf-8")
    return path.name


def _write_manifest(path: Path, data: dict[str, Any]) -> None:
    # write then rename, so a reader (the review page) never sees half a file
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


# what a clip is made of on disk: <stem>_clipNN<ext>, rendered as <stem>_clipNN.tmp<ext> first
CLIP_EXTS = (".mp4", ".ass", ".srt", ".jpg", ".txt")


def _render_clips(job: Job, info: MediaInfo, sig: segment.Signals, words: list[transcribe.Word],
                  clips: list[segment.Clip], out_dir: Path, stem: str, log: Log,
                  progress: Progress) -> list[dict[str, Any]]:
    """Renders every clip to its temp names (<stem>_clipNN.tmp.*) and returns the manifest entries,
    which already use the final names. `clips` is updated in place when --jumpcut lengthens one."""
    results: list[dict[str, Any]] = []
    copy = job.copy  # set to None after a failure that would repeat on every clip
    for i, clip in enumerate(clips, 1):
        why = ", ".join(clip.reasons)
        log(f"[{i}/{len(clips)}] {clip.start:7.1f}s - {clip.end:7.1f}s  score {clip.score:5.2f}  {why}")
        t = time.perf_counter()
        keep: jumpcut.Ranges | None | Literal["plan"] = "plan"
        if job.render.jumpcut:
            # before the copy and the render, so both see the range that's actually used
            clip, keep = _fit_jumpcut(info, clip, clips, job.clips, sig.boundaries, log)
            clips[i - 1] = clip  # the next clip's room and the --explain report use the new range
        post: dict[str, Any] | None = None
        if copy:  # before the render, so a --hook can use the AI title
            post, ok = _post_copy(job, words, clip.start, clip.end, log)
            if not ok:
                copy = None
                log("         skipping titles for the rest of the clips")
        hook = None
        if job.render.hook:
            hook = str(post["title"]) if post else hook_text(words, clip.start, clip.end)
        base = f"{stem}_clip{i:02d}"
        r = _render_one(info, words, clip.start, clip.end, out_dir, base, job.render, suffix=".tmp", log=log,
                        hook=hook, on_progress=_clip_share(progress, i - 1, len(clips)), keep=keep,
                        cuts=sig.cuts)
        name = f"{base}.mp4"  # what it's called once _swap_in has moved it
        # round once, so the log and the review page (which reads the manifest) show the same number
        length = round(r.length, 2)
        cut = clip.duration - length
        log(f"         rendered {name} in {time.perf_counter() - t:.1f}s"
            + (f", cut {cut:.1f}s of pauses ({length:.1f}s left)" if cut > 0.05 else ""))
        if cut > 0.05 and length < job.clips.min_len - 0.05:
            # _fit_jumpcut lengthens short clips, so this only happens when there was no room
            # left before the neighbouring clips or the ends of the video.
            log(f"         warning: {name} is {length:.1f}s after cutting pauses, under --min {job.clips.min_len:g}s")
        entry = {**asdict(clip), "file": name, "subtitles": f"{base}.ass" if r.subtitles else None,
                 "srt": f"{base}.srt" if r.srt else None, "thumbnail": f"{base}.jpg" if r.thumbnail else None,
                 "length": length}
        if job.copy:
            entry["copy"] = post
            entry["post"] = None
            if post:
                _write_post(out_dir / f"{base}.tmp.txt", post)
                entry["post"] = f"{base}.txt"
        if hook:
            entry["hook"] = hook
        results.append(entry)
        progress("render", i / len(clips))
    return results


def _remove_temp_clips(out_dir: Path, stem: str) -> None:
    """Deletes this video's <stem>_clipNN.tmp.* files. One that can't be deleted is left: on
    Windows that's a file still open elsewhere (a re-render of the same clip writes the same
    names), and failing here would stop a new run, or hide the error a stopped one is raising."""
    pattern = re.compile(re.escape(stem) + r"_clip\d{2,}\.tmp(" + "|".join(map(re.escape, CLIP_EXTS)) + ")")
    for f in out_dir.iterdir():
        if pattern.fullmatch(f.name):
            with contextlib.suppress(OSError):
                f.unlink(missing_ok=True)


@contextlib.contextmanager
def _holding_folder(out_dir: Path, log: Log, check: Callable[[], None] | None = None,
                    note: Log | None = None) -> Iterator[None]:
    """Holds the folder's edit lock (EDIT_LOCK) for the `with` block, with a note in the log when
    another process (a run or a re-render) has it. check is called while waiting and may raise to give up
    (a cancelled MCP call). note gets the same message, for a caller whose log nobody watches live
    (the MCP server sends it as a progress notification)."""
    def waiting() -> None:
        message = f"waiting for another clipwright process writing to {out_dir.name} to finish (a run or a re-render)"
        log(message)
        if note is not None:
            note(message)

    with folderlock.hold(out_dir / EDIT_LOCK, on_wait=waiting, check=check):
        yield


def _clear_leftovers(out_dir: Path, stem: str) -> None:
    """Deletes the temp files of a run that was killed before it could clean up. Call it under the
    folder's edit lock (_holding_folder): a re-render (review page trim, MCP rerender_clip) writes
    the same <base>.tmp.* names while it holds that lock, and deleting them under it loses the clip:
    on Linux all of them, on Windows the .tmp.ass and .tmp.srt (only the .tmp.mp4 is held open by
    ffmpeg)."""
    _remove_temp_clips(out_dir, stem)
    with contextlib.suppress(OSError):
        _words_temp(out_dir, stem).unlink(missing_ok=True)
    _remove_render_temps(out_dir)


def _words_temp(out_dir: Path, stem: str) -> Path:
    """Where run() writes the transcript until the clips are swapped in: the finished run's
    <stem>_words.json stays what its manifest's "words" points at until then."""
    return out_dir / f"{stem}_words.tmp.json"


# render()'s subtitle copies and the covers' title files: _clipwright_<key>.ass and
# _clipwright_cover_<key>.ass, the key unique per output file and process
RENDER_TEMP = re.compile(r"_clipwright_(cover_)?[0-9a-f]{16}\.ass")


def _remove_render_temps(out_dir: Path) -> None:
    """Deletes the render temp files a killed process left behind, however new. The name has the
    process id in it, so no later render reuses (and removes) one. Safe because this only runs
    under the folder's edit lock (_clear_leftovers), and everything that renders into the folder
    holds that lock while it does (#233): run() from its clean-up to the manifest write, and
    rerender_clip only under editing() (the review page's trim and relayout, MCP rerender_clip).
    So no process can be in the middle of an encode with one of these right now."""
    for f in out_dir.iterdir():
        if RENDER_TEMP.fullmatch(f.name):
            with contextlib.suppress(OSError):
                f.unlink()


def _swap_in(out_dir: Path, bases: list[str]) -> None:
    """Moves each <base>.tmp<ext> over <base><ext>. An <ext> the new clip doesn't have (no words
    for an .srt, no title for a .txt) is deleted, the old one belongs to a different clip."""
    for base in bases:
        for ext in CLIP_EXTS:
            tmp, final = out_dir / f"{base}.tmp{ext}", out_dir / f"{base}{ext}"
            if tmp.exists():
                os.replace(tmp, final)
            else:
                final.unlink(missing_ok=True)


def dead_share(sig: segment.Signals) -> float:
    """Share of the video's hops where nothing happens, by the same rule as segment.is_dead but
    hop by hop: still, no speech, no louder than average."""
    if sig.still is None or len(sig.still) == 0:
        return 0.0
    n = min(len(sig.still), len(sig.loudness))
    dead = sig.still[:n] & (sig.loudness[:n] <= 0)
    if sig.speech is not None:
        dead &= sig.speech[:n] <= 0
    return float(np.count_nonzero(dead)) / len(sig.loudness)


def short_run_note(sig: segment.Signals, opt: segment.Options, kept: int) -> str:
    """The note for a run that got `kept` clips, fewer than opt.count. When opt.count clips of
    --min with the gap between them can't fit in the video at all, the length is the reason,
    whatever is on screen (#282); only when there was room does a mostly dead video get blamed."""
    some = f"{kept} clip{'s' if kept != 1 else ''}"
    fit = f"only {some} fit, not {opt.count}"
    # with --jumpcut --min counts seconds of sound (segment.candidates), so the pauses are no room
    room = sig.duration - sum(b - a for a, b in sig.pauses or ())
    if opt.count * opt.min_len + (opt.count - 1) * opt.min_gap > room:
        return fit
    dead = dead_share(sig)
    if dead < 0.25:
        return fit
    # without a transcript there's no telling whether anyone talks, only that nothing is loud
    quiet = "no speech or sound" if sig.speech is not None else "nothing loud"
    return f"only {some} worth keeping, not {opt.count} ({dead:.0%} of the video is a still screen with {quiet})"


def run(job: Job, log: Log = print, progress: Progress = _no_progress, note: Log | None = None) -> Path:
    """Analyzes job.source, picks and renders the clips and writes manifest.json; returns its path.
    `note` also gets the message when the run has to wait for another process writing to the
    output folder, for callers that report waits separately from the log (the MCP server)."""
    info = probe(job.source)
    # taken before the analysis: if the file is replaced while this runs, the manifest still
    # describes the one the clips came from, and watch runs the new one (#281). Without one (the
    # file went away after probe) the manifest is written as before and watch counts it as done
    source_fingerprint: dict[str, int] | None = None
    with contextlib.suppress(OSError):
        source_fingerprint = cache.fingerprint(info.path)
    log(f"{info.path.name}: {info.duration / 60:.1f} min, {info.width}x{info.height} @ {info.fps:.0f}fps")
    sig, words = analyze(info, job, log, progress)
    # scored once, the report draws the same windows the clips were picked from
    cands = segment.candidates(sig, job.clips)
    if job.pick:
        backend, model = job.pick, job.copy_model
        progress("pick", 0.0)  # one AI request, 30-60 s with ollama on a CPU
        clips = aipick.find_clips(
            sig, job.clips, words,
            lambda prompt, system, schema: copywriting.ask_json(backend, prompt, system, schema, model),
            job.platform, log, cands=cands)
        progress("pick", 1.0)
    else:
        clips = segment.pick(cands, job.clips)
    if not clips:
        if sig.duration >= job.clips.min_len:
            raise RuntimeError("no clips found: nothing moves, nobody talks and nothing is loud anywhere "
                               "in this video")
        raise RuntimeError("no clips found, is the video shorter than --min?")
    if len(clips) < job.clips.count:
        log(short_run_note(sig, job.clips, len(clips)))

    if sig.silent_audio and job.render.normalize_audio:
        # every loudness pass on a silent track ends in "nothing to normalize" (about 2s a clip).
        # Saved in the manifest like this too, so re-renders skip them as well
        job = replace(job, render=replace(job.render, normalize_audio=False))
    out_dir = job.out_dir or info.path.with_name(f"{info.path.stem}_shorts")
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = info.path.stem
    # The edit lock is held from the clean-up to the manifest write. A re-render in another process
    # (the review page of another `serve`, the MCP server) writes the same <base>.tmp.* names this
    # renders into and rewrites manifest.json, so one that started in the middle would lose its clip
    # to the swap-in, or put its entry into a manifest this is about to replace (#175).
    with _holding_folder(out_dir, log, check=lambda: progress("render", 0.0), note=note):
        _clear_leftovers(out_dir, stem)
        words_file = f"{stem}_words.json" if words else None
        words_temp = _words_temp(out_dir, stem)
        progress("render", 0.0)
        # Every clip is rendered to <base>.tmp.* and only swapped in once they're all done, so a run
        # that's stopped (Ctrl+C, a cancelled MCP call, a failed encode) leaves the folder as the last
        # finished run had it instead of a truncated clip its manifest still points at. The
        # transcript too: a re-render of the old run's clips reads <stem>_words.json (#246)
        try:
            results = _render_clips(job, info, sig, words, clips, out_dir, stem, log, progress)
            if words_file:
                transcribe.save_words(words, words_temp)
                # before the clips: on Windows this fails while the page's Write title is reading the
                # old transcript (it does that without the edit lock), and then nothing has changed yet
                os.replace(words_temp, out_dir / words_file)
        except BaseException:
            _remove_temp_clips(out_dir, stem)
            with contextlib.suppress(OSError):  # don't hide the error that stopped the run
                words_temp.unlink(missing_ok=True)
            raise
        _swap_in(out_dir, [f"{stem}_clip{i:02d}" for i in range(1, len(clips) + 1)])
        removed = remove_stale_clips(out_dir, stem, keep=len(clips))
        if removed:
            log(f"removed {removed} clip file(s) left over from an earlier run")

        # after the renders, so it shows the lengths after --jumpcut like the log and manifest do
        report_path = out_dir / f"{stem}_explain.html"
        report: str | None = None
        if job.explain:
            tl = explain.timeline(sig, job.clips, cands)
            page = explain.page(tl, clips, info.path.name, lengths=[float(r["length"]) for r in results])
            report_path.write_text(page, encoding="utf-8")
            # what a re-timed clip's re-render needs to draw the report again (rerender_clip)
            explain.save_timeline(tl, report_path.with_suffix(".json"))
            report = report_path.name
            log(f"wrote {report}")
        else:
            # one from an earlier --explain run would describe clips that aren't there anymore
            report_path.unlink(missing_ok=True)
            report_path.with_suffix(".json").unlink(missing_ok=True)

        manifest = out_dir / "manifest.json"
        _write_manifest(manifest, {"source": str(info.path), "source_fingerprint": source_fingerprint,
                                   "duration": info.duration, "platform": job.platform,
                                   "url": job.url, "pick": job.pick, "copy": job.copy, "copy_model": job.copy_model,
                                   "render": asdict(job.render), "keywords": job.keywords,
                                   "words": words_file, "explain": report, "clips": results})
    progress("done", 1.0)
    return manifest


def _render_options(saved: dict[str, Any] | None) -> RenderOptions:
    """RenderOptions from a manifest. Older manifests don't have them, unknown keys are ignored."""
    known = {f.name for f in fields(RenderOptions)}
    return RenderOptions(**{k: v for k, v in (saved or {}).items() if k in known})


def check_layout(layout: object) -> Layout:
    """`layout` as a Layout, or ValueError with what's wrong (unknown, or speaker without OpenCV)."""
    for known in LAYOUTS:
        if layout == known:
            if known == "speaker" and not speaker.available():
                raise ValueError('the speaker layout needs OpenCV: pip install "clipwright[speaker]"')
            return known
    raise ValueError(f"layout must be one of {', '.join(LAYOUTS)}")


def rerender_clip(manifest: Path, n: int, start: float, end: float, log: Log = print,
                  layout: str | None = None, progress: Progress = _no_progress) -> dict[str, Any]:
    """Re-renders clip number n (1-based) of a finished run over [start, end] and updates manifest.json.

    `layout` changes the layout of this clip only. It's saved on the clip's entry, so later
    re-renders of it (a trim on the review page) keep it; other clips keep the run's layout.

    Renders to a temp name first and swaps it in at the end, so a failed render leaves the old clip
    (and its captions) as they were. progress gets ("render", fraction) while it encodes.

    Call it under editing(manifest). A run into the same folder that starts in the middle of an
    unlocked re-render takes it to be a killed process's leftovers (_clear_leftovers): any run
    deletes the render's _clipwright_*.ass subtitle copy, and a run of the same video its
    <base>.tmp.* clip too.
    """
    data = json.loads(manifest.read_text(encoding="utf-8"))
    clips = data["clips"]
    if not 1 <= n <= len(clips):
        raise ValueError(f"clip {n} doesn't exist, this run has {len(clips)}")
    if layout is not None:
        layout = check_layout(layout)
    start, end = max(0.0, float(start)), min(float(data["duration"]), float(end))
    if end - start < MIN_CLIP:
        raise ValueError(f"clip must be at least {MIN_CLIP:g}s long (got {start:.2f}s - {end:.2f}s)")
    target = platforms.PLATFORMS.get(data.get("platform") or "")
    if target and end - start > target.limit:
        raise ValueError(f"{target.name} clips can be at most {target.limit:g}s (this range is {end - start:.1f}s)")

    out_dir = manifest.parent
    entry = clips[n - 1]
    base = Path(entry["file"]).stem
    opts = _render_options(data.get("render"))
    chosen = layout or entry.get("layout")
    if chosen:
        opts = replace(opts, layout=check_layout(chosen))
    words: list[transcribe.Word] = []
    if data.get("words"):
        try:
            words = transcribe.load_words(out_dir / data["words"])
        except (OSError, ValueError, TypeError) as e:
            log(f"can't read the transcript ({e}), re-rendering without captions")
    source = Path(data["source"])
    if not source.is_file():
        # otherwise ffprobe fails and all you get is its command line
        raise ValueError(f"the original video is gone ({source}), was it moved or renamed?")
    info = probe(source)
    store = _saved_analysis(source)
    if opts.normalize_audio and store is not None and store.audio_silent():
        # a run from before #195 saved normalize_audio: true for a silent track, and every loudness
        # pass on one ends in "nothing to normalize". Its cache knows the track is silent
        opts = replace(opts, normalize_audio=False)
    # a hook quoted from the transcript is picked again from the new range, like run() picks it (#185)
    hook = clip_hook(entry, words or None, start, end) if opts.hook else None
    log(f"re-rendering {entry['file']}: {start:.1f}s - {end:.1f}s, {opts.layout} layout")
    try:
        r = _render_one(info, words, start, end, out_dir, base, opts, suffix=".tmp", log=log,
                        hook=hook, cuts=_saved_cuts(store),
                        on_progress=lambda f: progress("render", f))
    except BaseException:
        for leftover in (f"{base}.tmp.mp4", f"{base}.tmp.ass", f"{base}.tmp.srt", f"{base}.tmp.jpg"):
            (out_dir / leftover).unlink(missing_ok=True)
        raise
    os.replace(out_dir / r.file, out_dir / entry["file"])
    # the old captions and cover are for the old range, don't leave them looking like they belong to this clip
    swaps = (("subtitles", r.subtitles, ".ass"), ("srt", r.srt, ".srt"), ("thumbnail", r.thumbnail, ".jpg"))
    for key, tmp, ext in swaps:
        if tmp:
            os.replace(out_dir / tmp, out_dir / f"{base}{ext}")
            entry[key] = f"{base}{ext}"
        else:
            if entry.get(key):
                (out_dir / Path(entry[key]).name).unlink(missing_ok=True)
            entry[key] = None
    # the score and reasons were worked out for the picked range, so `edited` says the range moved
    # away from it. A new layout over the same range leaves them true.
    moved = abs(start - float(entry["start"])) > 0.005 or abs(end - float(entry["end"])) > 0.005
    entry.update(start=round(start, 2), end=round(end, 2), length=round(r.length, 2),
                 edited=bool(entry.get("edited")) or moved)
    if layout is not None:
        entry["layout"] = layout
    if hook:
        if hook != entry.get("hook"):
            log(f"hook: {hook}")
        entry["hook"] = hook
    elif opts.hook and entry.pop("hook", None):
        # nothing said early in the new range: the old line isn't in the clip
        log(f"no hook: nothing is said in the first half of {start:.1f}s - {end:.1f}s")
    if moved and data.get("explain"):
        _redraw_report(out_dir, data, log)
    _write_manifest(manifest, data)
    return dict(entry)


def _redraw_report(out_dir: Path, data: dict[str, Any], log: Log) -> None:
    """The --explain report shades the ranges the clips had when it was written. After a clip
    moved it's drawn again from the timeline the run saved next to it, with the manifest's ranges.
    Without that file (a run from before it was saved, or it was deleted) the report is removed
    instead and data["explain"] set to None. The new clip is already swapped in, so nothing here
    may stop the manifest write."""
    report = out_dir / Path(data["explain"]).name
    try:
        tl = explain.load_timeline(report.with_suffix(".json"))
    except (OSError, ValueError):
        pass
    else:
        clips = [segment.Clip(float(c["start"]), float(c["end"]), float(c.get("score", 0.0)),
                              tuple(c.get("reasons") or ()) + (("re-timed by hand, scored for the picked range",)
                                                               if c.get("edited") else ()))
                 for c in data["clips"]]
        lengths = [float(c.get("length", c["end"] - c["start"])) for c in data["clips"]]
        try:
            report.write_text(explain.page(tl, clips, Path(data["source"]).name, lengths), encoding="utf-8")
            log(f"updated {report.name} with the new range")
            return
        except OSError as e:
            log(f"couldn't update {report.name} ({e.strerror or e}), removing it")
    data["explain"] = None
    try:
        report.unlink(missing_ok=True)
        log("removed the --explain report, it showed this clip's old range")
    except OSError as e:
        log(f"couldn't remove {report.name} ({e.strerror or e}), it still shows this clip's old range")


def clip_hook(entry: dict[str, Any], words: Sequence[transcribe.Word] | None = None,
              start: float | None = None, end: float | None = None) -> str | None:
    """The hook a --hook clip should show: its title when it has one (a run with --copy, or one
    written later on the review page), like run() does. Otherwise, with the transcript and the
    clip's range, the opening line hook_text picks from that range (None when nothing is said in
    its first half). Without them, the hook it was rendered with."""
    title = (entry.get("copy") or {}).get("title")
    if title:
        return str(title)
    if words is not None and start is not None and end is not None:
        return hook_text(words, start, end)
    return entry.get("hook")


def _saved_analysis(source: Path) -> cache.AnalysisCache | None:
    """The source's analysis cache, for re-renders (they have no Signals). Empty when nothing is
    saved (a --no-cache run, or the cache was deleted), None when the video can't be read."""
    try:
        return cache.AnalysisCache(source)
    except OSError:
        return None


def _saved_cuts(store: cache.AnalysisCache | None) -> list[float]:
    """The scene cuts in a source's analysis cache. None saved: no cuts, the camera pans as before."""
    return (store.get_cuts(scenes.THRESHOLD, scenes.FPS) if store is not None else None) or []


# in a run folder, next to manifest.json. Held for the whole read-render-write of a clip edit.
EDIT_LOCK = ".clipwright-edit.lock"


@contextlib.contextmanager
def editing(manifest: Path, on_wait: Callable[[], None] | None = None,
            check: Callable[[], None] | None = None) -> Iterator[None]:
    """Holds the run's edit lock for the `with` block, across processes.

    The review page (`serve`) and the MCP server each serialise their own edits, but they're
    separate processes that can edit the same run: both re-render into the same <clip>.tmp.* names
    and both read-modify-write manifest.json, so without this the last write drops the other's
    change. on_wait and check are folderlock.hold's: a note when it has to wait, and a callback
    between tries that may raise to give up."""
    with folderlock.hold(manifest.parent / EDIT_LOCK, on_wait=on_wait, check=check):
        yield


def mark_clip(manifest: Path, n: int, keep: bool | None) -> dict[str, Any]:
    """Records a keep (True) / drop (False) / undecided (None) choice for clip n in manifest.json."""
    data = json.loads(manifest.read_text(encoding="utf-8"))
    clips = data["clips"]
    if not 1 <= n <= len(clips):
        raise ValueError(f"clip {n} doesn't exist, this run has {len(clips)}")
    clips[n - 1]["keep"] = keep
    _write_manifest(manifest, data)
    return dict(clips[n - 1])


@dataclass(frozen=True)
class CopyDraft:
    """A title written for clip n while it had this file and range, not saved yet."""
    n: int
    file: str
    start: float
    end: float
    post: dict[str, Any]


def draft_clip_copy(manifest: Path, n: int, backend: str | None = None, model: str | None = None,
                    log: Log = print) -> CopyDraft:
    """Asks the backend for the title, description and hashtags of clip n from its current range.
    Writes nothing, so it needs no edit lock while the backend answers (up to
    copywriting.TIMEOUT); save_clip_copy() saves the result under the lock.

    `backend` and `model` default to what the run used (--copy / --copy-model). Raises ValueError for
    a request that can't work (no backend, no transcript) and copywriting.CopyError when the backend
    fails."""
    data = json.loads(manifest.read_text(encoding="utf-8"))
    clips = data["clips"]
    if not 1 <= n <= len(clips):
        raise ValueError(f"clip {n} doesn't exist, this run has {len(clips)}")
    backend = backend or data.get("copy")
    if not backend:
        raise ValueError("this run didn't write titles, choose a backend to write them with")
    if backend not in copywriting.BACKENDS:
        raise ValueError(f"backend must be one of {', '.join(copywriting.BACKENDS)}")
    if not data.get("words"):
        raise ValueError("titles are written from the transcript, and this run has none (captions were off)")
    try:
        words = transcribe.load_words(manifest.parent / data["words"])
    except (OSError, ValueError, TypeError) as e:
        raise ValueError(f"can't read the transcript ({e})") from None
    entry = clips[n - 1]
    start, end = float(entry["start"]), float(entry["end"])
    inside = [w for w in words if w.end > start and w.start < end]
    if not model and backend == data.get("copy"):
        # the run's model only means something to the run's backend: an ollama tag sent to an
        # OpenAI server (or the other way round) is a "model not found"
        model = data.get("copy_model")
    log(f"writing a title for {entry['file']} with {backend}")
    post = copywriting.write_copy(inside, backend, data.get("platform"), model or None).to_json()
    return CopyDraft(n, str(entry["file"]), start, end, post)


def save_clip_copy(manifest: Path, draft: CopyDraft, log: Log = print) -> dict[str, Any]:
    """Saves a draft in a freshly read manifest.json and <clip>.txt and returns the clip's entry.
    Hold the edit lock around it. Raises ValueError, and saves nothing, when the clip was trimmed
    or re-rendered since the draft was written: the title would describe a different range."""
    data = json.loads(manifest.read_text(encoding="utf-8"))
    clips = data["clips"]
    if not 1 <= draft.n <= len(clips):
        raise ValueError(f"clip {draft.n} doesn't exist, this run has {len(clips)}")
    entry = clips[draft.n - 1]
    if (entry["file"], float(entry["start"]), float(entry["end"])) != (draft.file, draft.start, draft.end):
        raise ValueError(f"clip {draft.n} changed while its title was being written, write it again")
    entry["copy"] = draft.post
    entry["post"] = _write_post(manifest.parent / f"{Path(draft.file).stem}.txt", draft.post)
    log(f"         title: {draft.post['title']}")
    _write_manifest(manifest, data)
    return dict(entry)


def write_clip_copy(manifest: Path, n: int, backend: str | None = None, model: str | None = None,
                    log: Log = print) -> dict[str, Any]:
    """draft_clip_copy() then save_clip_copy(): writes (or rewrites) clip n's title, description and
    hashtags and returns its entry. A failure leaves the old text as it was."""
    return save_clip_copy(manifest, draft_clip_copy(manifest, n, backend, model, log), log)
