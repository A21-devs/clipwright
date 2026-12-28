"""clipwright command line."""

from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path, PurePosixPath

from . import __version__, copywriting, download, keywords, progressbar, render, speaker, transcribe
from .captions import STYLES
from .pipeline import Job, Progress, run
from .platforms import PLATFORMS, aspect_for, lengths
from .probe import ToolMissing, require
from .render import ASPECTS, LAYOUTS, RenderOptions
from .segment import Options
from .subtitles import sidecar


def add_job_args(p: argparse.ArgumentParser) -> None:
    """Options that shape each job, shared by the normal run and `watch`."""
    p.add_argument("-n", "--count", type=int, default=6, help="how many clips (default 6)")
    p.add_argument("--platform", choices=list(PLATFORMS),
                   help="pick clip lengths for this platform: "
                        + ", ".join(f"{k} {v.min_len:g}-{v.max_len:g}s" for k, v in PLATFORMS.items()))
    p.add_argument("--min", dest="min_len", type=float, help="shortest clip in seconds (default 20, or the platform's)")
    p.add_argument("--max", dest="max_len", type=float, help="longest clip in seconds (default 55, or the platform's)")
    p.add_argument("--layout", choices=LAYOUTS, default="blur",
                   help="blur = video on a blurred background, crop = fill the frame, "
                        "follow = fill the frame and pan toward the action, speaker = fill the frame and cut to "
                        "whoever is talking (podcasts, interviews; needs clipwright[speaker]), fit = black bars")
    p.add_argument("--aspect", choices=list(ASPECTS),
                   help="output frame: 9:16 vertical (default), 1:1 square, 4:5 feed, 16:9 landscape. "
                        "--platform youtube/x pick 16:9 and linkedin 1:1 unless this is given")
    p.add_argument("--no-captions", action="store_true", help="skip transcription and captions")
    p.add_argument("--caption-style", choices=list(STYLES), default="bold",
                   help="bold (default, all caps with a yellow word), clean (mixed case, green), boxed (on a dark "
                        "box, for busy gameplay), pop (huge, two words at a time), minimal (small, no highlight)")
    p.add_argument("--hook", action="store_true",
                   help="show a title at the top for the first 3 seconds: the --copy title if there is one, "
                        "otherwise the clip's first sentence")
    p.add_argument("--jumpcut", action="store_true",
                   help="cut out pauses longer than 0.5s inside each clip (captions are retimed to match)")
    p.add_argument("--pick", choices=copywriting.BACKENDS,
                   help="let an AI read the transcript of the best candidate moments and help choose the clips: "
                        "claude (Claude Code CLI, no API key), ollama, or openai (LM Studio or any OpenAI-compatible "
                        "server, see CLIPWRIGHT_OPENAI_URL). Only transcript text is sent")
    p.add_argument("--keywords", metavar="WORDS",
                   help='comma separated words or phrases to look for in the transcript, like "clutch,no way". '
                        "Moments where they're said score higher. Whole words, case and punctuation don't matter, "
                        "a trailing * matches word forms (win* finds wins, winning)")
    p.add_argument("--copy", choices=copywriting.BACKENDS,
                   help="write a title, description and hashtags for each clip with an AI (same choices as "
                        "--pick). Only the clip's transcript is sent")
    p.add_argument("--copy-model", default=None,
                   help=f"model for ollama or openai with --copy/--pick (ollama default "
                        f"{copywriting.DEFAULT_OLLAMA_MODEL}, openai default $CLIPWRIGHT_OPENAI_MODEL)")
    p.add_argument("--model", default="small",
                   help=f"whisper model: {', '.join(transcribe.OFFERED)} (default small), or any other "
                        "faster-whisper model, a model folder or a Hugging Face repo id")
    p.add_argument("--language", help="force a language code like en (default: auto detect)")
    p.add_argument("--encoder", default="auto", choices=render.ENCODERS,
                   help="auto (NVENC when it runs here, else libx264), h264_nvenc or libx264")
    p.add_argument("--no-cache", action="store_true",
                   help="analyze the video from scratch and don't save <video>.clipwright.json next to it (normally "
                        "the loudness, scene cuts and transcript are saved there so re-runs skip them)")
    p.add_argument("--explain", action="store_true",
                   help="also write <video>_explain.html to the output folder: loudness, motion, speech, scene cuts "
                        "and the score over time, with the picked clips highlighted, to see why they were picked")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="clipwright", description="Cut a long video into short clips.")
    p.add_argument("video", help="input video file, a folder of videos (each one is clipped, ones that already have "
                                 "clips are skipped), or a link (YouTube, Twitch, ...) with clipwright[link] installed")
    p.add_argument("--downloads", type=Path, default=Path("."),
                   help="where links are downloaded to (default: the current folder)")
    p.add_argument("-o", "--out", type=Path, help="output folder (default: <video name>_shorts next to the video)")
    add_job_args(p)
    p.add_argument("--srt", type=Path,
                   help="use this subtitle file instead of transcribing (default: <video name>.srt next to the "
                        "video, if there is one)")
    p.add_argument("--json", action="store_true",
                   help="print the finished manifest (or, for a folder, the list of runs) as JSON on stdout and "
                        "send the progress log to stderr, for scripts and agents")
    p.add_argument("--no-progress", action="store_true",
                   help="don't draw the progress bar (it's only drawn when stderr is a terminal anyway)")
    p.add_argument("--version", action="version", version=f"clipwright {__version__}")
    return p


def progress_bar(args: argparse.Namespace) -> progressbar.Bar | None:
    """The bar on stderr, or None when stderr isn't a terminal (a log file, a pipe, an agent
    reading --json) or it was turned off."""
    if args.no_progress or not sys.stderr.isatty():
        return None
    return progressbar.Bar(sys.stderr)


def _no_progress(_stage: str, _fraction: float) -> None:
    pass


def _error(msg: str, bar: progressbar.Bar | None) -> None:
    """Prints an error on its own line, taking the progress bar off first if it's drawn."""
    if bar is not None:
        bar.finish()
    print(f"error: {msg}", file=sys.stderr)


# what a shell returns for a command stopped with Ctrl+C (128 + SIGINT)
STOPPED = 130


def _stopped(bar: progressbar.Bar | None, msg: str = "stopped") -> int:
    """Ctrl+C: one line instead of a KeyboardInterrupt traceback, with the bar taken off first.
    A run renders to temp names and only swaps them in at the end, so its folder still has the
    clips of the last finished run."""
    if bar is not None:
        bar.finish()
    print(msg, file=sys.stderr)
    return STOPPED


def _stopped_run(out_dir: Path) -> str:
    """What a stopped run left in its folder: the clips of the last finished run if there was one
    (its manifest is only written at the end), else nothing."""
    if (out_dir / "manifest.json").is_file():
        return f"stopped, {out_dir} still has the clips of the last finished run"
    return "stopped, no clips were written"


# set to show the full traceback of a failed run instead of the one-line error, for bug reports
DEBUG_ENV = "CLIPWRIGHT_DEBUG"
# what a run raises for things the user can act on (an offline model, a failed encode, a bad file),
# as opposed to bugs. batch_main handles the same ones per video
RUN_ERRORS = (RuntimeError, OSError, ValueError, subprocess.CalledProcessError)


def describe(e: BaseException) -> str:
    """The message of a failed run, for `error: ...`. Multi-line messages (render()'s ffmpeg tail)
    are kept whole. A failed subprocess gets the end of its stderr when it was captured."""
    if isinstance(e, subprocess.CalledProcessError):
        # Python's own message is the whole argv repr, full tool path first. The tool's name and
        # its stderr say more; the command is one CLIPWRIGHT_DEBUG=1 away
        cmd = e.cmd if isinstance(e.cmd, (list, tuple)) else str(e.cmd).split()
        # either separator: Path on Linux keeps a backslash as part of the name
        tool = PurePosixPath(str(cmd[0]).replace("\\", "/")).stem if cmd else "a command"
        text = f"{tool} failed (exit {e.returncode})"
    else:
        text = str(e).strip() or type(e).__name__
    if isinstance(e, subprocess.CalledProcessError) and e.stderr:
        err = e.stderr if isinstance(e.stderr, str) else e.stderr.decode(errors="replace")
        tail = "\n".join(err.strip().splitlines()[-5:])
        if tail:
            text += "\n" + tail
    return text


def job_warnings(args: argparse.Namespace) -> list[str]:
    """Job options that are allowed together but won't do what they ask, each as a line to print
    before the run starts (after check_job_args passed)."""
    out: list[str] = []
    if args.hook and args.no_captions:
        # the hook is the --copy title or the clip's first sentence, and both come from the
        # transcript; --copy can't be used with --no-captions, so there's never a title (#261)
        out.append("--hook shows the clip's first sentence, and --no-captions skips the transcript, "
                   "so the clips get no hook")
    return out


def _print_warnings(args: argparse.Namespace, log: Callable[[str], None]) -> None:
    """Through the run's own log, where its other warning: lines go: stdout (stderr with --json),
    and for `watch` the file its output usually goes to."""
    for line in job_warnings(args):
        log(f"warning: {line}")


def _folder_videos(folder: Path) -> list[Path]:
    from . import watch

    return sorted(p for p in folder.iterdir() if p.is_file() and watch.is_candidate(p))


def _needs_whisper(args: argparse.Namespace, videos: list[Path] | None) -> bool:
    if args.no_captions or getattr(args, "srt", None) is not None:
        return False
    source = getattr(args, "video", None)
    if source is None or download.is_url(str(source)):
        return True  # watch and links don't know their subtitles yet
    if videos is None:
        path = Path(source)
        if not path.is_dir():
            return sidecar(path) is None
        videos = _folder_videos(path)  # the menu checks the folder before starting the run
    from . import watch

    return any(sidecar(p) is None and watch.run_state(p, watch.out_dir_for(p, args.out)) != "done"
               for p in videos)


def check_job_args(args: argparse.Namespace, videos: list[Path] | None = None) -> str | None:
    """Validates the shared job options (filling in min/max from --platform). Returns an error
    message, or None when they're fine."""
    if args.layout == "speaker" and not speaker.available():
        return '--layout speaker needs OpenCV: pip install "clipwright[speaker]"'
    if args.copy and args.no_captions:
        return "--copy writes from the transcript, so it can't be used with --no-captions"
    if args.pick and args.no_captions:
        return "--pick reads the transcript, so it can't be used with --no-captions"
    out = getattr(args, "out", None)
    if out is not None and out.exists() and not out.is_dir():
        # run() would only fail at its mkdir, after the whole analysis, with the raw OS error (#283)
        return f"-o {out} is a file, not a folder"
    if args.count < 1:
        return "--count must be at least 1"
    if isinstance(args.keywords, str):  # the raw --keywords text, None when it isn't given
        try:
            args.keywords = keywords.parse(args.keywords)
        except ValueError as e:
            return f"--keywords: {e}"
        if not args.keywords:
            return '--keywords needs at least one word, like --keywords "clutch,no way"'
    if args.keywords and args.no_captions:
        return "--keywords looks for words in the transcript, so it can't be used with --no-captions"
    if _needs_whisper(args, videos):
        # whisper only says so once it's loaded, after the audio decode and the scene scan, and in
        # a folder run again for every video
        if (err := transcribe.check_model(args.model)) is not None:
            return f"--model {err}"
        if args.language is not None:
            try:
                args.language = transcribe.check_language(args.language)
            except ValueError as e:
                return f"--language {e}"
    if args.encoder == "h264_nvenc":
        # auto tests it before using it, a forced one would only fail at the first clip, after
        # the whole analysis, with ffmpeg's error
        try:
            why = render.encoder_error("h264_nvenc")
        except ToolMissing:
            why = None  # no ffmpeg at all: the run says so, with the install hint
        if why is not None:
            return f"--encoder h264_nvenc doesn't run on this machine ({why}). Use --encoder auto or libx264"
    try:
        args.min_len, args.max_len = lengths(args.platform, args.min_len, args.max_len)
    except ValueError as e:
        return str(e)
    if args.min_len <= 0 or args.max_len < args.min_len:
        return "--min must be > 0 and --max must be >= --min"
    args.aspect = aspect_for(args.platform, args.aspect)
    return None


def job_from_args(args: argparse.Namespace, video: Path, out_dir: Path | None, srt: Path | None,
                  url: str | None = None) -> Job:
    return Job(
        source=video,
        out_dir=out_dir,
        clips=Options(count=args.count, min_len=args.min_len, max_len=args.max_len),
        render=RenderOptions(layout=args.layout, encoder=args.encoder, jumpcut=args.jumpcut, aspect=args.aspect,
                             caption_style=args.caption_style, hook=args.hook),
        captions=not args.no_captions,
        whisper_model=args.model,
        language=args.language,
        srt=srt,
        platform=args.platform,
        url=url,
        copy=args.copy,
        copy_model=args.copy_model,
        pick=args.pick,
        keywords=list(args.keywords or []),
        cache=not args.no_cache,
        explain=args.explain,
    )


def build_serve_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="clipwright serve", description="Run the local review server.")
    p.add_argument("--port", type=int, default=8765, help="port on 127.0.0.1 (default 8765, 0 = any free port)")
    p.add_argument("--downloads", type=Path, help="where pasted links are downloaded to (default: Videos/clipwright)")
    return p


def serve_main(argv: list[str]) -> int:
    args = build_serve_parser().parse_args(argv)
    if not 0 <= args.port <= 65535:
        print("error: --port must be between 0 and 65535", file=sys.stderr)
        return 2
    from .server import serve  # keeps http.server out of the normal CLI path

    try:
        serve(port=args.port, downloads=args.downloads)
    except OSError as e:
        print(f"error: can't listen on port {args.port}: {e}", file=sys.stderr)
        return 2
    return 0


def build_watch_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="clipwright watch",
        description="Wait for new recordings in a folder (OBS and the like) and clip each one when it's finished. "
                    "Recordings that already have clips are skipped, so it's safe to restart.")
    p.add_argument("folder", type=Path, help="folder the recorder saves to (subfolders are not watched)")
    p.add_argument("-o", "--out", type=Path,
                   help="put each recording's <name>_shorts folder here (default: next to the recording)")
    p.add_argument("--settle", type=float, default=10.0,
                   help="seconds a file has to stop changing before it counts as finished (default 10)")
    p.add_argument("--interval", type=float, default=2.0, help="seconds between folder checks (default 2)")
    add_job_args(p)
    return p


def watch_main(argv: list[str]) -> int:
    args = build_watch_parser().parse_args(argv)
    if not args.folder.is_dir():
        print(f"error: {args.folder} is not a folder", file=sys.stderr)
        return 2
    if args.settle < 0 or args.interval <= 0:
        print("error: --settle must be >= 0 and --interval > 0", file=sys.stderr)
        return 2
    if (err := check_job_args(args)) is not None:
        print(f"error: {err}", file=sys.stderr)
        return 2
    _print_warnings(args, print)
    try:
        # the normal run finds out on the first ffprobe call, a watcher would only log a failure
        # per recording and look healthy
        require("ffmpeg")
        require("ffprobe")
    except ToolMissing as e:
        print(f"error: {e}", file=sys.stderr)
        return 3
    if isinstance(sys.stdout, io.TextIOWrapper):
        # a watcher usually runs with its output going to a file (Task Scheduler, `> watch.log`),
        # where Python would buffer it in 8 KB blocks and lose the tail if it's stopped
        sys.stdout.reconfigure(line_buffering=True)
    from . import watch  # only needed here

    def handle(video: Path) -> None:
        srt = None if args.no_captions else sidecar(video)
        manifest = run(job_from_args(args, video, watch.out_dir_for(video, args.out), srt))
        print(f"done: {manifest.parent}\n")

    print(f"watching {args.folder.resolve()} (Ctrl+C to stop)")
    try:
        watch.watch(args.folder, handle, settle=args.settle, interval=args.interval, out_root=args.out)
    except KeyboardInterrupt:
        print("stopped")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    # no arguments in a terminal: the menu instead of a usage error. Pipes, CI and agents still
    # get the error, since nobody is there to answer it.
    if argv == ["menu"] or (not argv and sys.stdin.isatty() and sys.stdout.isatty()):
        from .menu import run_menu  # keeps the menu out of the normal CLI path

        return run_menu()
    # `menu`, `serve`, `watch` and `mcp` are subcommands, everything else is the original
    # `clipwright video.mp4 ...` form. A video literally named "serve" can still be passed as ./serve.
    if argv[:1] == ["serve"]:
        return serve_main(argv[1:])
    if argv[:1] == ["watch"]:
        return watch_main(argv[1:])
    if argv[:1] == ["mcp"]:
        from .mcp_server import main as mcp_main  # keeps the MCP SDK out of the normal CLI path

        return mcp_main()
    args = build_parser().parse_args(argv)
    url = args.video if download.is_url(args.video) else None
    if url is None:
        args.video = Path(args.video)
    bar = progress_bar(args)
    log: Callable[[str], None] = _stderr if args.json else print
    if bar is not None:
        log = bar.wrap_log(log)
    progress: Progress = bar.progress if bar is not None else _no_progress
    if url is None and args.video.is_dir():
        return batch_main(args, log, bar)
    if url is None and not args.video.is_file():
        print(f"error: {args.video} not found", file=sys.stderr)
        return 2
    if url is not None and not download.available():
        print('error: links need yt-dlp: pip install "clipwright[link]"', file=sys.stderr)
        return 2
    if (err := check_job_args(args)) is not None:
        print(f"error: {err}", file=sys.stderr)
        return 2
    _print_warnings(args, log)
    srt = args.srt
    if srt is not None and not srt.is_file():
        print(f"error: {srt} not found", file=sys.stderr)
        return 2
    if url is not None:
        # checked everything else first, so a typo in --max doesn't cost a 2 GB download
        try:
            args.video = download.download(url, args.downloads, log=log,
                                           on_progress=lambda f: progress("download", f),
                                           subtitles=None if args.no_captions or srt else (args.language or "en"))
        except download.DownloadError as e:
            _error(str(e), bar)
            return 4
        except KeyboardInterrupt:
            return _stopped(bar)
    if srt is None and not args.no_captions:
        srt = sidecar(args.video)
    job = job_from_args(args, args.video, args.out, srt, url)
    try:
        manifest = run(job, log=log, progress=progress)
    except ToolMissing as e:
        _error(str(e), bar)
        return 3
    except RUN_ERRORS as e:
        if os.environ.get(DEBUG_ENV):
            raise
        _error(describe(e), bar)
        print(f"(set {DEBUG_ENV}=1 for the full traceback)", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return _stopped(bar, _stopped_run(job.out_dir or job.source.with_name(f"{job.source.stem}_shorts")))
    finally:
        if bar is not None:
            bar.finish()  # a traceback shouldn't land after half a bar either
    if args.json:
        print(manifest.read_text(encoding="utf-8"))
    else:
        print(f"\ndone: {manifest.parent}")
    return 0


def _stderr(msg: str) -> None:
    print(msg, file=sys.stderr)


def batch_main(args: argparse.Namespace, log: Callable[[str], None], bar: progressbar.Bar | None = None) -> int:
    """`clipwright FOLDER`: clip every video directly inside it, one after the other. Videos that
    already have clips are skipped (same check as `watch`), and one failure doesn't stop the rest."""
    from . import watch

    if args.srt is not None:
        print("error: --srt is for one video; in a folder each video uses its own <name>.srt", file=sys.stderr)
        return 2
    videos = _folder_videos(args.video)
    if (err := check_job_args(args, videos)) is not None:
        print(f"error: {err}", file=sys.stderr)
        return 2
    _print_warnings(args, log)
    if not videos:
        print(f"error: no videos in {args.video}", file=sys.stderr)
        return 2
    done: list[dict[str, object]] = []
    failed = skipped = 0

    def summary(**extra: object) -> str:
        return json.dumps({"done": done, "skipped": skipped, "failed": failed, **extra}, indent=2)

    # the video being looked at and not counted yet as done, skipped or failed, for a stop
    current: Path | None = None
    try:
        for n, video in enumerate(videos, 1):
            current = video
            out_dir = watch.out_dir_for(video, args.out)
            state = watch.run_state(video, out_dir)
            if state == "done":
                skipped += 1
                current = None
                log(f"({n}/{len(videos)}) {video.name}: already has clips, skipping")
                continue
            changed = ", changed since its clips were made, replacing them" if state == "changed" else ""
            log(f"({n}/{len(videos)}) {video.name}{changed}")
            srt = None if args.no_captions else sidecar(video)
            try:
                manifest = run(job_from_args(args, video, out_dir, srt), log=log,
                               progress=bar.progress if bar is not None else _no_progress)
            except ToolMissing as e:
                _error(str(e), bar)
                return 3
            except (RuntimeError, OSError, ValueError, subprocess.CalledProcessError) as e:
                if bar is not None:
                    bar.finish()  # its bar would otherwise come back under every later log line
                failed += 1
                current = None
                log(f"failed: {video.name}: {str(e).splitlines()[0] if str(e) else type(e).__name__}\n")
                continue
            done.append({"video": str(video), "manifest": str(manifest)})
            current = None
            log(f"done: {manifest.parent}\n")
    except KeyboardInterrupt:
        # Ctrl+C anywhere in the loop (a run, or skipping a folder of done videos) stops the whole
        # folder, it isn't one failed video to move on from. A script reading --json still gets
        # what finished before it, whose clips are there to use. `stopped` is null between videos
        if args.json:
            print(summary(stopped=str(current) if current else None))
        where = f" at {current.name}" if current else ""
        return _stopped(bar, f"stopped{where} ({len(done)} done, {skipped} skipped, {failed} failed before it)")
    log(f"{len(done)} done, {skipped} skipped, {failed} failed")
    if args.json:
        print(summary())
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
