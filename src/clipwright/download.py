"""Video links in, local files out (yt-dlp, optional).

Anything yt-dlp supports works: YouTube, Twitch VODs, Kick, X, and so on. The file name is
`<title> [<id>].mp4`, so pasting the same link again finds the file that's already there and
skips the download. The modification time is left as the download time (not the upload date),
so the analysis cache still matches on the second run.

Two downloads of the same video into one folder take turns, across processes (`serve` and
`clipwright mcp` both use Videos/clipwright): they would write the same `.part` file. The second
one waits, and yt-dlp then finds the finished file. Different videos download at the same time.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import folderlock

Log = Callable[[str], None]
Fraction = Callable[[float], None]

_URL = re.compile(r"https?://\S+", re.IGNORECASE)

# h264 + aac in mp4 when the site has it (cuts and decodes fastest), never above 1080p:
# the shorts are 1080 wide anyway, and a 4K VOD is 4x the download for nothing.
FORMAT = ("bv*[height<=1080][vcodec^=avc1]+ba[ext=m4a]/bv*[height<=1080]+ba/b[height<=1080]/b")


class DownloadError(RuntimeError):
    pass


# yt-dlp warnings that come up on every YouTube download, as one line each with what to do
KNOWN_WARNINGS = {
    "No supported JavaScript runtime": "no JavaScript runtime, some YouTube formats may be missing "
                                       "(install deno to fix: https://deno.com)",
    "no impersonate target is available": "no browser impersonation available, fine unless the site blocks "
                                          "the download (pip install curl_cffi to fix)",
}


def short_warning(msg: str) -> str:
    for needle, short in KNOWN_WARNINGS.items():
        if needle in msg:
            return short
    return msg.removeprefix("WARNING: ")


def is_url(text: str) -> bool:
    return bool(_URL.fullmatch(text.strip()))


def available() -> bool:
    try:
        import yt_dlp  # noqa: F401
    except ImportError:
        return False
    return True


def options(folder: Path, log: Log, on_progress: Fraction | None, subtitles: str | None) -> dict[str, Any]:
    def hook(d: dict[str, Any]) -> None:
        if on_progress and d.get("status") == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate")
            if total:
                on_progress(min(1.0, d.get("downloaded_bytes", 0) / total))

    class Logger:
        def debug(self, msg: str) -> None:
            if msg.startswith("[download] ") and "has already been downloaded" in msg:
                log("already downloaded, reusing the file")

        def info(self, msg: str) -> None:
            pass

        def warning(self, msg: str) -> None:
            short = short_warning(msg)
            if short not in shown:
                shown.add(short)
                log(f"yt-dlp: {short}")

        def error(self, msg: str) -> None:
            pass  # yt-dlp raises DownloadError with the same text right after, the caller reports that

    shown: set[str] = set()

    opts: dict[str, Any] = {
        "format": FORMAT,
        "merge_output_format": "mp4",
        "outtmpl": "%(title).80B [%(id)s].%(ext)s",
        "paths": {"home": str(folder)},
        "windowsfilenames": True,
        "updatetime": False,
        "noplaylist": True,
        "progress_hooks": [hook],
        "logger": Logger(),
    }
    if subtitles:
        # creator subtitles if there are any, auto captions otherwise. clipwright reads
        # <video>.srt next to the video, so it's renamed to that after the download.
        opts.update(writesubtitles=True, writeautomaticsub=True, subtitleslangs=[subtitles],
                    subtitlesformat="srt/best",
                    postprocessors=[{"key": "FFmpegSubtitlesConvertor", "format": "srt"}])
    return opts


# for a link whose video yt-dlp can't name without downloading (a direct file on some site)
LOCK_NAME = ".clipwright-download.lock"


def video_key(url: str) -> str | None:
    """`<extractor>-<id>` for the video at url, without a network request, or None when yt-dlp
    can't tell (no extractor claims it but the generic one, or yt-dlp isn't importable).

    It's the extractor's own URL pattern, so youtu.be/x, youtube.com/watch?v=x&t=10 and
    youtube.com/shorts/x all give Youtube-x, the same id that goes in the file name."""
    try:
        from yt_dlp.extractor import gen_extractor_classes
    except ImportError:
        return None
    for ie in gen_extractor_classes():
        if ie.ie_key() == "Generic":
            continue  # it takes anything, and its id is a guess from the url
        if ie.suitable(url):
            vid = ie.get_temp_id(url)
            return f"{ie.ie_key()}-{vid}" if vid else None
    return None


def lock_name(url: str) -> str:
    """The lock file for a download of url: one per video, or one for the whole folder when the
    video can't be told apart before downloading."""
    key = video_key(url)
    if key is None:
        return LOCK_NAME
    safe = re.sub(r"[^A-Za-z0-9_-]", "_", key)[:60]
    if safe != key:  # ids with other characters, keep two of them that differ only there apart
        safe += "-" + hashlib.sha1(key.encode()).hexdigest()[:8]
    return f".clipwright-download-{safe}.lock"


def download(url: str, folder: Path, log: Log = print, on_progress: Fraction | None = None,
             subtitles: str | None = None, on_wait: Callable[[], None] | None = None,
             check: Callable[[], None] | None = None) -> Path:
    """Downloads url into folder and returns the video file. subtitles: a language code like
    "en" to also fetch subtitles as <video>.srt, or None to skip them.

    Waits while another download (in any process) of the same video is writing into the same
    folder (see lock_name): on_wait is called once if it does, and check between tries (it may
    raise to stop waiting)."""
    if not available():
        raise DownloadError('links need yt-dlp: pip install "clipwright[link]"')
    folder.mkdir(parents=True, exist_ok=True)
    with folderlock.hold(folder / lock_name(url), on_wait=on_wait, check=check):
        return _download(url, folder, log, on_progress, subtitles)


def _download(url: str, folder: Path, log: Log, on_progress: Fraction | None, subtitles: str | None) -> Path:
    import yt_dlp

    log(f"downloading {url}")
    with yt_dlp.YoutubeDL(options(folder, log, on_progress, subtitles)) as ydl:
        try:
            info = ydl.extract_info(url, download=True)
        except yt_dlp.utils.DownloadError as e:
            raise DownloadError(str(e).removeprefix("ERROR: ")) from None
        if info is None:
            raise DownloadError(f"nothing to download at {url}")
        video = Path(ydl.prepare_filename(info)).with_suffix(".mp4")
    if not video.is_file():
        raise DownloadError(f"yt-dlp finished but {video.name} isn't there")
    if subtitles:
        _rename_subtitles(video, subtitles)
    return video


def _rename_subtitles(video: Path, lang: str) -> None:
    """`<video>.en.srt` (or `.en-orig.srt`, `.en-US.srt`, ...) -> `<video>.srt`."""
    target = video.with_suffix(".srt")
    stem = video.with_suffix("").name
    for sub in sorted(video.parent.glob(f"{glob_escape(stem)}.{lang}*.srt")):
        sub.replace(target)
        break


def glob_escape(name: str) -> str:
    # video titles are full of [ ] which glob treats as character classes
    return re.sub(r"([\[\]*?])", r"[\1]", name)
