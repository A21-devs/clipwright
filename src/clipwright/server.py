"""`clipwright serve`: a small local HTTP API for running jobs and fetching their clips.

Standard library only. It binds to 127.0.0.1 by default and is meant for one person on their
own machine, but it still refuses the two ways a web page could poke at it from a browser:
- POSTs must be application/json, which a cross-origin page can't send without a CORS
  preflight (and we never answer preflights)
- the Host header must be localhost / 127.0.0.1, which stops DNS rebinding

Endpoints:
  GET  /                               the review page (web/index.html)
  GET  /api/info                      what this install can do: {"layouts": [{"name", "available", "why"}]}
  GET  /api/jobs                      all jobs, newest first
  POST /api/jobs                       {"video": path, ...options} -> {"id": ...}
  GET  /api/jobs/<id>                  state, stage, fraction, log tail, manifest or error
  GET  /api/jobs/<id>/files/<name>     a file from the job's output folder (Range supported)
  POST /api/jobs/<id>/clips/<n>        {"start", "end"} re-renders clip n, {"keep": bool|null} records a choice
"""

from __future__ import annotations

import io
import json
import math
import mimetypes
import queue
import re
import socket
import threading
import time
import traceback
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from . import copywriting, download, folderlock, keywords, transcribe
from .captions import STYLES
from .pipeline import (
    EDIT_LOCK,
    CopyDraft,
    Job,
    check_layout,
    draft_clip_copy,
    editing,
    mark_clip,
    rerender_clip,
    run,
    save_clip_copy,
)
from .platforms import aspect_for, lengths
from .render import ASPECTS, LAYOUTS, RenderOptions
from .segment import Options
from .subtitles import sidecar

PAGE = Path(__file__).with_name("web") / "index.html"
MAX_BODY = 64 * 1024
MAX_COUNT = 50  # most clips one job asks for
# an error sent before the body was read still reads (and drops) up to this much of it first, see _discard_body
DRAIN_MAX = 1024 * 1024
DRAIN_SECONDS = 2.0  # and gives up after this long, a client that never sends its body gets the error anyway
LOG_LINES = 200
CHUNK = 256 * 1024
# how long a client gets to send its request line and headers, and then again its body (so a
# request can take up to twice this). Without a limit a client that dies mid-request (or the MCP
# server killed while posting) leaves a thread blocked forever.
REQUEST_SECONDS = 10.0
KEEP_WAIT = 2.0  # seconds a keep/drop waits for another edit of the same job to finish
# seconds saving a written title waits for another edit (a re-render takes the length of an ffmpeg run).
# Giving up after KEEP_WAIT would throw away an answer the backend took a minute to write.
SAVE_WAIT = 60.0
MODEL_NAME = re.compile(r"[A-Za-z0-9._-]{1,40}")
# ollama tags (qwen2.5:7b) and OpenAI-style ids (org/model) are wider than whisper names
COPY_MODEL_NAME = re.compile(r"[A-Za-z0-9._:/-]{1,100}")
# what a browser opens from a run folder as a document that can run scripts
# The extensions of the files clipwright writes as UTF-8 text. It goes by extension only, so another
# file with one of these in a shared -o folder is labelled UTF-8 too; the page never links those.
# Without a charset a browser showing one guesses, and Edge guesses windows-1252, which garbles
# anything outside ASCII (#184). Fixed here rather than taken from mimetypes, which reads the
# system's table: Windows maps .ass to audio/aac.
TEXT_TYPES = {".txt": "text/plain", ".srt": "text/plain", ".ass": "text/plain", ".json": "application/json",
              ".html": "text/html"}
DOCUMENT_TYPES = frozenset({"text/html", "application/xhtml+xml", "image/svg+xml", "text/xml", "application/xml"})


class BadRequest(ValueError):
    pass


class FolderBusy(RuntimeError):
    pass


@dataclass
class JobState:
    id: str
    video: str  # the file, or the link until it's downloaded
    out_dir: Path | None  # None until a link is downloaded and the default folder is known
    job: Job
    created: float = field(default_factory=time.time)
    state: str = "queued"  # downloading | queued | running | done | error
    stage: str = ""
    fraction: float = 0.0
    error: str | None = None
    manifest: dict[str, Any] | None = None
    superseded_by: str | None = None  # a later job that wrote to the same folder
    # every stage reported so far, so the page can tell transcription was skipped
    stages: list[str] = field(default_factory=list)
    log: deque[str] = field(default_factory=lambda: deque(maxlen=LOG_LINES))
    lock: threading.Lock = field(default_factory=threading.Lock)

    def add_log(self, line: str) -> None:
        self.log.append(line)

    def set_progress(self, stage: str, fraction: float) -> None:
        if stage not in self.stages:
            self.stages.append(stage)
        self.stage, self.fraction = stage, fraction

    def to_json(self, log_lines: int = 50) -> dict[str, Any]:
        return {
            "id": self.id, "video": self.video, "out_dir": str(self.out_dir) if self.out_dir else None,
            "created": self.created,
            "state": self.state, "stage": self.stage, "fraction": round(self.fraction, 4),
            "stages": list(self.stages),
            "error": self.error, "log": list(self.log)[-log_lines:] if log_lines else [],
            "manifest": self.manifest, "superseded_by": self.superseded_by,
        }


def _num(body: dict[str, Any], key: str, default: float, lo: float, hi: float) -> float:
    v = body.get(key, default)
    if isinstance(v, bool) or not isinstance(v, int | float) or not lo <= v <= hi:
        raise BadRequest(f"{key} must be a number between {lo:g} and {hi:g}")
    return float(v)


# where pasted links are downloaded to unless --downloads says otherwise (also used by the MCP server)
DEFAULT_DOWNLOADS = Path.home() / "Videos" / "clipwright"


MAX_KEYWORDS = 20
MAX_KEYWORDS_TEXT = 500


def _keywords(value: object) -> list[str]:
    """keywords as a comma separated string (the form) or a list of strings (scripts), parsed.
    Each list item is one phrase. null, "" and [] all mean no keywords."""
    if value is None or value == "" or value == []:
        return []
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        size, items = sum(len(v) for v in value), value
    elif isinstance(value, str):
        size, items = len(value), value.split(",")
    else:
        raise BadRequest("keywords must be a comma separated string or a list of strings")
    try:
        phrases = keywords.parse_list(items)
    except ValueError as e:  # a `*` prefix that's too short
        raise BadRequest(f"keywords: {e}") from None
    if size > MAX_KEYWORDS_TEXT:
        raise BadRequest(f"keywords can be at most {MAX_KEYWORDS_TEXT} characters")
    if not phrases:
        raise BadRequest("keywords has no words in it")
    if len(phrases) > MAX_KEYWORDS:
        raise BadRequest(f"at most {MAX_KEYWORDS} keywords")
    return phrases


def parse_job(body: dict[str, Any]) -> Job:
    """Validates a POST /api/jobs body into a Job. Same defaults and limits as the CLI."""
    video = body.get("video")
    if not isinstance(video, str) or not video.strip():
        raise BadRequest("video must be a path to a video file or a link")
    # people paste paths straight from Explorer's "Copy as path", which adds quotes
    text = video.strip().strip('"')
    url = text if download.is_url(text) else None
    if url is not None:
        if not download.available():
            raise BadRequest('links need yt-dlp: pip install "clipwright[link]"')
        src = Path()  # filled in by App.execute once it's downloaded
    else:
        src = Path(text).expanduser().resolve()
        if not src.is_file():
            raise BadRequest(f"{src} not found")
    count = _num(body, "count", 6, 1, MAX_COUNT)
    if count != int(count):
        raise BadRequest("count must be a whole number")
    platform = body.get("platform")
    if platform is not None and not isinstance(platform, str):
        raise BadRequest("platform must be a string")
    try:
        min_len, max_len = lengths(platform, _num(body, "min", 0, 1, 600) if "min" in body else None,
                                   _num(body, "max", 0, 1, 600) if "max" in body else None)
    except ValueError as e:
        raise BadRequest(str(e)) from None
    if max_len < min_len:
        raise BadRequest("max must be >= min")
    layout = body.get("layout", "blur")
    try:
        layout = check_layout(layout)
    except ValueError as e:
        raise BadRequest(str(e)) from None
    aspect = body.get("aspect")
    if aspect is not None and aspect not in ASPECTS:
        raise BadRequest(f"aspect must be one of {', '.join(ASPECTS)}")
    aspect = aspect_for(platform, aspect)
    captions = body.get("captions", True)
    if not isinstance(captions, bool):
        raise BadRequest("captions must be true or false")
    jump = body.get("jumpcut", False)
    if not isinstance(jump, bool):
        raise BadRequest("jumpcut must be true or false")
    caption_style = body.get("caption_style", "bold")
    if caption_style not in STYLES:
        raise BadRequest(f"caption_style must be one of {', '.join(STYLES)}")
    hook = body.get("hook", False)
    if not isinstance(hook, bool):
        raise BadRequest("hook must be true or false")
    pick = body.get("pick")
    if pick is not None and pick not in copywriting.BACKENDS:
        raise BadRequest(f"pick must be one of {', '.join(copywriting.BACKENDS)}")
    if pick and not captions:
        raise BadRequest("pick reads the transcript, so it needs captions on")
    copy = body.get("copy")
    if copy == "":
        copy = None  # a select's "off" value sent as is, same as null
    if copy is not None and copy not in copywriting.BACKENDS:
        raise BadRequest(f"copy must be one of {', '.join(copywriting.BACKENDS)}")
    if copy and not captions:
        raise BadRequest("copy writes from the transcript, so it needs captions on")
    copy_model = body.get("copy_model")
    if copy_model == "":
        copy_model = None  # an empty model box means the backend's default
    if copy_model is not None and (not isinstance(copy_model, str) or not COPY_MODEL_NAME.fullmatch(copy_model)):
        raise BadRequest("copy_model must be a model name like llama3.2 or qwen2.5:7b")
    phrases = _keywords(body.get("keywords"))
    if phrases and not captions:
        raise BadRequest("keywords are looked for in the transcript, so they need captions on")
    use_cache = body.get("cache", True)
    if not isinstance(use_cache, bool):
        raise BadRequest("cache must be true or false")
    explain = body.get("explain", False)
    if not isinstance(explain, bool):
        raise BadRequest("explain must be true or false")
    model = body.get("model", "small")
    if not isinstance(model, str) or not MODEL_NAME.fullmatch(model):
        raise BadRequest("model must be a whisper model name like small or large-v3")
    srt = sidecar(src) if captions and url is None else None
    if captions and srt is None and (err := transcribe.check_model(model, paths=False)) is not None:
        # whisper would only refuse it once it's loaded, after the audio decode and the scene scan.
        # With a .srt next to the video it's never loaded
        raise BadRequest(f"model {err}")
    out = body.get("out")
    if out is not None and not isinstance(out, str):
        raise BadRequest("out must be a folder path")
    out_dir = Path(out).expanduser().resolve() if out else None
    if out_dir is not None and out_dir.exists() and not out_dir.is_dir():
        # run() would only fail at its mkdir, after the whole analysis (#283)
        raise BadRequest(f"out {out} is a file, not a folder")
    if out_dir is None and url is None:
        out_dir = src.with_name(f"{src.stem}_shorts")
    return Job(
        source=src,
        out_dir=out_dir,
        clips=Options(count=int(count), min_len=min_len, max_len=max_len),
        render=RenderOptions(layout=layout, jumpcut=jump, aspect=aspect, caption_style=caption_style, hook=hook),
        captions=captions,
        whisper_model=model,
        srt=srt,
        platform=platform,
        url=url,
        pick=pick,
        copy=copy,
        copy_model=copy_model,
        keywords=phrases,
        cache=use_cache,
        explain=explain,
    )


# states of a job that will still write to its folder
ACTIVE = ("downloading", "queued", "running")


class App:
    """Job registry plus one worker thread. Jobs run one at a time: two whisper models and two
    ffmpeg encodes fighting over the same GPU is slower than doing them in order.

    Links are downloaded on a separate thread first (one at a time, so two downloads don't split
    the bandwidth and the order of pasted links is kept) and join the worker's queue when the file
    is there. A long VOD download doesn't hold up local files pasted after it."""

    def __init__(self, downloads: Path | None = None) -> None:
        # where pasted links are downloaded to
        self.downloads = downloads or DEFAULT_DOWNLOADS
        self.jobs: dict[str, JobState] = {}
        self._lock = threading.Lock()  # submit() runs on request threads
        self._queue: queue.Queue[JobState] = queue.Queue()
        self._downloads: queue.Queue[JobState] = queue.Queue()
        self._worker = threading.Thread(target=self._work, name="clipwright-worker", daemon=True)
        self._worker.start()
        self._downloader = threading.Thread(target=self._download_links, name="clipwright-download", daemon=True)
        self._downloader.start()

    def submit(self, job: Job) -> JobState:
        """Queues a job. Raises FolderBusy if a queued or running job already writes to the same folder.
        Finished jobs in that folder get `superseded_by`, since the new run will overwrite their clips."""
        with self._lock:
            st = JobState(id=uuid.uuid4().hex[:12], video=job.url or str(job.source), out_dir=job.out_dir, job=job)
            # a link's folder is only known after the download, execute() checks it then
            if job.out_dir is not None:
                self._claim(st, job.out_dir)
            if job.url is not None and not job.source.is_file():
                st.state = "downloading"
            self.jobs[st.id] = st
        (self._downloads if st.state == "downloading" else self._queue).put(st)
        return st

    def _claim(self, st: JobState, out_dir: Path) -> None:
        """Makes out_dir st's folder. Call with self._lock held. Raises FolderBusy if a queued or
        running job (other than st) already writes there; finished ones there get `superseded_by`."""
        folder = out_dir.resolve()
        same = [s for s in self.jobs.values() if s is not st and s.out_dir and s.out_dir.resolve() == folder]
        # a finished job holding its lock is in the middle of re-rendering a clip into this folder
        busy = next((s for s in same if s.state in ACTIVE or s.lock.locked()), None)
        if busy:
            raise FolderBusy(f"job {busy.id} is still writing to {folder}")
        for old in same:
            old.superseded_by = st.id
        st.out_dir = out_dir

    def _fetch(self, st: JobState) -> None:
        """Downloads a link job's video and fills in its source, subtitles and output folder.
        The folder is claimed later by execute(), on the worker: a job that runs into the same
        folder may still be running now, and this one should wait its turn, not fail."""
        job = st.job
        assert job.url is not None
        lang = (job.language or "en") if job.captions else None
        path = download.download(job.url, self.downloads, log=st.add_log,
                                 on_progress=lambda f: st.set_progress("download", f), subtitles=lang,
                                 on_wait=lambda: st.add_log("waiting for another download of this video "
                                                            f"into {self.downloads}"))
        out_dir = job.out_dir or path.with_name(f"{path.stem}_shorts")
        st.video = str(path)
        st.job = replace(job, source=path, out_dir=out_dir, srt=sidecar(path) if job.captions else None)

    def begin_edit(self, st: JobState, wait: float = 0.0) -> None:
        """Takes st.lock for a clip edit, waiting up to `wait` seconds, or raises FolderBusy.
        The caller releases it.

        One edit at a time per job: two renders would write the same .tmp files, and every edit is a
        read-modify-write of manifest.json. The superseded check happens after taking the lock and
        under the registry lock: submit() refuses while the lock is held, so either the new job sees
        the edit and backs off, or the edit sees the new job and backs off."""
        acquired = st.lock.acquire(timeout=wait) if wait > 0 else st.lock.acquire(blocking=False)
        if not acquired:
            raise FolderBusy("this job is busy with another edit, try again in a moment")
        with self._lock:
            if st.superseded_by:
                st.lock.release()
                raise FolderBusy(f"a newer run ({st.superseded_by}) replaced these clips")

    def _work(self) -> None:
        while True:
            self.execute(self._queue.get())

    def _download_links(self) -> None:
        while True:
            st = self._downloads.get()
            if self.fetch(st):
                st.state = "queued"
                self._queue.put(st)

    def fetch(self, st: JobState) -> bool:
        """Downloads a link job. False (and the job in the error state) if that failed."""
        st.set_progress("download", 0.0)  # until this, a "downloading" job is waiting for its turn
        try:
            self._fetch(st)
        except Exception as e:  # a bad link or a full disk shows on the page like a pipeline error
            self._fail(st, e)
            return False
        return True

    def _fail(self, st: JobState, e: Exception) -> None:
        st.error = str(e) or type(e).__name__
        st.add_log("".join(traceback.format_exception_only(e)).strip())
        st.state = "error"

    def execute(self, st: JobState) -> None:
        if st.job.url is not None and not st.job.source.is_file():
            # submit() sends links to the download thread first; this is for jobs run directly
            st.state = "downloading"
            if not self.fetch(st):
                return
        st.state = "running"
        try:
            if st.out_dir is None:  # a link's folder, known since the download
                assert st.job.out_dir is not None
                with self._lock:
                    self._claim(st, st.job.out_dir)
            with st.lock:
                manifest = run(st.job, log=st.add_log, progress=st.set_progress)
                st.manifest = json.loads(manifest.read_text(encoding="utf-8"))
            st.state = "done"
        except Exception as e:  # anything the pipeline throws ends up on the page, not in a dead thread
            self._fail(st, e)


def info() -> dict[str, Any]:
    """GET /api/info: which layouts this install can render, so the page can grey out the ones
    that would only fail after the click (speaker without OpenCV). `why` is check_layout's message
    for one that can't, null otherwise."""
    layouts: list[dict[str, Any]] = []
    for name in LAYOUTS:
        try:
            check_layout(name)
            why = None
        except ValueError as e:
            why = str(e)
        layouts.append({"name": name, "available": why is None, "why": why})
    return {"layouts": layouts}


def _give_up_at(deadline: float, lock: Path) -> None:
    if time.monotonic() >= deadline:
        raise FolderBusy(busy_message(lock))


def busy_message(lock: Path) -> str:
    """The 409 for a page edit while another process holds the run folder's edit lock. That can be
    a re-render (the MCP server, another `serve`) or a whole run into the folder, which takes
    minutes. A holder on this machine that crashed has already been taken over by then
    (folderlock.holder_gone), so this one is running, or on another machine: say when its lock
    counts as stale and that deleting it frees the folder now."""
    msg = "another clipwright process is writing to this run (re-rendering a clip, or a new run into the folder)"
    who = folderlock.holder(lock)
    if who is not None:
        msg += f": process {who[0]} on {who[1]}"
    left = folderlock.stale_in(lock)
    if left is None:  # let go just now
        return msg + ". It's done now, try again"
    return (msg + f". Try again when it's done. If it crashed, its lock counts as stale in {math.ceil(left)}s, "
            f"or delete {lock} to free the folder now")


def _relayout(manifest: Path, n: int, layout: str, log: Callable[[str], None]) -> dict[str, Any]:
    """Re-renders clip n over its current range with a different layout. Nothing to do (and the
    entry as it is) when the clip already has that layout."""
    data = json.loads(manifest.read_text(encoding="utf-8"))
    clips = data["clips"]
    if not 1 <= n <= len(clips):
        raise ValueError(f"clip {n} doesn't exist, this run has {len(clips)}")
    clip: dict[str, Any] = clips[n - 1]
    if layout == (clip.get("layout") or (data.get("render") or {}).get("layout", "blur")):
        return dict(clip)
    return rerender_clip(manifest, n, clip["start"], clip["end"], log=log, layout=layout)


class _DeadlineReader(io.RawIOBase):
    """The handler's socket, read with the handler's header deadline: while one is set, every
    recv waits only for what's left of it, and one past it raises TimeoutError, which
    handle_one_request turns into closing the connection."""

    def __init__(self, handler: Handler) -> None:
        self._handler = handler

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        sock: socket.socket = self._handler.connection
        deadline = self._handler._header_deadline
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("the request line and headers took too long")
            sock.settimeout(remaining)
        return sock.recv_into(buffer)


class Handler(BaseHTTPRequestHandler):
    server_version = "clipwright"
    app: App  # set on the subclass made by make_server
    _body_read = False  # whether this request's body has been read (or dropped), see _discard_body

    _header_deadline: float | None = None  # monotonic time the request line and headers must be in by

    def setup(self) -> None:
        super().setup()
        # each read times out after REQUEST_SECONDS (handle_one_request then just closes the
        # connection). The stdlib reads the request line and headers a line at a time, so that alone
        # would let a client sending a byte every few seconds hold the thread forever: rfile reads
        # through _DeadlineReader, which also gives the request line and headers REQUEST_SECONDS in
        # all. The body has its own deadline in _read_body. _send_file lifts the timeout.
        self.connection.settimeout(REQUEST_SECONDS)
        self.rfile = io.BufferedReader(_DeadlineReader(self))

    def handle_one_request(self) -> None:
        self._header_deadline = time.monotonic() + REQUEST_SECONDS
        super().handle_one_request()

    def parse_request(self) -> bool:
        try:
            return super().parse_request()
        finally:
            # the headers are in (or failed), from here the body's own deadline applies
            self._header_deadline = None
            self.connection.settimeout(REQUEST_SECONDS)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - stdlib signature
        pass  # the default prints every request, including each Range chunk of a playing video

    # --- helpers ---

    def _send_json(self, status: int, data: Any) -> None:
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status: int, message: str) -> None:
        self._discard_body()
        self._send_json(status, {"error": message})

    def _discard_body(self) -> None:
        """Reads and drops a request body nobody has read yet (a 413, 415, 403 or 404 on a POST).

        The connection closes after every response. Closing a socket with unread data in it makes
        Windows send a RST instead of a normal close, and the client then often sees "connection
        aborted" instead of the error we just sent. Bodies over DRAIN_MAX aren't worth reading
        just to be polite, those clients may still get the reset."""
        if self._body_read:
            return
        self._body_read = True
        try:
            left = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return
        if not 0 < left <= DRAIN_MAX:
            return
        # a short deadline: the client gets the error whether it sends the body or not
        self._read_body(left, DRAIN_SECONDS, keep=False)

    def _read_body(self, length: int, seconds: float, keep: bool = True) -> bytes | None:
        """Reads `length` bytes of body within `seconds` in all (the socket timeout alone is per
        read, so a client sending a byte at a time could take forever). None if they didn't all
        arrive in time or the client went away. With keep=False the bytes are dropped as they come."""
        deadline = time.monotonic() + seconds
        before = self.connection.gettimeout()
        parts: list[bytes] = []
        left = length
        try:
            while left > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self.connection.settimeout(remaining)
                chunk = self.rfile.read1(min(left, CHUNK))
                if not chunk:
                    return None
                if keep:
                    parts.append(chunk)
                left -= len(chunk)
        except OSError:  # timed out or reset
            return None
        finally:
            self.connection.settimeout(before)
        return b"".join(parts)

    def _host_ok(self) -> bool:
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]").lower()
        return host in {"localhost", "127.0.0.1", "::1"}

    def _read_json(self) -> dict[str, Any]:
        ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if ctype != "application/json":
            raise _HttpError(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "send JSON with Content-Type: application/json")
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            raise _HttpError(HTTPStatus.BAD_REQUEST, "bad Content-Length") from None
        if length < 0:
            # rfile.read(-1) would wait for the client to close the connection
            raise _HttpError(HTTPStatus.BAD_REQUEST, "bad Content-Length")
        if length > MAX_BODY:
            raise _HttpError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "request body too large")
        self._body_read = True
        raw = self._read_body(length, REQUEST_SECONDS)
        if raw is None:
            raise _HttpError(HTTPStatus.REQUEST_TIMEOUT, f"the request body didn't arrive within {REQUEST_SECONDS:g}s")
        try:
            body = json.loads(raw or b"{}")
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise _HttpError(HTTPStatus.BAD_REQUEST, "body is not valid JSON") from None
        if not isinstance(body, dict):
            raise _HttpError(HTTPStatus.BAD_REQUEST, "body must be a JSON object")
        return body

    def _job(self, job_id: str) -> JobState:
        st = self.app.jobs.get(job_id)
        if st is None:
            raise _HttpError(HTTPStatus.NOT_FOUND, "no such job")
        return st

    # --- routing ---

    def _dispatch(self, method: str) -> None:
        self._body_read = False
        if not self._host_ok():
            self._error(HTTPStatus.FORBIDDEN, "only localhost may talk to this server")
            return
        path = self.path.split("?", 1)[0]
        # decode after splitting, so an encoded %2F stays inside one part (and gets rejected as a file name)
        parts = [unquote(p) for p in path.split("/") if p]
        try:
            if method == "GET" and parts in ([], ["index.html"]):
                self._send_page()
            elif method == "GET" and parts == ["api", "info"]:
                self._send_json(HTTPStatus.OK, info())
            elif method == "GET" and parts == ["api", "jobs"]:
                jobs = sorted(self.app.jobs.values(), key=lambda s: s.created, reverse=True)
                self._send_json(HTTPStatus.OK, [s.to_json(log_lines=0) for s in jobs])
            elif method == "POST" and parts == ["api", "jobs"]:
                try:
                    job = parse_job(self._read_json())
                except BadRequest as e:
                    raise _HttpError(HTTPStatus.BAD_REQUEST, str(e)) from None
                try:
                    st = self.app.submit(job)
                except FolderBusy as e:
                    raise _HttpError(HTTPStatus.CONFLICT, str(e)) from None
                self._send_json(HTTPStatus.CREATED, {"id": st.id})
            elif method == "GET" and len(parts) == 3 and parts[:2] == ["api", "jobs"]:
                self._send_json(HTTPStatus.OK, self._job(parts[2]).to_json())
            elif method == "GET" and len(parts) == 5 and parts[:2] == ["api", "jobs"] and parts[3] == "files":
                self._send_file(self._job(parts[2]), parts[4])
            elif method == "POST" and len(parts) == 5 and parts[:2] == ["api", "jobs"] and parts[3] == "clips":
                self._edit_clip(self._job(parts[2]), parts[4])
            else:
                self._error(HTTPStatus.NOT_FOUND, "not found")
        except _HttpError as e:
            self._error(e.status, e.message)

    def _edit_clip(self, st: JobState, number: str) -> None:
        # not str.isdigit(): that's true for "²", which int() then rejects
        if not re.fullmatch(r"[0-9]{1,6}", number):
            raise _HttpError(HTTPStatus.NOT_FOUND, "no such clip")
        body = self._read_json()
        if st.state != "done" or st.out_dir is None:
            raise _HttpError(HTTPStatus.CONFLICT, "the job isn't finished")
        out_dir = st.out_dir
        manifest = out_dir / "manifest.json"
        layout = body.get("layout")
        if layout is not None:
            try:
                layout = check_layout(layout)
            except ValueError as e:
                raise _HttpError(HTTPStatus.BAD_REQUEST, str(e)) from None
            if "keep" in body or "copy" in body:
                # either would win below and the layout would be dropped without a word
                raise _HttpError(HTTPStatus.BAD_REQUEST, "send layout with start and end, or on its own")
        if "keep" in body:
            if body["keep"] is not None and not isinstance(body["keep"], bool):
                raise _HttpError(HTTPStatus.BAD_REQUEST, "keep must be true, false or null")
            action = partial(mark_clip, manifest, int(number), body["keep"])
            # marking takes milliseconds, so clicking Keep on one clip right after another just queues up.
            # During a re-render (seconds) it still gives up and says busy.
            wait = KEEP_WAIT
        elif "start" in body and "end" in body:
            start, end = body["start"], body["end"]
            if not all(isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v)
                       for v in (start, end)):
                raise _HttpError(HTTPStatus.BAD_REQUEST, "start and end must be numbers of seconds")
            action = partial(rerender_clip, manifest, int(number), start, end, log=st.add_log)
            if layout is not None:  # otherwise the clip keeps the layout saved on its entry
                action = partial(action, layout=layout)
            wait = 0.0
        elif "copy" in body:
            backend, model = body["copy"], body.get("copy_model")
            if backend is not None and backend not in copywriting.BACKENDS:
                raise _HttpError(HTTPStatus.BAD_REQUEST, f"copy must be one of {', '.join(copywriting.BACKENDS)}")
            if model == "":
                model = None
            if model is not None and (not isinstance(model, str) or not COPY_MODEL_NAME.fullmatch(model)):
                raise _HttpError(HTTPStatus.BAD_REQUEST, "copy_model must be a model name like llama3.2 or qwen2.5:7b")
            # null means "whatever the run used". The backend can take a minute or two, so it's
            # asked without the edit lock: Keep/Drop and trims of other clips go ahead meanwhile,
            # and saving checks the clip's range didn't change in between.
            draft = self._draft_copy(st, manifest, int(number), backend, model)
            action = partial(save_clip_copy, manifest, draft, log=st.add_log)
            wait = SAVE_WAIT
        elif layout is not None:
            # a new layout on its own keeps the clip's range, read under the edit lock so a trim that
            # just finished isn't undone
            action = partial(_relayout, manifest, int(number), layout, st.add_log)
            wait = 0.0
        else:
            raise _HttpError(HTTPStatus.BAD_REQUEST,
                             'send {"keep": ...}, {"start": ..., "end": ...}, {"layout": ...} or {"copy": ...}')
        # one budget for both locks: what begin_edit spends waiting for another page edit is gone
        deadline = time.monotonic() + wait
        try:
            self.app.begin_edit(st, wait)
        except FolderBusy as e:
            raise _HttpError(HTTPStatus.CONFLICT, str(e)) from None
        try:
            # the page's own edits are already one at a time; this waits for the MCP server's
            with editing(manifest, check=partial(_give_up_at, deadline, manifest.parent / EDIT_LOCK)):
                action()
            st.manifest = json.loads(manifest.read_text(encoding="utf-8"))
        except FolderBusy as e:
            raise _HttpError(HTTPStatus.CONFLICT, str(e)) from None
        except ValueError as e:
            raise _HttpError(HTTPStatus.BAD_REQUEST, str(e)) from None
        except copywriting.CopyError as e:  # the AI backend failed or isn't there, not our fault or the page's
            st.add_log(f"no title: {e}")
            raise _HttpError(HTTPStatus.BAD_GATEWAY, str(e)) from None
        except Exception as e:  # ffmpeg failures and the like, the old clip is still there
            st.add_log(f"edit failed: {e}")
            raise _HttpError(HTTPStatus.INTERNAL_SERVER_ERROR, str(e)) from None
        finally:
            st.lock.release()
        self._send_json(HTTPStatus.OK, st.to_json())

    @staticmethod
    def _draft_copy(st: JobState, manifest: Path, n: int, backend: str | None,
                    model: str | None) -> CopyDraft:
        try:
            return draft_clip_copy(manifest, n, backend, model, log=st.add_log)
        except ValueError as e:
            raise _HttpError(HTTPStatus.BAD_REQUEST, str(e)) from None
        except copywriting.CopyError as e:  # the AI backend failed or isn't there, not our fault or the page's
            st.add_log(f"no title: {e}")
            raise _HttpError(HTTPStatus.BAD_GATEWAY, str(e)) from None
        except Exception as e:  # noqa: BLE001 - an unreadable manifest and the like
            st.add_log(f"edit failed: {e}")
            raise _HttpError(HTTPStatus.INTERNAL_SERVER_ERROR, str(e)) from None

    def do_GET(self) -> None:  # noqa: N802 - stdlib naming
        self._dispatch("GET")

    def do_POST(self) -> None:  # noqa: N802
        self._dispatch("POST")

    # --- files ---

    def _send_page(self) -> None:
        body = PAGE.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        # everything the page needs comes from here, and it never needs to be framed
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
                         "frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, st: JobState, name: str) -> None:
        # one plain file name inside the output folder, nothing else
        if "/" in name or "\\" in name or ":" in name or name in {"", ".", ".."}:
            raise _HttpError(HTTPStatus.NOT_FOUND, "no such file")
        if st.out_dir is None:
            raise _HttpError(HTTPStatus.NOT_FOUND, "no such file")
        f = st.out_dir / name
        if not f.is_file() or f.resolve().parent != st.out_dir.resolve():
            raise _HttpError(HTTPStatus.NOT_FOUND, "no such file")
        size = f.stat().st_size
        start, end = 0, size - 1
        status = HTTPStatus.OK
        rng = self.headers.get("Range")
        if rng:
            parsed = parse_range(rng, size)
            if parsed is None:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            start, end = parsed
            status = HTTPStatus.PARTIAL_CONTENT
        ext = Path(name).suffix.lower()
        ctype = TEXT_TYPES.get(ext) or mimetypes.guess_type(name)[0] or "application/octet-stream"
        self.send_response(status)
        self.send_header("Content-Type", f"{ctype}; charset=utf-8" if ext in TEXT_TYPES else ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Cache-Control", "no-cache")
        if ctype in DOCUMENT_TYPES:
            # the review page links the --explain report, which has no scripts. Any other HTML (or
            # SVG, XHTML, XML) that ends up in the folder must not run scripts on this origin, where
            # it could call the API.
            self.send_header("Content-Security-Policy",
                             "sandbox; default-src 'none'; style-src 'unsafe-inline'; frame-ancestors 'none'")
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        # a paused video stops reading and the send blocks; that's not a dead client, so the
        # request timeout from setup() doesn't apply here
        self.connection.settimeout(None)
        with f.open("rb") as fh:
            fh.seek(start)
            left = end - start + 1
            try:
                while left > 0:
                    chunk = fh.read(min(CHUNK, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass  # browsers drop video requests all the time when seeking


class _HttpError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status, self.message = status, message


def parse_range(header: str, size: int) -> tuple[int, int] | None:
    """Single byte range ("bytes=a-b", "bytes=a-", "bytes=-n") as inclusive (start, end), None if unsatisfiable."""
    m = re.fullmatch(r"\s*bytes=(\d*)-(\d*)\s*", header)
    if not m or (not m.group(1) and not m.group(2)) or size == 0:
        return None
    if not m.group(1):  # suffix: last n bytes
        n = int(m.group(2))
        return (max(0, size - n), size - 1) if n > 0 else None
    start = int(m.group(1))
    end = int(m.group(2)) if m.group(2) else size - 1
    if start >= size or end < start:
        return None
    return start, min(end, size - 1)


def make_server(host: str = "127.0.0.1", port: int = 8765, app: App | None = None) -> ThreadingHTTPServer:
    handler = type("BoundHandler", (Handler,), {"app": app or App()})
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    return server


def serve(host: str = "127.0.0.1", port: int = 8765, downloads: Path | None = None) -> None:
    server = make_server(host, port, App(downloads))
    print(f"clipwright is running at http://{host}:{server.server_address[1]}/  (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
