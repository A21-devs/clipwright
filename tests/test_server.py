import http.client
import json
import os
import select
import shutil
import socket
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from clipwright import server
from clipwright.pipeline import Job
from clipwright.server import App, BadRequest, make_server, parse_job, parse_range

release = threading.Event()


def fake_run(job: Job, log, progress) -> Path:
    """Stands in for the real pipeline: two fake clips and a manifest, with progress along the way."""
    if job.source.name == "broken.mp4":
        raise RuntimeError("ffmpeg could not read the audio")
    if job.source.name == "slow.mp4":
        release.wait(5)
    log("reading audio")
    progress("audio", 1.0)
    job.out_dir.mkdir(parents=True, exist_ok=True)
    clips = []
    for i in (1, 2):
        name = f"my clip_clip{i:02d}.mp4"
        (job.out_dir / name).write_bytes(bytes(range(256)) * 4)  # 1024 bytes
        clips.append({"start": i * 10.0, "end": i * 10.0 + 5, "file": name})
        progress("render", i / 2)
    manifest = job.out_dir / "manifest.json"
    manifest.write_text(json.dumps({"clips": clips}))
    progress("done", 1.0)
    return manifest


@pytest.fixture
def srv(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[str, int]]:
    monkeypatch.setattr(server, "run", fake_run)
    s = make_server(port=0, app=App())
    t = threading.Thread(target=s.serve_forever, daemon=True)
    t.start()
    yield "127.0.0.1", s.server_address[1]
    s.shutdown()
    s.server_close()


def request(addr: tuple[str, int], method: str, path: str, body: Any = None,
            headers: dict[str, str] | None = None) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection(*addr, timeout=5)
    data = None
    hdrs = dict(headers or {})
    if body is not None:
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        hdrs.setdefault("Content-Type", "application/json")
    conn.request(method, path, body=data, headers=hdrs)
    resp = conn.getresponse()
    out = resp.status, {k.lower(): v for k, v in resp.getheaders()}, resp.read()
    conn.close()
    return out


def wait_done(addr: tuple[str, int], job_id: str) -> dict[str, Any]:
    for _ in range(100):
        _, _, body = request(addr, "GET", f"/api/jobs/{job_id}")
        st = json.loads(body)
        if st["state"] in ("done", "error"):
            return st  # type: ignore[no-any-return]
        time.sleep(0.05)
    raise AssertionError("job never finished")


@pytest.fixture
def video(tmp_path: Path) -> Path:
    v = tmp_path / "my clip.mp4"
    v.write_bytes(b"x")
    return v


# --- parse_job ---

def test_parse_job_defaults(video: Path):
    job = parse_job({"video": f'"{video}"'})  # quotes from Explorer's "Copy as path"
    assert job.source == video.resolve()
    assert job.out_dir == video.resolve().with_name("my clip_shorts")
    assert (job.clips.count, job.clips.min_len, job.clips.max_len) == (6, 20, 55)
    assert job.render.layout == "blur" and job.captions and job.whisper_model == "small"
    assert not job.render.jumpcut
    assert parse_job({"video": str(video), "jumpcut": True}).render.jumpcut
    assert job.cache and not parse_job({"video": str(video), "cache": False}).cache


def test_form_presets_match_python():
    # the form fills min/max from data attributes, and always sends them, so they must not drift
    import re

    from clipwright.platforms import PLATFORMS
    html = (Path(__file__).parents[1] / "src" / "clipwright" / "web" / "index.html").read_text(encoding="utf-8")
    found = {k: (float(a), float(b)) for k, a, b in
             re.findall(r'<option value="(\w+)" data-min="([\d.]+)" data-max="([\d.]+)"', html)}
    assert found == {k: (p.min_len, p.max_len) for k, p in PLATFORMS.items()}


def test_parse_job_copy(video: Path):
    assert parse_job({"video": str(video)}).copy is None
    job = parse_job({"video": str(video), "copy": "ollama", "copy_model": "qwen2.5:7b"})
    assert (job.copy, job.copy_model) == ("ollama", "qwen2.5:7b")
    # the form sends null for "off" and an empty model box means the default
    for off in (None, ""):
        job = parse_job({"video": str(video), "copy": off, "copy_model": ""})
        assert (job.copy, job.copy_model) == (None, None)
    assert parse_job({"video": str(video), "copy": "openai", "copy_model": "org/model-7b"}).copy_model == "org/model-7b"


def test_form_offers_every_copy_backend():
    import re

    from clipwright.copywriting import BACKENDS
    html = (Path(__file__).parents[1] / "src" / "clipwright" / "web" / "index.html").read_text(encoding="utf-8")
    select = html[html.index('<select name="copy">'):]
    select = select[:select.index("</select>")]
    assert set(re.findall(r'<option value="(\w+)">', select)) == set(BACKENDS)


def test_form_offers_the_whisper_models():
    import re

    from clipwright.transcribe import OFFERED
    html = (Path(__file__).parents[1] / "src" / "clipwright" / "web" / "index.html").read_text(encoding="utf-8")
    select = html[html.index('<select name="model">'):]
    select = select[:select.index("</select>")]
    assert re.findall(r"<option(?: selected)?>([\w.-]+)</option>", select) == list(OFFERED)
    assert "<option selected>small</option>" in select


def test_parse_job_platform(video: Path):
    job = parse_job({"video": str(video), "platform": "shorts"})
    assert (job.clips.min_len, job.clips.max_len, job.platform) == (15, 58, "shorts")
    # the form always sends min and max, those win over the preset
    job = parse_job({"video": str(video), "platform": "tiktok", "min": 30, "max": 90})
    assert (job.clips.min_len, job.clips.max_len) == (30, 90)


@pytest.mark.parametrize(("patch", "msg"), [
    ({"video": None}, "video must be"),
    ({"video": "nope.mp4"}, "not found"),
    ({"count": 0}, "count"),
    ({"count": 2.5}, "whole number"),
    ({"count": True}, "count"),
    ({"min": 30, "max": 20}, "max must be"),
    ({"layout": "stretch"}, "layout"),
    ({"captions": "yes"}, "captions"),
    ({"jumpcut": 1}, "jumpcut"),
    ({"cache": "no"}, "cache must be"),
    ({"explain": "on"}, "explain must be"),
    ({"explain": 1}, "explain must be"),
    ({"keywords": 5}, "keywords must be"),
    ({"keywords": ["clutch", 3]}, "keywords must be"),
    ({"keywords": " , !"}, "no words"),
    ({"keywords": "x" * 501}, "at most 500"),
    ({"keywords": ["x" * 300, "y" * 201]}, "at most 500"),
    ({"keywords": [" ", "!"]}, "no words"),
    ({"keywords": ",".join(f"w{i}" for i in range(21))}, "at most 20"),
    ({"keywords": "clutch", "captions": False}, "need captions"),
    ({"keywords": "clutch, t*"}, "at least 3 letters"),
    ({"keywords": ["no way", "i*"]}, "at least 3 letters"),
    ({"model": "../../evil"}, "model"),
    ({"out": 5}, "out"),
    ({"platform": "myspace"}, "unknown platform"),
    ({"platform": 3}, "platform must be"),
    ({"platform": "shorts", "max": 90}, "at most 60s"),
    ({"copy": "gpt"}, "copy must be one of"),
    ({"copy": False}, "copy must be one of"),
    ({"copy": "claude", "captions": False}, "needs captions"),
    ({"copy": "ollama", "copy_model": "llama3.2; rm -rf"}, "copy_model"),
    ({"copy": "ollama", "copy_model": 7}, "copy_model"),
])
def test_parse_job_rejects(video: Path, patch: dict[str, Any], msg: str):
    with pytest.raises(BadRequest, match=msg):
        parse_job({"video": str(video), **patch})


def test_parse_job_refuses_an_out_that_is_a_file(video: Path):
    out = video.parent / "fake.mp4"
    out.write_bytes(b"x")
    with pytest.raises(BadRequest, match=r"^out .*fake\.mp4 is a file, not a folder$"):
        parse_job({"video": str(video), "out": str(out)})
    # a folder that's there, or one that isn't yet, is fine
    assert parse_job({"video": str(video), "out": str(video.parent)}).out_dir == video.parent.resolve()
    new = video.parent / "new"
    assert parse_job({"video": str(video), "out": str(new)}).out_dir == new.resolve()


def test_parse_job_checks_the_whisper_model_before_the_run(video: Path, monkeypatch: pytest.MonkeyPatch):
    # faster-whisper's list (#256), not read from an install here: CI's test env doesn't have it
    from clipwright import transcribe
    monkeypatch.setattr(transcribe, "_whisper_list", lambda module, name: ("tiny", "small", "large-v3"))
    with pytest.raises(BadRequest, match=r"model 'smal' isn't a whisper model \(one of tiny, small, large-v3\)$"):
        parse_job({"video": str(video), "model": "smal"})
    assert parse_job({"video": str(video), "model": "large-v3"}).whisper_model == "large-v3"
    # a folder name that happens to exist is still refused: the page and the MCP tool take sizes only
    (video.parent / "mymodel").mkdir()
    monkeypatch.chdir(video.parent)
    with pytest.raises(BadRequest, match="model .mymodel. isn.t a whisper model"):
        parse_job({"video": str(video), "model": "mymodel"})
    # without captions whisper never loads, so the model doesn't matter
    assert not parse_job({"video": str(video), "model": "smal", "captions": False}).captions
    # nor with a .srt next to the video, which is used instead
    srt = video.with_suffix(".srt")
    srt.write_text("1\n00:00:01,000 --> 00:00:02,000\nhello\n", encoding="utf-8")
    assert parse_job({"video": str(video), "model": "smal"}).srt == srt


def test_parse_job_skips_the_model_check_without_faster_whisper(video: Path, monkeypatch: pytest.MonkeyPatch):
    from clipwright import transcribe
    monkeypatch.setattr(transcribe, "_whisper_list", lambda module, name: None)
    assert parse_job({"video": str(video), "model": "smal"}).whisper_model == "smal"


# --- ranges ---

@pytest.mark.parametrize(("header", "expected"), [
    ("bytes=0-99", (0, 99)),
    ("bytes=100-", (100, 1023)),
    ("bytes=-24", (1000, 1023)),
    ("bytes=1000-5000", (1000, 1023)),
    ("bytes=-5000", (0, 1023)),
    ("bytes=1024-", None),
    ("bytes=50-10", None),
    ("bytes=-", None),
    ("bytes=-0", None),
    ("items=0-1", None),
    ("bytes=0-1,5-6", None),
])
def test_parse_range(header: str, expected: tuple[int, int] | None):
    assert parse_range(header, 1024) == expected


# --- HTTP ---

def test_job_lifecycle_and_files(srv, video: Path):
    status, _, body = request(srv, "POST", "/api/jobs", {"video": str(video), "count": 2})
    assert status == 201
    job_id = json.loads(body)["id"]

    st = wait_done(srv, job_id)
    assert st["state"] == "done", st
    assert (st["stage"], st["fraction"]) == ("done", 1.0)
    assert st["stages"] == ["audio", "render", "done"]
    assert st["log"] == ["reading audio"]
    assert [c["file"] for c in st["manifest"]["clips"]] == ["my clip_clip01.mp4", "my clip_clip02.mp4"]

    # file names with spaces come URL-encoded from the browser
    status, headers, data = request(srv, "GET", f"/api/jobs/{job_id}/files/my%20clip_clip01.mp4")
    assert status == 200 and len(data) == 1024
    assert headers["content-type"] == "video/mp4" and headers["accept-ranges"] == "bytes"

    status, headers, data = request(srv, "GET", f"/api/jobs/{job_id}/files/my%20clip_clip01.mp4",
                                    headers={"Range": "bytes=256-511"})
    assert status == 206 and data == bytes(range(256))
    assert headers["content-range"] == "bytes 256-511/1024"

    status, headers, _ = request(srv, "GET", f"/api/jobs/{job_id}/files/my%20clip_clip01.mp4",
                                 headers={"Range": "bytes=4096-"})
    assert status == 416 and headers["content-range"] == "bytes */1024"

    status, _, body = request(srv, "GET", "/api/jobs")
    assert [j["id"] for j in json.loads(body)] == [job_id]


def test_pipeline_error_is_reported(srv, tmp_path: Path):
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"x")
    _, _, body = request(srv, "POST", "/api/jobs", {"video": str(broken)})
    st = wait_done(srv, json.loads(body)["id"])
    assert st["state"] == "error"
    assert st["error"] == "ffmpeg could not read the audio"
    assert "RuntimeError" in st["log"][-1]


@pytest.mark.parametrize("name", ["..%2Fsecret.txt", "..", "%2E%2E", "..%5Csecret.txt", "C%3Asecret.txt",
                                  "missing.mp4"])
def test_files_outside_the_output_folder_are_refused(srv, video: Path, name: str):
    (video.parent / "secret.txt").write_text("nope")
    _, _, body = request(srv, "POST", "/api/jobs", {"video": str(video)})
    job_id = json.loads(body)["id"]
    wait_done(srv, job_id)
    status, _, data = request(srv, "GET", f"/api/jobs/{job_id}/files/{name}")
    assert status == 404
    assert b"nope" not in data


def test_post_needs_json_content_type(srv, video: Path):
    # what a cross-origin <form> post would look like
    status, _, _ = request(srv, "POST", "/api/jobs", f"video={video}".encode(),
                           headers={"Content-Type": "application/x-www-form-urlencoded"})
    assert status == 415


@pytest.mark.parametrize(("body", "status"), [(b"{not json", 400), (b"[1, 2]", 400), (b"x" * 70_000, 413)])
def test_bad_bodies(srv, body: bytes, status: int):
    assert request(srv, "POST", "/api/jobs", body)[0] == status


@pytest.mark.parametrize(("path", "ctype", "status"), [
    ("/api/jobs", "application/json", 413),                    # too big to parse
    ("/api/jobs", "text/plain", 415),                          # never parsed
    ("/api/nothing-here", "application/json", 404),            # never routed
])
def test_errors_arrive_even_with_an_unread_body(srv, path: str, ctype: str, status: int):
    # the server answers these without needing the body. If it closes the socket with the body still
    # unread, Windows resets the connection and the client sometimes gets WinError 10053 instead of
    # the status (#49: ~1 in 60 here). Repeat it so a regression shows up as a failure, not a flake.
    for _ in range(50):
        got = request(srv, "POST", path, b"x" * 70_000, headers={"Content-Type": ctype})[0]
        assert got == status


def test_error_doesnt_wait_forever_for_a_body_that_never_comes(srv, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(server, "DRAIN_SECONDS", 0.3)
    with socket.create_connection(srv, timeout=5) as c:
        c.sendall(b"POST /api/jobs HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: text/plain\r\n"
                  b"Content-Length: 5000\r\n\r\n")  # and then no body
        t = time.perf_counter()
        reply = c.recv(100)
    assert reply.startswith(b"HTTP/1.0 415")
    assert time.perf_counter() - t < 3


def read_all(c: socket.socket) -> bytes:
    out = b""
    while chunk := c.recv(4096):
        out += chunk
    return out


def test_body_that_never_arrives_gets_408(srv, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(server, "REQUEST_SECONDS", 0.3)
    with socket.create_connection(srv, timeout=5) as c:
        c.sendall(b'POST /api/jobs HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n'
                  b'Content-Length: 500\r\n\r\n{"video":')
        t = time.perf_counter()
        reply = read_all(c)
    assert reply.startswith(b"HTTP/1.0 408")
    assert b"didn't arrive within 0.3s" in reply
    assert time.perf_counter() - t < 3


def test_body_sent_a_byte_at_a_time_still_times_out(srv, monkeypatch: pytest.MonkeyPatch):
    # each byte comes well within the socket timeout, the deadline is for the whole body
    monkeypatch.setattr(server, "REQUEST_SECONDS", 0.5)
    with socket.create_connection(srv, timeout=5) as c:
        c.sendall(b"POST /api/jobs HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                  b"Content-Length: 100\r\n\r\n")
        t = time.perf_counter()
        for b in b'{"video": "x"' + b" " * 80:
            c.sendall(bytes([b]))
            # stop as soon as the answer is there: bytes the server never reads would make
            # Windows reset the connection on close and the answer could be lost
            if select.select([c], [], [], 0.05)[0]:
                break
        reply = read_all(c)
    assert reply.startswith(b"HTTP/1.0 408")
    assert time.perf_counter() - t < 2  # sending all 93 bytes would take 4.6 s


def test_headers_that_never_finish_close_the_connection(srv, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(server, "REQUEST_SECONDS", 0.3)
    with socket.create_connection(srv, timeout=5) as c:
        c.sendall(b"POST /api/jobs HTTP/1.1\r\nHost: 127.0.0.1\r\n")  # no blank line
        t = time.perf_counter()
        assert c.recv(100) == b""
    assert time.perf_counter() - t < 3


def test_headers_sent_a_byte_at_a_time_still_time_out(srv, monkeypatch: pytest.MonkeyPatch):
    # every byte is well within the socket timeout, the deadline is for the request line and
    # headers together (#187)
    monkeypatch.setattr(server, "REQUEST_SECONDS", 0.5)
    head = b"GET /api/jobs HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Slow: " + b"a" * 200
    with socket.create_connection(srv, timeout=5) as c:
        t = time.perf_counter()
        closed = False
        for b in head:
            try:
                c.sendall(bytes([b]))
            except OSError:  # the server closed it and Windows answered the next byte with a reset
                closed = True
                break
            if select.select([c], [], [], 0.1)[0]:
                try:
                    closed = c.recv(100) == b""
                except OSError:
                    closed = True
                break
        took = time.perf_counter() - t
    assert closed
    assert took < 2  # sending all of it would take over 20 s


def test_slow_headers_within_the_limit_are_fine(srv, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(server, "REQUEST_SECONDS", 2.0)
    with socket.create_connection(srv, timeout=5) as c:
        for part in (b"GET /api/jobs HTTP/1.1\r\n", b"Host: 127.0.0.1\r\n", b"\r\n"):
            c.sendall(part)
            time.sleep(0.3)
        assert c.recv(100).startswith(b"HTTP/1.0 200")


def test_a_slow_body_within_the_limit_is_fine(srv, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setattr(server, "REQUEST_SECONDS", 2.0)
    v = tmp_path / "a.mp4"
    v.write_bytes(b"x")
    body = json.dumps({"video": str(v)}).encode()
    with socket.create_connection(srv, timeout=5) as c:
        c.sendall(b"POST /api/jobs HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                  b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n")
        c.sendall(body[:5])
        time.sleep(0.4)
        c.sendall(body[5:])
        assert c.recv(100).startswith(b"HTTP/1.0 201")


def test_paused_video_is_not_cut_off_by_the_request_timeout(srv, video: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(server, "REQUEST_SECONDS", 0.3)
    job_id = json.loads(request(srv, "POST", "/api/jobs", {"video": str(video)})[2])["id"]
    st = wait_done(srv, job_id)
    big = Path(st["out_dir"]) / "my clip_clip01.mp4"
    size = 48 * 1024 * 1024  # far more than both socket buffers hold, so the server's send blocks
    big.write_bytes(bytes(size))
    with socket.socket() as c:
        c.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 64 * 1024)
        c.settimeout(5)
        c.connect(srv)
        c.sendall(f"GET /api/jobs/{job_id}/files/my%20clip_clip01.mp4 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n".encode())
        got = len(c.recv(65536))
        time.sleep(1.0)  # paused, more than three times the request timeout
        while chunk := c.recv(1 << 20):
            got += len(chunk)
    assert got > size  # headers plus the whole file


def test_negative_content_length_is_400_not_a_hang(srv):
    with socket.create_connection(srv, timeout=3) as c:
        c.sendall(b"POST /api/jobs HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                  b"Content-Length: -1\r\n\r\n{}")
        assert c.recv(64).startswith(b"HTTP/1.0 400")


def test_one_active_job_per_output_folder(srv, tmp_path: Path):
    slow = tmp_path / "slow.mp4"
    slow.write_bytes(b"x")
    release.clear()
    try:
        status, _, body = request(srv, "POST", "/api/jobs", {"video": str(slow)})
        first = json.loads(body)["id"]
        status, _, body = request(srv, "POST", "/api/jobs", {"video": str(slow), "count": 3})
        assert status == 409 and first in json.loads(body)["error"]
        # a different folder is fine
        status, _, _ = request(srv, "POST", "/api/jobs", {"video": str(slow), "out": str(tmp_path / "other")})
        assert status == 201
    finally:
        release.set()
    assert wait_done(srv, first)["state"] == "done"

    # once it's finished, a new run may reuse the folder, and the old job says it was replaced
    status, _, body = request(srv, "POST", "/api/jobs", {"video": str(slow)})
    assert status == 201
    second = json.loads(body)["id"]
    _, _, body = request(srv, "GET", f"/api/jobs/{first}")
    assert json.loads(body)["superseded_by"] == second
    wait_done(srv, second)


def test_job_list_has_no_logs(srv, video: Path):
    _, _, body = request(srv, "POST", "/api/jobs", {"video": str(video)})
    wait_done(srv, json.loads(body)["id"])
    _, _, body = request(srv, "GET", "/api/jobs")
    assert json.loads(body)[0]["log"] == []


def test_bad_job_options_are_400(srv):
    status, _, body = request(srv, "POST", "/api/jobs", {"video": "does/not/exist.mp4"})
    assert status == 400 and "not found" in json.loads(body)["error"]


@pytest.mark.parametrize("host", ["evil.example:8765", "192.168.1.5:8765", ""])
def test_foreign_host_header_is_refused(srv, host: str):
    # DNS rebinding: a page on evil.example resolves to 127.0.0.1 but the browser still sends its own Host
    assert request(srv, "GET", "/api/jobs", headers={"Host": host})[0] == 403


@pytest.mark.parametrize("host", ["localhost:1234", "127.0.0.1", "[::1]:8765"])
def test_local_host_headers_are_fine(srv, host: str):
    assert request(srv, "GET", "/api/jobs", headers={"Host": host})[0] == 200


def test_unknown_routes_and_jobs(srv):
    assert request(srv, "GET", "/api/nope")[0] == 404
    assert request(srv, "GET", "/api/jobs/doesnotexist")[0] == 404
    assert request(srv, "GET", "/api/jobs/doesnotexist/files/a.mp4")[0] == 404


def test_review_page(srv):
    status, headers, body = request(srv, "GET", "/")
    assert status == 200
    assert headers["content-type"] == "text/html; charset=utf-8"
    assert "frame-ancestors 'none'" in headers["content-security-policy"]
    assert b'id="new-job"' in body
    # the page talks to the same API the tests above use
    assert b"/api/jobs" in body
    assert request(srv, "GET", "/index.html")[0] == 200
    assert request(srv, "GET", "/", headers={"Host": "evil.example"})[0] == 403


@pytest.mark.parametrize("opencv", [True, False])
def test_info_lists_the_layouts_this_install_can_render(srv, monkeypatch: pytest.MonkeyPatch, opencv: bool):
    from clipwright import speaker
    from clipwright.render import LAYOUTS

    monkeypatch.setattr(speaker, "available", lambda: opencv)
    status, headers, body = request(srv, "GET", "/api/info")
    assert status == 200 and headers["content-type"] == "application/json"
    layouts = json.loads(body)["layouts"]
    assert [x["name"] for x in layouts] == list(LAYOUTS)
    off = {x["name"]: x["why"] for x in layouts if not x["available"]}
    assert all(x["why"] is None for x in layouts if x["available"])
    assert off == ({} if opencv else {"speaker": 'the speaker layout needs OpenCV: pip install "clipwright[speaker]"'})
    assert request(srv, "POST", "/api/info", {})[0] == 404
    assert request(srv, "GET", "/api/info", headers={"Host": "evil.example"})[0] == 403


def test_page_greys_out_layouts_from_info(srv):
    import re

    from clipwright.render import LAYOUTS
    body = request(srv, "GET", "/")[2].decode("utf-8")
    # the form lists every layout the server knows, so /api/info has an option to disable for each
    select = body[body.index('<select name="layout">'):]
    select = select[:select.index("</select>")]
    assert re.findall(r'<option value="(\w+)">', select) == list(LAYOUTS)
    assert 'await api("/api/info")' in body
    assert "opt.disabled = !layout.available;" in body and 'opt.title = layout.why || "";' in body
    assert 'if (!layout.available) opt.textContent += " (not installed)";' in body
    # the card select copies the disabled state and the tooltip, and is only built after the list is in
    assert "copy.disabled = opt.disabled;" in body and "copy.title = opt.title;" in body
    assert "loadLayouts().finally(watchFromHash);" in body


def test_review_page_cards_take_the_run_frame(srv):
    import re
    body = request(srv, "GET", "/")[2].decode("utf-8")
    # no fixed 9:16 on the video: the run's frame comes in through --clip-aspect, 9:16 as the fallback,
    # and object-fit: contain keeps the whole clip visible while the card changes shape
    video_rule = re.search(r"\.clip video \{([^}]*)\}", body)
    assert video_rule is not None
    assert "aspect-ratio: var(--clip-aspect, 9 / 16)" in video_rule.group(1)
    assert "object-fit: contain" in video_rule.group(1)
    assert 'setProperty("--clip-aspect"' in body


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_review_page_reads_the_aspect_from_the_manifest(srv):
    import re
    import subprocess

    from clipwright.render import ASPECTS
    body = request(srv, "GET", "/")[2].decode("utf-8")
    fn = re.search(r"^function clipAspect\(manifest\) \{.*?^\}", body, re.S | re.M)
    assert fn is not None
    manifests = [{"render": {"aspect": a}} for a in ASPECTS]
    # from before --aspect (#98), no render options at all, and nonsense
    manifests += [{"render": {"layout": "blur"}}, {}, {"render": {"aspect": "0:0"}}, {"render": {"aspect": "x"}}]
    script = f"{fn.group(0)}\nconsole.log(JSON.stringify({json.dumps(manifests)}.map(clipAspect)));"
    out = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout
    expected = [[int(n) for n in a.split(":")] for a in ASPECTS] + [[9, 16]] * 4
    assert json.loads(out) == expected


def _page_functions(srv, *names: str) -> str:
    import re
    body = request(srv, "GET", "/")[2].decode("utf-8")
    found = []
    for name in names:
        fn = re.search(rf"^function {name}\(.*?^\}}", body, re.S | re.M)
        assert fn is not None, name
        found.append(fn.group(0))
    return "\n".join(found)


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_review_page_card_layout(srv):
    import subprocess
    script = _page_functions(srv, "clipLayout", "editBody") + """
const m = { render: { layout: "fit" } };
const clip = { start: 10, end: 20 };
console.log(JSON.stringify([
  clipLayout(m, { layout: "crop" }), clipLayout(m, {}), clipLayout({}, {}), clipLayout({ render: {} }, {}),
  editBody(clip, 10, 20, "fit", "fit"),
  editBody(clip, 9, 20, "fit", "fit"),
  editBody(clip, 10, 20, "crop", "fit"),
  editBody(clip, 9, 21, "crop", "fit"),
]));"""
    out = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout
    assert json.loads(out) == [
        "crop", "fit", "blur", "blur",
        None,
        {"start": 9, "end": 20},
        {"layout": "crop"},
        {"start": 9, "end": 21, "layout": "crop"},
    ]


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_review_page_links_the_explain_report(srv):
    import subprocess
    script = _page_functions(srv, "fileUrl", "explainUrl") + """
console.log(JSON.stringify([
  explainUrl("ab12", { explain: "my clip_explain.html" }),
  explainUrl("ab12", { explain: null }),
  explainUrl("ab12", {}),
  explainUrl("ab12", { explain: "" }),
]));"""
    out = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout
    assert json.loads(out) == ["/api/jobs/ab12/files/my%20clip_explain.html", None, None, None]
    body = request(srv, "GET", "/")[2].decode("utf-8")
    # set on every redraw, so a report removed by a re-time hides the link on the next poll
    assert '$("explain").hidden = !report;' in body


def test_explain_report_is_served_sandboxed(srv, video: Path):
    job_id = finished_job(srv, video)
    out = video.with_name("my clip_shorts")
    (out / "my clip_explain.html").write_text("<!doctype html><title>why</title>", encoding="utf-8")
    status, headers, data = request(srv, "GET", f"/api/jobs/{job_id}/files/my%20clip_explain.html")
    assert status == 200 and data.startswith(b"<!doctype html>")
    assert headers["content-type"].startswith("text/html")
    csp = headers["content-security-policy"]
    assert csp.startswith("sandbox;") and "script-src" not in csp
    # an SVG opened on its own runs scripts too
    (out / "x.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg"><script>1</script></svg>', encoding="utf-8")
    _, headers, _ = request(srv, "GET", f"/api/jobs/{job_id}/files/x.svg")
    assert headers["content-security-policy"].startswith("sandbox;")
    # clips aren't affected
    _, headers, _ = request(srv, "GET", f"/api/jobs/{job_id}/files/my%20clip_clip01.mp4")
    assert "content-security-policy" not in headers


@pytest.mark.parametrize(("name", "ctype"), [
    ("my clip_clip01.txt", "text/plain; charset=utf-8"),
    ("my clip_clip01.srt", "text/plain; charset=utf-8"),
    ("my clip_clip01.ass", "text/plain; charset=utf-8"),  # mimetypes on Windows says audio/aac
    ("my clip_words.json", "application/json; charset=utf-8"),
    ("my clip_explain.html", "text/html; charset=utf-8"),
    ("my clip_clip01.TXT", "text/plain; charset=utf-8"),
    ("my clip_clip01.jpg", "image/jpeg"),
])
def test_text_files_are_served_as_utf8(srv, video: Path, name: str, ctype: str):
    job_id = finished_job(srv, video)
    text = "T\u00edtulo r\u00e1pido \u2014 ok"
    (video.with_name("my clip_shorts") / name).write_text(text, encoding="utf-8")
    status, headers, data = request(srv, "GET", f"/api/jobs/{job_id}/files/{name.replace(' ', '%20')}")
    assert status == 200 and headers["content-type"] == ctype
    assert data.decode("utf-8") == text


def test_review_page_card_layouts_come_from_the_form(srv):
    import re

    from clipwright.render import LAYOUTS
    body = request(srv, "GET", "/")[2].decode("utf-8")
    form = re.search(r'<select name="layout">(.*?)</select>', body, re.S)
    assert form is not None
    assert re.findall(r'<option value="([a-z]+)"', form.group(1)) == list(LAYOUTS)
    # the card copies the form's options instead of keeping its own list
    assert "document.querySelector('select[name=\"layout\"]').options" in body


def test_review_page_follows_the_hash(srv):
    import re
    body = request(srv, "GET", "/")[2].decode("utf-8")
    assert 'window.addEventListener("hashchange"' in body
    # a started job and the newer-run link get their own history entry, so Back goes to the last job
    assert body.count("history.pushState(") == 1
    assert "watch(id, true)" in body and "watch(job.superseded_by, true)" in body
    # a poll that comes back after switching jobs is dropped instead of drawing the old job
    assert body.count("if (id !== currentJob) return;") == 2
    # clearing the view (unknown job, no jobs) lets a new job be started again
    clear = re.search(r"^function clearJob\(\) \{.*?^\}", body, re.S | re.M)
    assert clear is not None and '$("new-job").querySelector("button").disabled = false' in clear.group(0)


# --- clip edits ---

def finished_job(srv, video: Path) -> str:
    _, _, body = request(srv, "POST", "/api/jobs", {"video": str(video)})
    job_id: str = json.loads(body)["id"]
    assert wait_done(srv, job_id)["state"] == "done"
    return job_id


def test_keep_and_drop_are_saved(srv, video: Path):
    job_id = finished_job(srv, video)
    status, _, body = request(srv, "POST", f"/api/jobs/{job_id}/clips/2", {"keep": False})
    assert status == 200
    assert json.loads(body)["manifest"]["clips"][1]["keep"] is False
    on_disk = json.loads((video.parent / "my clip_shorts" / "manifest.json").read_text())
    assert [c.get("keep") for c in on_disk["clips"]] == [None, False]

    request(srv, "POST", f"/api/jobs/{job_id}/clips/2", {"keep": None})
    _, _, body = request(srv, "GET", f"/api/jobs/{job_id}")
    assert json.loads(body)["manifest"]["clips"][1]["keep"] is None


def test_quick_keep_clicks_on_two_clips_both_save(srv, video: Path):
    # found in a real run: Keep on clip 1 then Drop on clip 2 right after gave a 409 for the second
    job_id = finished_job(srv, video)
    results: list[int] = []
    threads = [threading.Thread(target=lambda n=n, k=k: results.append(
        request(srv, "POST", f"/api/jobs/{job_id}/clips/{n}", {"keep": k})[0])) for n, k in ((1, True), (2, False))]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5)
    assert results == [200, 200]
    _, _, body = request(srv, "GET", f"/api/jobs/{job_id}")
    assert [c["keep"] for c in json.loads(body)["manifest"]["clips"]] == [True, False]


def test_rerender_goes_through_rerender_clip(srv, video: Path, monkeypatch: pytest.MonkeyPatch):
    job_id = finished_job(srv, video)
    calls = []

    def fake_rerender(manifest: Path, n: int, start: float, end: float, log) -> dict[str, Any]:
        calls.append((manifest.name, n, start, end))
        log("re-rendering")
        data = json.loads(manifest.read_text())
        data["clips"][n - 1].update(start=start, end=end, edited=True)
        manifest.write_text(json.dumps(data))
        return dict(data["clips"][n - 1])

    monkeypatch.setattr(server, "rerender_clip", fake_rerender)
    status, _, body = request(srv, "POST", f"/api/jobs/{job_id}/clips/1", {"start": 8, "end": 16.5})
    assert status == 200, body
    assert calls == [("manifest.json", 1, 8, 16.5)]
    st = json.loads(body)
    assert st["manifest"]["clips"][0]["end"] == 16.5 and st["log"][-1] == "re-rendering"


def _recording_rerender(calls: list[tuple[Any, ...]]):
    def fake(manifest: Path, n: int, start: float, end: float, log, layout: str | None = None) -> dict[str, Any]:
        calls.append((n, start, end, layout))
        data = json.loads(manifest.read_text())
        entry = data["clips"][n - 1]
        entry.update(start=start, end=end)
        if layout is not None:
            entry["layout"] = layout
        manifest.write_text(json.dumps(data))
        return dict(entry)
    return fake


def test_layout_with_a_range(srv, video: Path, monkeypatch: pytest.MonkeyPatch):
    job_id = finished_job(srv, video)
    calls: list[tuple[Any, ...]] = []
    monkeypatch.setattr(server, "rerender_clip", _recording_rerender(calls))
    status, _, body = request(srv, "POST", f"/api/jobs/{job_id}/clips/2", {"start": 19, "end": 26, "layout": "crop"})
    assert status == 200, body
    assert calls == [(2, 19, 26, "crop")]
    assert json.loads(body)["manifest"]["clips"][1]["layout"] == "crop"


def test_layout_on_its_own_keeps_the_range(srv, video: Path, monkeypatch: pytest.MonkeyPatch):
    job_id = finished_job(srv, video)
    calls: list[tuple[Any, ...]] = []
    monkeypatch.setattr(server, "rerender_clip", _recording_rerender(calls))
    status, _, body = request(srv, "POST", f"/api/jobs/{job_id}/clips/1", {"layout": "fit"})
    assert status == 200, body
    # fake_run made clip 1 from 10 to 15
    assert calls == [(1, 10.0, 15.0, "fit")]
    clip = json.loads(body)["manifest"]["clips"][0]
    assert (clip["start"], clip["end"], clip["layout"]) == (10.0, 15.0, "fit")


def test_a_plain_trim_sends_no_layout(srv, video: Path, monkeypatch: pytest.MonkeyPatch):
    job_id = finished_job(srv, video)
    calls: list[tuple[Any, ...]] = []
    monkeypatch.setattr(server, "rerender_clip", _recording_rerender(calls))
    assert request(srv, "POST", f"/api/jobs/{job_id}/clips/1", {"start": 9, "end": 15})[0] == 200
    assert calls == [(1, 9, 15, None)]


@pytest.mark.parametrize("layout", ["stretch", 3, ["crop"], ""])
def test_bad_layout_is_400_and_renders_nothing(srv, video: Path, monkeypatch: pytest.MonkeyPatch, layout: object):
    job_id = finished_job(srv, video)
    calls: list[tuple[Any, ...]] = []
    monkeypatch.setattr(server, "rerender_clip", _recording_rerender(calls))
    for body in ({"layout": layout}, {"start": 9, "end": 15, "layout": layout}):
        status, _, data = request(srv, "POST", f"/api/jobs/{job_id}/clips/1", body)
        assert status == 400 and "layout must be one of" in json.loads(data)["error"]
    assert calls == []


@pytest.mark.parametrize("body", [{"keep": True, "layout": "crop"}, {"copy": None, "layout": "crop"}])
def test_layout_with_keep_or_copy_is_400(srv, video: Path, monkeypatch: pytest.MonkeyPatch, body: dict[str, Any]):
    job_id = finished_job(srv, video)
    status, _, data = request(srv, "POST", f"/api/jobs/{job_id}/clips/1", body)
    assert status == 400 and "on its own" in json.loads(data)["error"]
    on_disk = json.loads((video.parent / "my clip_shorts" / "manifest.json").read_text())
    assert "keep" not in on_disk["clips"][0]


@pytest.mark.parametrize(("entry", "render", "layout"), [
    ({"layout": "crop"}, {"layout": "blur"}, "crop"),  # the clip's own layout
    ({}, {"layout": "fit"}, "fit"),                     # the run's
    ({}, None, "blur"),                                 # a manifest from before render was saved
])
def test_same_layout_renders_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                     entry: dict[str, Any], render: dict[str, Any] | None, layout: str):
    manifest = tmp_path / "manifest.json"
    data: dict[str, Any] = {"clips": [{"start": 1.0, "end": 9.0, "file": "a.mp4", **entry}]}
    if render is not None:
        data["render"] = render
    manifest.write_text(json.dumps(data))
    calls: list[tuple[Any, ...]] = []
    monkeypatch.setattr(server, "rerender_clip", _recording_rerender(calls))
    assert server._relayout(manifest, 1, layout, print)["start"] == 1.0
    assert calls == []
    other = "follow" if layout != "follow" else "fit"
    server._relayout(manifest, 1, other, print)
    assert calls == [(1, 1.0, 9.0, other)]


def test_speaker_layout_without_opencv_is_400(srv, video: Path, monkeypatch: pytest.MonkeyPatch):
    job_id = finished_job(srv, video)
    monkeypatch.setattr("clipwright.speaker.available", lambda: False)
    status, _, data = request(srv, "POST", f"/api/jobs/{job_id}/clips/1", {"layout": "speaker"})
    assert status == 400 and "OpenCV" in json.loads(data)["error"]


def test_layout_for_a_missing_clip_is_400(srv, video: Path, monkeypatch: pytest.MonkeyPatch):
    job_id = finished_job(srv, video)
    monkeypatch.setattr(server, "rerender_clip", _recording_rerender([]))
    status, _, data = request(srv, "POST", f"/api/jobs/{job_id}/clips/3", {"layout": "crop"})
    assert status == 400 and "doesn't exist" in json.loads(data)["error"]


@pytest.mark.parametrize(("path", "body", "status", "msg"), [
    ("clips/1", {"keep": "yes"}, 400, "keep must be"),
    ("clips/1", {"start": 1}, 400, "send"),
    ("clips/1", {"start": "1", "end": 5}, 400, "numbers"),
    ("clips/1", {"start": True, "end": 5}, 400, "numbers"),
    ("clips/9", {"keep": True}, 400, "doesn't exist"),
    ("clips/x", {"keep": True}, 404, "no such clip"),
    ("clips/%C2%B2", {"keep": True}, 404, "no such clip"),  # "²".isdigit() is True
    ("clips/1234567", {"keep": True}, 404, "no such clip"),
    ("clips/0", {"keep": True}, 400, "doesn't exist"),
])
def test_bad_edits(srv, video: Path, path: str, body: dict[str, Any], status: int, msg: str):
    job_id = finished_job(srv, video)
    got, _, data = request(srv, "POST", f"/api/jobs/{job_id}/{path}", body)
    assert got == status and msg in json.loads(data)["error"]


def test_nan_times_are_rejected(srv, video: Path):
    job_id = finished_job(srv, video)
    status, _, _ = request(srv, "POST", f"/api/jobs/{job_id}/clips/1", b'{"start": NaN, "end": 5}')
    assert status == 400


def test_failed_rerender_is_500_and_logged(srv, video: Path, monkeypatch: pytest.MonkeyPatch):
    job_id = finished_job(srv, video)

    def broken(*_a, **_kw):
        raise RuntimeError("ffmpeg failed for my clip_clip01.mp4")

    monkeypatch.setattr(server, "rerender_clip", broken)
    status, _, body = request(srv, "POST", f"/api/jobs/{job_id}/clips/1", {"start": 1, "end": 9})
    assert status == 500 and "ffmpeg failed" in json.loads(body)["error"]
    _, _, body = request(srv, "GET", f"/api/jobs/{job_id}")
    assert "edit failed: ffmpeg failed" in json.loads(body)["log"][-1]
    # the lock was released, the next edit works
    assert request(srv, "POST", f"/api/jobs/{job_id}/clips/1", {"keep": True})[0] == 200


def test_edits_need_a_finished_current_job(srv, tmp_path: Path):
    slow = tmp_path / "slow.mp4"
    slow.write_bytes(b"x")
    release.clear()
    try:
        _, _, body = request(srv, "POST", "/api/jobs", {"video": str(slow)})
        first = json.loads(body)["id"]
        status, _, body = request(srv, "POST", f"/api/jobs/{first}/clips/1", {"keep": True})
        assert status == 409 and "isn't finished" in json.loads(body)["error"]
    finally:
        release.set()
    wait_done(srv, first)
    _, _, body = request(srv, "POST", "/api/jobs", {"video": str(slow)})
    wait_done(srv, json.loads(body)["id"])
    status, _, body = request(srv, "POST", f"/api/jobs/{first}/clips/1", {"keep": True})
    assert status == 409 and "replaced" in json.loads(body)["error"]


def test_one_edit_at_a_time(srv, video: Path, monkeypatch: pytest.MonkeyPatch):
    job_id = finished_job(srv, video)
    started, finish = threading.Event(), threading.Event()

    def slow_rerender(manifest: Path, n: int, start: float, end: float, log) -> dict[str, Any]:
        started.set()
        finish.wait(5)
        return {}

    monkeypatch.setattr(server, "rerender_clip", slow_rerender)
    results: list[int] = []
    t = threading.Thread(target=lambda: results.append(
        request(srv, "POST", f"/api/jobs/{job_id}/clips/1", {"start": 1, "end": 9})[0]))
    t.start()
    assert started.wait(5)
    try:
        status, _, body = request(srv, "POST", f"/api/jobs/{job_id}/clips/2", {"keep": True})
        assert status == 409 and "busy" in json.loads(body)["error"]
        # and no new run may start writing into the folder mid-render either
        status, _, _ = request(srv, "POST", "/api/jobs", {"video": str(video)})
        assert status == 409
    finally:
        finish.set()
        t.join(5)
    assert results == [200]


# --- edits from another process (#95) ---

def test_page_edit_is_409_while_another_process_edits(srv, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from clipwright import pipeline
    video = tmp_path / "my clip.mp4"
    video.write_bytes(b"x")
    job_id = finished_job(srv, video)
    manifest = tmp_path / "my clip_shorts" / "manifest.json"
    monkeypatch.setattr(server, "rerender_clip", lambda *a, **k: pytest.fail("rendered while the run was locked"))
    monkeypatch.setattr(server, "KEEP_WAIT", 0.5)
    with pipeline.editing(manifest):  # the MCP server, as far as the page can tell
        for body in ({"start": 9, "end": 15}, {"layout": "crop"}, {"keep": True}):
            t = time.monotonic()
            status, _, data = request(srv, "POST", f"/api/jobs/{job_id}/clips/1", body)
            error = json.loads(data)["error"]
            assert status == 409 and "another clipwright process is writing to this run" in error, body
            # it's us holding it here, so it names this process and how long until it counts as stale
            assert f"process {os.getpid()} on " in error and "counts as stale in 12" in error
            # keep waits a moment for a quick edit to finish, the others give up at once
            assert time.monotonic() - t < (1.5 if "keep" in body else 0.5)
    # the job's own lock was let go each time, and the run can be edited again
    assert request(srv, "POST", f"/api/jobs/{job_id}/clips/1", {"keep": True})[0] == 200
    assert json.loads(manifest.read_text())["clips"][0]["keep"] is True


def test_keep_waits_for_a_short_edit_elsewhere(srv, tmp_path: Path):
    from clipwright import pipeline
    video = tmp_path / "my clip.mp4"
    video.write_bytes(b"x")
    job_id = finished_job(srv, video)
    manifest = tmp_path / "my clip_shorts" / "manifest.json"
    held, release = threading.Event(), threading.Event()

    def other_process() -> None:
        with pipeline.editing(manifest):
            held.set()
            release.wait(5)

    t = threading.Thread(target=other_process)
    t.start()
    assert held.wait(5)
    threading.Timer(0.5, release.set).start()
    status, _, _ = request(srv, "POST", f"/api/jobs/{job_id}/clips/2", {"keep": False})
    t.join(5)
    assert status == 200
    assert json.loads(manifest.read_text())["clips"][1]["keep"] is False


def test_one_wait_budget_for_both_locks(srv, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from clipwright import pipeline
    video = tmp_path / "my clip.mp4"
    video.write_bytes(b"x")
    job_id = finished_job(srv, video)
    manifest = tmp_path / "my clip_shorts" / "manifest.json"
    monkeypatch.setattr(server, "KEEP_WAIT", 1.0)
    real = App.begin_edit

    def slow_begin(self: App, st: Any, wait: float = 0.0) -> None:
        time.sleep(0.8)  # another keep on the page held the job for most of the budget
        real(self, st, wait)

    monkeypatch.setattr(App, "begin_edit", slow_begin)
    with pipeline.editing(manifest):
        t = time.monotonic()
        status, _, _ = request(srv, "POST", f"/api/jobs/{job_id}/clips/1", {"keep": True})
        took = time.monotonic() - t
    assert status == 409
    assert took < 1.5, took  # 1.8 s when the file lock got a fresh KEEP_WAIT of its own


def test_parse_job_link(monkeypatch: pytest.MonkeyPatch):
    from clipwright import download
    monkeypatch.setattr(download, "available", lambda: True)
    job = parse_job({"video": " https://www.youtube.com/watch?v=abc ", "platform": "shorts"})
    assert job.url == "https://www.youtube.com/watch?v=abc"
    assert job.out_dir is None and job.srt is None  # both depend on what gets downloaded
    monkeypatch.setattr(download, "available", lambda: False)
    with pytest.raises(BadRequest, match=r"clipwright\[link\]"):
        parse_job({"video": "https://www.youtube.com/watch?v=abc"})


def fake_link_download(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str | None]:
    from clipwright import download
    langs: list[str | None] = []

    def fetch(url: str, folder: Path, log: Any, on_progress: Any, subtitles: str | None, **_k: Any) -> Path:
        langs.append(subtitles)
        on_progress(0.5)
        folder.mkdir(parents=True, exist_ok=True)
        video = folder / "my clip [abc].mp4"
        video.write_bytes(b"video")
        (folder / "my clip [abc].srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nhi\n")
        return video

    monkeypatch.setattr(download, "available", lambda: True)
    monkeypatch.setattr(download, "download", fetch)
    monkeypatch.setattr(server, "run", fake_run)
    return langs


def test_link_job_downloads_then_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    langs = fake_link_download(tmp_path, monkeypatch)
    app = App(downloads=tmp_path / "dl")
    job = parse_job({"video": "https://x.test/v"})
    st = server.JobState(id="j1", video=job.url or "", out_dir=None, job=job)
    app.jobs[st.id] = st
    app.execute(st)
    assert st.state == "done", st.error
    assert langs == ["en"]
    assert st.video == str(tmp_path / "dl" / "my clip [abc].mp4")
    assert st.out_dir == tmp_path / "dl" / "my clip [abc]_shorts"
    assert st.job.srt == tmp_path / "dl" / "my clip [abc].srt"
    assert "download" in st.stages
    assert st.to_json()["out_dir"] == str(st.out_dir)


def test_link_job_refuses_a_folder_that_is_busy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    fake_link_download(tmp_path, monkeypatch)
    app = App(downloads=tmp_path / "dl")
    other = server.JobState(id="busy", video="x", out_dir=tmp_path / "dl" / "my clip [abc]_shorts",
                            job=Job(source=Path("x")), state="running")
    app.jobs[other.id] = other
    st = server.JobState(id="j2", video="https://x.test/v", out_dir=None, job=parse_job({"video": "https://x.test/v"}))
    app.jobs[st.id] = st
    app.execute(st)
    assert st.state == "error" and "still writing" in (st.error or "")


def test_a_slow_download_does_not_hold_up_a_local_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import threading
    import time

    from clipwright import download

    fake_link_download(tmp_path, monkeypatch)
    gate = threading.Event()
    real = download.download

    def slow(url: str, folder: Path, log: Any, on_progress: Any, subtitles: str | None, **_k: Any) -> Path:
        assert gate.wait(5)
        return real(url, folder, log, on_progress, subtitles)

    monkeypatch.setattr(download, "download", slow)
    app = App(downloads=tmp_path / "dl")
    link = app.submit(parse_job({"video": "https://x.test/v"}))
    second_link = app.submit(parse_job({"video": "https://x.test/w", "out": str(tmp_path / "w_out")}))
    video = tmp_path / "local.mp4"
    video.write_bytes(b"x")
    local = app.submit(parse_job({"video": str(video)}))

    deadline = time.time() + 5
    while local.state != "done" and time.time() < deadline:
        time.sleep(0.02)
    assert local.state == "done", local.error
    assert link.state == "downloading" and link.stage == "download"
    # one download at a time: the second link hasn't started yet
    assert second_link.state == "downloading" and second_link.stage == ""
    gate.set()
    deadline = time.time() + 5
    while (link.state, second_link.state) != ("done", "done") and time.time() < deadline:
        time.sleep(0.02)
    assert (link.state, second_link.state) == ("done", "done"), (link.error, second_link.error)


def test_failed_download_ends_in_error_and_frees_the_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import time

    from clipwright import download

    fake_link_download(tmp_path, monkeypatch)

    import threading
    gate = threading.Event()

    def broken(url: str, folder: Path, log: Any, on_progress: Any, subtitles: str | None, **_k: Any) -> Path:
        assert gate.wait(5)
        raise download.DownloadError("Video unavailable")

    monkeypatch.setattr(download, "download", broken)
    app = App(downloads=tmp_path / "dl")
    out = tmp_path / "mine"
    st = app.submit(parse_job({"video": "https://x.test/v", "out": str(out)}))
    with pytest.raises(server.FolderBusy):  # a downloading job already owns its --out folder
        app.submit(parse_job({"video": "https://x.test/w", "out": str(out)}))
    gate.set()
    deadline = time.time() + 5
    while st.state == "downloading" and time.time() < deadline:
        time.sleep(0.02)
    assert st.state == "error" and st.error == "Video unavailable"
    video = tmp_path / "local.mp4"
    video.write_bytes(b"x")
    app.submit(parse_job({"video": str(video), "out": str(out)}))  # no longer busy


def test_same_link_twice_waits_for_the_first_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import time

    fake_link_download(tmp_path, monkeypatch)
    started = threading.Event()

    def blocking_run(job: Job, log, progress) -> Path:
        started.set()
        assert release.wait(5)
        return fake_run(job, log, progress)

    monkeypatch.setattr(server, "run", blocking_run)
    release.clear()
    app = App(downloads=tmp_path / "dl")
    first = app.submit(parse_job({"video": "https://x.test/v"}))
    assert started.wait(5)
    second = app.submit(parse_job({"video": "https://x.test/v", "count": 2}))  # redo with other settings
    deadline = time.time() + 5
    while second.state == "downloading" and time.time() < deadline:
        time.sleep(0.02)
    assert first.state == "running" and second.state == "queued", second.error
    release.set()
    while second.state != "done" and time.time() < deadline:
        time.sleep(0.02)
    assert second.state == "done", second.error
    assert first.superseded_by == second.id and second.out_dir == first.out_dir


def test_parse_job_keywords(video: Path):
    assert parse_job({"video": str(video)}).keywords == []
    assert parse_job({"video": str(video), "keywords": ""}).keywords == []
    assert parse_job({"video": str(video), "keywords": "Clutch, no way"}).keywords == ["clutch", "no way"]
    assert parse_job({"video": str(video), "keywords": ["GG", "no way"]}).keywords == ["gg", "no way"]
    assert parse_job({"video": str(video), "keywords": []}).keywords == []
    # a list item is one phrase, a comma inside it doesn't split it
    assert parse_job({"video": str(video), "keywords": ["no, way", "gg"]}).keywords == ["no way", "gg"]


def test_form_keywords_field_matches_parse_job(video: Path):
    # the form sends the box as `keywords`, a comma separated string. No maxlength: the browser would
    # cut a long paste mid-word without a word, the server's 400 says what's wrong
    import re

    from clipwright.server import MAX_KEYWORDS_TEXT
    html = (Path(__file__).parents[1] / "src" / "clipwright" / "web" / "index.html").read_text(encoding="utf-8")
    field = re.search(r'<input type="text" name="keywords"[^>]*>', html)
    assert field, "no keywords input on the form"
    assert "maxlength" not in field.group(0)
    assert re.search(r"keywords: \(f\.get\(\"keywords\"\)", html), "the submit handler doesn't send keywords"
    # what the box holds when it's filled in, and when it's empty (sent as null)
    placeholder = re.search(r'placeholder="([^"]*)"', field.group(0))
    assert placeholder
    assert parse_job({"video": str(video), "keywords": placeholder.group(1)}).keywords == ["clutch", "no way"]
    assert parse_job({"video": str(video), "keywords": None}).keywords == []
    with pytest.raises(BadRequest, match=f"at most {MAX_KEYWORDS_TEXT}"):
        parse_job({"video": str(video), "keywords": "golden sword, " * 40})


def test_parse_job_explain(video: Path):
    assert parse_job({"video": str(video)}).explain is False
    assert parse_job({"video": str(video), "explain": True}).explain is True
    assert parse_job({"video": str(video), "explain": False}).explain is False


def test_form_explain_checkbox_matches_parse_job():
    import re
    html = (Path(__file__).parents[1] / "src" / "clipwright" / "web" / "index.html").read_text(encoding="utf-8")
    box = re.search(r'<input type="checkbox" name="explain"[^>]*>', html)
    assert box, "no explain checkbox on the form"
    assert "checked" not in box.group(0), "off by default, like the CLI"
    assert 'explain: f.get("explain") === "on",' in html
