"""Writing a clip's title from the review page: pipeline.write_clip_copy and its endpoint."""

import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from test_server import finished_job, request, srv, video  # noqa: F401 - fixtures

from clipwright import copywriting, pipeline, server
from clipwright.copywriting import CopyError, PostCopy
from clipwright.pipeline import CopyDraft, save_clip_copy, write_clip_copy
from clipwright.transcribe import Word, save_words


def finished_run(out: Path, copy: str | None = None, words: bool = True) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    if words:
        save_words([Word(9.0, 9.5, "before"), Word(10.5, 11.0, "inside"), Word(14.0, 14.5, "too"),
                    Word(16.0, 16.5, "after")], out / "src_words.json")
    data = {"source": str(out / "src.mp4"), "duration": 60.0, "platform": "tiktok", "copy": copy,
            "copy_model": "qwen2.5:7b" if copy == "ollama" else None, "words": "src_words.json" if words else None,
            "clips": [{"start": 10.0, "end": 15.0, "file": "src_clip01.mp4"},
                      {"start": 30.0, "end": 35.0, "file": "src_clip02.mp4"}]}
    manifest = out / "manifest.json"
    manifest.write_text(json.dumps(data))
    return manifest


@pytest.fixture
def asked(monkeypatch: pytest.MonkeyPatch) -> list[tuple[list[str], str, str | None, str | None]]:
    calls: list[tuple[list[str], str, str | None, str | None]] = []

    def fake(words: list[Word], backend: str, platform: str | None, model: str | None) -> PostCopy:
        calls.append(([w.text for w in words], backend, platform, model))
        return PostCopy("A title", "A description.", ["one", "two"])

    monkeypatch.setattr(copywriting, "write_copy", fake)
    return calls


def test_writes_from_the_clip_range_with_the_runs_backend(tmp_path: Path, asked):
    manifest = finished_run(tmp_path, copy="ollama")
    entry = write_clip_copy(manifest, 1, log=lambda _m: None)
    assert asked == [(["inside", "too"], "ollama", "tiktok", "qwen2.5:7b")]
    assert entry["copy"] == {"title": "A title", "description": "A description.", "hashtags": ["one", "two"]}
    assert entry["post"] == "src_clip01.txt"
    assert (tmp_path / "src_clip01.txt").read_text(encoding="utf-8") == "A title\n\nA description.\n\n#one #two\n"
    saved = json.loads(manifest.read_text())["clips"]
    assert saved[0]["copy"]["title"] == "A title" and "copy" not in saved[1]


def test_backend_and_model_from_the_request_win(tmp_path: Path, asked):
    manifest = finished_run(tmp_path, copy="ollama")
    write_clip_copy(manifest, 2, "openai", "org/model", log=lambda _m: None)
    assert asked[0][1:] == ("openai", "tiktok", "org/model")


def test_the_runs_model_stays_with_the_runs_backend(tmp_path: Path, asked):
    manifest = finished_run(tmp_path, copy="ollama")  # run used qwen2.5:7b
    write_clip_copy(manifest, 1, "openai", None, log=lambda _m: None)  # a different backend, no model given
    write_clip_copy(manifest, 1, "ollama", None, log=lambda _m: None)  # the run's backend asked for by name
    assert [a[1:] for a in asked] == [("openai", "tiktok", None), ("ollama", "tiktok", "qwen2.5:7b")]


@pytest.mark.parametrize(("kwargs", "msg"), [
    ({"n": 3}, "doesn't exist"),
    ({"n": 1}, "choose a backend"),            # run didn't use --copy and none was given
    ({"n": 1, "backend": "gpt"}, "backend must be one of"),
])
def test_requests_that_cant_work(tmp_path: Path, asked, kwargs: dict[str, Any], msg: str):
    manifest = finished_run(tmp_path)
    with pytest.raises(ValueError, match=msg):
        write_clip_copy(manifest, log=lambda _m: None, **kwargs)
    assert asked == []


def test_no_transcript(tmp_path: Path, asked):
    manifest = finished_run(tmp_path, copy="claude", words=False)
    with pytest.raises(ValueError, match="no transcript|has none"):
        write_clip_copy(manifest, 1, log=lambda _m: None)


def test_a_failed_backend_keeps_the_old_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    manifest = finished_run(tmp_path, copy="claude")
    data = json.loads(manifest.read_text())
    data["clips"][0]["copy"] = {"title": "old", "description": "", "hashtags": []}
    manifest.write_text(json.dumps(data))

    def down(*_args: object) -> PostCopy:
        raise CopyError("can't reach Ollama", setup=True)

    monkeypatch.setattr(copywriting, "write_copy", down)
    with pytest.raises(CopyError):
        write_clip_copy(manifest, 1, log=lambda _m: None)
    assert json.loads(manifest.read_text())["clips"][0]["copy"]["title"] == "old"


def test_a_draft_for_a_range_that_changed_is_dropped(tmp_path: Path, asked):
    manifest = finished_run(tmp_path, copy="ollama")
    draft = pipeline.draft_clip_copy(manifest, 1, log=lambda _m: None)
    data = json.loads(manifest.read_text())
    data["clips"][0]["end"] = 18.0  # trimmed by the MCP server while the backend was thinking
    data["clips"][1]["keep"] = True
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="changed while its title was being written"):
        save_clip_copy(manifest, draft, log=lambda _m: None)
    saved = json.loads(manifest.read_text())["clips"]
    assert "copy" not in saved[0] and saved[0]["end"] == 18.0
    assert not (tmp_path / "src_clip01.txt").exists()


def test_saving_a_draft_keeps_edits_made_meanwhile(tmp_path: Path, asked):
    manifest = finished_run(tmp_path, copy="ollama")
    before = manifest.read_bytes()
    draft = pipeline.draft_clip_copy(manifest, 1, log=lambda _m: None)
    assert manifest.read_bytes() == before  # drafting wrote nothing
    assert not (tmp_path / "src_clip01.txt").exists()
    data = json.loads(manifest.read_text())
    data["clips"][1]["keep"] = False  # Keep/Drop on another clip while the title was written
    manifest.write_text(json.dumps(data))
    save_clip_copy(manifest, draft, log=lambda _m: None)
    saved = json.loads(manifest.read_text())["clips"]
    assert saved[0]["copy"]["title"] == "A title" and saved[1]["keep"] is False


def draft_for(manifest: Path, n: int, title: str = "t") -> CopyDraft:
    clip = json.loads(manifest.read_text())["clips"][n - 1]
    return CopyDraft(n, clip["file"], float(clip["start"]), float(clip["end"]),
                     {"title": title, "description": "d", "hashtags": []})


# --- the endpoint ---

def test_endpoint_passes_backend_and_model(srv, video: Path, monkeypatch: pytest.MonkeyPatch):  # noqa: F811
    job_id = finished_job(srv, video)
    calls = []

    def fake(manifest: Path, n: int, backend: str | None, model: str | None, log) -> CopyDraft:
        calls.append((n, backend, model))
        return draft_for(manifest, n)

    monkeypatch.setattr(server, "draft_clip_copy", fake)
    status, _, body = request(srv, "POST", f"/api/jobs/{job_id}/clips/2", {"copy": "ollama", "copy_model": ""})
    assert status == 200, body
    assert json.loads(body)["manifest"]["clips"][1]["copy"]["title"] == "t"
    request(srv, "POST", f"/api/jobs/{job_id}/clips/1", {"copy": None})
    assert calls == [(2, "ollama", None), (1, None, None)]


@pytest.mark.parametrize(("body", "msg"), [
    ({"copy": "gpt"}, "copy must be one of"),
    ({"copy": "ollama", "copy_model": "a b"}, "copy_model"),
    ({"copy": None}, "choose a backend"),  # the fake run didn't use --copy
])
def test_endpoint_rejects(srv, video: Path, body: dict[str, Any], msg: str):  # noqa: F811
    job_id = finished_job(srv, video)
    status, _, data = request(srv, "POST", f"/api/jobs/{job_id}/clips/1", body)
    assert status == 400 and msg in json.loads(data)["error"]


def test_backend_failure_is_a_502(srv, video: Path, monkeypatch: pytest.MonkeyPatch):  # noqa: F811
    job_id = finished_job(srv, video)

    def down(*_args: object, **_kw: object) -> dict[str, Any]:
        raise CopyError("can't reach Ollama at http://127.0.0.1:11434, is it running?", setup=True)

    monkeypatch.setattr(server, "draft_clip_copy", down)
    status, _, data = request(srv, "POST", f"/api/jobs/{job_id}/clips/1", {"copy": "ollama"})
    assert status == 502 and "is it running" in json.loads(data)["error"]
    _, _, st = request(srv, "GET", f"/api/jobs/{job_id}")
    assert json.loads(st)["log"][-1].startswith("no title: can't reach Ollama")


def slow_backend(monkeypatch: pytest.MonkeyPatch) -> tuple[threading.Event, threading.Event]:
    """draft_clip_copy that waits for `go` like a slow AI backend. `asking` is set once it's waiting."""
    asking, go = threading.Event(), threading.Event()

    def slow(manifest: Path, n: int, *_a: object, **_k: object) -> CopyDraft:
        draft = draft_for(manifest, n, "slow title")  # the range when the backend was asked
        asking.set()
        assert go.wait(5)
        return draft

    monkeypatch.setattr(server, "draft_clip_copy", slow)
    return asking, go


def in_background(addr: tuple[str, int], job_id: str, n: int,
                  body: dict[str, Any]) -> tuple[threading.Thread, list[Any]]:
    out: list[Any] = []
    t = threading.Thread(target=lambda: out.append(request(addr, "POST", f"/api/jobs/{job_id}/clips/{n}", body)))
    t.start()
    return t, out


def test_keep_works_while_a_title_is_being_written(srv, video: Path, monkeypatch: pytest.MonkeyPatch):  # noqa: F811
    job_id = finished_job(srv, video)
    asking, go = slow_backend(monkeypatch)
    t, out = in_background(srv, job_id, 1, {"copy": "ollama"})
    assert asking.wait(5)
    started = time.perf_counter()
    status, _, body = request(srv, "POST", f"/api/jobs/{job_id}/clips/2", {"keep": True})
    assert status == 200, body
    assert time.perf_counter() - started < 1  # not KEEP_WAIT and a 409
    go.set()
    t.join(5)
    assert out[0][0] == 200
    clips = json.loads(out[0][2])["manifest"]["clips"]
    assert clips[0]["copy"]["title"] == "slow title" and clips[1]["keep"] is True


def test_a_trim_during_the_title_write_drops_the_title(srv, video: Path, monkeypatch: pytest.MonkeyPatch):  # noqa: F811
    job_id = finished_job(srv, video)
    asking, go = slow_backend(monkeypatch)
    t, out = in_background(srv, job_id, 1, {"copy": "ollama"})
    assert asking.wait(5)
    manifest = video.parent / "my clip_shorts" / "manifest.json"
    with pipeline.editing(manifest):  # the MCP server trims clip 1 meanwhile
        data = json.loads(manifest.read_text())
        data["clips"][0]["end"] = 14.0
        manifest.write_text(json.dumps(data))
    go.set()
    t.join(5)
    status, _, body = out[0]
    assert status == 400 and "changed while its title was being written" in json.loads(body)["error"]
    assert "copy" not in json.loads(manifest.read_text())["clips"][0]


def test_a_title_waits_out_a_rerender_instead_of_being_thrown_away(srv, video: Path,  # noqa: F811
                                                                    monkeypatch: pytest.MonkeyPatch):
    job_id = finished_job(srv, video)
    asking, go = slow_backend(monkeypatch)
    t, out = in_background(srv, job_id, 1, {"copy": "ollama"})
    assert asking.wait(5)
    manifest = video.parent / "my clip_shorts" / "manifest.json"
    with pipeline.editing(manifest):  # a re-render of clip 2 (MCP server) is running when the answer comes
        go.set()
        time.sleep(server.KEEP_WAIT + 1)
    t.join(10)
    assert out[0][0] == 200, out[0]
    assert json.loads(manifest.read_text())["clips"][0]["copy"]["title"] == "slow title"


def test_the_post_text_can_be_downloaded_after_writing_a_title(srv, video: Path,  # noqa: F811
                                                               monkeypatch: pytest.MonkeyPatch):
    job_id = finished_job(srv, video)
    monkeypatch.setattr(server, "draft_clip_copy",
                        lambda manifest, n, *_a, **_k: draft_for(manifest, n, "Title é"))
    status, _, body = request(srv, "POST", f"/api/jobs/{job_id}/clips/1", {"copy": "ollama"})
    assert status == 200, body
    post = json.loads(body)["manifest"]["clips"][0]["post"]
    assert post == "my clip_clip01.txt"  # written by the real save_clip_copy
    status, headers, data = request(srv, "GET", f"/api/jobs/{job_id}/files/{post.replace(' ', '%20')}")
    assert status == 200 and data == (video.parent / "my clip_shorts" / post).read_bytes()
    assert data.decode("utf-8").splitlines()[0] == "Title é"
    assert headers["content-type"].startswith("text/plain")


def test_page_links_the_post_text_and_refreshes_it():
    html = (Path(__file__).parents[1] / "src" / "clipwright" / "web" / "index.html").read_text(encoding="utf-8")
    assert '["text", clip.post]' in html
    write = html[html.index("const writeTitle = button("):]
    write = write[:write.index("titleRow.append(writeTitle)")]
    assert "clip.post = updated.manifest.clips[n - 1].post;" in write and "showFiles();" in write


def test_page_flags_an_out_of_date_hook():
    html = (Path(__file__).parents[1] / "src" / "clipwright" / "web" / "index.html").read_text(encoding="utf-8")
    note = html[html.index("const showHookNote = () => {"):]
    note = note[:note.index("showHookNote();")]
    # only for --hook runs, and only when the burned-in hook isn't the current title
    assert "manifest.render?.hook" in note and "clip.hook === clip.copy.title" in note
    # a pending trim or layout goes along, an untouched card renders its current range
    assert "renderWith(editBody(clip, start, end, layout, saved) ?? { start: clip.start, end: clip.end }" in note
    write = html[html.index("const writeTitle = button("):]
    assert "showHookNote();" in write[:write.index("titleRow.append(writeTitle)")]
