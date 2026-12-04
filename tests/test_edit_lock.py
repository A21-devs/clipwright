"""The run folder's edit lock, shared by `serve` and the MCP server (#95)."""

import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from test_server import finished_job, request, srv  # noqa: F401 - srv is a fixture

from clipwright import mcp_server, pipeline, server
from clipwright.mcp_server import rerender_clip

# Stands in for a clip edit in another process: read the manifest, take a while (the render), write
# it back with one change. Without the lock, two of these at once lose one of the changes.
EDITOR = """
import json, sys, time
from pathlib import Path
from clipwright.pipeline import editing
m, n, layout = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
with editing(m):
    data = json.loads(m.read_text(encoding="utf-8"))
    time.sleep(0.6)
    data["clips"][n - 1]["layout"] = layout
    m.write_text(json.dumps(data), encoding="utf-8")
"""


def _manifest(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    m = folder / "manifest.json"
    m.write_text(json.dumps({"clips": [{"start": 1.0, "end": 9.0, "file": "a_clip01.mp4"},
                                       {"start": 20.0, "end": 29.0, "file": "a_clip02.mp4"}]}), encoding="utf-8")
    return m


def test_two_processes_editing_one_run_both_land(tmp_path: Path):
    m = _manifest(tmp_path / "run")
    procs = [subprocess.Popen([sys.executable, "-c", EDITOR, str(m), str(n), layout])
             for n, layout in ((1, "crop"), (2, "fit"))]
    for p in procs:
        assert p.wait(30) == 0
    assert [c.get("layout") for c in json.loads(m.read_text(encoding="utf-8"))["clips"]] == ["crop", "fit"]
    assert not (m.parent / pipeline.EDIT_LOCK).exists()


def test_page_edit_is_409_while_another_process_edits(srv, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):  # noqa: F811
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
            assert status == 409 and "another clipwright process" in json.loads(data)["error"], body
            # keep waits a moment for a quick edit to finish, the others give up at once
            assert time.monotonic() - t < (1.5 if "keep" in body else 0.5)
    # the job's own lock was let go each time, and the run can be edited again
    assert request(srv, "POST", f"/api/jobs/{job_id}/clips/1", {"keep": True})[0] == 200
    assert json.loads(manifest.read_text())["clips"][0]["keep"] is True


def test_keep_waits_for_a_short_edit_elsewhere(srv, tmp_path: Path):  # noqa: F811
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


def test_mcp_rerender_waits_for_the_page(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    m = _manifest(tmp_path / "run")
    calls: list[tuple[float, float, str | None]] = []
    monkeypatch.setattr(pipeline, "rerender_clip",
                        lambda manifest, n, start, end, log=print, layout=None, progress=None:
                        calls.append((start, end, layout)))
    notes: list[str] = []
    with pipeline.editing(m):  # the review page in the middle of a trim
        t = threading.Thread(target=rerender_clip, args=(str(m), 1),
                             kwargs={"layout": "crop", "report": lambda _f, msg: notes.append(msg)})
        t.start()
        time.sleep(0.4)
        assert calls == []
        data = json.loads(m.read_text(encoding="utf-8"))
        data["clips"][0].update(start=2.0, end=8.0)  # the trim it finishes
        m.write_text(json.dumps(data), encoding="utf-8")
    t.join(5)
    assert notes == ["waiting for another edit of this run to finish", "done"]
    assert calls == [(2.0, 8.0, "crop")]  # read after the wait, so the trim isn't undone
    assert not mcp_server._RUN_LOCK.locked()


def test_mcp_rerender_waiting_for_the_page_can_be_cancelled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    m = _manifest(tmp_path / "run")
    monkeypatch.setattr(pipeline, "rerender_clip", lambda *a, **k: pytest.fail("rendered after cancelling"))

    class Cancelled(Exception):
        pass

    checks: list[int] = []

    def check() -> None:
        checks.append(1)
        if len(checks) >= 3:
            raise Cancelled

    with pipeline.editing(m), pytest.raises(Cancelled):
        rerender_clip(str(m), 1, layout="crop", check=check)
    assert not mcp_server._RUN_LOCK.locked()
    assert not (m.parent / pipeline.EDIT_LOCK).exists()
