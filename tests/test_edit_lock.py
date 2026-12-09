"""The run folder's edit lock, shared by `serve` and the MCP server (#95)."""

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from clipwright import mcp_server, pipeline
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


# A re-render in another process: under the edit lock it writes its temp clip, encodes for a
# while, then renames it over the clip, like rerender_clip does.
RERENDER = """
import os, sys, time
from pathlib import Path
from clipwright.pipeline import editing
m = Path(sys.argv[1])
with editing(m):
    tmp = m.parent / "v_clip01.tmp.mp4"
    tmp.write_bytes(b"new")
    (m.parent / "started").write_text("")
    time.sleep(1.0)
    os.replace(tmp, m.parent / "v_clip01.mp4")
"""


def test_a_new_run_leaves_a_rerenders_temp_files_alone(tmp_path: Path):
    m = _manifest(tmp_path / "run")
    (m.parent / "v_clip02.tmp.ass").write_text("left by a killed run")
    proc = subprocess.Popen([sys.executable, "-c", RERENDER, str(m)])
    deadline = time.monotonic() + 20
    while not (m.parent / "started").exists():
        assert time.monotonic() < deadline and proc.poll() is None
        time.sleep(0.02)
    lines: list[str] = []
    pipeline._clear_leftovers(m.parent, "v", lines.append)
    assert proc.wait(30) == 0  # its rename found the temp file
    assert (m.parent / "v_clip01.mp4").read_bytes() == b"new"
    assert not (m.parent / "v_clip02.tmp.ass").exists()  # the killed run's leftover still goes
    assert lines == ["waiting for a re-render in run to finish"]
    assert not (m.parent / pipeline.EDIT_LOCK).exists()


def test_waiting_to_clear_leftovers_can_be_given_up(tmp_path: Path):
    m = _manifest(tmp_path / "run")
    (m.parent / "v_clip01.tmp.mp4").write_text("being written")

    class Cancelled(Exception):
        pass

    def check() -> None:
        raise Cancelled

    with pipeline.editing(m), pytest.raises(Cancelled):
        pipeline._clear_leftovers(m.parent, "v", lambda _m: None, check=check)
    assert (m.parent / "v_clip01.tmp.mp4").exists()


def test_clearing_leftovers_without_a_rerender_doesnt_wait(tmp_path: Path):
    m = _manifest(tmp_path / "run")
    (m.parent / "v_clip01.tmp.mp4").write_text("left by a killed run")
    lines: list[str] = []
    t = time.perf_counter()
    pipeline._clear_leftovers(m.parent, "v", lines.append)
    assert time.perf_counter() - t < 0.5 and lines == []
    assert not (m.parent / "v_clip01.tmp.mp4").exists() and not (m.parent / pipeline.EDIT_LOCK).exists()


def test_old_render_temp_files_are_cleared_with_the_leftovers(tmp_path: Path):
    m = _manifest(tmp_path / "run")
    old, fresh = "_clipwright_0123456789abcdef.ass", "_clipwright_cover_fedcba9876543210.ass"
    for name in (old, fresh, "_clipwright_notakey.ass", "_clipwright_0123456789abcdef.srt"):
        (m.parent / name).write_text("x")
    hours_ago = time.time() - 2 * pipeline.RENDER_TEMP_AGE
    for name in (old, "_clipwright_notakey.ass", "_clipwright_0123456789abcdef.srt"):
        os.utime(m.parent / name, (hours_ago, hours_ago))
    pipeline._clear_leftovers(m.parent, "v", lambda _m: None)
    left = sorted(p.name for p in m.parent.iterdir())
    # a fresh one may belong to another run encoding into a shared folder; names that aren't ours stay
    assert left == sorted([fresh, "_clipwright_notakey.ass", "_clipwright_0123456789abcdef.srt", "manifest.json"])
