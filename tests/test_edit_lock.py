"""The run folder's edit lock, shared by `serve` and the MCP server (#95)."""

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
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
    assert notes == ["waiting for another run or edit of this folder to finish", "done"]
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
    with pipeline._holding_folder(m.parent, lines.append):
        pipeline._clear_leftovers(m.parent, "v")
    assert proc.wait(30) == 0  # its rename found the temp file
    assert (m.parent / "v_clip01.mp4").read_bytes() == b"new"
    assert not (m.parent / "v_clip02.tmp.ass").exists()  # the killed run's leftover still goes
    assert lines == ["waiting for another clipwright process writing to run to finish (a run or a re-render)"]
    assert not (m.parent / pipeline.EDIT_LOCK).exists()


def test_waiting_to_clear_leftovers_can_be_given_up(tmp_path: Path):
    m = _manifest(tmp_path / "run")
    (m.parent / "v_clip01.tmp.mp4").write_text("being written")

    class Cancelled(Exception):
        pass

    def check() -> None:
        raise Cancelled

    with pipeline.editing(m), pytest.raises(Cancelled), pipeline._holding_folder(m.parent, lambda _m: None, check):
        pipeline._clear_leftovers(m.parent, "v")
    assert (m.parent / "v_clip01.tmp.mp4").exists()


def test_clearing_leftovers_without_a_rerender_doesnt_wait(tmp_path: Path):
    m = _manifest(tmp_path / "run")
    (m.parent / "v_clip01.tmp.mp4").write_text("left by a killed run")
    lines: list[str] = []
    t = time.perf_counter()
    with pipeline._holding_folder(m.parent, lines.append):
        pipeline._clear_leftovers(m.parent, "v")
    assert time.perf_counter() - t < 0.5 and lines == []
    assert not (m.parent / "v_clip01.tmp.mp4").exists() and not (m.parent / pipeline.EDIT_LOCK).exists()


def test_render_temp_files_are_cleared_with_the_leftovers(tmp_path: Path):
    m = _manifest(tmp_path / "run")
    old, fresh = "_clipwright_0123456789abcdef.ass", "_clipwright_cover_fedcba9876543210.ass"
    ours_not = ("_clipwright_notakey.ass", "_clipwright_0123456789abcdef.srt", "clipwright_0123456789abcdef.ass")
    for name in (old, fresh, *ours_not):
        (m.parent / name).write_text("x")
    hours_ago = time.time() - 2 * 3600
    os.utime(m.parent / old, (hours_ago, hours_ago))
    # a fresh one too: every render into the folder holds the edit lock (#233), so when a run
    # clears leftovers under it, any render temp there is a killed process's (#239)
    with pipeline._holding_folder(m.parent, lambda _m: None):
        pipeline._clear_leftovers(m.parent, "v")
    left = sorted(p.name for p in m.parent.iterdir())
    assert left == sorted([*ours_not, "manifest.json"])


def test_a_killed_runs_subtitle_copy_is_gone_on_the_next_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The temp names render() really uses, left by a process that died mid-encode a minute ago."""
    from clipwright import render

    out_dir = tmp_path / "run"
    out_dir.mkdir()
    left = [out_dir / f"_clipwright_{render._temp_key(out_dir / 'v_clip01.tmp.mp4')}.ass",
            out_dir / f"_clipwright_cover_{render._temp_key(out_dir / 'v_clip01.tmp.jpg')}.ass"]
    for f in left:
        f.write_text("[Script Info]")
    from clipwright.segment import Options, Signals

    info = type("I", (), {"path": tmp_path / "v.mp4", "duration": 120.0, "width": 1920, "height": 1080,
                          "fps": 30.0})
    loud = np.zeros(240)
    loud[100:140] = 2.0
    monkeypatch.setattr(pipeline, "probe", lambda p: info)
    monkeypatch.setattr(pipeline, "analyze", lambda *a: (Signals(0.5, loud), []))
    monkeypatch.setattr(pipeline, "_render_one",
                        lambda *a, **k: pipeline.Rendered(f"{a[5]}.mp4", None, None, None, a[3] - a[2]))
    job = pipeline.Job(source=tmp_path / "v.mp4", out_dir=out_dir, captions=False,
                       clips=Options(count=1, min_len=20, max_len=30))
    pipeline.run(job, log=lambda _m: None)
    assert not any(f.exists() for f in left)


# A clip edit in another process that starts while a run is rendering into the same folder: it
# writes down when it got the lock, then sets clip 1's layout in whatever manifest is there.
LATE_EDITOR = """
import json, sys, time
from pathlib import Path
from clipwright.pipeline import editing
m = Path(sys.argv[1])
(m.parent / "editor-started").write_text("")
with editing(m):
    (m.parent / "editor-got-lock").write_text(repr(time.time()))
    data = json.loads(m.read_text(encoding="utf-8"))
    data["clips"][0]["layout"] = "crop"
    m.write_text(json.dumps(data), encoding="utf-8")
"""


def test_an_edit_that_starts_during_a_run_waits_for_its_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from clipwright.segment import Clip, Options, Signals

    out = tmp_path / "run"
    m = _manifest(out)  # the run before this one
    info = type("I", (), {"path": tmp_path / "v.mp4", "duration": 90.0, "width": 1, "height": 1, "fps": 30.0})()
    monkeypatch.setattr(pipeline, "probe", lambda p: info)
    monkeypatch.setattr(pipeline, "analyze", lambda *a: (Signals(hop=0.5, loudness=np.zeros(180)), []))
    monkeypatch.setattr(pipeline.segment, "candidates", lambda *a: [Clip(10.0, 25.0, 1.0, ())])
    proc: list[subprocess.Popen[bytes]] = []
    rendered: list[float] = []

    def render(info: object, words: object, start: float, end: float, out_dir: Path, base: str, *a: object,
               **k: object) -> pipeline.Rendered:
        (out_dir / f"{base}.tmp.mp4").write_bytes(b"new run")
        # the edit starts once the run is past its clean-up, the order #226 didn't cover
        proc.append(subprocess.Popen([sys.executable, "-c", LATE_EDITOR, str(m)]))
        deadline = time.monotonic() + 20
        while not (out_dir / "editor-started").exists():
            assert time.monotonic() < deadline
            time.sleep(0.02)
        time.sleep(0.5)  # long enough for the editor to have taken the lock if it could
        assert not (out_dir / "editor-got-lock").exists()
        rendered.append(time.time())
        return pipeline.Rendered(f"{base}.tmp.mp4", None, None, None, 15.0)

    monkeypatch.setattr(pipeline, "_render_one", render)
    job = pipeline.Job(source=info.path, out_dir=out, clips=Options(count=1))
    assert pipeline.run(job, log=lambda _m: None) == m
    assert proc[0].wait(30) == 0
    assert float((out / "editor-got-lock").read_text()) > rendered[0]
    assert (out / "v_clip01.mp4").read_bytes() == b"new run"
    clips = json.loads(m.read_text(encoding="utf-8"))["clips"]
    # the edit landed in the new run's manifest instead of being overwritten by it
    assert [(c["file"], c.get("layout")) for c in clips] == [("v_clip01.mp4", "crop")]
    assert not (out / pipeline.EDIT_LOCK).exists()


def test_mcp_make_clips_says_when_it_waits_for_a_rerender(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from clipwright.segment import Clip, Signals

    out = tmp_path / "run"
    m = _manifest(out)  # the run the review page is re-rendering a clip of
    video = tmp_path / "v.mp4"
    video.write_bytes(b"stand-in, probe and analyze are faked")
    info = type("I", (), {"path": video, "duration": 90.0, "width": 1, "height": 1, "fps": 30.0})()
    monkeypatch.setattr(pipeline, "probe", lambda p: info)
    monkeypatch.setattr(pipeline, "analyze", lambda *a: (Signals(hop=0.5, loudness=np.zeros(180)), []))
    monkeypatch.setattr(pipeline.segment, "candidates", lambda *a: [Clip(10.0, 25.0, 1.0, ())])
    rendered: list[str] = []

    def render(info: object, words: object, start: float, end: float, out_dir: Path, base: str, *a: object,
               **k: object) -> pipeline.Rendered:
        (out_dir / f"{base}.tmp.mp4").write_bytes(b"new run")
        rendered.append(base)
        return pipeline.Rendered(f"{base}.tmp.mp4", None, None, None, 15.0)

    monkeypatch.setattr(pipeline, "_render_one", render)
    notes: list[str] = []
    failed: list[BaseException] = []

    def call() -> None:
        try:
            mcp_server.make_clips(str(video), count=1, captions=False, out=str(out),
                                  report=lambda _f, msg: notes.append(msg))
        except BaseException as e:  # checked after the join, a thread can't fail the test itself
            failed.append(e)

    waiting = "waiting for another clipwright process writing to run to finish (a run or a re-render)"
    with pipeline.editing(m):  # a re-render of one of its clips in the middle of its encode
        t = threading.Thread(target=call)
        t.start()
        deadline = time.monotonic() + 10
        while waiting not in notes:
            assert time.monotonic() < deadline and t.is_alive(), (notes, failed)
            time.sleep(0.02)
        assert rendered == []
    t.join(10)
    assert not t.is_alive() and failed == []
    assert rendered == ["v_clip01"]
    assert notes.count(waiting) == 1
    # sent before the render's progress, which is where the call sat silently before, and the
    # cancel checks while it waits don't follow it with a "render 0%"
    assert "render 0%" not in notes[notes.index(waiting):]
    assert not mcp_server._RUN_LOCK.locked()
