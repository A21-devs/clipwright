"""--layout follow reframes on the source's scene cuts, through run() and re-renders (#53)."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from clipwright import cache, pipeline, render, scenes
from clipwright.pipeline import Job, rerender_clip, run
from clipwright.probe import MediaInfo
from clipwright.render import RenderOptions, clip_cuts
from clipwright.segment import Options


def test_clip_cuts_are_on_the_clips_clock():
    assert clip_cuts([3.0, 12.5, 30.0, 47.25, 80.0], 10.0, 50.0) == [2.5, 20.0, 37.25]
    # a cut on the clip's first or last frame isn't inside it
    assert clip_cuts([10.0, 50.0], 10.0, 50.0) == []
    assert clip_cuts([], 0.0, 10.0) == []


def _box_cut_video(path: Path, cut: float = 5.0, seconds: int = 12, fps: int = 30) -> None:
    """1280x720: bars with a white box moving around the left, hard cut at `cut` to a brown
    background with the box on the right."""
    graph = (f"[0:v]format=yuv420p[a];[1:v]format=yuv420p[b];[a][b]blend=all_expr='if(lt(T,{cut}),A,B)'[bg];"
             f"[bg][2:v]overlay=x='if(lt(t,{cut}),200+80*sin(t*5),1000+80*sin(t*5))':y='300+80*cos(t*4)'")
    subprocess.run(["ffmpeg", "-v", "error", "-y",
                    "-f", "lavfi", "-i", f"smptehdbars=s=1280x720:r={fps}:d={seconds}",
                    "-f", "lavfi", "-i", f"color=c=0x604020:s=1280x720:r={fps}:d={seconds}",
                    "-f", "lavfi", "-i", f"color=c=white:s=100x100:r={fps}:d={seconds}",
                    "-f", "lavfi", "-i", f"sine=f=300:d={seconds}",
                    "-filter_complex", graph, "-map", "3:a",
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac",
                    "-shortest", str(path)], check=True)


def _box_frames(clip: Path, t0: float, t1: float) -> tuple[int, int]:
    """How many frames in [t0, t1) of the clip show the white box, and how many there are."""
    out = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t0}", "-t", f"{t1 - t0}", "-i", str(clip),
                          "-vf", "scale=108:192,format=gray", "-f", "rawvideo", "-"],
                         capture_output=True, check=True).stdout
    frames = np.frombuffer(out, np.uint8).reshape(-1, 192, 108)
    return sum(float((f > 245).mean()) > 0.01 for f in frames), len(frames)


@pytest.mark.ffmpeg
@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_follow_clip_is_framed_on_the_box_right_after_the_cut(tmp_path: Path):
    src = tmp_path / "box.mp4"
    _box_cut_video(src)
    job = Job(source=src, out_dir=tmp_path / "out", clips=Options(count=1, min_len=10, max_len=12),
              render=RenderOptions(layout="follow", encoder="libx264", normalize_audio=False), captions=False)
    manifest = json.loads(run(job, log=lambda _m: None).read_text())
    clip = manifest["clips"][0]
    cut = 5.0 - clip["start"]
    seen, total = _box_frames(tmp_path / "out" / clip["file"], cut + 0.05, cut + 3.0)
    # panning at 0.12 widths/s the box was out of frame for most of these 3 seconds
    assert seen == total


@pytest.mark.ffmpeg
@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_rerender_takes_the_cuts_from_the_analysis_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    src = tmp_path / "box.mp4"
    _box_cut_video(src)
    job = Job(source=src, out_dir=tmp_path / "out", clips=Options(count=1, min_len=10, max_len=12),
              render=RenderOptions(layout="follow", encoder="libx264", normalize_audio=False), captions=False)
    manifest = run(job, log=lambda _m: None)
    assert cache.AnalysisCache(src).get_cuts(scenes.THRESHOLD, scenes.FPS) == [5.0]
    seen: list[list[float]] = []
    real = pipeline.render

    def spy(*a, **k):
        seen.append(list(k.get("cuts", ())))
        return real(*a, **k)

    monkeypatch.setattr(pipeline, "render", spy)
    rerender_clip(manifest, 1, 1.0, 11.0, log=lambda _m: None)
    assert seen == [[5.0]]
    clip = json.loads(manifest.read_text())["clips"][0]
    hit, total = _box_frames(tmp_path / "out" / clip["file"], 4.05, 7.0)
    assert hit == total


def test_rerender_without_a_cache_has_no_cuts(tmp_path: Path):
    src = tmp_path / "v.mp4"
    src.write_bytes(b"not a video")
    assert pipeline._saved_cuts(pipeline._saved_analysis(src)) == []
    # a source that's gone can't be fingerprinted, which is no cache either
    assert pipeline._saved_analysis(tmp_path / "gone.mp4") is None
    assert pipeline._saved_cuts(None) == []


@pytest.mark.ffmpeg
@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
@pytest.mark.parametrize("cut", [5.0, 5.0333, 5.4])
def test_refine_puts_the_cut_between_the_right_frames(tmp_path: Path, cut: float):
    src = tmp_path / "box.mp4"
    _box_cut_video(src, cut=cut)
    found = scenes.scan(src, 0, 1280, 720, duration=12)[0]
    assert len(found) == 1 and abs(found[0] - cut) <= 0.1 + 1e-6  # on the 0.2s grid
    exact = scenes.refine(src, 0, found[0], 30.0)
    first_new = round(cut * 30) / 30  # first frame of the new shot
    assert exact == pytest.approx(first_new - 1 / 60, abs=0.002)


def test_refine_keeps_the_time_when_nothing_scores(tmp_path: Path):
    if not shutil.which("ffmpeg"):
        pytest.skip("needs ffmpeg")
    src = tmp_path / "still.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=gray:s=320x180:r=30:d=3",
                    "-c:v", "libx264", "-preset", "ultrafast", str(src)], check=True)
    assert scenes.refine(src, 0, 1.4, 30.0) == 1.4


@pytest.mark.ffmpeg
@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_reframe_and_cut_are_the_same_frame(tmp_path: Path):
    # cut between two 5 fps samples: the scan says 5.0, the picture changes at 5.033
    src = tmp_path / "box.mp4"
    _box_cut_video(src, cut=5.0333)
    job = Job(source=src, out_dir=tmp_path / "out", clips=Options(count=1, min_len=10, max_len=12),
              render=RenderOptions(layout="follow", encoder="libx264", normalize_audio=False), captions=False)
    clip = json.loads(run(job, log=lambda _m: None).read_text())["clips"][0]
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(tmp_path / "out" / clip["file"]),
                          "-vf", "scale=108:192,format=gray", "-f", "rawvideo", "-"],
                         capture_output=True, check=True).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, 192, 108).astype(float)
    jumps = [i for i in range(1, len(frames)) if np.abs(frames[i] - frames[i - 1]).mean() > 30]
    assert len(jumps) == 1  # was 2: the reframe one frame before the cut, then the cut


@pytest.mark.ffmpeg
@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_refine_uses_the_real_frame_times_on_variable_frame_rate(tmp_path: Path):
    # 60 fps source keeping every 3rd frame plus the two around the cut: the average rate is about
    # 20 fps, but the last old frame is only 1/60 s before the first new one
    cfr = tmp_path / "cfr.mp4"
    _box_cut_video(cfr, cut=301 / 60, fps=60)
    src = tmp_path / "vfr.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(cfr), "-vf",
                    r"select='not(mod(n\,3))+eq(n\,300)+eq(n\,301)'", "-fps_mode", "passthrough",
                    "-an", "-c:v", "libx264", "-preset", "ultrafast", str(src)], check=True)
    exact = scenes.refine(src, 0, 5.0, fps=20.0)
    assert 5.0 < exact < 301 / 60  # between frame 300 (old shot) and 301 (new shot)


def _many_cuts_video(path: Path, period: float = 3.0, seconds: int = 40, fps: int = 30) -> list[float]:
    """1280x720 switching between bars and a brown frame every `period` seconds, one frame before
    the 5 fps grid (half a frame of slack in the offset, so rounding can't push it to the next).
    Returns the first frame of each new shot."""
    graph = (f"[0:v]format=yuv420p[a];[1:v]format=yuv420p[b];"
             f"[a][b]blend=all_expr='if(lt(mod(T+{1.5 / fps:.4f},{2 * period}),{period}),A,B)'")
    subprocess.run(["ffmpeg", "-v", "error", "-y",
                    "-f", "lavfi", "-i", f"testsrc2=s=1280x720:r={fps}:d={seconds}",
                    "-f", "lavfi", "-i", f"color=c=0x604020:s=1280x720:r={fps}:d={seconds}",
                    "-filter_complex", graph, "-c:v", "libx264", "-preset", "ultrafast", "-g", "250",
                    str(path)], check=True)
    return [k * period - 1 / fps for k in range(1, int(seconds / period))]


@pytest.mark.ffmpeg
@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_refine_all_matches_one_at_a_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    src = tmp_path / "cuts.mp4"
    real = _many_cuts_video(src)
    # on the scan's 0.2 s grid like scan returns them, out of order, two far enough apart to get
    # their own input (GROUP_GAP), and one where nothing happens
    found = [round(c * 5) / 5 for c in real]
    asked = [found[5], found[0], found[1], found[2], found[9], 7.6]
    one = [scenes.refine_all(src, 0, [c], 30.0)[0] for c in asked]
    runs: list[list[str]] = []
    real_run = subprocess.run

    def spy(cmd, *a, **k):
        runs.append(cmd)
        return real_run(cmd, *a, **k)

    monkeypatch.setattr(scenes.subprocess, "run", spy)
    together = scenes.refine_all(src, 0, asked, 30.0)
    assert together == one
    assert len(runs) == 1 and runs[0].count("-i") == 3  # 0-3 s, 15 s, 27 s
    assert runs[0].count("-threads") == 3  # the cores are split between the inputs
    # more groups than MAX_INPUTS: more runs, same answers
    runs.clear()
    monkeypatch.setattr(scenes, "MAX_INPUTS", 2)
    assert scenes.refine_all(src, 0, asked, 30.0) == one
    assert [cmd.count("-i") for cmd in runs] == [2, 1]
    assert together[-1] == 7.6  # no cut there, unchanged
    runs.clear()
    scenes.refine_all(src, 0, [found[0]], 30.0)
    assert "-threads" not in runs[0]  # one input keeps ffmpeg's own thread count
    for got, c in zip(together, [real[5], real[0], real[1], real[2], real[9]], strict=False):
        assert got == pytest.approx(round(c * 30) / 30 - 1 / 60, abs=0.002)


def test_refine_all_with_no_cuts_runs_nothing(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(scenes.subprocess, "run", lambda *a, **k: pytest.fail("should not run ffmpeg"))
    assert scenes.refine_all(Path("x.mp4"), 0, [], 30.0) == []


def test_refine_all_keeps_the_times_when_ffmpeg_fails(tmp_path: Path):
    if not shutil.which("ffmpeg"):
        pytest.skip("needs ffmpeg")
    src = tmp_path / "broken.mp4"
    src.write_bytes(b"not a video")
    failed: list[int] = []
    assert scenes.refine_all(src, 0, [1.0, 9.0], 30.0, on_fail=failed.append) == [1.0, 9.0]
    assert failed == [2]  # one run, both cuts in it


def test_refine_all_reports_each_failed_run(monkeypatch: pytest.MonkeyPatch):
    # three groups, two inputs a run: the first run fails, the second works
    calls: list[list[str]] = []

    def run(cmd: list[str], *_a: object, **_k: object) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        if len(calls) == 1:
            return subprocess.CompletedProcess(cmd, 1, "", "")
        # one frame inside 40.0's window (its input starts at 39.8), with a low score
        log = ("[metadata@g0 @ 0x1] frame:0 pts:3 pts_time:0.1\n"
               "[metadata@g0 @ 0x1] lavfi.scene_score=0.01\n")
        return subprocess.CompletedProcess(cmd, 0, "", log)

    monkeypatch.setattr(scenes, "require", lambda name: name)
    monkeypatch.setattr(scenes.subprocess, "run", run)
    monkeypatch.setattr(scenes, "MAX_INPUTS", 2)
    failed: list[int] = []
    got = scenes.refine_all(Path("x.mp4"), 0, [1.0, 1.1, 20.0, 40.0], 30.0, on_fail=failed.append)
    assert len(calls) == 2
    assert failed == [3]  # 1.0 and 1.1 share an input, 20.0 has its own, 40.0 went in the run that worked
    assert got == [1.0, 1.1, 20.0, 40.0]  # nothing scored, so unchanged either way
    assert scenes.refine_all(Path("x.mp4"), 0, [1.0], 30.0) == [1.0]  # no on_fail is fine


@pytest.mark.ffmpeg
@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_a_truncated_file_counts_as_a_failed_refine(tmp_path: Path):
    # a recording that stopped mid-write: ffmpeg exits 0 but nothing decodes after the break
    full = tmp_path / "full.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=640x360:r=30:d=12",
                    "-c:v", "libx264", "-preset", "ultrafast", "-g", "30", "-movflags", "+faststart", str(full)],
                   check=True)
    data = full.read_bytes()
    src = tmp_path / "truncated.mp4"
    src.write_bytes(data[:int(len(data) * 4.0 / 12)])  # the last frame is at about 3.9s
    failed: list[int] = []
    assert scenes.refine_all(src, 0, [2.0, 5.0, 9.0], 30.0, on_fail=failed.append) == [2.0, 5.0, 9.0]
    assert failed == [2]  # 2.0 decoded (a fade, no cut there), 5.0 and 9.0 didn't
    # a window that decoded but has no cut isn't a failure
    failed.clear()
    scenes.refine_all(full, 0, [5.0], 30.0, on_fail=failed.append)
    assert failed == []


@pytest.mark.ffmpeg
@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_failed_refine_is_logged_and_the_clip_still_renders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    src = tmp_path / "cut.mp4"
    _box_cut_video(src)
    real_run = subprocess.run

    def run(cmd, *a, **k):
        if any("metadata@g0" in str(c) for c in cmd):  # only the refine's ffmpeg fails
            return subprocess.CompletedProcess(cmd, 1, "", "Invalid data found when processing input")
        return real_run(cmd, *a, **k)

    monkeypatch.setattr(scenes.subprocess, "run", run)
    lines: list[str] = []
    info = MediaInfo(src, 12, 1280, 720, 30, False, 0)
    out = tmp_path / "out.mp4"
    opts = RenderOptions(layout="follow", encoder="libx264", normalize_audio=False)
    render.render(info, 1.0, 11.0, out, opts, cuts=[5.0], log=lines.append)
    assert lines == ["         couldn't find the exact frames of 1 scene cut, "
                     "the camera may move a few frames off them"]
    assert out.is_file() and out.stat().st_size > 0
    # cuts outside the clip aren't refined, so there's nothing to fail or log
    lines.clear()
    render.render(info, 6.0, 11.0, out, opts, cuts=[5.0], log=lines.append)
    assert lines == []


def _steps(crop: str | None, start: float) -> list[float]:
    """The source times where a follow crop steps (a reframe at a cut), from the x expression
    render() returns: centre_expr writes each step as `gte(t,<clip time>)`."""
    assert crop is not None
    return [round(start + float(t), 3) for t in re.findall(r"gte\(t,([0-9.]+)\)", crop)]


@pytest.mark.ffmpeg
@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_a_cached_follow_run_reframes_on_the_same_cuts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # the cached-run end-to-end test renders with blur, which doesn't use cuts (#254). A follow run
    # from the cache has to reframe at the same source times as the fresh one, without scanning.
    # make_video(cuts=True) has cuts, but its shots keep the focus in the middle, so a follow
    # crop never steps there: the box video jumps from the left to the right at its cut
    src = tmp_path / "box.mp4"
    _box_cut_video(src, cut=5.0333)  # 12s, cut between two 5 fps samples
    calls: list[tuple[float, float, list[float], str | None]] = []
    real = pipeline.render

    def spy(info: MediaInfo, start: float, end: float, *a: object, **k: object) -> str | None:
        crop = real(info, start, end, *a, **k)  # type: ignore[arg-type]
        calls.append((start, end, list(k.get("cuts", ())), crop))  # type: ignore[call-overload]
        return crop

    monkeypatch.setattr(pipeline, "render", spy)
    scans: list[Path] = []
    real_scan = scenes.scan
    monkeypatch.setattr(scenes, "scan", lambda path, *a, **k: scans.append(path) or real_scan(path, *a, **k))

    def follow_run(out: str) -> Path:
        job = Job(source=src, out_dir=tmp_path / out, clips=Options(count=1, min_len=10, max_len=12),
                  render=RenderOptions(layout="follow", encoder="libx264", normalize_audio=False), captions=False)
        return run(job, log=lambda _m: None)

    follow_run("fresh")
    assert len(scans) == 1
    cuts = cache.AnalysisCache(src).get_cuts(scenes.THRESHOLD, scenes.FPS)
    assert cuts == [5.0]  # as the scan found it, on its 0.2s grid
    cached = follow_run("cached")
    assert len(scans) == 1  # the second run's cuts came from the cache

    (s1, e1, cuts1, crop1), (s2, e2, cuts2, crop2) = calls
    assert cuts1 == cuts2 == cuts
    # while #152 is open a cached run can pick a range a little off the fresh one, so the reframes
    # are compared on the source's clock
    assert clip_cuts(cuts, s1, e1) and clip_cuts(cuts, s2, e2)
    steps = _steps(crop1, s1)
    assert steps == _steps(crop2, s2)
    # one step, on the cut moved onto its real frame: between frame 150 (old shot, 5.0s) and 151
    assert len(steps) == 1 and 5.0 < steps[0] < 151 / 30

    # and a re-render of the cached run reads them from the cache too, and reframes there again
    calls.clear()
    # a range of its own around the cut, so this doesn't depend on what the picker chose
    rerender_clip(cached, 1, 1.0, 11.0, log=lambda _m: None)
    assert calls[0][2] == cuts
    assert _steps(calls[0][3], 1.0) == steps
    assert len(scans) == 1
