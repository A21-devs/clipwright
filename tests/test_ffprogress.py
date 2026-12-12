import shutil
from pathlib import Path

import pytest

from clipwright import ffprogress
from clipwright.ffprogress import fractions, parse_out_time

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def test_parse_out_time():
    assert parse_out_time("out_time_us=2500000\n") == 2.5
    # older ffmpeg names it _ms but it's microseconds too
    assert parse_out_time("out_time_ms=1000000") == 1.0
    assert parse_out_time("out_time_us=N/A") is None
    assert parse_out_time("out_time=00:00:02.500000") is None
    assert parse_out_time("frame=12") is None
    # a negative start time (edit lists) shows up before the first real frame
    assert parse_out_time("out_time_us=-23220") == 0.0


def test_fractions_one_per_block_rising_and_clamped():
    lines = [
        "frame=1", "out_time_us=N/A", "progress=continue",         # nothing yet
        "out_time_us=2000000", "progress=continue",                # 0.2
        "out_time_us=2000000", "progress=continue",                # same, skipped
        "out_time_us=5000000", "out_time_ms=5000000", "progress=continue",  # 0.5 once
        "out_time_us=10400000", "progress=end",                    # past the end, clamped
    ]
    assert list(fractions(lines, 10.0)) == [0.2, 0.5, 1.0]


def test_fractions_without_a_duration_reports_nothing():
    assert list(fractions(["out_time_us=1000000", "progress=continue"], 0.0)) == []


@needs_ffmpeg
def test_run_reports_progress_and_keeps_stderr():
    seen: list[float] = []
    cmd = [shutil.which("ffmpeg") or "ffmpeg", "-hide_banner", "-f", "lavfi", "-i",
           "testsrc=size=160x90:rate=25:duration=4", "-vf", "showinfo", "-f", "null", "-"]
    proc = ffprogress.run(cmd, 4.0, seen.append)
    assert proc.returncode == 0
    assert "Parsed_showinfo" in proc.stderr  # stderr still comes back whole
    assert seen and seen[-1] == 1.0
    assert seen == sorted(seen)


@needs_ffmpeg
def test_run_kills_ffmpeg_when_the_callback_raises():
    cmd = [shutil.which("ffmpeg") or "ffmpeg", "-hide_banner", "-re", "-f", "lavfi", "-i",
           "testsrc=size=160x90:rate=25:duration=60", "-f", "null", "-"]

    def stop(_f: float) -> None:
        raise KeyboardInterrupt

    # -re makes this take a minute if it isn't killed
    with pytest.raises(KeyboardInterrupt):
        ffprogress.run(cmd, 60.0, stop)


@needs_ffmpeg
def test_run_passes_the_exit_code_through():
    cmd = [shutil.which("ffmpeg") or "ffmpeg", "-hide_banner", "-i", "does-not-exist.mp4", "-f", "null", "-"]
    proc = ffprogress.run(cmd, 1.0, lambda _f: None)
    assert proc.returncode != 0
    assert "does-not-exist.mp4" in proc.stderr


def test_clip_share_spreads_each_clip_over_its_part_of_render():
    from clipwright.pipeline import _clip_share

    seen: list[tuple[str, float]] = []
    second_of_four = _clip_share(lambda s, f: seen.append((s, f)), 1, 4)
    for f in (0.0, 0.5, 1.0):
        second_of_four(f)
    assert seen == [("render", 0.25), ("render", 0.375), ("render", 0.5)]


@needs_ffmpeg
def test_render_reports_progress_against_the_kept_length(tmp_path: Path):
    from conftest import make_video

    from clipwright.probe import probe
    from clipwright.render import RenderOptions, render

    src = tmp_path / "src.mp4"
    make_video(src, duration=20)
    info = probe(src)
    seen: list[float] = []
    # 12s of range but only 6s kept (clip-relative ranges): the fraction is measured against 6s
    render(info, 2.0, 14.0, tmp_path / "out.mp4", RenderOptions(encoder="libx264"), workdir=tmp_path,
           keep=[(0.0, 3.0), (9.0, 12.0)], on_progress=seen.append)
    assert seen and seen == sorted(seen)
    assert seen[-1] > 0.95
    assert abs(probe(tmp_path / "out.mp4").duration - 6.0) < 0.2


@needs_ffmpeg
def test_render_progress_moves_during_the_loudness_passes(tmp_path: Path):
    from conftest import make_video

    from clipwright import render as r
    from clipwright.probe import probe

    src = tmp_path / "src.mp4"
    make_video(src, duration=60)
    info = probe(src)
    passes: list[list[float]] = []
    real = r.measure

    def counted(*args, **kwargs):  # type: ignore[no-untyped-def]
        passes.append([])
        inner = kwargs.get("on_progress")
        kwargs["on_progress"] = lambda f: (passes[-1].append(f), inner and inner(f))
        return real(*args, **kwargs)

    seen: list[float] = []
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(r, "measure", counted)
        r.render(info, 35.0, 60.0, tmp_path / "out.mp4", r.RenderOptions(encoder="libx264"), workdir=tmp_path,
                 on_progress=seen.append)
    assert passes and all(p for p in passes), "a measure pass reported nothing"
    assert seen == sorted(seen) and seen[-1] > 0.95
    # the passes fill the first GAIN_SHARE, the encode the rest
    gain_part = [f for f in seen if f <= r.GAIN_SHARE]
    assert len(gain_part) >= len(passes) and gain_part[-1] == pytest.approx(r.GAIN_SHARE)
    assert any(r.GAIN_SHARE < f < 1 for f in seen)


def test_fit_gain_slots_end_at_one_when_it_converges_early(monkeypatch):
    from clipwright import render as r
    from clipwright.probe import MediaInfo

    results = iter([-20.0, -14.2])  # converges on the first correction
    def fake(info, start, end, chain=None, on_progress=None):  # type: ignore[no-untyped-def]
        if on_progress:
            on_progress(0.5)
            on_progress(1.0)
        return next(results)

    monkeypatch.setattr(r, "measure", fake)
    seen: list[float] = []
    info = MediaInfo.__new__(MediaInfo)
    assert r.fit_gain(info, 0.0, 10.0, seen.append) == 6.0
    # pass 1 is the first fifth, the correction the second, then it jumps to the end
    assert seen == pytest.approx([0.1, 0.2, 0.3, 0.4, 1.0])


def test_frame_progress_reports_in_steps_up_to_one():
    from clipwright.motion import frame_progress

    assert frame_progress(None, 100) is None
    assert frame_progress(lambda f: None, 0) is None
    seen: list[float] = []
    report = frame_progress(seen.append, 1000)
    assert report is not None
    for n in range(1, 1011):  # ffmpeg can hand over a few frames more than duration * fps
        report(n)
    assert len(seen) == 202 and seen == sorted(seen) and seen[-1] == 1.0


@needs_ffmpeg
@pytest.mark.parametrize("layout", ["follow", "speaker"])
def test_render_progress_moves_during_the_crop_analysis(tmp_path: Path, layout: str):
    from conftest import make_video

    from clipwright import render as r
    from clipwright import speaker
    from clipwright.probe import probe

    src = tmp_path / "src.mp4"
    make_video(src, duration=30)
    info = probe(src)
    seen: list[float] = []
    with pytest.MonkeyPatch.context() as mp:
        # no OpenCV needed: a detector that finds nothing
        real_faces = speaker.read_faces
        mp.setattr(speaker, "read_faces", lambda *a, **k: real_faces(*a, detect=lambda g: [], **k))
        r.render(info, 5.0, 25.0, tmp_path / "out.mp4", r.RenderOptions(encoder="libx264", layout=layout),
                 workdir=tmp_path, on_progress=seen.append)
    share = r.ANALYSIS_SHARE[layout]
    gain_end = r.GAIN_SHARE * (1 - share)
    assert seen == sorted(seen) and seen[-1] > 0.95
    during = [f for f in seen if gain_end < f < gain_end + share]
    # 20s at 5 fps is 100 frames, reported every frame (step 1 under 200 expected)
    assert len(during) > 50
    assert any(f == pytest.approx(gain_end + share) for f in seen)
    assert any(gain_end + share < f < 1 for f in seen)


@needs_ffmpeg
def test_no_analysis_share_when_the_source_is_too_narrow_to_pan(tmp_path: Path):
    import subprocess

    from clipwright import render as r
    from clipwright.probe import probe

    src = tmp_path / "tall.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=360x640:r=30:d=12",
                    "-f", "lavfi", "-i", "sine=f=440:d=12", "-shortest", "-c:v", "libx264", "-preset", "ultrafast",
                    str(src)], check=True)
    info = probe(src)
    assert not r.pans(info)
    seen: list[float] = []
    r.render(info, 1.0, 11.0, tmp_path / "out.mp4", r.RenderOptions(encoder="libx264", layout="speaker"),
             workdir=tmp_path, on_progress=seen.append)
    # the passes get all of GAIN_SHARE like any other layout: with the speaker share reserved
    # they'd stop at GAIN_SHARE * 0.75 and the bar would jump over the share
    assert max(f for f in seen if f <= r.GAIN_SHARE) == pytest.approx(r.GAIN_SHARE)
    assert seen == sorted(seen) and seen[-1] > 0.95
