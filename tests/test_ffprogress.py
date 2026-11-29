import shutil
from pathlib import Path

import pytest

from clipwright import ffprogress, scenes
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


@needs_ffmpeg
def test_detect_cuts_reports_progress(tmp_path: Path):
    import subprocess

    video = tmp_path / "cuts.mp4"
    # white, black, white: two hard cuts at 2s and 4s
    subprocess.run([shutil.which("ffmpeg") or "ffmpeg", "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", "color=white:size=160x90:rate=25:duration=2",
                    "-f", "lavfi", "-i", "color=black:size=160x90:rate=25:duration=2",
                    "-f", "lavfi", "-i", "color=white:size=160x90:rate=25:duration=2",
                    "-filter_complex", "[0][1][2]concat=n=3:v=1:a=0", "-c:v", "libx264", str(video)],
                   check=True)
    seen: list[float] = []
    cuts = scenes.detect_cuts(video, duration=6.0, on_progress=seen.append)
    assert [round(c) for c in cuts] == [2, 4]
    assert seen and seen[-1] == 1.0
    # and without a duration it still works, just quietly
    assert [round(c) for c in scenes.detect_cuts(video, on_progress=seen.append)] == [2, 4]


@needs_ffmpeg
def test_run_keeps_only_the_wanted_lines_but_the_tail_on_failure():
    ffmpeg = shutil.which("ffmpeg") or "ffmpeg"
    ok = [ffmpeg, "-hide_banner", "-f", "lavfi", "-i", "testsrc=size=160x90:rate=25:duration=1",
          "-vf", "showinfo", "-f", "null", "-"]
    proc = ffprogress.run(ok, 1.0, keep=lambda line: "Parsed_showinfo" in line and " n:" in line)
    assert proc.returncode == 0
    lines = proc.stderr.splitlines()
    assert len(lines) == 25 and all("Parsed_showinfo" in line for line in lines)

    bad = [ffmpeg, "-hide_banner", "-i", "does-not-exist.mp4", "-f", "null", "-"]
    proc = ffprogress.run(bad, 1.0, lambda _f: None, keep=lambda _line: False)
    assert proc.returncode != 0
    assert "does-not-exist.mp4" in proc.stderr  # from the tail
