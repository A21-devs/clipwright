import io
import sys

import pytest

from clipwright import cli
from clipwright.progressbar import Bar, format_eta, render_line


class Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


def last_line(out: io.StringIO) -> str:
    return out.getvalue().split("\r")[-1].rstrip()


def test_format_eta():
    assert format_eta(4.4) == "4s"
    assert format_eta(-2) == "0s"
    assert format_eta(65) == "1m05s"
    assert format_eta(3 * 3600 + 7 * 60) == "3h07m"


def test_render_line():
    assert render_line("scenes", 0.5, None) == "scenes     [############------------]  50%"
    assert render_line("render", 1.3, 12).endswith("[########################] 100%  ~12s left")


def test_eta_comes_from_the_stage_speed_after_the_first_report():
    out, clock = io.StringIO(), Clock()
    bar = Bar(out, clock)
    bar.progress("transcribe", 0.0)
    clock.t += 30          # model load: not part of the speed
    bar.progress("transcribe", 0.1)
    clock.t += 10          # 10% more took 10s
    bar.progress("transcribe", 0.2)
    # 0.1 -> 0.2 took 10s, so the other 0.8 is about 80s; the 30s before 0.1 doesn't count
    assert last_line(out) == "transcribe [####--------------------]  20%  ~1m20s left"


def test_no_eta_too_early_and_a_new_stage_starts_over():
    out, clock = io.StringIO(), Clock()
    bar = Bar(out, clock)
    bar.progress("scenes", 0.5)
    assert "left" not in last_line(out)  # nothing to go on yet
    clock.t += 5
    bar.progress("scenes", 1.0)
    clock.t += 1
    bar.progress("render", 0.0)
    assert last_line(out) == "render     [------------------------]   0%"


def test_redraws_are_throttled_but_the_end_of_a_stage_always_shows():
    out, clock = io.StringIO(), Clock()
    bar = Bar(out, clock)
    for i in range(1, 50):
        bar.progress("transcribe", i / 100)  # all at the same instant
    assert out.getvalue().count("\r") == 1
    bar.progress("transcribe", 1.0)
    assert out.getvalue().count("\r") == 2
    assert "100%" in last_line(out)


def test_done_clears_the_line():
    out, clock = io.StringIO(), Clock()
    bar = Bar(out, clock)
    bar.progress("render", 0.5)
    bar.progress("done", 1.0)
    assert last_line(out) == ""
    assert out.getvalue().endswith("\r")


def test_log_lines_go_above_the_bar():
    out, clock = io.StringIO(), Clock()
    bar = Bar(out, clock)
    printed: list[str] = []

    def log(msg: str) -> None:
        printed.append(msg)
        out.write(msg + "\n")

    wrapped = bar.wrap_log(log)
    wrapped("before any progress")
    bar.progress("render", 0.25)
    wrapped("[1/2] rendered")
    assert printed == ["before any progress", "[1/2] rendered"]
    text = out.getvalue()
    # the bar was blanked before the log line and drawn again after it
    blank = "\r" + " " * len(render_line("render", 0.25, None)) + "\r"
    assert blank + "[1/2] rendered\n" in text
    assert text.endswith(render_line("render", 0.25, None))


def test_bar_only_on_a_terminal(monkeypatch: pytest.MonkeyPatch):
    args = cli.build_parser().parse_args(["video.mp4"])

    class Tty(io.StringIO):
        def isatty(self) -> bool:
            return True

    monkeypatch.setattr(sys, "stderr", io.StringIO())
    assert cli.progress_bar(args) is None
    monkeypatch.setattr(sys, "stderr", Tty())
    assert cli.progress_bar(args) is not None
    args = cli.build_parser().parse_args(["video.mp4", "--no-progress"])
    assert cli.progress_bar(args) is None


def test_a_failed_download_prints_its_error_on_a_clean_line(monkeypatch: pytest.MonkeyPatch, tmp_path):
    from clipwright import download

    class Tty(io.StringIO):
        def isatty(self) -> bool:
            return True

    err = Tty()
    monkeypatch.setattr(sys, "stderr", err)
    monkeypatch.setattr(download, "available", lambda: True)

    def fail(_url, _folder, log=print, on_progress=None, subtitles=None):
        on_progress(0.4)
        raise download.DownloadError("HTTP Error 403: Forbidden")

    monkeypatch.setattr(download, "download", fail)
    assert cli.main(["https://example.com/v", "--no-captions", "--downloads", str(tmp_path)]) == 4
    # the bar was drawn, then blanked, then the error went on a line of its own
    assert err.getvalue().split("\r")[-1] == "error: HTTP Error 403: Forbidden\n"


def test_a_failed_last_video_in_a_folder_leaves_no_bar_behind(monkeypatch: pytest.MonkeyPatch, tmp_path):
    class Tty(io.StringIO):
        def isatty(self) -> bool:
            return True

    (tmp_path / "a.mp4").write_bytes(b"x")
    err = Tty()
    monkeypatch.setattr(sys, "stderr", err)

    def fail(_job, log=print, progress=None):
        progress("render", 0.4)
        raise RuntimeError("ffmpeg failed for a_clip01.mp4")

    monkeypatch.setattr(cli, "run", fail)
    assert cli.main([str(tmp_path), "--no-captions", "--json"]) == 1
    assert err.getvalue().endswith("0 done, 0 skipped, 1 failed\n")
