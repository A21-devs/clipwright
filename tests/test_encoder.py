"""--encoder: only the encoders the command builder knows, and a forced NVENC is tested before the
analysis instead of failing at the first clip (#257)."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from clipwright import cli, render
from clipwright.probe import ToolMissing

OLD_DRIVER = """\
[h264_nvenc @ 0000017f02a9c940] Driver does not support the required nvenc API version. Required: 13.1 Found: 13.0
[h264_nvenc @ 0000017f02a9c940] The minimum required Nvidia driver for nvenc is 610.00 or newer
[vost#0:0/h264_nvenc @ 0000017f02a9c6c0] [enc:h264_nvenc @ 0000017f029c7c00] Error while opening encoder - maybe incorrect parameters such as bit_rate, rate, width or height.
[vf#0:0 @ 0000017f04a9cb00] Error sending frames to consumers: Function not implemented
[out#0/null @ 0000017f02a6e4c0] Nothing was written into output file, because at least one of its streams received no packets.
"""


@pytest.fixture(autouse=True)
def fresh_cache() -> Iterator[None]:
    render.encoder_error.cache_clear()
    yield
    render.encoder_error.cache_clear()


def _ffmpeg_says(monkeypatch: pytest.MonkeyPatch, code: int, stderr: str, listed: bool = True) -> list[list[str]]:
    runs: list[list[str]] = []

    def fake(cmd: list[str], *a: Any, **k: Any) -> subprocess.CompletedProcess[str]:
        runs.append(cmd)
        return subprocess.CompletedProcess(cmd, code, "", stderr)

    monkeypatch.setattr(render, "has_encoder", lambda _name: listed)
    monkeypatch.setattr(render, "require", lambda _tool: "ffmpeg")
    monkeypatch.setattr(render.subprocess, "run", fake)
    return runs


def test_encoder_error_keeps_the_encoders_own_lines(monkeypatch: pytest.MonkeyPatch):
    _ffmpeg_says(monkeypatch, 127, OLD_DRIVER)
    assert render.encoder_error("h264_nvenc") == (
        "Driver does not support the required nvenc API version. Required: 13.1 Found: 13.0 "
        "The minimum required Nvidia driver for nvenc is 610.00 or newer")
    assert not render.encoder_works("h264_nvenc")


def test_encoder_error_without_lines_of_its_own(monkeypatch: pytest.MonkeyPatch):
    _ffmpeg_says(monkeypatch, 1, "Unknown encoder 'x'\n\n")
    assert render.encoder_error("h264_nvenc") == "Unknown encoder 'x'"
    render.encoder_error.cache_clear()
    _ffmpeg_says(monkeypatch, 69, "")
    assert render.encoder_error("h264_nvenc") == "ffmpeg exited with 69"


def test_encoder_error_when_it_works_or_isnt_built_in(monkeypatch: pytest.MonkeyPatch):
    runs = _ffmpeg_says(monkeypatch, 0, "")
    assert render.encoder_error("h264_nvenc") is None and render.encoder_works("h264_nvenc")
    assert render.encoder_error("h264_nvenc") is None
    assert len(runs) == 1  # tested once per process
    render.encoder_error.cache_clear()
    runs = _ffmpeg_says(monkeypatch, 0, "", listed=False)
    assert render.encoder_error("h264_nvenc") == "this ffmpeg has no h264_nvenc encoder"
    assert runs == []


@pytest.fixture
def runs(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    jobs: list[Any] = []

    def run(job: Any, log: Any = print, progress: Any = None) -> Path:
        jobs.append(job)
        out = job.out_dir or job.source.with_name(f"{job.source.stem}_shorts")
        out.mkdir(parents=True, exist_ok=True)
        (out / "manifest.json").write_text(json.dumps({"source": str(job.source), "clips": []}))
        return out / "manifest.json"

    monkeypatch.setattr(cli, "run", run)
    return jobs


@pytest.fixture
def video(tmp_path: Path) -> Path:
    v = tmp_path / "v.mp4"
    v.write_bytes(b"x")
    return v


@pytest.mark.parametrize("name", ["bogus", "nvenc", "h264_nvec", "hevc_nvenc"])
def test_unknown_encoders_are_refused(video: Path, runs: list[Any], name: str, capsys: pytest.CaptureFixture[str]):
    with pytest.raises(SystemExit) as e:
        cli.main([str(video), "--no-captions", "--encoder", name])
    assert e.value.code == 2
    assert f"argument --encoder: invalid choice: '{name}'" in capsys.readouterr().err
    assert runs == []


def test_a_forced_nvenc_that_cant_run_stops_before_the_analysis(video: Path, runs: list[Any],
                                                               monkeypatch: pytest.MonkeyPatch,
                                                               capsys: pytest.CaptureFixture[str]):
    monkeypatch.setattr(render, "encoder_error", lambda _name: "No capable devices found")
    assert cli.main([str(video), "--no-captions", "--no-progress", "--encoder", "h264_nvenc"]) == 2
    assert capsys.readouterr().err == ("error: --encoder h264_nvenc doesn't run on this machine (No capable devices "
                                       "found). Use --encoder auto or libx264\n")
    assert runs == []


def test_a_forced_nvenc_that_runs_is_used(video: Path, runs: list[Any], monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(render, "encoder_error", lambda _name: None)
    assert cli.main([str(video), "--no-captions", "--no-progress", "--encoder", "h264_nvenc"]) == 0
    assert runs[0].render.encoder == "h264_nvenc"


@pytest.mark.parametrize("name", ["auto", "libx264"])
def test_other_encoders_arent_test_encoded_up_front(video: Path, runs: list[Any], monkeypatch: pytest.MonkeyPatch,
                                                    name: str):
    monkeypatch.setattr(render, "encoder_error", lambda _name: pytest.fail("tested before the run"))
    assert cli.main([str(video), "--no-captions", "--no-progress", "--encoder", name]) == 0
    assert runs[0].render.encoder == name


def test_no_ffmpeg_leaves_it_to_the_run(video: Path, runs: list[Any], monkeypatch: pytest.MonkeyPatch):
    def missing(_name: str) -> str | None:
        raise ToolMissing("ffmpeg not found")

    monkeypatch.setattr(render, "encoder_error", missing)
    assert cli.main([str(video), "--no-captions", "--no-progress", "--encoder", "h264_nvenc"]) == 0
    assert len(runs) == 1
