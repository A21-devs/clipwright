import shutil
from pathlib import Path

import pytest

from clipwright.cli import main
from clipwright.pipeline import remove_stale_clips


@pytest.mark.parametrize("args", [["-n", "0"], ["-n", "-3"], ["--min", "0"], ["--min", "30", "--max", "20"]])
def test_bad_numbers_are_rejected(tmp_path: Path, args: list[str], capsys):
    video = tmp_path / "v.mp4"
    video.write_bytes(b"not really a video")
    assert main([str(video), *args]) == 2
    assert "error:" in capsys.readouterr().err


def test_missing_file(tmp_path: Path):
    assert main([str(tmp_path / "nope.mp4")]) == 2


def test_stale_clips_removed_but_nothing_else(tmp_path: Path):
    for name in ["vod_clip01.mp4", "vod_clip01.ass", "vod_clip02.mp4", "vod_clip05.mp4", "vod_clip05.ass",
                 "vod_clip05.srt", "vod_clip05_edit.mp4", "other_clip09.mp4", "notes.txt"]:
        (tmp_path / name).write_text("x")
    assert remove_stale_clips(tmp_path, "vod", keep=2) == 3
    left = sorted(p.name for p in tmp_path.iterdir())
    assert left == ["notes.txt", "other_clip09.mp4", "vod_clip01.ass", "vod_clip01.mp4", "vod_clip02.mp4",
                    "vod_clip05_edit.mp4"]


def test_serve_rejects_bad_port(capsys):
    assert main(["serve", "--port", "70000"]) == 2
    assert "--port" in capsys.readouterr().err


def test_missing_srt_is_rejected(tmp_path: Path, capsys):
    video = tmp_path / "v.mp4"
    video.write_bytes(b"not really a video")
    assert main([str(video), "--srt", str(tmp_path / "nope.srt")]) == 2
    assert "nope.srt" in capsys.readouterr().err


def test_platform_max_over_limit(tmp_path: Path, capsys):
    video = tmp_path / "v.mp4"
    video.write_bytes(b"not really a video")
    assert main([str(video), "--platform", "shorts", "--max", "90"]) == 2
    assert "at most 60s" in capsys.readouterr().err


def test_no_cache_flag_reaches_the_job(tmp_path: Path):
    from clipwright.cli import build_parser, check_job_args, job_from_args

    video = tmp_path / "v.mp4"
    for argv, expected in ([[str(video)], True], [[str(video), "--no-cache"], False]):
        args = build_parser().parse_args(argv)
        assert check_job_args(args) is None
        assert job_from_args(args, video, None, None).cache is expected


def test_explain_flag_reaches_the_job(tmp_path: Path):
    from clipwright.cli import build_parser, check_job_args, job_from_args

    video = tmp_path / "v.mp4"
    for argv, expected in ([[str(video)], False], [[str(video), "--explain"], True]):
        args = build_parser().parse_args(argv)
        assert check_job_args(args) is None
        assert job_from_args(args, video, None, None).explain is expected


def test_keywords_flag(tmp_path: Path, capsys):
    from clipwright.cli import build_parser, check_job_args, job_from_args

    video = tmp_path / "v.mp4"
    args = build_parser().parse_args([str(video), "--keywords", "Clutch, no way!,clutch"])
    assert check_job_args(args) is None
    assert job_from_args(args, video, None, None).keywords == ["clutch", "no way"]
    args = build_parser().parse_args([str(video)])
    assert check_job_args(args) is None and job_from_args(args, video, None, None).keywords == []

    video.write_bytes(b"not really a video")
    assert main([str(video), "--keywords", " , !"]) == 2
    assert "at least one word" in capsys.readouterr().err
    assert main([str(video), "--keywords", "clutch", "--no-captions"]) == 2
    assert "--no-captions" in capsys.readouterr().err


def test_keywords_short_prefix_is_an_error(tmp_path: Path, capsys):
    video = tmp_path / "v.mp4"
    video.write_bytes(b"not really a video")
    assert main([str(video), "--keywords", "win*, t*"]) == 2
    err = capsys.readouterr().err
    assert '--keywords: "t*" would match too many words' in err and "Traceback" not in err


OFFLINE = ("whisper small isn't downloaded yet and HF_HUB_OFFLINE is set, so it can't be fetched. "
           "Run once without HF_HUB_OFFLINE to download it.")


def test_a_failed_run_prints_an_error_line_not_a_traceback(tmp_path: Path, capsys, monkeypatch):
    import clipwright.cli as cli

    video = tmp_path / "v.mp4"
    video.write_bytes(b"not really a video")

    def offline(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise RuntimeError(OFFLINE)

    monkeypatch.delenv(cli.DEBUG_ENV, raising=False)
    monkeypatch.setattr(cli, "run", offline)
    assert main([str(video), "--no-progress"]) == 1
    err = capsys.readouterr().err
    assert f"error: {OFFLINE}" in err and "Traceback" not in err
    assert cli.DEBUG_ENV in err  # says how to get the traceback

    # with the debug switch the real exception comes out, for a bug report
    monkeypatch.setenv(cli.DEBUG_ENV, "1")
    with pytest.raises(RuntimeError, match="HF_HUB_OFFLINE"):
        main([str(video), "--no-progress"])


def test_a_bug_is_not_turned_into_an_error_line(tmp_path: Path, monkeypatch):
    import clipwright.cli as cli

    video = tmp_path / "v.mp4"
    video.write_bytes(b"not really a video")

    def bug(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise KeyError("clips")

    monkeypatch.delenv(cli.DEBUG_ENV, raising=False)
    monkeypatch.setattr(cli, "run", bug)
    with pytest.raises(KeyError):
        main([str(video), "--no-progress"])


def test_describe_keeps_multi_line_messages_and_subprocess_stderr():
    import subprocess

    from clipwright.cli import describe

    tail = "ffmpeg failed for a.mp4:\nline 1\nline 2"
    assert describe(RuntimeError(tail)) == tail
    assert describe(OSError()) == "OSError"
    e = subprocess.CalledProcessError(1, [r"C:\tools\ffmpeg\bin\ffprobe.EXE", "-v", "error", "x.mp4"],
                                      stderr="a\nb\nx.mp4: Invalid data found\n")
    assert describe(e) == "ffprobe failed (exit 1)\na\nb\nx.mp4: Invalid data found"
    assert describe(subprocess.CalledProcessError(2, ["ffprobe"], stderr=b"bad\n")) == "ffprobe failed (exit 2)\nbad"
    assert describe(subprocess.CalledProcessError(1, "ffmpeg -i x.mp4")) == "ffmpeg failed (exit 1)"
    assert describe(subprocess.CalledProcessError(1, [])) == "a command failed (exit 1)"


@pytest.mark.ffmpeg
@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_a_failed_encode_shows_the_ffmpeg_tail(tmp_path: Path, capsys, monkeypatch):
    from conftest import make_video

    import clipwright.cli as cli
    from clipwright import render

    video = tmp_path / "v.mp4"
    make_video(video, duration=30)
    real = render.build_command

    def broken(*args, **kwargs):  # type: ignore[no-untyped-def]
        cmd = real(*args, **kwargs)
        return [*cmd[:-1], "-c:v", "no_such_encoder", cmd[-1]]

    monkeypatch.delenv(cli.DEBUG_ENV, raising=False)
    monkeypatch.setattr(render, "build_command", broken)
    assert main([str(video), "-n", "1", "--min", "10", "--max", "12", "--no-captions", "--no-progress",
                 "-o", str(tmp_path / "out")]) == 1
    err = capsys.readouterr().err
    assert "error: ffmpeg failed for v_clip01" in err and "no_such_encoder" in err
    assert "Traceback" not in err


def test_ctrl_c_prints_one_line_and_exits_130(tmp_path: Path, capsys, monkeypatch):
    import clipwright.cli as cli

    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")

    def interrupted(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "run", interrupted)
    assert main([str(video), "--no-progress"]) == cli.STOPPED == 130
    assert capsys.readouterr().err == "stopped, no clips were written\n"
    # a finished run's manifest is only written at the end, so its clips are still there
    out = tmp_path / "v_shorts"
    out.mkdir()
    (out / "manifest.json").write_text("{}")
    assert main([str(video), "--no-progress"]) == 130
    assert capsys.readouterr().err == f"stopped, {out} still has the clips of the last finished run\n"
    assert main([str(video), "--no-progress", "-o", str(tmp_path / "elsewhere")]) == 130
    assert capsys.readouterr().err == "stopped, no clips were written\n"


def test_hook_without_captions_warns_before_the_run(tmp_path: Path, capsys, monkeypatch):
    # #261: --copy can't be used with --no-captions, so a --hook has no title to show
    import clipwright.cli as cli

    video = tmp_path / "v.mp4"
    video.write_bytes(b"not really a video")
    seen: list[tuple[str, str]] = []

    def fake_run(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        printed = capsys.readouterr()  # what was printed before the analysis started
        seen.append((printed.out, printed.err))
        raise RuntimeError("stop here")

    monkeypatch.setattr(cli, "run", fake_run)
    assert main([str(video), "--hook", "--no-captions", "--no-progress"]) == 1
    out, err = seen[-1]
    assert out.count("warning: --hook") == 1 and "no hook" in out and "warning:" not in err
    # with --json stdout is only the summary, so the warning goes with the log to stderr
    assert main([str(video), "--hook", "--no-captions", "--no-progress", "--json"]) == 1
    out, err = seen[-1]
    assert "warning:" not in out and err.count("warning: --hook") == 1
    # nothing to say with captions on, or without --hook
    for argv in ([str(video), "--hook", "--no-progress"], [str(video), "--no-captions", "--no-progress"]):
        assert main(argv) == 1
        assert "warning:" not in "".join(seen[-1])


def test_hook_without_captions_warns_once_for_a_folder(tmp_path: Path, capsys):
    from clipwright.cli import build_parser, job_warnings

    args = build_parser().parse_args([str(tmp_path), "--hook", "--no-captions"])
    assert len(job_warnings(args)) == 1
    # a folder with no videos stops after the checks, with the warning already printed once
    assert main([str(tmp_path), "--hook", "--no-captions", "--no-progress"]) == 2
    out = capsys.readouterr()
    assert out.out.count("warning: --hook") == 1 and "no videos" in out.err


def test_out_that_is_a_file_is_refused_before_the_run(tmp_path: Path, capsys, monkeypatch):
    import clipwright.cli as cli

    video = tmp_path / "v.mp4"
    video.write_bytes(b"not really a video")
    out = tmp_path / "fake.mp4"
    out.write_bytes(b"x")
    monkeypatch.setattr(cli, "run", lambda *a, **k: pytest.fail("the run started"))
    assert main([str(video), "--no-captions", "-o", str(out)]) == 2
    assert capsys.readouterr().err.strip() == f"error: -o {out} is a file, not a folder"
    # a folder run and watch take the same check
    assert main([str(tmp_path), "--no-captions", "-o", str(out)]) == 2
    assert "is a file, not a folder" in capsys.readouterr().err
    assert main(["watch", str(tmp_path), "--no-captions", "-o", str(out)]) == 2
    assert "is a file, not a folder" in capsys.readouterr().err
