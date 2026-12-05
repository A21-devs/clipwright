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
