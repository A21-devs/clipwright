"""`clipwright FOLDER`, --json, and the post .txt written next to clips with --copy."""

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from conftest import make_video

from clipwright import cli, copywriting, pipeline
from clipwright.copywriting import PostCopy


def test_post_text_is_ready_to_paste():
    post = {"title": "He beat the boss", "description": "Two hours in.", "hashtags": ["gaming", "eldenring"]}
    assert pipeline.post_text(post) == "He beat the boss\n\nTwo hours in.\n\n#gaming #eldenring\n"
    assert pipeline.post_text({"title": "Only a title", "description": "", "hashtags": []}) == "Only a title\n"


def test_stale_post_files_are_removed(tmp_path: Path):
    for name in ["v_clip01.txt", "v_clip03.txt", "notes.txt"]:
        (tmp_path / name).write_text("x")
    assert pipeline.remove_stale_clips(tmp_path, "v", keep=2) == 1
    assert sorted(p.name for p in tmp_path.iterdir()) == ["notes.txt", "v_clip01.txt"]


def fake_run(calls: list[Path], fail: set[str] = frozenset()):  # type: ignore[assignment]
    def run(job: pipeline.Job, log: Any = print, progress: Any = None) -> Path:
        calls.append(job.source)
        if job.source.name in fail:
            raise RuntimeError("no clips found, is the video shorter than --min?")
        assert job.out_dir is not None
        job.out_dir.mkdir(parents=True, exist_ok=True)
        manifest = job.out_dir / "manifest.json"
        manifest.write_text(json.dumps({"source": str(job.source.resolve()), "clips": []}), encoding="utf-8")
        return manifest
    return run


def test_folder_clips_every_video_and_skips_done_ones(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                      capsys: pytest.CaptureFixture[str]):
    for name in ["a.mp4", "b.mkv", "c.mp4", "notes.txt", "d.mp4.part"]:
        (tmp_path / name).write_bytes(b"x")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "e.mp4").write_bytes(b"x")
    calls: list[Path] = []
    monkeypatch.setattr(cli, "run", fake_run(calls, fail={"b.mkv"}))
    # c already has clips from an earlier run
    done = tmp_path / "c_shorts"
    done.mkdir()
    (done / "manifest.json").write_text(json.dumps({"source": str((tmp_path / "c.mp4").resolve())}))

    assert cli.main([str(tmp_path), "--no-captions", "--json"]) == 1  # b failed
    assert [p.name for p in calls] == ["a.mp4", "b.mkv"]
    out = capsys.readouterr()
    result = json.loads(out.out)
    assert [Path(d["video"]).name for d in result["done"]] == ["a.mp4"]
    assert result["skipped"] == 1 and result["failed"] == 1
    assert "failed: b.mkv: no clips found" in out.err and "c.mp4: already has clips" in out.err


def test_a_stopped_json_folder_run_still_prints_what_finished(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                              capsys: pytest.CaptureFixture[str]):
    for name in ["a.mp4", "b.mp4", "c.mp4", "d.mp4"]:
        (tmp_path / name).write_bytes(b"x")
    calls: list[Path] = []
    done = fake_run(calls, fail={"b.mp4"})
    # a already has clips from an earlier run
    (tmp_path / "a_shorts").mkdir()
    (tmp_path / "a_shorts" / "manifest.json").write_text(json.dumps({"source": str((tmp_path / "a.mp4").resolve())}))

    def run(job: pipeline.Job, log: Any = print, progress: Any = None) -> Path:
        if job.source.name == "d.mp4":
            calls.append(job.source)
            raise KeyboardInterrupt
        return done(job, log, progress)

    monkeypatch.setattr(cli, "run", run)
    assert cli.main([str(tmp_path), "--no-captions", "--no-progress", "--json"]) == cli.STOPPED
    assert [p.name for p in calls] == ["b.mp4", "c.mp4", "d.mp4"]
    out = capsys.readouterr()
    result = json.loads(out.out)  # stdout is only the summary
    assert [Path(d["video"]).name for d in result["done"]] == ["c.mp4"]
    assert Path(result["done"][0]["manifest"]) == tmp_path / "c_shorts" / "manifest.json"
    assert (result["skipped"], result["failed"]) == (1, 1)
    # the same path as the done entries give, so a script can match them up
    assert result["stopped"] == str(tmp_path / "d.mp4")
    assert out.err.endswith("stopped at d.mp4 (1 done, 1 skipped, 1 failed before it)\n")
    assert "Traceback" not in out.err


def test_a_stop_while_skipping_done_videos_still_prints_the_summary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                    capsys: pytest.CaptureFixture[str]):
    # a watch-style folder where most videos already have clips spends its time in the skip check
    from clipwright import watch

    for name in ["a.mp4", "b.mp4", "c.mp4"]:
        (tmp_path / name).write_bytes(b"x")
    real = watch.run_state

    def done_until_c(video: Path, out_dir: Path) -> watch.RunState:
        if video.name == "c.mp4":
            raise KeyboardInterrupt
        return "done" if video.name == "a.mp4" else real(video, out_dir)

    monkeypatch.setattr(watch, "run_state", done_until_c)
    monkeypatch.setattr(cli, "run", fake_run([]))
    assert cli.main([str(tmp_path), "--no-captions", "--no-progress", "--json"]) == cli.STOPPED
    out = capsys.readouterr()
    result = json.loads(out.out)
    assert [Path(d["video"]).name for d in result["done"]] == ["b.mp4"]
    assert (result["skipped"], result["failed"], result["stopped"]) == (1, 0, str(tmp_path / "c.mp4"))
    assert out.err.endswith("stopped at c.mp4 (1 done, 1 skipped, 0 failed before it)\n")


def test_a_stop_between_videos_names_none(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                          capsys: pytest.CaptureFixture[str]):
    # after a video is counted as done, before the next one is looked at: none was cut short
    (tmp_path / "a.mp4").write_bytes(b"x")
    (tmp_path / "b.mp4").write_bytes(b"x")
    real_log: list[str] = []

    def log(msg: str) -> None:
        real_log.append(msg)
        if msg.startswith("done:"):
            raise KeyboardInterrupt

    monkeypatch.setattr(cli, "run", fake_run([]))
    args = cli.build_parser().parse_args([str(tmp_path), "--no-captions", "--json"])
    args.video = Path(args.video)
    assert cli.batch_main(args, log) == cli.STOPPED
    out = capsys.readouterr()
    result = json.loads(out.out)
    assert [Path(d["video"]).name for d in result["done"]] == ["a.mp4"]
    assert result["stopped"] is None
    assert out.err.endswith("stopped (1 done, 0 skipped, 0 failed before it)\n")


def test_a_finished_json_folder_run_has_no_stopped_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                      capsys: pytest.CaptureFixture[str]):
    (tmp_path / "a.mp4").write_bytes(b"x")
    monkeypatch.setattr(cli, "run", fake_run([]))
    assert cli.main([str(tmp_path), "--no-captions", "--no-progress", "--json"]) == 0
    assert set(json.loads(capsys.readouterr().out)) == {"done", "skipped", "failed"}


def test_folder_rejects_one_srt(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    (tmp_path / "a.mp4").write_bytes(b"x")
    srt = tmp_path / "a.srt"
    srt.write_text("")
    assert cli.main([str(tmp_path), "--srt", str(srt)]) == 2
    assert "--srt is for one video" in capsys.readouterr().err


def test_empty_folder(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    assert cli.main([str(tmp_path)]) == 2
    assert "no videos in" in capsys.readouterr().err


@pytest.mark.ffmpeg
@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_json_and_post_file_on_a_real_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                          capsys: pytest.CaptureFixture[str]):
    src = tmp_path / "long.mp4"
    make_video(src)
    (tmp_path / "long.srt").write_text("\n".join(
        f"{i + 1}\n00:00:{i * 5:02d},000 --> 00:00:{i * 5 + 4:02d},000\nline {i}.\n" for i in range(12)),
        encoding="utf-8")
    monkeypatch.setattr(copywriting, "write_copy",
                        lambda *a, **k: PostCopy("A title", "A description.", ["one", "two"]))
    assert cli.main([str(src), "-n", "1", "--min", "15", "--max", "20", "--encoder", "libx264",
                     "--copy", "claude", "--hook", "--json"]) == 0
    out = capsys.readouterr()
    data = json.loads(out.out)  # stdout is only the manifest
    clip = data["clips"][0]
    assert clip["post"] == "long_clip01.txt" and clip["hook"] == "A title"
    folder = tmp_path / "long_shorts"
    assert (folder / "long_clip01.txt").read_text(encoding="utf-8").startswith("A title\n\nA description.")
    assert "rendered long_clip01.mp4" in out.err


def test_json_keeps_the_download_log_off_stdout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                capsys: pytest.CaptureFixture[str]):
    from clipwright import download

    video = tmp_path / "dl.mp4"
    video.write_bytes(b"x")

    def fake_download(url: str, folder: Path, log: Any = print, **_k: Any) -> Path:
        log("downloading 50%")
        return video

    monkeypatch.setattr(download, "available", lambda: True)
    monkeypatch.setattr(download, "download", fake_download)
    monkeypatch.setattr(cli, "run", fake_run([]))
    assert cli.main(["https://www.youtube.com/watch?v=x", "--no-captions", "--json", "-o", str(tmp_path / "o")]) == 0
    out = capsys.readouterr()
    json.loads(out.out)
    assert "downloading 50%" in out.err


def test_ctrl_c_stops_the_whole_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                       capsys: pytest.CaptureFixture[str]):
    for name in ["a.mp4", "b.mp4", "c.mp4"]:
        (tmp_path / name).write_bytes(b"x")
    calls: list[Path] = []
    done = fake_run(calls)

    def run(job: pipeline.Job, log: Any = print, progress: Any = None) -> Path:
        if job.source.name == "b.mp4":
            calls.append(job.source)
            raise KeyboardInterrupt
        return done(job, log, progress)

    monkeypatch.setattr(cli, "run", run)
    assert cli.main([str(tmp_path), "--no-captions", "--no-progress"]) == cli.STOPPED
    assert [p.name for p in calls] == ["a.mp4", "b.mp4"]  # not counted as one failure and moved on to c
    err = capsys.readouterr().err
    assert err.endswith("stopped at b.mp4 (1 done, 0 skipped, 0 failed before it)\n")
    assert "Traceback" not in err


def test_folder_runs_a_video_replaced_since_its_clips_were_made(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                capsys: pytest.CaptureFixture[str]):
    """#281: a manifest for a.mp4 whose size or mtime no longer match is not "already has clips"."""
    from clipwright import cache

    video = tmp_path / "a.mp4"
    video.write_bytes(b"old")
    (tmp_path / "a_shorts").mkdir()
    (tmp_path / "a_shorts" / "manifest.json").write_text(
        json.dumps({"source": str(video.resolve()), "source_fingerprint": cache.fingerprint(video)}))
    video.write_bytes(b"a newer recording")
    calls: list[Path] = []
    monkeypatch.setattr(cli, "run", fake_run(calls))
    assert cli.main([str(tmp_path), "--no-captions", "--no-progress"]) == 0
    assert [p.name for p in calls] == ["a.mp4"]
    assert "(1/1) a.mp4, changed since its clips were made, replacing them" in capsys.readouterr().out
