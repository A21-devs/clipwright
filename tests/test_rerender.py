import json
import os
import shutil
from pathlib import Path

import pytest
from conftest import make_video

from clipwright import pipeline
from clipwright.pipeline import Job, rerender_clip, run
from clipwright.probe import probe
from clipwright.render import RenderOptions
from clipwright.segment import Options
from clipwright.transcribe import Word, load_words, save_words


def fake_run(out: Path, clips: int = 2) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    data = {"source": str(out / "src.mp4"), "duration": 60.0, "render": {"layout": "fit"}, "words": None,
            "clips": [{"start": 10.0 * i, "end": 10.0 * i + 5, "score": 1.0, "reasons": [],
                       "file": f"src_clip{i:02d}.mp4", "subtitles": None} for i in range(1, clips + 1)]}
    (out / "src.mp4").write_bytes(b"source")
    for c in data["clips"]:
        (out / c["file"]).write_bytes(b"old clip")
    manifest = out / "manifest.json"
    manifest.write_text(json.dumps(data))
    return manifest


def test_words_round_trip(tmp_path: Path):
    words = [Word(1.0, 1.4, "héllo"), Word(1.5, 2.0, "world.")]
    save_words(words, tmp_path / "w.json")
    assert load_words(tmp_path / "w.json") == words


def test_rerender_respects_the_platform_limit(tmp_path: Path):
    manifest = fake_run(tmp_path)
    data = json.loads(manifest.read_text())
    data["platform"], data["duration"] = "shorts", 120.0
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="at most 60s"):
        rerender_clip(manifest, 1, 0, 61, log=lambda _m: None)


@pytest.mark.parametrize("n", [0, 3, -1])
def test_bad_clip_number(tmp_path: Path, n: int):
    with pytest.raises(ValueError, match="doesn't exist"):
        rerender_clip(fake_run(tmp_path), n, 1, 10, log=lambda _m: None)


@pytest.mark.parametrize(("start", "end"), [(10, 10), (12, 11), (59.5, 80), (-5, 0.5)])
def test_too_short_after_clamping(tmp_path: Path, start: float, end: float):
    with pytest.raises(ValueError, match="at least"):
        rerender_clip(fake_run(tmp_path), 1, start, end, log=lambda _m: None)


def test_render_options_from_manifest():
    assert pipeline._render_options(None) == RenderOptions()
    assert pipeline._render_options({"layout": "crop", "from_the_future": 1}) == RenderOptions(layout="crop")


def test_failed_render_keeps_old_clip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    manifest = fake_run(tmp_path)

    def broken_render(_info, _a, _b, out: Path, *_args, **_kw):
        out.write_bytes(b"half a file")
        raise RuntimeError("ffmpeg failed")

    monkeypatch.setattr(pipeline, "probe", lambda p: None)
    monkeypatch.setattr(pipeline, "render", broken_render)
    with pytest.raises(RuntimeError):
        rerender_clip(manifest, 1, 5, 20, log=lambda _m: None)
    assert (tmp_path / "src_clip01.mp4").read_bytes() == b"old clip"
    assert not list(tmp_path.glob("*.tmp*"))
    assert json.loads(manifest.read_text())["clips"][0]["start"] == 10.0


def fake_render(_info, _a, _b, out: Path, *_args, **_kw):
    out.write_bytes(b"new clip")


def test_old_manifest_drops_stale_captions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # manifests from before `words` existed: the clip had captions but there's no transcript to rebuild them
    manifest = fake_run(tmp_path)
    data = json.loads(manifest.read_text())
    del data["words"]
    data["clips"][0]["subtitles"] = "src_clip01.ass"
    data["clips"][0]["srt"] = "src_clip01.srt"
    manifest.write_text(json.dumps(data))
    (tmp_path / "src_clip01.ass").write_text("old captions")
    (tmp_path / "src_clip01.srt").write_text("old captions")
    monkeypatch.setattr(pipeline, "probe", lambda p: None)
    monkeypatch.setattr(pipeline, "render", fake_render)

    entry = rerender_clip(manifest, 1, 5, 20, log=lambda _m: None)

    assert entry["subtitles"] is None and entry["srt"] is None
    assert not (tmp_path / "src_clip01.ass").exists() and not (tmp_path / "src_clip01.srt").exists()
    assert (tmp_path / "src_clip01.mp4").read_bytes() == b"new clip"


@pytest.mark.parametrize("contents", [None, "not json", '[["a"]]'])
def test_unreadable_transcript_renders_without_captions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                        contents: str | None):
    manifest = fake_run(tmp_path)
    data = json.loads(manifest.read_text())
    data["words"] = "src_words.json"
    manifest.write_text(json.dumps(data))
    if contents is not None:
        (tmp_path / "src_words.json").write_text(contents)
    monkeypatch.setattr(pipeline, "probe", lambda p: None)
    monkeypatch.setattr(pipeline, "render", fake_render)
    logs: list[str] = []

    entry = rerender_clip(manifest, 1, 5, 20, log=logs.append)

    assert entry["subtitles"] is None
    assert any("without captions" in m for m in logs)


@pytest.mark.ffmpeg
@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_rerender_real_clip_with_captions(tmp_path: Path):
    src = tmp_path / "long.mp4"
    make_video(src, duration=60)
    out = tmp_path / "out"
    job = Job(source=src, out_dir=out, clips=Options(count=2, min_len=10, max_len=15),
              render=RenderOptions(encoder="libx264", layout="fit"), captions=False)
    manifest = run(job, log=lambda _m: None)
    # pretend whisper ran so the captions path gets exercised
    save_words([Word(12.0, 12.5, "nudged"), Word(12.6, 13.0, "clip")], out / "long_words.json")
    data = json.loads(manifest.read_text())
    data["words"] = "long_words.json"
    manifest.write_text(json.dumps(data))

    entry = rerender_clip(manifest, 2, 11.0, 23.0, log=lambda _m: None)

    assert (entry["start"], entry["end"], entry["edited"]) == (11.0, 23.0, True)
    assert json.loads(manifest.read_text())["clips"][1] == entry
    clip = probe(out / entry["file"])
    assert (clip.width, clip.height) == (1080, 1920)
    assert abs(clip.duration - 12.0) < 0.2
    assert "NUDGED" in (out / entry["subtitles"]).read_text(encoding="utf-8")
    # the upload .srt is rebuilt for the new range too, relative to its start
    assert (out / entry["srt"]).read_text(encoding="utf-8") == "1\n00:00:01,000 --> 00:00:02,000\nnudged clip\n"
    assert not list(out.glob("*.tmp*"))


def test_moved_source_is_a_clear_error(tmp_path: Path):
    manifest = fake_run(tmp_path)
    (tmp_path / "src.mp4").unlink()
    with pytest.raises(ValueError, match="original video is gone"):
        rerender_clip(manifest, 1, 5, 20, log=lambda _m: None)
    assert (tmp_path / "src_clip01.mp4").read_bytes() == b"old clip"


def test_mark_clip(tmp_path: Path):
    manifest = fake_run(tmp_path)
    assert pipeline.mark_clip(manifest, 2, True)["keep"] is True
    assert pipeline.mark_clip(manifest, 2, None)["keep"] is None
    assert [c.get("keep", "unset") for c in json.loads(manifest.read_text())["clips"]] == ["unset", None]
    with pytest.raises(ValueError, match="doesn't exist"):
        pipeline.mark_clip(manifest, 3, True)


def test_no_srt_when_the_clip_has_no_words(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # words exist in the video, just not in the new range: captions file yes (empty), upload .srt no
    manifest = fake_run(tmp_path)
    data = json.loads(manifest.read_text())
    data["words"] = "src_words.json"
    data["clips"][0]["srt"] = "src_clip01.srt"
    manifest.write_text(json.dumps(data))
    save_words([Word(50.0, 50.5, "later")], tmp_path / "src_words.json")
    (tmp_path / "src_clip01.srt").write_text("old")
    monkeypatch.setattr(pipeline, "probe", lambda p: None)
    monkeypatch.setattr(pipeline, "render", fake_render)

    entry = rerender_clip(manifest, 1, 5, 20, log=lambda _m: None)

    assert entry["srt"] is None
    assert not (tmp_path / "src_clip01.srt").exists()
    assert not list(tmp_path.glob("*.tmp*"))


def test_failed_cover_is_one_short_log_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    manifest = fake_run(tmp_path)
    monkeypatch.setattr(pipeline, "probe", lambda p: None)
    monkeypatch.setattr(pipeline, "render", fake_render)
    logs: list[str] = []

    entry = rerender_clip(manifest, 1, 5, 20, log=logs.append)  # fake clip bytes: ffprobe can't read it

    assert entry["thumbnail"] is None
    assert any(m.endswith("no thumbnail for src_clip01.tmp.mp4 (ffprobe couldn't read it)") for m in logs)
    assert all(len(m) < 120 for m in logs)


def _capture_layouts(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    layouts: list[str] = []

    def render(_info, _a, _b, out: Path, opts: RenderOptions, *_args, **_kw):
        layouts.append(opts.layout)
        out.write_bytes(b"new clip")

    monkeypatch.setattr(pipeline, "probe", lambda p: None)
    monkeypatch.setattr(pipeline, "render", render)
    return layouts


def test_layout_override_applies_to_one_clip_and_sticks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    manifest = fake_run(tmp_path)  # the run's layout is "fit"
    layouts = _capture_layouts(monkeypatch)
    lines: list[str] = []
    entry = rerender_clip(manifest, 1, 10, 15, log=lines.append, layout="crop")
    assert entry["layout"] == "crop" and "crop layout" in lines[0]
    # a later trim without a layout keeps the clip's own one
    rerender_clip(manifest, 1, 11, 15, log=lambda _m: None)
    # the other clip still uses the run's layout
    rerender_clip(manifest, 2, 20, 25, log=lambda _m: None)
    assert layouts == ["crop", "crop", "fit"]
    data = json.loads(manifest.read_text())
    assert data["clips"][0]["layout"] == "crop" and "layout" not in data["clips"][1]
    assert data["render"]["layout"] == "fit"


def test_edited_means_the_range_moved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    manifest = fake_run(tmp_path)  # clip 1 is 10-15
    _capture_layouts(monkeypatch)
    # a new layout over the same range: the score still belongs to it
    assert rerender_clip(manifest, 1, 10, 15, log=lambda _m: None, layout="crop")["edited"] is False
    assert rerender_clip(manifest, 1, 10.001, 15, log=lambda _m: None, layout="blur")["edited"] is False
    assert rerender_clip(manifest, 1, 11, 15, log=lambda _m: None)["edited"] is True
    # trimming back to the picked range doesn't make the score right again, nothing remembers it
    assert rerender_clip(manifest, 1, 10, 15, log=lambda _m: None)["edited"] is True
    assert rerender_clip(manifest, 1, 10, 15, log=lambda _m: None, layout="fit")["edited"] is True
    assert json.loads(manifest.read_text())["clips"][0]["edited"] is True


def test_bad_layout_is_refused_before_rendering(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    manifest = fake_run(tmp_path)
    before = manifest.read_text()
    monkeypatch.setattr(pipeline, "render", lambda *a, **k: pytest.fail("should not render"))
    with pytest.raises(ValueError, match="layout must be one of blur, crop, follow, speaker, fit"):
        rerender_clip(manifest, 1, 10, 15, log=lambda _m: None, layout="zoom")
    monkeypatch.setattr(pipeline.speaker, "available", lambda: False)
    with pytest.raises(ValueError, match="needs OpenCV"):
        rerender_clip(manifest, 1, 10, 15, log=lambda _m: None, layout="speaker")
    assert manifest.read_text() == before


@pytest.mark.ffmpeg
@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_rerender_reports_progress_and_a_raising_callback_keeps_the_old_clip(tmp_path: Path):
    src = tmp_path / "long.mp4"
    make_video(src, duration=40)
    out = tmp_path / "out"
    job = Job(source=src, out_dir=out, clips=Options(count=1, min_len=10, max_len=15),
              render=RenderOptions(encoder="libx264", layout="fit"), captions=False)
    manifest = run(job, log=lambda _m: None)
    first = json.loads(manifest.read_text())["clips"][0]
    clip = out / first["file"]
    before = clip.read_bytes()
    # a range that isn't the one it already has, or the re-render could come out byte-identical
    start = 2.0 if abs(first["start"] - 2.0) > 1 else 20.0

    seen: list[tuple[str, float]] = []
    rerender_clip(manifest, 1, start, start + 15, log=lambda _m: None, progress=lambda s, f: seen.append((s, f)))
    assert seen and {s for s, _ in seen} == {"render"} and seen[-1][1] > 0.5
    assert clip.read_bytes() != before
    after_first = clip.read_bytes()

    class Cancelled(Exception):
        pass

    def cancel(_stage: str, _f: float) -> None:
        raise Cancelled

    with pytest.raises(Cancelled):
        rerender_clip(manifest, 1, start + 3, start + 17, log=lambda _m: None, progress=cancel)
    assert clip.read_bytes() == after_first
    assert not list(out.glob("*.tmp.*"))
    assert json.loads(manifest.read_text())["clips"][0]["start"] == start


def test_a_stopped_run_leaves_the_last_finished_run_alone(tmp_path: Path):
    src = tmp_path / "v.mp4"
    make_video(src, duration=60)
    out = tmp_path / "out"
    job = Job(source=src, out_dir=out, clips=Options(count=2, min_len=10, max_len=15),
              render=RenderOptions(encoder="libx264", layout="fit"), captions=False)
    manifest = run(job, log=lambda _m: None)
    before = {p.name: p.read_bytes() for p in out.iterdir()}

    class Stopped(BaseException):
        pass

    def stop_in_the_second_clip(stage: str, f: float) -> None:
        if stage == "render" and 0.6 < f < 0.9:
            raise Stopped

    with pytest.raises(Stopped):
        run(job, log=lambda _m: None, progress=stop_in_the_second_clip)
    # clip 1 was already re-encoded and clip 2 half way, but nothing was swapped in
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before
    assert all(probe(out / c["file"]).duration > 9 for c in json.loads(manifest.read_text())["clips"])


def _transcribes_as(monkeypatch: pytest.MonkeyPatch, text: str) -> None:
    """Runs see a transcript of `text` repeated every 2s, without loading whisper."""
    real = pipeline.analyze

    def analyze(info, job, log, progress):
        sig, _ = real(info, job, log, progress)
        return sig, [Word(t, t + 1.0, text) for t in range(0, int(info.duration), 2)]
    monkeypatch.setattr(pipeline, "analyze", analyze)


def test_a_stopped_run_keeps_the_last_finished_runs_transcript(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    src = tmp_path / "v.mp4"
    make_video(src, duration=60)
    out = tmp_path / "out"
    job = Job(source=src, out_dir=out, clips=Options(count=2, min_len=10, max_len=15),
              render=RenderOptions(encoder="libx264", layout="fit"), captions=False)
    _transcribes_as(monkeypatch, "tiny")
    manifest = run(job, log=lambda _m: None)
    words_file = out / json.loads(manifest.read_text())["words"]
    assert words_file.name == "v_words.json" and {w.text for w in load_words(words_file)} == {"tiny"}

    class Stopped(BaseException):
        pass

    def stop_in_the_second_clip(stage: str, f: float) -> None:
        if stage == "render" and 0.6 < f < 0.9:
            raise Stopped

    _transcribes_as(monkeypatch, "large")
    with pytest.raises(Stopped):
        run(job, log=lambda _m: None, progress=stop_in_the_second_clip)
    # the old manifest still points at v_words.json, so a re-render of its clips must find its words
    assert {w.text for w in load_words(words_file)} == {"tiny"}
    assert not (out / "v_words.tmp.json").exists()

    run(job, log=lambda _m: None)  # a run that finishes does replace it
    assert {w.text for w in load_words(words_file)} == {"large"}
    assert not (out / "v_words.tmp.json").exists()


@pytest.mark.parametrize("fails", ["write", "replace"])
def test_a_transcript_that_cant_be_saved_leaves_the_last_finished_run_alone(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fails: str):
    src = tmp_path / "v.mp4"
    make_video(src, duration=60)
    out = tmp_path / "out"
    job = Job(source=src, out_dir=out, clips=Options(count=2, min_len=10, max_len=15),
              render=RenderOptions(encoder="libx264", layout="fit"), captions=False)
    _transcribes_as(monkeypatch, "tiny")
    run(job, log=lambda _m: None)
    before = {p.name: p.read_bytes() for p in out.iterdir()}

    _transcribes_as(monkeypatch, "large")
    if fails == "write":  # a full disk: part of the file, then an error
        def save_words(words: list[Word], path: Path) -> None:
            path.write_text('[[0.0, 1.0, "lar', encoding="utf-8")
            raise OSError(28, "No space left on device")
        monkeypatch.setattr(pipeline.transcribe, "save_words", save_words)
    else:  # Windows, while Write title on the review page has the old one open
        real_replace = os.replace

        def replace(a, b) -> None:
            if Path(b).name == "v_words.json":
                raise PermissionError(13, "The process cannot access the file", str(b))
            real_replace(a, b)
        monkeypatch.setattr(pipeline.os, "replace", replace)
    with pytest.raises(OSError):
        run(job, log=lambda _m: None)
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before


def test_a_killed_runs_temp_transcript_is_removed_by_the_next_run(tmp_path: Path):
    for name in ("v_words.tmp.json", "v_words.json", "vv_words.tmp.json"):
        (tmp_path / name).write_text("[]")
    pipeline._clear_leftovers(tmp_path, "v")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["v_words.json", "vv_words.tmp.json"]


def test_swap_in_replaces_and_drops_what_the_new_clip_lacks(tmp_path: Path):
    for name in ("v_clip01.mp4", "v_clip01.srt", "v_clip01.txt", "v_clip01.jpg"):
        (tmp_path / name).write_text("old")
    (tmp_path / "v_clip01.tmp.mp4").write_text("new")
    (tmp_path / "v_clip01.tmp.jpg").write_text("new")
    (tmp_path / "other_clip01.srt").write_text("someone else's")
    pipeline._swap_in(tmp_path, ["v_clip01"])
    assert sorted(p.name for p in tmp_path.iterdir()) == ["other_clip01.srt", "v_clip01.jpg", "v_clip01.mp4"]
    assert (tmp_path / "v_clip01.mp4").read_text() == "new"


def test_leftover_temp_clips_are_removed_by_the_next_run(tmp_path: Path):
    names = ["v_clip01.tmp.mp4", "v_clip12.tmp.ass", "v_clip01.mp4", "v_clip01.tmp.mp4.part",
             "vv_clip01.tmp.mp4", "v_clip1.tmp.mp4", "manifest.json.tmp"]
    for name in names:
        (tmp_path / name).write_text("x")
    pipeline._remove_temp_clips(tmp_path, "v")
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(names[2:])


@pytest.mark.skipif(os.name != "nt", reason="only Windows refuses to delete an open file")
def test_temp_clips_still_open_elsewhere_are_skipped(tmp_path: Path):
    names = ["v_clip01.tmp.mp4", "v_clip02.tmp.mp4", "v_clip03.tmp.ass"]
    for name in names:
        (tmp_path / name).write_bytes(b"x")
    with open(tmp_path / "v_clip02.tmp.mp4", "rb"):  # like ffmpeg still writing a re-render
        pipeline._remove_temp_clips(tmp_path, "v")
        assert sorted(p.name for p in tmp_path.iterdir()) == ["v_clip02.tmp.mp4"]


def _capture_hooks(monkeypatch: pytest.MonkeyPatch) -> list[str | None]:
    hooks: list[str | None] = []

    def build_ass(*_a: object, hook: str | None = None, **_kw: object) -> str:
        hooks.append(hook)
        return ""

    def make_cover(*_a: object, title: str | None = None, **_kw: object) -> None:
        hooks.append(f"cover: {title}")
        raise RuntimeError("no cover in this test")

    _capture_layouts(monkeypatch)
    monkeypatch.setattr(pipeline, "build_ass", build_ass)
    monkeypatch.setattr(pipeline.thumbnail, "make_cover", make_cover)
    return hooks


def test_rerender_burns_in_the_current_title_as_the_hook(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    manifest = fake_run(tmp_path)
    data = json.loads(manifest.read_text())
    data["render"]["hook"] = True
    # clip 1's title was rewritten on the review page after the run burned in the old one
    data["clips"][0].update(hook="Old title", copy={"title": "New title", "description": "", "hashtags": []})
    data["clips"][1]["hook"] = "no way he did that"  # a run without --copy: the hook came from the transcript
    manifest.write_text(json.dumps(data))
    hooks = _capture_hooks(monkeypatch)
    assert rerender_clip(manifest, 1, 10, 15, log=lambda _m: None)["hook"] == "New title"
    assert rerender_clip(manifest, 2, 21, 25, log=lambda _m: None)["hook"] == "no way he did that"
    # the cover draws the hook too (#173)
    assert hooks == ["New title", "cover: New title", "no way he did that", "cover: no way he did that"]
    assert json.loads(manifest.read_text())["clips"][0]["hook"] == "New title"


def test_a_trimmed_clip_without_a_title_picks_its_hook_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    manifest = fake_run(tmp_path)
    data = json.loads(manifest.read_text())
    data["render"]["hook"] = True
    data["words"] = "src_words.json"
    # clip 2 (20-25 s) was rendered with the hook quoted from its first sentence
    save_words([Word(20.2, 20.6, "no"), Word(20.6, 20.9, "way"), Word(20.9, 21.2, "he"), Word(21.2, 21.5, "did"),
                Word(21.5, 22.0, "that."), Word(30.0, 30.4, "then"), Word(30.4, 30.8, "this"),
                Word(30.8, 31.4, "happened"), Word(31.4, 32.0, "instead.")], tmp_path / "src_words.json")
    data["clips"][1]["hook"] = "no way he did that."
    manifest.write_text(json.dumps(data))
    hooks = _capture_hooks(monkeypatch)
    lines: list[str] = []
    # the start moved past that sentence: the hook comes from what's said at the new start
    assert rerender_clip(manifest, 2, 29.5, 36, log=lines.append)["hook"] == "then this happened instead."
    assert lines[-1] == "hook: then this happened instead."
    # a layout change over the same range keeps it, and says nothing about it
    before = len(lines)
    rerender_clip(manifest, 2, 29.5, 36, log=lines.append, layout="crop")
    assert not any(ln.startswith("hook") for ln in lines[before:])
    # nothing said in the first half of this range: no hook rather than a line from elsewhere
    entry = rerender_clip(manifest, 2, 36, 50, log=lines.append)
    assert "hook" not in entry and "hook" not in json.loads(manifest.read_text())["clips"][1]
    assert lines[-1] == "no hook: nothing is said in the first half of 36.0s - 50.0s"
    assert hooks[::2] == ["then this happened instead.", "then this happened instead.", None]


def test_a_titled_clip_keeps_its_title_as_the_hook_after_a_trim(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    manifest = fake_run(tmp_path)
    data = json.loads(manifest.read_text())
    data["render"]["hook"] = True
    data["words"] = "src_words.json"
    save_words([Word(30.0, 30.4, "then"), Word(30.4, 31.0, "this.")], tmp_path / "src_words.json")
    data["clips"][0].update(hook="A title", copy={"title": "A title", "description": "", "hashtags": []})
    manifest.write_text(json.dumps(data))
    _capture_hooks(monkeypatch)
    assert rerender_clip(manifest, 1, 29.5, 36, log=lambda _m: None)["hook"] == "A title"


def test_an_unreadable_transcript_keeps_the_old_hook(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    manifest = fake_run(tmp_path)
    data = json.loads(manifest.read_text())
    data["render"]["hook"] = True
    data["words"] = "src_words.json"  # never written
    data["clips"][0]["hook"] = "what he said"
    manifest.write_text(json.dumps(data))
    hooks = _capture_hooks(monkeypatch)
    assert rerender_clip(manifest, 1, 11, 15, log=lambda _m: None)["hook"] == "what he said"
    assert hooks[0] == "what he said"


def test_no_hook_without_the_hook_option(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    manifest = fake_run(tmp_path)  # render has no hook
    data = json.loads(manifest.read_text())
    data["clips"][0]["copy"] = {"title": "A title", "description": "", "hashtags": []}
    manifest.write_text(json.dumps(data))
    hooks = _capture_hooks(monkeypatch)
    entry = rerender_clip(manifest, 1, 10, 15, log=lambda _m: None)
    assert hooks == ["cover: None"] and "hook" not in entry  # no words and no hook: no .ass at all


def test_clip_hook():
    assert pipeline.clip_hook({"hook": "old", "copy": {"title": "new"}}) == "new"
    assert pipeline.clip_hook({"hook": "old"}) == "old"
    assert pipeline.clip_hook({"hook": "old", "copy": None}) == "old"
    assert pipeline.clip_hook({}) is None
    words = [Word(5.0, 5.5, "fresh"), Word(5.5, 6.0, "line.")]
    assert pipeline.clip_hook({"hook": "old"}, words, 4.0, 10.0) == "fresh line."
    assert pipeline.clip_hook({"hook": "old"}, words, 6.0, 10.0) is None
    assert pipeline.clip_hook({"hook": "old", "copy": {"title": "new"}}, words, 4.0, 10.0) == "new"


def test_moving_a_clip_removes_the_explain_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    manifest = fake_run(tmp_path)  # clip 1 is 10-15
    data = json.loads(manifest.read_text())
    data["explain"] = "src_explain.html"
    manifest.write_text(json.dumps(data))
    report = tmp_path / "src_explain.html"
    report.write_text("<html>old ranges</html>")
    _capture_layouts(monkeypatch)
    logs: list[str] = []
    # a new layout over the same range: the report still matches
    rerender_clip(manifest, 1, 10, 15, log=logs.append, layout="crop")
    assert report.exists() and json.loads(manifest.read_text())["explain"] == "src_explain.html"
    rerender_clip(manifest, 1, 12, 15, log=logs.append)
    assert not report.exists()
    assert json.loads(manifest.read_text())["explain"] is None
    assert "removed the --explain report, it showed this clip's old range" in logs
    # already gone: a second move doesn't complain
    rerender_clip(manifest, 1, 13, 15, log=logs.append)
    assert logs.count("removed the --explain report, it showed this clip's old range") == 1


def test_a_report_that_cant_be_removed_still_lets_the_manifest_update(tmp_path: Path,
                                                                      monkeypatch: pytest.MonkeyPatch):
    manifest = fake_run(tmp_path)
    data = json.loads(manifest.read_text())
    data["explain"] = "src_explain.html"
    manifest.write_text(json.dumps(data))
    (tmp_path / "src_explain.html").mkdir()  # unlink() on a folder raises an OSError on every OS
    _capture_layouts(monkeypatch)
    logs: list[str] = []
    rerender_clip(manifest, 1, 12, 15, log=logs.append)
    data = json.loads(manifest.read_text())
    assert data["clips"][0]["start"] == 12 and data["explain"] is None
    assert any(m.startswith("couldn't remove src_explain.html (") for m in logs)


def test_moving_a_clip_redraws_the_explain_report_from_its_timeline(tmp_path: Path,
                                                                    monkeypatch: pytest.MonkeyPatch):
    import numpy as np

    from clipwright import explain
    from clipwright.segment import Signals, candidates

    manifest = fake_run(tmp_path)  # clips at 10-15 and 20-25 of a 60s video
    sig = Signals(0.5, np.zeros(120), cuts=(12.0,))
    explain.save_timeline(explain.timeline(sig, Options(), candidates(sig, Options())),
                          tmp_path / "src_explain.json")
    report = tmp_path / "src_explain.html"
    report.write_text("<html>old ranges</html>")
    data = json.loads(manifest.read_text())
    data["explain"] = report.name
    manifest.write_text(json.dumps(data))
    _capture_layouts(monkeypatch)
    logs: list[str] = []
    rerender_clip(manifest, 1, 3, 15, log=logs.append)
    assert json.loads(manifest.read_text())["explain"] == "src_explain.html"
    page = report.read_text(encoding="utf-8")
    assert "<b>1.</b> 0:03 - 0:15" in page and "<b>2.</b> 0:20 - 0:25" in page
    assert "re-timed by hand, scored for the picked range" in page
    assert page.count("re-timed by hand") == 1  # clip 2 wasn't touched
    assert "updated src_explain.html with the new range" in logs
