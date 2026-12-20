"""Builds a synthetic video with ffmpeg and runs the whole pipeline on it (no whisper)."""

import json
import shutil
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from conftest import make_video

from clipwright import cache
from clipwright.pipeline import Job, run
from clipwright.probe import probe
from clipwright.render import RenderOptions
from clipwright.segment import Options

pytestmark = [pytest.mark.ffmpeg, pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")]


def test_pipeline_finds_the_loud_part_and_renders_vertical(tmp_path: Path):
    src = tmp_path / "long.mp4"
    make_video(src)
    job = Job(source=src, out_dir=tmp_path / "out", clips=Options(count=1, min_len=15, max_len=25),
              render=RenderOptions(encoder="libx264"), captions=False)
    events: list[tuple[str, float]] = []
    manifest = json.loads(run(job, log=lambda _m: None, progress=lambda s, f: events.append((s, f))).read_text())

    # no captions here, so no transcribe stage
    stages = list(dict.fromkeys(s for s, _ in events))
    assert stages == ["audio", "scenes", "render", "done"]
    for stage in stages:
        fractions = [f for s, f in events if s == stage]
        assert fractions == sorted(fractions) and fractions[-1] == 1.0
    assert events[-1] == ("done", 1.0)
    # the encode reports while ffmpeg runs, not just 0 and 1 (scene detection on 90s is too fast to show it)
    assert any(0 < f < 1 for s, f in events if s == "render")

    clip = manifest["clips"][0]
    assert clip["start"] <= 45 and clip["end"] >= 50
    assert manifest["render"]["encoder"] == "libx264"
    assert manifest["words"] is None
    assert manifest["explain"] is None
    cover = probe(tmp_path / "out" / clip["thumbnail"])
    assert (cover.width, cover.height) == (720, 1280)

    out = probe(tmp_path / "out" / clip["file"])
    assert (out.width, out.height) == (1080, 1920)
    assert 15 <= out.duration <= 26
    assert out.has_audio


@pytest.mark.parametrize("captions", [False, True])
def test_relative_source_path_from_the_video_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, captions: bool):
    make_video(tmp_path / "long.mp4")
    srt = None
    if captions:
        # subtitles instead of whisper, so the .ass path through render() (cwd = output folder) is covered
        srt = tmp_path / "long.srt"
        cues = [f"{i + 1}\n00:00:{i * 5:02d},000 --> 00:00:{i * 5 + 4:02d},000\nline {i}\n" for i in range(12)]
        srt.write_text("\n".join(cues), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    # render runs ffmpeg inside the output folder, so a relative input used to point at out/long.mp4
    job = Job(source=Path("long.mp4"), out_dir=Path("out"), clips=Options(count=1, min_len=15, max_len=25),
              render=RenderOptions(encoder="libx264"), captions=captions, srt=srt)
    manifest = json.loads(run(job, log=lambda _m: None).read_text())
    assert Path(manifest["source"]) == tmp_path / "long.mp4"
    assert manifest["source_fingerprint"] == cache.fingerprint(tmp_path / "long.mp4")
    clip = manifest["clips"][0]
    assert (tmp_path / "out" / clip["file"]).stat().st_size > 0
    assert bool(clip["subtitles"]) == captions


def test_explain_writes_a_report_and_a_plain_rerun_removes_it(tmp_path: Path):
    src = tmp_path / "long.mp4"
    make_video(src)
    out = tmp_path / "out"
    job = Job(source=src, out_dir=out, clips=Options(count=2, min_len=15, max_len=25),
              render=RenderOptions(encoder="libx264"), captions=False, explain=True)
    logs: list[str] = []
    manifest = json.loads(run(job, log=logs.append).read_text())
    assert manifest["explain"] == "long_explain.html"
    page = (out / "long_explain.html").read_text(encoding="utf-8")
    assert "long.mp4" in page and page.count('class="pick"') == 2
    assert "wrote long_explain.html" in logs
    assert (out / "long_explain.json").is_file()  # for redrawing it after a re-timed clip

    again = json.loads(run(replace(job, explain=False), log=lambda _m: None).read_text())
    assert again["explain"] is None and not (out / "long_explain.html").exists()
    assert not (out / "long_explain.json").exists()



Picks = list[tuple[float, float, float, list[str]]]


@pytest.fixture(scope="module")
def three_runs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """The same video run fresh, again with the analysis cache, and with cache=False.

    The cache unit tests fake the decode and the scene scan; this runs the real ones, so it catches
    what comes back out of the JSON differing from a fresh analysis."""
    from clipwright import audio, scenes

    tmp = tmp_path_factory.mktemp("cached")
    src = tmp / "long.mp4"
    make_video(src, cuts=True)  # so the cached cut times are compared, not two empty lists

    def job(out: str, cache: bool = True) -> Job:
        return Job(source=src, out_dir=tmp / out, clips=Options(count=2, min_len=15, max_len=25),
                   render=RenderOptions(encoder="libx264"), captions=False, cache=cache)

    def picks(manifest: Path) -> Picks:
        m = json.loads(manifest.read_text(encoding="utf-8"))
        return [(c["start"], c["end"], c["score"], c["reasons"]) for c in m["clips"]]

    out: dict[str, Any] = {"logs": {}, "picks": {}, "calls": {}, "fresh": {}, "src": src}
    calls = {"read_loudness": 0, "scan": 0}

    def counted(name: str, real: Callable[..., Any]) -> Callable[..., Any]:
        # only reads of the source count: the cover picker reads each rendered clip's loudness too.
        # The first result is kept to compare with what the cache gives back
        def wrapper(path: Path, *args: Any, **kwargs: Any) -> Any:
            result = real(path, *args, **kwargs)
            if Path(path) == src:
                calls[name] += 1
                out["fresh"].setdefault(name, result)
            return result
        return wrapper

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(audio, "read_loudness", counted("read_loudness", audio.read_loudness))
        mp.setattr(scenes, "scan", counted("scan", scenes.scan))
        for name, cache in (("first", True), ("second", True), ("third", False)):
            log: list[str] = []
            before = dict(calls)
            out["picks"][name] = picks(run(job(name, cache), log=log.append))
            out["logs"][name] = log
            out["calls"][name] = {k: calls[k] - before[k] for k in calls}
    return out


def test_second_run_reads_the_analysis_cache(three_runs: dict[str, Any]):
    logs, calls = three_runs["logs"], three_runs["calls"]
    assert calls["first"] == {"read_loudness": 1, "scan": 1}
    assert "reading audio" in logs["first"] and "finding scene cuts and motion" in logs["first"]
    # nothing decoded again for the analysis
    assert calls["second"] == {"read_loudness": 0, "scan": 0}
    assert "reading audio (loudness from the analysis cache)" in logs["second"]
    assert "scene cuts and motion from the analysis cache" in logs["second"]
    assert len(three_runs["picks"]["second"]) == 2


def test_cache_gives_back_what_the_fresh_analysis_found(three_runs: dict[str, Any]):
    # catches the saved data or its keys drifting from what read_loudness and scan return, which
    # the picks comparison below can't while #152 has it xfailed
    from clipwright import audio, scenes
    from clipwright.cache import AnalysisCache

    store = AnalysisCache(three_runs["src"])
    db, _pcm = three_runs["fresh"]["read_loudness"]
    cuts, moved = three_runs["fresh"]["scan"]
    saved = store.get_audio(Job.hop)
    assert saved is not None
    # loudness and motion are saved rounded to 2 decimals (#152)
    assert saved[0] == pytest.approx(list(db), abs=0.005)
    assert saved[1] is (float(max(db)) <= audio.SILENCE_DB + 1.0)
    assert len(cuts) >= 2  # the two hard cuts make_video(cuts=True) puts in
    assert store.get_cuts(scenes.THRESHOLD, scenes.FPS) == cuts
    assert store.get_motion(scenes.FPS) == pytest.approx(list(moved.energy), abs=0.005)


def test_no_cache_run_analyses_again_and_agrees(three_runs: dict[str, Any]):
    assert three_runs["calls"]["third"] == {"read_loudness": 1, "scan": 1}
    assert "reading audio" in three_runs["logs"]["third"]
    assert three_runs["picks"]["third"] == three_runs["picks"]["first"]


# on Windows with ffmpeg 9 the cached run picked 40-55s where the fresh one picked 42-58.75s
@pytest.mark.xfail(strict=True, reason="the cache rounds loudness and motion to 2 decimals, which changes "
                                       "the picks (#152)")
def test_cached_run_picks_the_same_clips(three_runs: dict[str, Any]):
    assert three_runs["picks"]["second"] == three_runs["picks"]["first"]


def frozen_after(path: Path, moving: int, total: int) -> None:
    """`moving` seconds of a moving test pattern, then a still frame until `total`, silent track
    (like Roblox's recorder)."""
    import subprocess

    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=s=320x180:r=30:d={moving}",
         "-f", "lavfi", "-i", f"color=c=gray:s=320x180:r=30:d={total - moving}",
         "-f", "lavfi", "-i", f"anullsrc=r=44100:cl=mono:d={total}",
         "-filter_complex", "[0:v][1:v]concat=n=2:v=1[v]", "-map", "[v]", "-map", "2:a",
         "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", str(path)],
        check=True,
    )


def test_a_frozen_screen_gives_fewer_clips_instead_of_padding(tmp_path: Path):
    src = tmp_path / "frozen.mp4"
    frozen_after(src, 30, 150)
    job = Job(source=src, out_dir=tmp_path / "out", clips=Options(count=3, min_len=15, max_len=25),
              render=RenderOptions(encoder="libx264"), captions=False, cache=False)
    logs: list[str] = []
    manifest = json.loads(run(job, log=logs.append).read_text())
    # two 15s clips 5s apart fit in the 30s that move (#209), the third would be a still screen
    assert len(manifest["clips"]) == 2
    assert all(c["start"] < 30 and c["end"] <= 36 for c in manifest["clips"])
    assert any(m.startswith("only 2 clips worth keeping, not 3 (") and "still screen" in m for m in logs), logs


def test_a_video_where_nothing_happens_says_so(tmp_path: Path):
    src = tmp_path / "still.mp4"
    frozen_after(src, 1, 60)
    job = Job(source=src, out_dir=tmp_path / "out", clips=Options(count=2, min_len=15, max_len=25),
              render=RenderOptions(encoder="libx264"), captions=False, cache=False)
    with pytest.raises(RuntimeError, match="nothing moves, nobody talks and nothing is loud"):
        run(job, log=lambda _m: None)


def test_a_short_video_says_the_clips_dont_fit(tmp_path: Path):
    src = tmp_path / "short.mp4"
    make_video(src, duration=40)
    job = Job(source=src, out_dir=tmp_path / "out", clips=Options(count=3, min_len=15, max_len=25),
              render=RenderOptions(encoder="libx264"), captions=False, cache=False)
    logs: list[str] = []
    manifest = json.loads(run(job, log=logs.append).read_text())
    assert f"only {len(manifest['clips'])} clip" in "\n".join(logs)
    assert any(m.endswith("fit, not 3") for m in logs) and not any("worth keeping" in m for m in logs)


def test_a_silent_track_skips_the_loudness_passes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # every pass on a silent track ends in "nothing to normalize", about 2s a clip on a real
    # recording (#195). The clip keeps its silent audio stream, and a re-render skips them too
    from clipwright import render
    from clipwright.pipeline import rerender_clip

    calls: list[tuple[float, float]] = []
    real = render.measure

    def counting(info: Any, start: float, end: float, *args: Any, **kwargs: Any) -> float | None:
        calls.append((start, end))
        return real(info, start, end, *args, **kwargs)

    monkeypatch.setattr(render, "measure", counting)
    src = tmp_path / "silent.mp4"
    frozen_after(src, 50, 60)
    job = Job(source=src, out_dir=tmp_path / "out", clips=Options(count=2, min_len=15, max_len=25),
              render=RenderOptions(encoder="libx264"), captions=False, cache=False)
    logs: list[str] = []
    path = run(job, log=logs.append)
    data = json.loads(path.read_text())
    assert any("audio track is silent" in m for m in logs)
    assert calls == []
    assert data["render"]["normalize_audio"] is False
    clip = probe(path.parent / data["clips"][0]["file"])
    assert clip.has_audio
    rerender_clip(path, 1, data["clips"][0]["start"] + 1, data["clips"][0]["end"], log=logs.append)
    assert calls == []


def test_a_rerender_of_an_old_silent_run_skips_the_loudness_pass(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # runs from before #195 saved normalize_audio: true for a silent track. Their analysis cache
    # knows it's silent, so a re-render doesn't measure it (#247). Without a cache it still does
    from clipwright import cache, render
    from clipwright.pipeline import rerender_clip

    calls: list[tuple[float, float]] = []
    real = render.measure

    def counting(info: Any, start: float, end: float, *args: Any, **kwargs: Any) -> float | None:
        calls.append((start, end))
        return real(info, start, end, *args, **kwargs)

    monkeypatch.setattr(render, "measure", counting)
    src = tmp_path / "silent.mp4"
    frozen_after(src, 50, 60)
    job = Job(source=src, out_dir=tmp_path / "out", clips=Options(count=1, min_len=15, max_len=25),
              render=RenderOptions(encoder="libx264"), captions=False)
    path = run(job, log=lambda _m: None)
    assert cache.AnalysisCache(src).audio_silent() is True
    data = json.loads(path.read_text())
    data["render"]["normalize_audio"] = True  # what the run would have saved before #195
    path.write_text(json.dumps(data))
    clip = data["clips"][0]

    rerender_clip(path, 1, clip["start"] + 1, clip["end"], log=lambda _m: None)
    assert calls == []
    assert probe(path.parent / clip["file"]).has_audio

    cache.cache_path(src).unlink()  # a --no-cache run from before has nothing to go by
    rerender_clip(path, 1, clip["start"], clip["end"], log=lambda _m: None)
    assert len(calls) == 1
