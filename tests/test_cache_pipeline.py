"""analyze() reusing the loudness curve and scene cuts saved next to the video."""

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from clipwright import audio, pipeline, scenes, transcribe
from clipwright import cache as cache_module
from clipwright.cache import AnalysisCache, cache_path
from clipwright.motion import Motion
from clipwright.probe import MediaInfo, probe


def info_for(path: Path, has_audio: bool = True) -> MediaInfo:
    return MediaInfo(path=path, duration=60.0, width=1920, height=1080, fps=30.0, has_audio=has_audio,
                     video_stream=0)


class Counts:
    def __init__(self) -> None:
        self.decodes = 0
        self.scene_runs = 0


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch) -> Counts:
    counts = Counts()

    def decode(_path: Path, *_a: object, **_k: object) -> np.ndarray:
        counts.decodes += 1
        t = np.arange(60 * audio.SAMPLE_RATE) / audio.SAMPLE_RATE
        # quiet tone with a loud stretch in the middle, so the curve isn't flat
        return (np.where((t > 20) & (t < 30), 0.8, 0.02) * np.sin(2 * np.pi * 220 * t)).astype(np.float32)

    def scan(_path: Path, _stream: int = 0, *_a: object, **_k: object) -> tuple[list[float], Motion]:
        counts.scene_runs += 1
        # 60s at 5 fps, moving a lot from 40s on
        cols = np.where(np.arange(300)[:, None] >= 200, 8.0, 0.5).repeat(4, axis=1).astype(np.float32)
        return [12.0, 31.5], Motion(5.0, cols)

    monkeypatch.setattr(audio, "decode_pcm", decode)
    monkeypatch.setattr(scenes, "scan", scan)
    return counts


@pytest.fixture
def video(tmp_path: Path) -> Path:
    v = tmp_path / "game.mp4"
    v.write_bytes(b"stand-in, the decoders are faked")
    return v


def analyze(video: Path, **job: Any) -> pipeline.segment.Signals:
    sig, _words = pipeline.analyze(info_for(video), pipeline.Job(source=video, captions=False, **job),
                                   log=lambda _m: None)
    return sig


def test_second_run_reuses_loudness_and_cuts(video: Path, fakes: Counts):
    first = analyze(video)
    assert cache_path(video).exists()
    assert (fakes.decodes, fakes.scene_runs) == (1, 1)

    second = analyze(video)
    assert (fakes.decodes, fakes.scene_runs) == (1, 1)
    assert second.cuts == first.cuts == (12.0, 31.5)
    np.testing.assert_array_equal(second.loudness, first.loudness)
    assert second.boundaries == first.boundaries
    assert first.motion is not None and second.motion is not None
    np.testing.assert_array_equal(second.motion, first.motion)


@pytest.mark.ffmpeg
def test_generated_video_has_identical_signals_on_cache_hit(tmp_path: Path):
    source = tmp_path / "tone.mp4"
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=160x90:r=15:d=12",
        "-f", "lavfi", "-i", "sine=f=300:d=12",
        "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", str(source),
    ], check=True)
    info = probe(source)
    expected, _ = pipeline.analyze(info, pipeline.Job(source=source, captions=False, cache=False), log=lambda _: None)
    pipeline.analyze(info, pipeline.Job(source=source, captions=False), log=lambda _: None)
    logs: list[str] = []
    actual, _ = pipeline.analyze(info, pipeline.Job(source=source, captions=False), log=logs.append)

    assert "reading audio (loudness from the analysis cache)" in logs
    assert "scene cuts and motion from the analysis cache" in logs
    assert actual.cuts == expected.cuts
    assert actual.boundaries == expected.boundaries
    np.testing.assert_array_equal(actual.loudness, expected.loudness)
    assert actual.motion is not None and expected.motion is not None
    np.testing.assert_array_equal(actual.motion, expected.motion)


def test_motion_is_on_the_loudness_timeline(video: Path, fakes: Counts):
    sig = analyze(video)
    assert sig.motion is not None and len(sig.motion) == len(sig.loudness) == 120
    # z-scored: the still part is below average, the busy part from 40s above it
    assert sig.motion[:78].max() < 0 < sig.motion[82:].min()


def test_a_cache_without_motion_scans_again(video: Path, fakes: Counts):
    analyze(video)
    # what a cache written before motion was measured looks like
    saved = json.loads(cache_path(video).read_text(encoding="utf-8"))
    del saved["motion"]
    cache_path(video).write_text(json.dumps(saved), encoding="utf-8")
    sig = analyze(video)
    assert (fakes.decodes, fakes.scene_runs) == (1, 2)
    assert sig.motion is not None and sig.motion[82:].min() > 0
    assert AnalysisCache(video).get_motion(scenes.FPS) is not None


def test_cache_off_neither_reads_nor_writes(video: Path, fakes: Counts):
    analyze(video)
    analyze(video, cache=False)
    assert (fakes.decodes, fakes.scene_runs) == (2, 2)
    cache_path(video).unlink()
    analyze(video, cache=False)
    assert not cache_path(video).exists()


def test_other_hop_decodes_again_but_keeps_the_cuts(video: Path, fakes: Counts):
    analyze(video)
    sig = analyze(video, hop=0.25)
    assert (fakes.decodes, fakes.scene_runs) == (2, 1)
    assert len(sig.loudness) == 240


def test_silent_track_is_remembered(video: Path, monkeypatch: pytest.MonkeyPatch, fakes: Counts):
    decodes: list[int] = []

    def silence(*_a: object, **_k: object) -> np.ndarray:
        decodes.append(1)
        return np.zeros(60 * audio.SAMPLE_RATE, dtype=np.float32)

    monkeypatch.setattr(audio, "decode_pcm", silence)
    logs: list[str] = []
    for _ in range(2):
        sig, _ = pipeline.analyze(info_for(video), pipeline.Job(source=video, captions=False), log=logs.append)
        assert not sig.loudness.any() and sig.boundaries == ()
    assert len(decodes) == 1
    assert sum("silent" in m for m in logs) == 2
    assert AnalysisCache(video).get_audio(0.5) is not None


def test_whisper_still_gets_samples_when_loudness_is_cached(video: Path, fakes: Counts,
                                                             monkeypatch: pytest.MonkeyPatch):
    analyze(video)  # no captions: caches loudness only
    heard: list[int] = []

    def fake_transcribe(pcm: np.ndarray, *_a: object, **_k: object) -> list[transcribe.Word]:
        heard.append(len(pcm))
        return [transcribe.Word(21.0, 21.4, "hello.")]

    monkeypatch.setattr(transcribe, "available", lambda: True)
    monkeypatch.setattr(transcribe, "transcribe", fake_transcribe)
    _sig, words = pipeline.analyze(info_for(video), pipeline.Job(source=video), log=lambda _m: None)
    assert heard == [60 * audio.SAMPLE_RATE] and words
    assert fakes.decodes == 2


def test_unwritable_cache_is_only_a_log_line(video: Path, fakes: Counts, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(AnalysisCache, "save", lambda _self: False)
    logs: list[str] = []
    pipeline.analyze(info_for(video), pipeline.Job(source=video, captions=False), log=logs.append)
    assert any("couldn't write game.mp4.clipwright.json" in m for m in logs)


def test_edited_video_is_analyzed_again(video: Path, fakes: Counts):
    analyze(video)
    video.write_bytes(b"re-exported, different size now")
    analyze(video)
    assert (fakes.decodes, fakes.scene_runs) == (2, 2)


class Whisper:
    def __init__(self, words: list[transcribe.Word]) -> None:
        self.words = words
        self.calls: list[tuple[str, str | None]] = []

    def __call__(self, _pcm: np.ndarray, model: str, language: str | None = None,
                 **_k: object) -> list[transcribe.Word]:
        self.calls.append((model, language))
        return list(self.words)


@pytest.fixture
def whisper(monkeypatch: pytest.MonkeyPatch) -> Whisper:
    fake = Whisper([transcribe.Word(21.0, 21.4, "no"), transcribe.Word(21.4, 21.9, "way.")])
    monkeypatch.setattr(transcribe, "available", lambda: True)
    monkeypatch.setattr(transcribe, "transcribe", fake)
    return fake


def captioned(video: Path, **job: Any) -> tuple[pipeline.segment.Signals, list[transcribe.Word]]:
    return pipeline.analyze(info_for(video), pipeline.Job(source=video, **job), log=lambda _m: None)


def test_second_captioned_run_skips_decode_and_whisper(video: Path, fakes: Counts, whisper: Whisper):
    sig1, words1 = captioned(video)
    sig2, words2 = captioned(video)
    assert whisper.calls == [("small", None)]
    assert fakes.decodes == 1
    assert words2 == words1
    assert sig2.boundaries == sig1.boundaries and sig2.speech is not None


def test_transcripts_are_kept_per_model_and_language(video: Path, fakes: Counts, whisper: Whisper):
    captioned(video)
    captioned(video, whisper_model="tiny")
    captioned(video, language="en")
    captioned(video, whisper_model="tiny")
    assert whisper.calls == [("small", None), ("tiny", None), ("small", "en")]


def test_no_speech_is_cached_too(video: Path, fakes: Counts, whisper: Whisper):
    whisper.words = []
    for _ in range(2):
        _sig, words = captioned(video)
        assert words == []
    assert len(whisper.calls) == 1


def test_cached_transcript_works_without_faster_whisper(video: Path, fakes: Counts, whisper: Whisper,
                                                         monkeypatch: pytest.MonkeyPatch):
    _sig, words = captioned(video)
    monkeypatch.setattr(transcribe, "available", lambda: False)
    assert captioned(video)[1] == words


def test_failed_transcription_keeps_audio_and_cuts(video: Path, fakes: Counts, monkeypatch: pytest.MonkeyPatch):
    def crash(*_a: object, **_k: object) -> list[transcribe.Word]:
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(transcribe, "available", lambda: True)
    monkeypatch.setattr(transcribe, "transcribe", crash)
    with pytest.raises(RuntimeError):
        captioned(video)
    saved = AnalysisCache(video)
    assert saved.get_audio(0.5) is not None and saved.get_cuts(0.35, 5) == [12.0, 31.5]
    assert saved.get_words("small", None) is None


def test_progress_still_reports_transcribe_on_a_hit(video: Path, fakes: Counts, whisper: Whisper):
    captioned(video)
    events: list[tuple[str, float]] = []
    pipeline.analyze(info_for(video), pipeline.Job(source=video), log=lambda _m: None,
                     progress=lambda s, f: events.append((s, f)))
    assert ("transcribe", 0.0) in events and ("transcribe", 1.0) in events


def test_unwritable_cache_warns_once_and_stops_trying(video: Path, fakes: Counts, whisper: Whisper,
                                                      monkeypatch: pytest.MonkeyPatch):
    attempts: list[str] = []

    def refuse(src: object, _dst: object) -> None:
        attempts.append(str(src))
        raise PermissionError("read-only folder")

    monkeypatch.setattr(cache_module.os, "replace", refuse)
    logs: list[str] = []
    _sig, words = pipeline.analyze(info_for(video), pipeline.Job(source=video), log=logs.append)
    assert words  # the run itself carries on
    assert len(attempts) == 1
    assert sum("couldn't write" in m for m in logs) == 1
    assert not cache_path(video).exists()
    assert not list(video.parent.glob("*.tmp"))


def test_keywords_become_hits_and_are_logged(video: Path, fakes: Counts, whisper: Whisper):
    logs: list[str] = []
    sig, _ = pipeline.analyze(info_for(video), pipeline.Job(source=video, keywords=["no way", "clutch"]),
                              log=logs.append)
    assert sig.keywords == ((21.0, "no way"),)
    assert 'keywords: "no way" 1x, "clutch" 0x' in logs


def test_keywords_without_a_transcript_warn(video: Path, fakes: Counts, whisper: Whisper):
    whisper.words = []
    logs: list[str] = []
    sig, _ = pipeline.analyze(info_for(video), pipeline.Job(source=video, keywords=["clutch"]), log=logs.append)
    assert sig.keywords == ()
    assert any("--keywords can't find anything" in m for m in logs)
