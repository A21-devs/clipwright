"""analyze() reusing the loudness curve and scene cuts saved next to the video."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from clipwright import audio, pipeline, scenes, transcribe
from clipwright import cache as cache_module
from clipwright.cache import AnalysisCache, cache_path
from clipwright.motion import Motion
from clipwright.probe import MediaInfo


def info_for(path: Path, has_audio: bool = True) -> MediaInfo:
    return MediaInfo(path=path, duration=60.0, width=1920, height=1080, fps=30.0, has_audio=has_audio,
                     video_stream=0)


def as_chunks(make: Any) -> Any:
    """A fake audio._pcm_chunks that yields what `make` returns (float samples) as 16-bit chunks,
    so decode_pcm and read_loudness both run their real code on it."""

    def chunks(*a: object, **k: object) -> Any:
        x = np.round(np.asarray(make(*a, **k)) * 32767).astype(np.int16)
        step = int(audio.SAMPLE_RATE * audio.CHUNK_SECONDS)
        for i in range(0, len(x), step):
            yield x[i:i + step]

    return chunks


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

    monkeypatch.setattr(audio, "_pcm_chunks", as_chunks(decode))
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
    # the cache rounds dB to 2 places, the z-scores barely move
    assert np.allclose(second.loudness, first.loudness, atol=1e-3)
    assert second.boundaries == first.boundaries
    assert first.motion is not None and second.motion is not None
    assert np.allclose(second.motion, first.motion, atol=0.01)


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

    monkeypatch.setattr(audio, "_pcm_chunks", as_chunks(silence))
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
    fake = Whisper([transcribe.Word(21.0, 21.4, "hello.")])
    monkeypatch.setattr(transcribe, "available", lambda: True)
    monkeypatch.setattr(transcribe, "transcribe_windows", fake)
    _sig, words = pipeline.analyze(info_for(video), pipeline.Job(source=video), log=lambda _m: None)
    assert fake.heard == [60 * audio.SAMPLE_RATE] and words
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
        self.heard: list[int] = []

    def __call__(self, read: Any, windows: list[tuple[float, float]], model: str, language: str | None = None,
                 **_k: object) -> list[transcribe.Word]:
        self.calls.append((model, language))
        self.heard = [len(read(a, b - a)) for a, b in windows]
        return list(self.words)


@pytest.fixture
def whisper(monkeypatch: pytest.MonkeyPatch) -> Whisper:
    fake = Whisper([transcribe.Word(21.0, 21.4, "no"), transcribe.Word(21.4, 21.9, "way.")])
    monkeypatch.setattr(transcribe, "available", lambda: True)
    monkeypatch.setattr(transcribe, "transcribe_windows", fake)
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
    monkeypatch.setattr(transcribe, "transcribe_windows", crash)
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


def test_samples_are_only_kept_when_whisper_will_run(video: Path, fakes: Counts, whisper: Whisper,
                                                      monkeypatch: pytest.MonkeyPatch):
    kept: list[bool] = []
    real = audio.read_loudness

    def spy(*a: Any, **k: Any) -> Any:
        kept.append(k["keep_samples"])
        return real(*a, **k)

    monkeypatch.setattr(audio, "read_loudness", spy)
    analyze(video, cache=False)  # captions off
    captioned(video, cache=False)
    captioned(video)  # fills the cache with the transcript
    captioned(video, hop=0.25)  # loudness has to be read again, the transcript is cached
    assert kept == [False, True, True, False]


def test_short_video_gives_whisper_the_kept_samples(video: Path, fakes: Counts, whisper: Whisper):
    captioned(video, cache=False)
    assert whisper.heard == [60 * audio.SAMPLE_RATE]
    assert fakes.decodes == 1


def test_long_video_is_transcribed_a_window_at_a_time(video: Path, whisper: Whisper,
                                                      monkeypatch: pytest.MonkeyPatch):
    """With 20 s windows the 60 s fake track is too long to keep, so each window is decoded on its
    own with ffmpeg's -ss/-t, cut at the quiet points of the curve."""
    reads: list[tuple[float | None, float | None]] = []

    def chunks(_path: Path, sample_rate: int, start: float | None, duration: float | None) -> Any:
        reads.append((start, duration))
        t = np.arange(60 * sample_rate) / sample_rate
        # loud, with a dip to silence at 19 s and 41 s for the cuts to find
        x = np.where((np.abs(t - 19.25) < 0.25) | (np.abs(t - 41.25) < 0.25), 0.0, 0.5 * np.sin(2 * np.pi * 220 * t))
        a = int((start or 0.0) * sample_rate)
        b = len(x) if duration is None else a + int(duration * sample_rate)
        yield np.round(x[a:b] * 32767).astype(np.int16)

    kept: list[bool] = []
    real = audio.read_loudness

    def spy(*a: Any, **k: Any) -> Any:
        kept.append(k["keep_samples"])
        return real(*a, **k)

    monkeypatch.setattr(audio, "_pcm_chunks", chunks)
    monkeypatch.setattr(audio, "read_loudness", spy)
    monkeypatch.setattr(scenes, "scan", lambda *_a, **_k: ([], Motion(5.0, np.zeros((300, 4), np.float32))))
    monkeypatch.setattr(transcribe, "WINDOW_SECONDS", 20.0)
    monkeypatch.setattr(transcribe, "CUT_SEARCH", 5.0)
    logs: list[str] = []
    pipeline.analyze(info_for(video), pipeline.Job(source=video, cache=False), log=logs.append)
    assert kept == [False]
    assert reads == [(None, None), (0.0, 19.25), (19.25, 22.0), (41.25, 18.75)]
    assert whisper.heard == [19.25 * audio.SAMPLE_RATE, 22 * audio.SAMPLE_RATE, 18.75 * audio.SAMPLE_RATE]
    assert "transcribing in 3 parts of about 20s" in logs


def test_audio_stage_moves_while_decoding(video: Path, fakes: Counts):
    events: list[tuple[str, float]] = []
    pipeline.analyze(info_for(video), pipeline.Job(source=video, captions=False), log=lambda _m: None,
                     progress=lambda s, f: events.append((s, f)))
    seen = [f for s, f in events if s == "audio"]
    # 60 s of fake audio in two 30 s chunks
    assert seen == [0.0, pytest.approx(0.5), pytest.approx(0.99), 1.0]


def test_jumpcut_on_a_loudness_hit_decodes_once_for_pauses_and_whisper(video: Path, fakes: Counts,
                                                                        whisper: Whisper):
    from clipwright.render import RenderOptions

    analyze(video)  # no captions: caches loudness only
    sig, words = captioned(video, render=RenderOptions(jumpcut=True))
    assert fakes.decodes == 2  # the first run, then one for the 50 ms curve that whisper reuses
    assert whisper.heard == [60 * audio.SAMPLE_RATE] and words
    assert sig.pauses is not None


def test_second_jumpcut_run_reuses_the_pauses(video: Path, fakes: Counts):
    from clipwright.render import RenderOptions

    first = analyze(video, render=RenderOptions(jumpcut=True))
    assert fakes.decodes == 1  # the 0.5 s and 50 ms curves come out of one decode
    second = analyze(video, render=RenderOptions(jumpcut=True))
    assert fakes.decodes == 1
    assert first.pauses and second.pauses == first.pauses


def test_jumpcut_with_another_max_finds_the_pauses_again(video: Path, fakes: Counts):
    from clipwright.render import RenderOptions
    from clipwright.segment import Options

    analyze(video, render=RenderOptions(jumpcut=True))
    analyze(video, render=RenderOptions(jumpcut=True), clips=Options(max_len=20.0, min_len=10.0))
    assert fakes.decodes == 2
    # both are kept, so going back and forth between them (two platform presets) doesn't decode
    analyze(video, render=RenderOptions(jumpcut=True), clips=Options(max_len=20.0, min_len=10.0))
    analyze(video, render=RenderOptions(jumpcut=True))
    assert fakes.decodes == 2


def test_a_cache_without_pauses_still_reuses_the_loudness(video: Path, fakes: Counts):
    from clipwright.render import RenderOptions

    first = analyze(video, render=RenderOptions(jumpcut=True))
    # what a cache written before the pauses were saved looks like
    saved = json.loads(cache_path(video).read_text(encoding="utf-8"))
    del saved["pauses"]
    cache_path(video).write_text(json.dumps(saved), encoding="utf-8")
    second = analyze(video, render=RenderOptions(jumpcut=True))
    assert fakes.decodes == 2
    assert second.pauses == first.pauses
    assert np.allclose(second.loudness, first.loudness, atol=1e-3)
    # and they're saved again, so the run after that doesn't decode
    analyze(video, render=RenderOptions(jumpcut=True))
    assert fakes.decodes == 2


def test_pauses_from_older_rules_are_found_again(video: Path, fakes: Counts, monkeypatch: pytest.MonkeyPatch):
    from clipwright import jumpcut
    from clipwright.render import RenderOptions

    analyze(video, render=RenderOptions(jumpcut=True))
    monkeypatch.setattr(jumpcut, "REVISION", jumpcut.REVISION + 1)
    analyze(video, render=RenderOptions(jumpcut=True))
    assert fakes.decodes == 2


def test_no_jumpcut_run_leaves_the_pauses_alone(video: Path, fakes: Counts):
    from clipwright.render import RenderOptions

    analyze(video, render=RenderOptions(jumpcut=True))
    analyze(video)
    assert fakes.decodes == 1
    assert "pauses" in json.loads(cache_path(video).read_text(encoding="utf-8"))
