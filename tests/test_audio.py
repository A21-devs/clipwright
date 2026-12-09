import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from conftest import make_video

from clipwright import audio
from clipwright.audio import SILENCE_DB, loudness_curve, quiet_threshold, silences, zscore


def test_loudness_of_full_scale_sine_is_about_minus_3db():
    sr = 16000
    t = np.arange(sr * 2) / sr
    sine = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    db = loudness_curve(sine, sr, hop=0.5)
    assert len(db) == 4
    assert np.allclose(db, -3.01, atol=0.1)


def test_digital_silence_is_clamped():
    db = loudness_curve(np.zeros(16000, dtype=np.float32), 16000, hop=0.5)
    assert np.all(db == SILENCE_DB)


def test_too_short_input():
    assert len(loudness_curve(np.zeros(10, dtype=np.float32), 16000, hop=0.5)) == 0


def test_silences_found_and_min_length_respected():
    db = np.array([-20, -60, -60, -20, -60, -20, -60, -60, -60], dtype=float)
    assert silences(db, hop=0.5, threshold_db=-40, min_len=1.0) == [(0.5, 1.5), (3.0, 4.5)]


def test_loud_video_still_gets_quiet_points():
    # constant game music around -18 dB with a few dips to -27, never below -40
    db = np.full(200, -18.0)
    db[50:53] = -27.0
    db[120:124] = -27.5
    assert silences(db, hop=0.5, min_len=1.0) == [(25.0, 26.5), (60.0, 62.0)]


def test_real_silence_keeps_minus_40_floor():
    db = np.concatenate([np.full(50, -20.0), np.full(10, -60.0), np.full(50, -20.0)])
    assert quiet_threshold(db) == -40.0


def test_zscore_constant_is_zero():
    assert np.all(zscore(np.full(5, 7.0)) == 0)


def test_streamed_curve_matches_the_whole_track_exactly():
    rng = np.random.default_rng(3)
    pcm16 = (rng.standard_normal(16000 * 7 + 123) * 4000).astype(np.int16)
    whole = loudness_curve(pcm16.astype(np.float32) / 32768.0, 16000, hop=0.5)
    meter = audio._Meter(16000, 0.5)
    i = 0
    for size in [1, 7999, 8001, 30000, 5, 40000, 10**6]:  # pieces that don't line up with windows
        meter.add(pcm16[i:i + size])
        i += size
    assert np.array_equal(meter.result(), whole)


def test_samples_buffer_grows_and_trims():
    chunks = [np.full(1000, 16384, dtype=np.int16), np.full(2500, -32768, dtype=np.int16)]
    short = audio._Samples(1200)  # estimate too small: grows
    for c in chunks:
        short.add(c)
    out = short.result()
    assert len(out) == 3500 and out.dtype == np.float32
    assert out[0] == 0.5 and out[-1] == -1.0
    long = audio._Samples(100_000)  # far too big: the result doesn't keep the slack
    long.add(chunks[0])
    assert len(long.result()) == 1000 and long.result().base is None


@pytest.mark.ffmpeg
def test_read_loudness_on_a_real_file(tmp_path: Path):
    video = tmp_path / "v.mp4"
    make_video(video, duration=70)  # longer than two CHUNK_SECONDS reads
    db, samples = audio.read_loudness(video, 0.5, keep_samples=True, expected=70.0)
    pcm = audio.decode_pcm(video, expected=70.0)
    assert samples is not None and np.array_equal(samples, pcm)
    assert np.array_equal(db, loudness_curve(pcm, hop=0.5))
    assert db[85:105].mean() > db[:75].mean() + 20  # the loud burst from 40s to 55s
    db2, none = audio.read_loudness(video, 0.5)
    assert none is None and np.array_equal(db2, db)


@pytest.mark.ffmpeg
def test_unreadable_audio_raises_with_ffmpegs_message(tmp_path: Path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(RuntimeError, match="could not read the audio of bad.mp4"):
        audio.decode_pcm(bad)
    with pytest.raises(RuntimeError, match="could not read the audio of bad.mp4"):
        audio.read_loudness(bad)


@pytest.mark.ffmpeg
def test_buffer_is_sized_from_ffprobe_when_no_length_is_given(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    video = tmp_path / "v.mp4"
    make_video(video, duration=40)
    sizes: list[int] = []
    real = audio._Samples.__init__

    def spy(self: audio._Samples, expected: int) -> None:
        sizes.append(expected)
        real(self, expected)

    monkeypatch.setattr(audio._Samples, "__init__", spy)
    pcm = audio.decode_pcm(video)
    _db, kept = audio.read_loudness(video, keep_samples=True)
    assert kept is not None and np.array_equal(kept, pcm)
    assert len(sizes) == 2 and all(abs(n - 40 * audio.SAMPLE_RATE) < audio.SAMPLE_RATE for n in sizes)
    assert audio._seconds(tmp_path / "missing.mp4") == 0.0


@pytest.mark.ffmpeg
def test_buffer_from_start_to_the_end_is_sized_for_that_part(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    video = tmp_path / "v.mp4"
    make_video(video, duration=30)
    sizes: list[int] = []
    real = audio._Samples.__init__

    def spy(self: audio._Samples, expected: int) -> None:
        sizes.append(expected)
        real(self, expected)

    monkeypatch.setattr(audio._Samples, "__init__", spy)
    pcm = audio.decode_pcm(video, start=20.0)
    assert abs(len(pcm) - 10 * audio.SAMPLE_RATE) < audio.SAMPLE_RATE // 10
    assert abs(sizes[0] - 10 * audio.SAMPLE_RATE) < audio.SAMPLE_RATE // 10


@pytest.mark.ffmpeg
def test_decode_reports_rising_progress(tmp_path: Path):
    video = tmp_path / "v.mp4"
    make_video(video, duration=75)  # three CHUNK_SECONDS reads
    seen: list[float] = []
    audio.read_loudness(video, expected=75.0, on_progress=seen.append)
    assert len(seen) == 3 and seen == sorted(seen) and seen[0] > 0 and seen[-1] <= 0.99
    assert seen[0] == pytest.approx(30 / 75, abs=0.01)
    seen.clear()
    audio.decode_pcm(video, start=15.0, on_progress=seen.append)  # sized from ffprobe minus start
    assert len(seen) == 2 and seen[0] == pytest.approx(0.5, abs=0.01)
    seen.clear()
    audio.read_loudness(video, on_progress=seen.append)  # no estimate, nothing to report against
    assert seen == []


def test_progress_holds_below_one_when_the_audio_runs_long():
    chunks = [np.zeros(400, dtype=np.int16)] * 4
    seen: list[float] = []
    out = list(audio._reporting(chunks, 1000, seen.append))  # 1600 samples against 1000 expected
    assert len(out) == 4
    assert seen == [0.4, 0.8, 0.99]  # no repeats once it's capped


@pytest.mark.ffmpeg
@pytest.mark.parametrize("read", [lambda v, cb: audio.read_loudness(v, expected=75.0, on_progress=cb),
                                  lambda v, cb: audio.decode_pcm(v, on_progress=cb)])
def test_a_raising_callback_stops_ffmpeg_right_away(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, read: Any):
    video = tmp_path / "v.mp4"
    make_video(video, duration=75)
    started: list[subprocess.Popen[bytes]] = []
    real = subprocess.Popen

    def spy(*a: Any, **k: Any) -> subprocess.Popen[bytes]:
        proc = real(*a, **k)
        started.append(proc)
        return proc

    monkeypatch.setattr(audio.subprocess, "Popen", spy)

    def cancel(_f: float) -> None:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt) as held:  # `held` keeps the traceback alive
        read(video, cancel)
    assert held.value is not None
    decode = [p for p in started if "s16le" in p.args]
    assert len(decode) == 1 and decode[0].poll() is not None


@pytest.mark.ffmpeg
def test_read_curves_gives_each_hop_from_one_decode(tmp_path: Path):
    video = tmp_path / "v.mp4"
    make_video(video, duration=40)
    (coarse, fine), samples = audio.read_curves(video, (0.5, 0.05), keep_samples=True, expected=40.0)
    assert samples is not None
    assert np.array_equal(coarse, loudness_curve(samples, hop=0.5))
    assert np.array_equal(fine, loudness_curve(samples, hop=0.05))
    assert np.array_equal(coarse, audio.read_loudness(video, 0.5)[0])
