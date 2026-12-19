import sys
import types
from dataclasses import dataclass, field

import numpy as np
import pytest

from clipwright import transcribe
from clipwright.transcribe import Word, plan_windows

SR = transcribe.SAMPLE_RATE


def plan(db: np.ndarray, hop: float, duration: float) -> list[tuple[float, float]]:
    """The planner with 10 minute windows and a 30 s search, which the numbers below are made for."""
    return plan_windows(db, hop, duration, 600.0, 30.0)


def test_default_windows_keep_whisper_features_small():
    # faster-whisper's feature extraction peaks at ~1 MB per second of audio it's given, so no
    # window may be longer than about 140 s with the defaults
    rng = np.random.default_rng(2)
    windows = plan_windows(rng.uniform(-40, -10, 3 * 3600 * 2), 0.5, 3 * 3600.0)
    assert max(b - a for a, b in windows) <= transcribe.WINDOW_SECONDS + transcribe.CUT_SEARCH <= 140
    assert len(windows) == pytest.approx(3 * 3600 / transcribe.WINDOW_SECONDS, abs=6)


def test_short_audio_is_one_window():
    db = np.full(100, -20.0)
    assert plan(db, 0.5, 50.0) == [(0.0, 50.0)]
    # up to length + search still fits in one window
    assert plan(np.full(1260, -20.0), 0.5, 630.0) == [(0.0, 630.0)]


def test_nothing_to_plan_for_no_audio():
    assert plan(np.zeros(0), 0.5, 0.0) == []


def test_cut_goes_to_the_quietest_point_near_the_plan():
    db = np.full(3000, -20.0)  # 25 minutes at hop 0.5
    db[1180] = -45.0  # 590 s, inside 600 +- 30
    db[2500] = -60.0  # quieter, but 650 s past the first cut, out of the search range for the first one
    windows = plan(db, 0.5, 1500.0)
    assert windows[0] == (0.0, 590.25)
    assert windows[1][0] == 590.25
    # 590 + 600 = 1190 +- 30 is all -20, so the cut stays on the plan
    assert windows[1][1] == 1190.25
    assert windows[2] == (1190.25, 1500.0)


def test_flat_curve_cuts_on_the_plan():
    assert plan(np.full(3000, -20.0), 0.5, 1500.0) == [(0.0, 599.75), (599.75, 1199.75), (1199.75, 1500.0)]


def test_windows_are_back_to_back_and_cover_everything():
    rng = np.random.default_rng(1)
    db = rng.uniform(-40, -10, 3 * 3600 * 2)
    windows = plan(db, 0.5, 3 * 3600.0)
    assert windows[0][0] == 0.0 and windows[-1][1] == 3 * 3600.0
    assert all(a[1] == b[0] for a, b in zip(windows, windows[1:], strict=False))
    lengths = [b - a for a, b in windows]
    assert all(570 <= n <= 630 for n in lengths[:-1])
    assert lengths[-1] <= 630 + 30


def test_short_tail_is_merged_into_the_last_window():
    db = np.full(2500, -20.0)
    db[1199] = -50.0  # cut at 599.75
    windows = plan(db, 0.5, 1210.0)
    # 1210 - 599.75 = 610 fits in one window, no 10 s piece at the end
    assert windows == [(0.0, 599.75), (599.75, 1210.0)]


def test_curve_shorter_than_the_duration_cuts_on_the_plan():
    windows = plan(np.full(10, -20.0), 0.5, 1500.0)
    assert windows[0] == (0.0, 600.0)
    assert windows[-1][1] == 1500.0


@dataclass
class Fake:
    """Records what the fake WhisperModel saw. Each call answers with one word 1 s into the
    audio it was given, named after its length in seconds."""
    loads: list[str] = field(default_factory=list)
    calls: list[tuple[str, int]] = field(default_factory=list)
    fail_on_cuda: bool = False
    languages: list[str | None] = field(default_factory=list)  # what each call was asked for
    detects: list[str] = field(default_factory=list)  # what each call detects, "en" when empty
    silent: set[int] = field(default_factory=set)  # calls (by number) that hear no speech


def install(monkeypatch: pytest.MonkeyPatch) -> Fake:
    fake = Fake()

    @dataclass
    class W:
        word: str
        start: float
        end: float

    @dataclass
    class Seg:
        end: float
        words: list[W]

    class WhisperModel:
        def __init__(self, path: str, device: str, compute_type: str) -> None:
            self.device = device
            fake.loads.append(device)

        def transcribe(self, audio: np.ndarray, language: str | None = None, **_kw: object):
            call = len(fake.calls)
            fake.calls.append((self.device, len(audio)))
            fake.languages.append(language)
            seconds = len(audio) / SR

            def segments():
                if fake.fail_on_cuda and self.device == "cuda":
                    raise RuntimeError("Library cublas64_12.dll is not found or cannot be loaded")
                if call not in fake.silent:
                    yield Seg(seconds, [W(f" {seconds:g}s", 1.0, 1.5)])

            detected = language or (fake.detects[call] if call < len(fake.detects) else "en")
            return segments(), types.SimpleNamespace(language=detected)

    pkg = types.ModuleType("faster_whisper")
    pkg.WhisperModel = WhisperModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "faster_whisper", pkg)
    monkeypatch.setattr(transcribe, "_add_cuda_dll_dirs", lambda: None)
    monkeypatch.setattr(transcribe, "ensure_model", lambda size, _log: size)
    return fake


def reader(reads: list[tuple[float, float]]):
    def read(start: float, duration: float) -> np.ndarray:
        reads.append((start, duration))
        return np.zeros(int(duration * SR), dtype=np.float32)
    return read


WINDOWS = [(0.0, 590.0), (590.0, 1200.0), (1200.0, 1500.0)]


def test_each_window_is_read_when_needed_and_words_are_on_the_video_timeline(monkeypatch: pytest.MonkeyPatch):
    fake = install(monkeypatch)
    reads: list[tuple[float, float]] = []
    seen: list[float] = []
    words = transcribe.transcribe_windows(reader(reads), WINDOWS, device="cuda", log=lambda _m: None,
                                          on_progress=seen.append)
    assert fake.loads == ["cuda"]  # one model for all windows
    assert reads == [(0.0, 590.0), (590.0, 610.0), (1200.0, 300.0)]
    assert [c[1] for c in fake.calls] == [590 * SR, 610 * SR, 300 * SR]
    assert words == [Word(1.0, 1.5, "590s"), Word(591.0, 591.5, "610s"), Word(1201.0, 1201.5, "300s")]
    assert seen == pytest.approx([590 / 1500, 1200 / 1500, 1.0])


def test_progress_moves_past_a_window_without_speech(monkeypatch: pytest.MonkeyPatch):
    fake = install(monkeypatch)
    seen: list[float] = []
    real_load = transcribe._load

    def load(size: str, device: str, log: object) -> object:
        model = real_load(size, device, log)  # type: ignore[arg-type]
        answer = model.transcribe  # type: ignore[attr-defined]

        def transcribe_(audio: np.ndarray, **kw: object):
            if len(fake.calls) == 1:  # the second window is all music, no segments
                fake.calls.append(("quiet", len(audio)))
                return iter(()), None
            return answer(audio, **kw)

        model.transcribe = transcribe_  # type: ignore[attr-defined]
        return model

    monkeypatch.setattr(transcribe, "_load", load)
    transcribe.transcribe_windows(reader([]), WINDOWS, device="cpu", log=lambda _m: None, on_progress=seen.append)
    assert seen == pytest.approx([590 / 1500, 1200 / 1500, 1.0])


def test_cuda_failure_starts_every_window_over_on_the_cpu(monkeypatch: pytest.MonkeyPatch):
    fake = install(monkeypatch)
    fake.fail_on_cuda = True
    reads: list[tuple[float, float]] = []
    logs: list[str] = []
    words = transcribe.transcribe_windows(reader(reads), WINDOWS, log=logs.append)
    assert fake.loads == ["cuda", "cpu"]
    assert [w.start for w in words] == [1.0, 591.0, 1201.0]  # nothing from the failed attempt
    assert reads[0] == (0.0, 590.0) and reads[1:] == [(0.0, 590.0), (590.0, 610.0), (1200.0, 300.0)]
    assert any(m.startswith("GPU transcription unavailable") for m in logs)


def test_no_windows_loads_nothing(monkeypatch: pytest.MonkeyPatch):
    fake = install(monkeypatch)
    assert transcribe.transcribe_windows(reader([]), [], log=lambda _m: None) == []
    assert fake.loads == []


def test_whole_array_is_still_one_call(monkeypatch: pytest.MonkeyPatch):
    fake = install(monkeypatch)
    audio = np.zeros(90 * SR, dtype=np.float32)
    words = transcribe.transcribe(audio, device="cpu", log=lambda _m: None)
    assert fake.calls == [("cpu", 90 * SR)]
    assert words == [Word(1.0, 1.5, "90s")]


def test_language_from_the_first_window_with_speech_is_used_for_the_rest(monkeypatch: pytest.MonkeyPatch):
    fake = install(monkeypatch)
    fake.silent = {0}  # intro music: nothing heard, and its guess ("cy") isn't kept
    fake.detects = ["cy", "de", "en"]
    logs: list[str] = []
    words = transcribe.transcribe_windows(reader([]), WINDOWS, device="cpu", log=logs.append)
    assert fake.languages == [None, None, "de"]
    assert "language: de (detected at 590s, used for the rest)" in logs
    assert len(words) == 2


def test_a_given_language_is_never_replaced(monkeypatch: pytest.MonkeyPatch):
    fake = install(monkeypatch)
    fake.detects = ["de", "de", "de"]
    logs: list[str] = []
    transcribe.transcribe_windows(reader([]), WINDOWS, device="cpu", language="en", log=logs.append)
    assert fake.languages == ["en", "en", "en"]
    assert not any(m.startswith("language:") for m in logs)


def test_one_window_says_nothing_about_the_language(monkeypatch: pytest.MonkeyPatch):
    fake = install(monkeypatch)
    logs: list[str] = []
    transcribe.transcribe(np.zeros(90 * SR, dtype=np.float32), device="cpu", log=logs.append)
    assert fake.languages == [None]
    assert not any(m.startswith("language:") for m in logs)


def tone_at(seconds: float, start: float, end: float, noise: float = 0.003,
            more: tuple[tuple[float, float], ...] = ()) -> np.ndarray:
    """seconds of low noise with a loud tone from start to end, like a word after a pause, and
    one more tone for each (start, end) in `more`."""
    rng = np.random.default_rng(0)
    audio = rng.normal(0, noise, int(seconds * SR)).astype(np.float32)
    for a, b in ((start, end), *more):
        t = np.arange(int(a * SR), int(b * SR))
        audio[t] += 0.3 * np.sin(2 * np.pi * 220 * t / SR).astype(np.float32)
    return audio


def test_first_word_moves_to_where_its_sound_starts():
    curve = transcribe.onset_curve(tone_at(5.0, 1.4, 1.8))
    # whisper said 1.0, 0.4 s early from the VAD padding; the window starts at 100 s
    word = transcribe.snap_first_word(Word(101.0, 101.8, "Okay"), curve, 100.0)
    assert word.start == pytest.approx(101.4, abs=0.02)
    assert word.end == 101.8 and word.text == "Okay"


def test_first_word_is_never_moved_earlier():
    curve = transcribe.onset_curve(tone_at(5.0, 1.0, 1.8))
    word = Word(1.2, 1.8, "late")
    assert transcribe.snap_first_word(word, curve, 0.0) == word


def test_first_word_without_a_clear_onset_is_left_alone():
    flat = transcribe.onset_curve(np.zeros(5 * SR, dtype=np.float32))
    assert transcribe.snap_first_word(Word(1.0, 1.5, "a"), flat, 0.0) == Word(1.0, 1.5, "a")
    noise = transcribe.onset_curve(tone_at(5.0, 0.0, 0.0, noise=0.05))  # steady noise, no tone
    assert transcribe.snap_first_word(Word(1.0, 1.5, "a"), noise, 0.0) == Word(1.0, 1.5, "a")
    # a word past the end of the curve
    assert transcribe.snap_first_word(Word(9.0, 9.5, "a"), noise, 0.0) == Word(9.0, 9.5, "a")


def test_an_onset_at_the_end_of_the_span_is_not_taken():
    # sound only in the last 10 ms of whisper's span: most likely the next word, so the word
    # keeps its start instead of shrinking to one frame
    curve = transcribe.onset_curve(tone_at(5.0, 1.49, 1.8))
    assert transcribe.snap_first_word(Word(1.0, 1.5, "cut"), curve, 0.0) == Word(1.0, 1.5, "cut")
    # an onset that leaves 0.1 s or more is taken
    curve = transcribe.onset_curve(tone_at(5.0, 1.38, 1.8))
    assert transcribe.snap_first_word(Word(1.0, 1.5, "cut"), curve, 0.0).start == pytest.approx(1.38, abs=0.02)
    # exactly 0.1 s too, though the onset's time comes out as 1.4000000000000001 in floats
    curve = transcribe.onset_curve(tone_at(5.0, 1.4, 1.8))
    assert transcribe.snap_first_word(Word(1.06, 1.5, "cut"), curve, 0.0) == Word(1.4, 1.5, "cut")


def test_onset_curve_matches_the_loudness_curve_without_a_float64_copy():
    import tracemalloc

    from clipwright.audio import loudness_curve

    audio = tone_at(140.0, 30.0, 31.0, noise=0.05)
    tracemalloc.start()
    try:
        curve = transcribe.onset_curve(audio)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    np.testing.assert_allclose(curve, loudness_curve(audio, SR, transcribe.ONSET_HOP), atol=1e-3)
    assert peak < audio.nbytes / 2  # loudness_curve peaks at 4x the samples (36 MB here)


def test_only_the_first_word_of_each_window_is_snapped(monkeypatch: pytest.MonkeyPatch):
    install(monkeypatch)
    snapped: list[tuple[Word, float]] = []

    def snap(word: Word, curve: np.ndarray, offset: float, limit: float | None = None) -> Word:
        snapped.append((word, offset))
        assert len(curve) == pytest.approx((590.0 if offset == 0 else 610.0 if offset == 590 else 300.0) * 100)
        return Word(word.start + 0.25, word.end, word.text)

    monkeypatch.setattr(transcribe, "snap_first_word", snap)
    words = transcribe.transcribe_windows(reader([]), WINDOWS, device="cpu", log=lambda _m: None)
    assert [o for _w, o in snapped] == [0.0, 590.0, 1200.0]
    assert [w.start for w in words] == [1.25, 591.25, 1201.25]


def test_words_after_a_pause_are_snapped_and_the_rest_are_not(monkeypatch: pytest.MonkeyPatch):
    snapped: list[str] = []

    def snap(word: Word, curve: np.ndarray, offset: float, limit: float | None = None) -> Word:
        snapped.append(word.text)
        return Word(word.start + 0.1, word.end, word.text)

    monkeypatch.setattr(transcribe, "snap_first_word", snap)
    words = [Word(1.0, 1.4, "first"), Word(1.5, 1.9, "close"), Word(1.9, 2.3, "touching"),
             Word(2.55, 2.95, "short"),  # 0.25 s, a breath between words
             Word(3.5, 3.9, "after"), Word(5.0, 5.4, "pause")]
    out = transcribe.snap_after_pauses(words, np.zeros(10), 0.0)
    assert snapped == ["first", "after", "pause"]
    assert [w.start for w in out] == pytest.approx([1.1, 1.5, 1.9, 2.55, 3.6, 5.1])
    assert transcribe.snap_after_pauses([], np.zeros(10), 0.0) == []


def test_a_word_inside_the_pause_moves_to_its_sound_when_it_fits_before_the_next():
    # whisper's whole span sits in the pause and ends 0.05 s into the sound (#258): with room
    # before the next word it starts at the sound and gets ONSET_MIN_WORD of it
    curve = transcribe.onset_curve(tone_at(5.0, 1.45, 2.2))
    word = transcribe.snap_first_word(Word(1.0, 1.5, "The"), curve, 0.0, limit=1.7)
    assert word.start == pytest.approx(1.45, abs=0.02)
    assert word.end == pytest.approx(word.start + transcribe.ONSET_MIN_WORD)
    # without a limit it's left alone
    assert transcribe.snap_first_word(Word(1.0, 1.5, "The"), curve, 0.0) == Word(1.0, 1.5, "The")


def test_a_word_inside_the_pause_with_the_next_word_right_after_keeps_its_end():
    # "Let" 161.00-161.48 with its sound from 161.39 and "us" from 161.48, seen on a TTS video
    curve = transcribe.onset_curve(tone_at(5.0, 1.39, 2.2))
    word = transcribe.snap_first_word(Word(1.0, 1.48, "Let"), curve, 0.0, limit=1.48)
    assert word.start == pytest.approx(1.39, abs=0.02) and word.end == 1.48
    # sound only in the last 30 ms before the next word: more likely the next word's
    curve = transcribe.onset_curve(tone_at(5.0, 1.47, 2.2))
    assert transcribe.snap_first_word(Word(1.0, 1.5, "a"), curve, 0.0, limit=1.5) == Word(1.0, 1.5, "a")


def test_the_pause_snap_keeps_the_words_in_order():
    # "the" is in the pause and ends just into the tone, "cat" starts 0.2 s later
    curve = transcribe.onset_curve(tone_at(6.0, 2.46, 3.0))
    words = [Word(0.2, 0.6, "one"), Word(1.9, 2.5, "the"), Word(2.7, 3.0, "cat"), Word(3.0, 3.3, "sat")]
    out = transcribe.snap_after_pauses(words, curve, 0.0)
    assert out[1].start == pytest.approx(2.46, abs=0.02) and out[1].end <= words[2].start
    assert out[2:] == words[2:]
    assert all(a.end <= b.start for a, b in zip(out, out[1:], strict=False))
    # the same word with "cat" right after it stays where whisper put it
    tight = [Word(0.2, 0.6, "one"), Word(1.9, 2.5, "the"), Word(2.5, 3.0, "cat")]
    assert transcribe.snap_after_pauses(tight, curve, 0.0)[1] == tight[1]


def test_a_squeezed_word_keeps_whispers_end_when_it_already_overlaps_the_next():
    # whisper ran the word past where it says the next one starts: the snap moves the start and
    # leaves the end, it doesn't cut the word short at the next word's start
    curve = transcribe.onset_curve(tone_at(5.0, 1.43, 2.2))
    word = transcribe.snap_first_word(Word(1.0, 1.5, "so"), curve, 0.0, limit=1.45)
    assert word.start == pytest.approx(1.43, abs=0.02) and word.end == 1.5


def test_the_last_word_of_a_window_ends_by_the_window_end():
    curve = transcribe.onset_curve(tone_at(3.0, 2.93, 3.0))  # the window ends at 3.0
    out = transcribe.snap_after_pauses([Word(2.4, 2.98, "end")], curve, 0.0)
    assert out[0].start == pytest.approx(2.93, abs=0.02) and out[0].end == 3.0
    curve = transcribe.onset_curve(tone_at(3.0, 2.97, 3.0))
    assert transcribe.snap_after_pauses([Word(2.4, 2.99, "end")], curve, 0.0) == [Word(2.4, 2.99, "end")]


def test_a_word_after_a_pause_moves_to_its_sound():
    # two words of tone with a 2 s pause; whisper put the second one 0.4 s early, inside the pause
    curve = transcribe.onset_curve(tone_at(8.0, 1.0, 1.5, more=((3.5, 4.0),)))
    words = transcribe.snap_after_pauses([Word(11.0, 11.5, "one"), Word(13.1, 14.0, "two")], curve, 10.0)
    assert words[0] == Word(11.0, 11.5, "one")
    assert words[1].start == pytest.approx(13.5, abs=0.02) and words[1].end == 14.0


def test_every_window_goes_through_the_pause_snap(monkeypatch: pytest.MonkeyPatch):
    install(monkeypatch)
    seen: list[float] = []

    def snap(words: list[Word], curve: np.ndarray, offset: float) -> list[Word]:
        seen.append(offset)
        return words

    monkeypatch.setattr(transcribe, "snap_after_pauses", snap)
    transcribe.transcribe_windows(reader([]), WINDOWS, device="cpu", log=lambda _m: None)
    assert seen == [0.0, 590.0, 1200.0]
