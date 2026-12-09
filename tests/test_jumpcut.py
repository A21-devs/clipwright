import numpy as np
import pytest

from clipwright.captions import build_ass
from clipwright.jumpcut import (
    dead_air,
    dead_air_threshold,
    extend_to_min,
    keep_ranges,
    kept_duration,
    noise_floor,
    retime,
    retime_words,
    source_time,
)
from clipwright.transcribe import Word

SR = 16000


def _tone(seconds: float, amp: float = 0.3) -> np.ndarray:
    t = np.arange(int(SR * seconds)) / SR
    return (amp * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def _quiet(seconds: float, amp: float = 0.0) -> np.ndarray:
    rng = np.random.default_rng(0)
    return (amp * rng.standard_normal(int(SR * seconds))).astype(np.float32)


def test_dead_air_finds_the_pause_between_speech():
    pcm = np.concatenate([_tone(2), _quiet(1.0), _tone(2), _quiet(0.3), _tone(1)])
    pauses = dead_air(pcm, SR)
    assert len(pauses) == 1  # the 0.3s gap is normal rhythm
    a, b = pauses[0]
    assert a == pytest.approx(2.0, abs=0.06) and b == pytest.approx(3.0, abs=0.06)


def test_room_noise_still_counts_as_a_pause():
    # -50 dBFS hiss in the pause, above the old absolute floor tricks but far under the speech
    pcm = np.concatenate([_tone(2), _quiet(1.0, amp=0.003), _tone(2)])
    assert len(dead_air(pcm, SR)) == 1


def test_constant_music_has_no_dead_air():
    pcm = np.concatenate([_tone(3, 0.3), _tone(1, 0.15), _tone(3, 0.3)])  # a 6 dB dip is not a pause
    assert dead_air(pcm, SR) == []


def test_threshold_stays_above_the_silence_clamp():
    assert dead_air_threshold(np.full(10, -50.0)) == -49.0
    assert dead_air_threshold(np.zeros(0)) == -49.0


def test_quiet_mic_still_gets_cuts():
    # speech peaking around -33 dBFS: 25 dB under that is below the clamp
    pcm = np.concatenate([_tone(2, 0.03), _quiet(1.0), _tone(2, 0.03)])
    assert len(dead_air(pcm, SR)) == 1


def test_mostly_silent_clip_uses_the_speech_level():
    pcm = np.concatenate([_tone(2), _quiet(20), _tone(2), _quiet(20)])
    pauses = dead_air(pcm, SR)
    assert [(round(a), round(b)) for a, b in pauses] == [(2, 22), (24, 44)]


def _with_noise(pcm: np.ndarray, amp: float) -> np.ndarray:
    rng = np.random.default_rng(1)
    return (pcm + amp * rng.standard_normal(len(pcm))).astype(np.float32)


def test_pauses_over_a_raised_noise_floor_are_found():
    # noise ~14.5 dB under the speech: 25 dB under the speech is below the noise, so the old
    # threshold found nothing here (#50)
    speech = np.concatenate([_tone(2), _quiet(1.5), _tone(2), _quiet(2.0), _tone(2), _quiet(1.5), _tone(2),
                             _quiet(2.0), _tone(2)])
    pauses = dead_air(_with_noise(speech, 0.04), SR)
    assert len(pauses) == 4
    for (a, b), want in zip(pauses, [(2.0, 3.5), (5.5, 7.5), (9.5, 11.0), (13.0, 15.0)], strict=True):
        assert a == pytest.approx(want[0], abs=0.06) and b == pytest.approx(want[1], abs=0.06)


@pytest.mark.parametrize("lead_in", [0.0, 2.0, 5.0])
def test_digital_silence_doesnt_hide_the_noise_floor(lead_in):
    # a muted intro used to make the 10th percentile the clamp, back to the fixed threshold
    speech = _with_noise(np.concatenate([_tone(2), _quiet(1.5), _tone(2), _quiet(2.0), _tone(2)]), 0.04)
    pauses = dead_air(np.concatenate([_quiet(lead_in), speech]), SR)
    found = [(round(a - lead_in, 1), round(b - lead_in, 1)) for a, b in pauses if b > lead_in + 0.1]
    assert found == [(2.0, 3.5), (5.5, 7.5)]


def test_clean_speech_word_tails_are_not_a_noise_floor():
    # pauses of digital silence, and the quiet end of the rest is word tails spread over 20 dB:
    # no steady background, so it's the fixed 25 dB rule and comma-length dips stay
    db = np.concatenate([np.full(30, -50.0), np.linspace(-45.0, -25.0, 40), np.full(130, -15.0)])
    assert noise_floor(db[db > -49.0]) is None
    assert dead_air_threshold(db) == pytest.approx(-40.0)


def test_threshold_sits_between_a_raised_floor_and_the_speech():
    db = np.concatenate([np.full(20, -28.0), np.full(80, -13.0)])
    assert dead_air_threshold(db) == pytest.approx(-28.0 + 0.4 * 15.0)


def test_mostly_hiss_clip_uses_the_talk_as_its_speech_level():
    # -45 dB room hiss for most of the clip: the hiss used to be the "loud" 90th percentile
    pcm = _with_noise(np.concatenate([_tone(2), _quiet(20), _tone(2), _quiet(20)]), 0.0056)
    pauses = dead_air(pcm, SR)
    assert [(round(a), round(b)) for a, b in pauses] == [(2, 22), (24, 44)]


def test_noise_alone_has_no_dead_air():
    assert dead_air(_quiet(10, amp=0.05), SR) == []


def test_music_with_a_noise_floor_and_small_dips_has_no_dead_air():
    pcm = _with_noise(np.concatenate([_tone(3, 0.3), _tone(1, 0.15), _tone(3, 0.3)]), 0.01)
    assert dead_air(pcm, SR) == []


def test_keep_ranges_pads_both_sides():
    assert keep_ranges(10, [(4.0, 5.0)], pad=0.1) == [(0.0, 4.1), (4.9, 10.0)]


def test_pause_at_the_edges_is_trimmed_without_padding():
    assert keep_ranges(10, [(0.0, 1.0), (9.0, 10.0)], pad=0.1) == [(0.9, 9.1)]


def test_short_leftover_pieces_are_dropped():
    # two pauses 0.1s apart leave a 0.1s sliver (a click) between them
    assert keep_ranges(10, [(3.0, 4.0), (4.1, 5.0)], pad=0.0) == [(0.0, 3.0), (5.0, 10.0)]
    # with padding the piece between them grows to 0.45s and stays
    assert keep_ranges(10, [(3.0, 4.0), (4.25, 5.0)], pad=0.1) == [(0.0, 3.1), (3.9, 4.35), (4.9, 10.0)]


def test_pause_shorter_than_twice_the_pad_is_kept():
    assert keep_ranges(10, [(4.0, 4.15)], pad=0.1) == [(0.0, 10.0)]


def test_no_pauses_keeps_everything():
    assert keep_ranges(12.5, []) == [(0.0, 12.5)]
    assert kept_duration([(0.0, 4.1), (4.9, 10.0)]) == pytest.approx(9.2)


def test_retime_maps_across_cuts():
    ranges = [(0.0, 4.0), (5.0, 10.0)]
    assert retime(2.0, ranges) == 2.0
    assert retime(4.5, ranges) == 4.0     # inside the cut -> the cut point
    assert retime(6.0, ranges) == 5.0
    assert retime(-1.0, ranges) == 0.0
    assert retime(99.0, ranges) == 9.0


def test_source_time_undoes_retime():
    ranges = [(0.0, 4.0), (5.0, 10.0), (12.5, 13.0)]
    for t in (0.0, 1.5, 3.99, 5.0, 7.25, 9.99, 12.5, 12.9):
        assert abs(source_time(retime(t, ranges), ranges) - t) < 1e-9
    assert source_time(4.0, ranges) == 5.0    # on the join: the first frame after the cut
    assert source_time(9.0, ranges) == 12.5    # second join
    assert source_time(9.25, ranges) == 12.75
    assert source_time(-1.0, ranges) == 0.0
    assert source_time(99.0, ranges) == 13.0  # past the end clamps to the last kept frame


def test_source_time_with_a_cut_at_the_start():
    ranges = [(1.2, 3.0), (3.6, 6.0)]
    assert source_time(0.0, ranges) == 1.2
    assert abs(source_time(2.0, ranges) - 3.8) < 1e-9
    assert source_time(2.0, []) == 2.0  # nothing cut: the clip timeline is the output timeline


def test_retimed_words_build_captions_on_the_short_timeline():
    ranges = [(0.0, 4.1), (4.9, 10.0)]
    words = [Word(102.0, 102.5, "before"), Word(105.0, 105.4, "after"), Word(104.4, 104.6, "gone")]
    out = retime_words(words, 100.0, ranges)
    assert out[0] == Word(2.0, 2.5, "before")
    assert out[1] == Word(4.2, 4.6, "after")
    assert len(out) == 2  # "gone" was inside the cut
    ass = build_ass(out, 0.0, kept_duration(ranges))
    assert "BEFORE" in ass and "AFTER" in ass and "GONE" not in ass


def _planner(pauses: list[tuple[float, float]]):
    """plan() for extend_to_min over a fake video with these absolute pauses, no padding."""
    calls: list[tuple[float, float]] = []

    def plan(a: float, b: float):
        calls.append((a, b))
        inside = [(max(p, a) - a, min(q, b) - a) for p, q in pauses if q > a and p < b]
        keep = keep_ranges(b - a, inside, pad=0.0)
        return None if keep == [(0.0, round(b - a, 3))] else keep

    return plan, calls


def test_short_clip_grows_forward_until_it_reaches_the_minimum():
    plan, calls = _planner([(5.0, 10.0)])
    start, end, keep = extend_to_min(0.0, 20.0, 20.0, 55.0, 0.0, 100.0, plan)
    assert (start, end) == (0.0, 25.0)
    assert keep is not None and kept_duration(keep) == pytest.approx(20.0)
    assert len(calls) == 2


def test_new_pauses_in_the_added_part_are_made_up_for_too():
    plan, calls = _planner([(5.0, 10.0), (21.0, 24.0)])
    start, end, keep = extend_to_min(0.0, 20.0, 20.0, 24.0, 0.0, 100.0, plan)
    # +5s to 25 keeps 2 of those 5s, so the next step scales the missing 3s by 1/0.4, capped so
    # the clip ends up at most --max (24s) after the cuts
    assert end == pytest.approx(32.0)
    assert keep is not None and kept_duration(keep) == pytest.approx(24.0)
    assert len(calls) == 3


def test_footage_thats_half_pauses_converges_in_a_few_steps():
    pauses = [(t + 3.0, t + 6.0) for t in range(0, 300, 6)]  # 3s on, 3s off
    plan, calls = _planner(pauses)
    start, end, keep = extend_to_min(0.0, 24.0, 20.0, 30.0, 0.0, 300.0, plan)
    assert keep is not None and 20.0 <= kept_duration(keep) <= 30.0
    assert len(calls) <= 4  # growing by just the missing seconds each time takes 5


def test_grows_backward_when_the_next_clip_is_in_the_way():
    plan, _ = _planner([(35.0, 40.0)])
    start, end, keep = extend_to_min(30.0, 50.0, 20.0, 55.0, 10.0, 52.0, plan)
    assert (start, end) == (27.0, 52.0)
    assert keep is not None and kept_duration(keep) == pytest.approx(20.0)


def test_boxed_in_clip_stays_short():
    plan, calls = _planner([(5.0, 10.0)])
    start, end, keep = extend_to_min(0.0, 20.0, 20.0, 55.0, 0.0, 20.0, plan)
    assert (start, end) == (0.0, 20.0)
    assert keep is not None and kept_duration(keep) == pytest.approx(15.0)
    assert len(calls) == 1


def test_clip_without_cuts_is_left_alone():
    plan, calls = _planner([])
    assert extend_to_min(0.0, 20.0, 20.0, 55.0, 0.0, 100.0, plan) == (0.0, 20.0, None)
    assert len(calls) == 1


def test_new_edges_snap_outward_to_a_boundary():
    plan, _ = _planner([(5.0, 10.0)])
    # 25.0 is needed, the sentence ends at 26.4: end there instead of mid-sentence
    start, end, _keep = extend_to_min(0.0, 20.0, 20.0, 55.0, 0.0, 100.0, plan, boundaries=(12.0, 26.4, 40.0))
    assert end == 26.4
    # a boundary past the next clip doesn't count
    start, end, _keep = extend_to_min(0.0, 20.0, 20.0, 55.0, 0.0, 26.0, plan, boundaries=(26.4,))
    assert end == 25.0


def test_track_dead_air_matches_dead_air_on_one_window():
    from clipwright.audio import loudness_curve
    from clipwright.jumpcut import HOP, track_dead_air

    pcm = np.concatenate([_tone(3), _quiet(1.0), _tone(2), _quiet(0.7, 0.001), _tone(3)])
    db = loudness_curve(pcm, SR, hop=HOP)
    # shorter than one window: one threshold for all of it, same as dead_air on the clip
    assert track_dead_air(db, window=60.0) == dead_air(pcm, SR)


def test_track_dead_air_sets_the_threshold_per_window():
    from clipwright.audio import loudness_curve
    from clipwright.jumpcut import HOP, track_dead_air

    # 40s of loud talk with pauses over -40 dB hiss, then 40s of quiet talk with pauses of
    # digital silence. One threshold over the whole track would come from the loud half
    # and call most of the quiet talk dead air.
    loud = [part for _ in range(8) for part in (_tone(4, 0.5), _quiet(1.0, 0.01))]
    quiet = [part for _ in range(8) for part in (_tone(4, 0.01), _quiet(1.0))]
    pcm = np.concatenate(loud + quiet)
    db = loudness_curve(pcm, SR, hop=HOP)
    pauses = track_dead_air(db, window=20.0)
    # away from the change, each half gets its own pauses and nothing else. Right at it, the
    # window that's half of each cuts the first quiet word too, as dead_air does on a clip there.
    first, second = [p for p in pauses if p[1] <= 36], [p for p in pauses if p[0] >= 45]
    expected = [(5.0 * i + 4, 5.0 * i + 5) for i in range(16)]
    assert np.allclose(first, expected[:7], atol=0.06)
    assert np.allclose(second, expected[9:], atol=0.06)
    whole = track_dead_air(db, window=200.0)
    assert sum(b - a for a, b in whole) > 30  # the quiet talk went too


def test_track_dead_air_on_nothing():
    from clipwright.jumpcut import track_dead_air

    assert track_dead_air(np.zeros(0), window=30.0) == []


def test_kept_length_matches_keep_ranges_on_the_clipped_pauses():
    from clipwright.jumpcut import kept_length

    pauses = [(4.0, 6.0), (10.0, 12.0), (16.0, 16.3), (20.0, 23.0)]
    ends = [b for _, b in pauses]
    # inside pauses lose 2s minus 0.1s padding on each side
    assert kept_length(pauses, ends, 0.0, 14.0) == pytest.approx(14 - 2 * 1.8)
    # one cut short by the range's end only loses what's inside, without padding on that side
    assert kept_length(pauses, ends, 0.0, 21.0) == pytest.approx(21 - 2 * 1.8 - 0.9)
    # a clipped piece under MIN_SILENCE isn't a pause in the clip's own audio
    assert kept_length(pauses, ends, 5.8, 9.0) == pytest.approx(3.2)
    # the 0.3s one never counts, a range that's all pause renders as it is
    assert kept_length(pauses, ends, 15.0, 18.0) == pytest.approx(3.0)
    assert kept_length(pauses, ends, 20.5, 22.5) == pytest.approx(2.0)
    assert kept_length([], [], 3.0, 9.0) == pytest.approx(6.0)


def test_kept_length_agrees_with_keep_ranges_on_random_pauses():
    from clipwright.jumpcut import kept_length

    rng = np.random.default_rng(5)
    t, pauses = 0.0, []
    while t < 600:
        t += rng.uniform(0.05, 6)
        d = rng.uniform(0.3, 3)
        pauses.append((round(t, 2), round(t + d, 2)))
        t += d
    ends = [b for _, b in pauses]
    for _ in range(500):
        s = float(rng.uniform(0, 560))
        e = s + float(rng.uniform(1, 40))
        inside = [(max(a, s) - s, min(b, e) - s) for a, b in pauses if b > s and a < e]
        inside = [(a, b) for a, b in inside if b - a >= 0.5]
        keep = keep_ranges(e - s, inside)
        want = kept_duration(keep) if inside and keep else e - s
        assert kept_length(pauses, ends, s, e) == pytest.approx(want, abs=0.005)
