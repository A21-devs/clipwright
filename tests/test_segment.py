from dataclasses import replace

import numpy as np
import pytest

from clipwright import aipick
from clipwright.segment import Clip, Options, Signals, candidates, find_clips, is_dead, motion_signal, pick


def flat(seconds: float, hop: float = 0.5) -> np.ndarray:
    return np.zeros(int(seconds / hop))


def test_picks_the_loud_part():
    loud = flat(600)
    loud[400:440] = 3.0  # 200s-220s is way louder than the rest
    clips = find_clips(Signals(0.5, loud), Options(count=1, min_len=20, max_len=40))
    assert len(clips) == 1
    c = clips[0]
    assert c.start <= 200 and c.end >= 220


def test_clips_never_overlap_and_respect_gap():
    rng = np.random.default_rng(0)
    sig = Signals(0.5, rng.normal(size=2400))
    opt = Options(count=8, min_len=20, max_len=50, min_gap=5)
    clips = find_clips(sig, opt)
    assert len(clips) == 8
    for a, b in zip(clips, clips[1:], strict=False):
        assert a.end + opt.min_gap <= b.start


def test_lengths_stay_in_range():
    rng = np.random.default_rng(1)
    sig = Signals(0.5, rng.normal(size=1200), boundaries=tuple(float(x) for x in range(0, 600, 7)))
    opt = Options(count=5, min_len=15, max_len=45)
    for c in find_clips(sig, opt):
        assert opt.min_len <= c.duration <= opt.max_len + 1e-6


def test_snaps_to_boundaries():
    sig = Signals(0.5, flat(300), boundaries=(101.0, 131.5))
    cands = candidates(sig, Options(min_len=25, max_len=35, snap=2.5))
    assert any(c.start == 101.0 and c.end == 131.5 for c in cands)


def test_short_video_becomes_one_clip():
    clips = find_clips(Signals(0.5, flat(12)), Options(min_len=20))
    assert [(c.start, c.end) for c in clips] == [(0.0, 12.0)]


def test_empty_video():
    assert find_clips(Signals(0.5, flat(0)), Options()) == []


def test_pick_returns_time_order():
    cands = [Clip(100, 130, 5.0), Clip(10, 40, 9.0), Clip(200, 230, 7.0)]
    assert [c.start for c in pick(cands, Options(count=3))] == [10, 100, 200]


def test_talking_beats_silence():
    loud = flat(300)
    speech = flat(300)
    speech[100:160] = 3.0  # 50s-80s someone is talking
    clips = find_clips(Signals(0.5, loud, speech=speech), Options(count=1, min_len=20, max_len=30))
    assert clips[0].start == pytest.approx(50, abs=12)
    assert "lots of talking" in clips[0].reasons


def test_unsorted_inputs_are_sorted():
    sig = Signals(0.5, flat(100), cuts=(30.0, 10.0, 20.0), boundaries=(50.0, 5.0))
    assert sig.cuts == (10.0, 20.0, 30.0) and sig.boundaries == (5.0, 50.0)



def _every(step: float, until: float, start: float = 0.0) -> tuple[float, ...]:
    return tuple(float(t) for t in np.arange(start, until, step))


def test_cut_rate_is_per_minute_over_the_video():
    assert Signals(0.5, flat(120), cuts=(10.0, 50.0, 90.0)).cut_rate == pytest.approx(1.5)
    assert Signals(0.5, flat(0)).cut_rate == 0.0


def test_busy_gameplay_still_tells_windows_apart():
    # 7 cuts a minute everywhere (the #30 recording), and 200-240s cuts twice as often. The old
    # absolute cap scored every window the same and picked the start of the video.
    cuts = set(_every(60 / 7, 600)) | set(_every(60 / 14, 240, start=200))
    sig = Signals(0.5, flat(600), cuts=tuple(cuts))
    clip = find_clips(sig, Options(count=1, min_len=30, max_len=40))[0]
    assert 200 <= (clip.start + clip.end) / 2 <= 240
    assert "scene changes" in clip.reasons


def test_steady_cut_rate_gives_no_bonus_or_reason():
    sig = Signals(0.5, flat(600), cuts=_every(60 / 7, 600))
    cands = candidates(sig, Options(min_len=30, max_len=30))
    assert max(c.score for c in cands) - min(c.score for c in cands) < 0.05
    assert not any("scene changes" in c.reasons for c in cands)


def test_a_single_cut_in_a_long_video_is_capped():
    # one cut in 10 minutes: the floor keeps it from being worth more than the usual bonus
    quiet = Signals(0.5, flat(600), cuts=(300.0,))
    best = max(candidates(quiet, Options(min_len=30, max_len=30)), key=lambda c: c.score)
    assert 270 <= best.start <= 300 <= best.end
    assert best.score <= 0.3 + 0.02


def test_flicker_is_still_penalised():
    cuts = set(_every(60 / 4, 600)) | set(_every(2.0, 340, start=300))  # 30/min for 40s
    sig = Signals(0.5, flat(600), cuts=tuple(cuts))
    by_start = {c.start: c for c in candidates(sig, Options(min_len=30, max_len=30))}
    assert by_start[305.0].score < by_start[0.0].score
    assert "scene changes" not in by_start[305.0].reasons


def test_short_windows_dont_win_on_a_few_cuts():
    # 7/min everywhere plus a burst of 4 cuts at 100-115s: a 20s window around the burst used to
    # count it as a much higher rate than a 40s one and pull the clip down to --min
    cuts = set(_every(60 / 7, 600)) | {101.0, 105.0, 109.0, 113.0}
    sig = Signals(0.5, flat(600), cuts=tuple(cuts))
    by_len = {c.duration: c for c in candidates(sig, Options(min_len=20, max_len=40)) if c.start == 98.0}
    assert by_len[40.0].score >= by_len[20.0].score



def test_motion_signal_squashes_spikes():
    # mostly still, normal movement in the middle, one cut-sized spike
    energy = np.zeros(200)
    energy[80:120] = 4.0
    energy[10] = 90.0
    z = motion_signal(energy)
    assert z[80:120].min() > 1.0  # the moving part still stands out
    assert z[10] < 4 * z[100]     # and a spike 22x the movement isn't worth 22x of it
    assert motion_signal(np.full(50, 3.0)).tolist() == [0.0] * 50
    assert motion_signal(np.zeros(0)).size == 0


def test_silent_video_picks_where_things_move():
    # silent track and no cuts: every window used to tie and the picker took the start
    energy = np.zeros(1200)
    energy[700:780] = 6.0  # 350-390s is the action
    sig = Signals(0.5, flat(600), motion=motion_signal(energy))
    clip = find_clips(sig, Options(count=1, min_len=30, max_len=40))[0]
    assert clip.start <= 360 and clip.end >= 380
    assert "lots of movement" in clip.reasons


def test_loudness_outranks_the_same_amount_of_motion():
    loud = flat(600)
    loud[200:260] = 2.0       # 100-130s loud
    energy = np.zeros(1200)
    energy[800:860] = 6.0     # 400-430s moving
    z = motion_signal(energy)
    sig = Signals(0.5, loud, motion=z)
    clip = find_clips(sig, Options(count=1, min_len=30, max_len=30))[0]
    assert 90 <= clip.start <= 110


def frozen(seconds: int = 300, hop: float = 0.5) -> Signals:
    """A video with action in its first minute and a frozen screen after it, silent track."""
    n = int(seconds / hop)
    still = np.ones(n, dtype=bool)
    still[:120] = False
    motion = np.where(still, -0.5, 1.5)
    return Signals(hop, np.zeros(n), motion=motion, still=still)


def test_windows_where_nothing_happens_are_not_candidates():
    sig = frozen()
    opt = Options(count=6, min_len=20, max_len=40)
    cands = candidates(sig, opt)
    assert cands and all(is_dead(sig, int(c.start / sig.hop), int(c.end / sig.hop)) is False for c in cands)
    # a window may still reach into the frozen part as long as under 90% of it is still
    assert max(c.end for c in cands) > 60
    assert max(c.start for c in cands) < 60
    clips = pick(cands, opt)
    assert 0 < len(clips) < 6  # fewer clips, not padding


def test_speech_or_loudness_keeps_a_still_window():
    base = frozen()
    n = len(base.loudness)
    talk = np.zeros(n)
    talk[300:340] = 2.0  # a narrated slide at 150-170s
    loud = np.zeros(n)
    loud[400:420] = 2.5   # a loud moment over a frozen screen at 200-210s
    for sig, at in ((replace(base, speech=talk), 150), (replace(base, loudness=loud), 200)):
        a = int(at / sig.hop)
        assert not is_dead(sig, a, a + 40)
        assert is_dead(sig, a + 80, a + 120)  # 40s later it's frozen and silent again


def test_without_the_still_signal_nothing_is_dead():
    sig = replace(frozen(), still=None)
    assert not is_dead(sig, 200, 300)
    opt = Options(count=6, min_len=20, max_len=40)
    assert len(pick(candidates(sig, opt), opt)) == 6  # the frozen part pads it out, as before


def test_a_quiet_stretch_with_sound_is_dead_only_below_average():
    n = 200
    loud = np.full(n, -0.6)
    sig = Signals(0.5, loud, still=np.ones(n, dtype=bool))
    assert is_dead(sig, 0, 60)
    loud[30] = 0.5  # one hop in 60 above average is under 5%
    assert is_dead(sig, 0, 60)
    loud[30:36] = 0.5
    assert not is_dead(sig, 0, 60)


def test_hops_without_a_still_value_are_never_dead():
    n = 400
    sig = Signals(0.5, np.full(n, -1.0), still=np.ones(n - 200, dtype=bool))
    assert is_dead(sig, 100, 150)
    assert not is_dead(sig, 300, 350)  # past the end of `still`: unknown, so not dead
    assert not is_dead(sig, 180, 230)  # partly past it


def test_running_counts_match_the_direct_check():
    rng = np.random.default_rng(3)
    n = 2000
    still = rng.random(n) < 0.93
    speech = np.where(rng.random(n) < 0.01, 1.0, 0.0)
    sig = Signals(0.5, rng.normal(-0.8, 0.5, size=n), speech=speech, still=still)
    for a, b in rng.integers(0, n, size=(300, 2)):
        a, b = sorted((int(a), int(b)))
        direct = (b > a and still[a:b].mean() >= 0.9 and not speech[a:b].any()
                  and (sig.loudness[a:b] > 0).mean() <= 0.05)
        assert is_dead(sig, a, b) == bool(direct)


def test_dead_share_counts_hops_by_the_same_rule():
    from clipwright.pipeline import dead_share

    sig = frozen()  # 600 hops, the first 120 moving
    assert dead_share(sig) == pytest.approx(480 / 600)
    talk = np.zeros(600)
    talk[200:260] = 1.0
    assert dead_share(replace(sig, speech=talk)) == pytest.approx(420 / 600)
    assert dead_share(replace(sig, still=sig.still[:300])) == pytest.approx(180 / 600)  # unknown past 300
    assert dead_share(replace(sig, still=None)) == 0.0


def test_jumpcut_without_pauses_picks_exactly_as_without_jumpcut():
    from dataclasses import replace

    rng = np.random.default_rng(7)
    for n in (400, 1300, 3600):
        loud = rng.normal(size=n)
        sig = Signals(0.5, loud, speech=np.clip(rng.normal(1, 1, n), 0, None), motion=rng.normal(size=n),
                      cuts=tuple(sorted(rng.uniform(0, n / 2, 20))),
                      boundaries=tuple(sorted(rng.uniform(0, n / 2, 60))))
        opt = Options(count=5, min_len=15, max_len=40)
        assert candidates(replace(sig, pauses=()), opt) == candidates(sig, opt)


def test_jumpcut_windows_keep_their_length_after_the_cuts():
    from clipwright.jumpcut import kept_length

    n = 600  # 300s, a 3s pause every 10s
    pauses = tuple((10.0 * i + 6, 10.0 * i + 9) for i in range(30))
    sig = Signals(0.5, np.random.default_rng(3).normal(size=n), pauses=pauses)
    opt = Options(count=4, min_len=20, max_len=30)
    ends = [b for _, b in pauses]
    cands = candidates(sig, opt)
    assert cands
    for c in cands:
        kept = kept_length(pauses, ends, c.start, c.end)
        assert opt.min_len - 0.01 <= kept <= opt.max_len + 0.01
    assert max(c.duration for c in cands) > opt.max_len  # ranges run past --max to make up for pauses


def test_jumpcut_falls_back_to_ranges_when_nothing_keeps_the_minimum():
    sig = Signals(0.5, np.zeros(60), pauses=((2.0, 21.0),))  # 30s with a 19s pause
    opt = Options(count=1, min_len=20, max_len=30)
    assert candidates(sig, opt) == candidates(Signals(0.5, np.zeros(60)), opt)


def test_jumpcut_windows_dont_grow_across_a_long_silence():
    from clipwright.segment import MAX_GROWTH

    n = 1200  # 600s: 1s pauses every 6s, and 150s of silence at 200-350s
    pauses = sorted([(float(t), t + 1.0) for t in range(5, 600, 6) if not 200 <= t < 350] + [(200.0, 350.0)])
    sig = Signals(0.5, np.random.default_rng(0).normal(size=n), pauses=tuple(pauses))
    opt = Options()
    cands = candidates(sig, opt)
    assert cands
    assert not [c for c in cands if c.start < 200 and c.end > 350]
    assert max(c.duration for c in cands) <= MAX_GROWTH * opt.max_len + opt.snap


def test_jumpcut_long_best_range_doesnt_cost_a_clip():
    """#228: a --jumpcut window's range runs up to twice its length, so greedy's best pick can be a
    long range in the middle that leaves room for only one clip on each side. pick still makes -n
    clips, each keeping --min, when they fit."""
    from clipwright.jumpcut import kept_length
    from clipwright.segment import greedy_pick

    loud = np.zeros(300)  # 150s
    loud[100:228] = 2.0  # 50-114s is the loud part, talk with a 0.9s pause every 2s
    pauses = [(t + 2.2, t + 3.0) for t in np.arange(0, 50, 3.0)]
    pauses += [(t + 1.1, t + 2.0) for t in np.arange(50, 114, 2.0)]
    pauses += [(t + 2.2, t + 3.0) for t in np.arange(114, 147, 3.0)]
    sig = Signals(0.5, loud, pauses=tuple((float(a), float(b)) for a, b in pauses))
    opt = Options(count=4, min_len=20, max_len=35)
    cands = candidates(sig, opt)
    greedy = greedy_pick(cands, opt)
    assert len(greedy) == 3 and greedy[0].duration > 50  # the repro: one long range takes the room

    clips = pick(cands, opt)
    assert len(clips) == 4
    ends = [b for _, b in sig.pauses]
    for c in clips:
        assert kept_length(sig.pauses, ends, c.start, c.end) >= opt.min_len - 0.01
    for a, b in zip(clips, clips[1:], strict=False):
        assert a.end + opt.min_gap <= b.start
    # when greedy already makes -n clips nothing changes
    three = replace(opt, count=3)
    assert pick(cands, three) == sorted(greedy_pick(cands, three), key=lambda c: c.start)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_peak_and_mean_match_numpy_bit_for_bit(dtype):
    from clipwright.segment import _mean, _peak

    rng = np.random.default_rng(7)
    for n in [*range(1, 130), 400, 1111]:
        x = rng.normal(size=n).astype(dtype)
        if n % 3 == 0:
            x = np.round(x, 1)  # ties
        assert _peak(x) == float(np.percentile(x, 95)), n
        assert _mean(x) == float(np.mean(x)), n


def test_candidates_are_unchanged_by_the_fast_peak_and_mean(monkeypatch):
    from clipwright import segment

    rng = np.random.default_rng(208)
    for size, step in [(2400, 1.0), (7201, 1.0), (3000, 0.5)]:
        sig = Signals(0.5, rng.normal(size=size), speech=rng.exponential(size=size),
                      motion=rng.normal(size=size), cuts=tuple(rng.uniform(0, size / 2, 40)),
                      boundaries=tuple(float(x) for x in range(0, size // 2, 7)))
        fast = candidates(sig, Options(), step)
        with monkeypatch.context() as m:
            m.setattr(segment, "_peak", lambda seg: float(np.percentile(seg, 95)))
            m.setattr(segment, "_mean", lambda x: float(np.mean(x)))
            slow = candidates(sig, Options(), step)
        assert fast == slow


def test_dead_starts_is_is_dead_for_every_start():
    from clipwright.segment import dead_starts

    rng = np.random.default_rng(207)
    for speech in (None, "some"):
        n = 1200
        still = rng.random(n) < 0.8
        still[300:600] = True
        loud = rng.normal(size=n) - 1.0
        loud[300:600] = -1.0
        talk = None if speech is None else np.where(rng.random(n) < 0.05, 1.0, 0.0)
        if talk is not None:
            talk[300:600] = 0.0
        sig = Signals(0.5, loud, speech=talk, still=still)
        got = dead_starts(sig, 20.0)
        want = [a + 40 <= n and is_dead(sig, a, a + 40) for a in range(n)]
        assert got.tolist() == want
        assert got[300:560].all()  # the frozen, silent stretch


def test_dead_starts_without_the_still_signal_or_too_short():
    from clipwright.segment import dead_starts

    assert not dead_starts(Signals(0.5, np.full(100, -1.0)), 20.0).any()
    assert not dead_starts(Signals(0.5, np.full(30, -1.0), still=np.ones(30, dtype=bool)), 20.0).any()


def _greedy(cands: list[Clip], opt: Options) -> list[Clip]:
    """pick without the fill-in, as it was before #209."""
    chosen: list[Clip] = []
    for c in sorted(cands, key=lambda c: c.score, reverse=True):
        if len(chosen) < opt.count and all(c.end + opt.min_gap <= o.start or c.start >= o.end + opt.min_gap
                                           for o in chosen):
            chosen.append(c)
    return sorted(chosen, key=lambda c: c.start)


def test_a_clip_in_the_middle_doesnt_block_the_room_for_two():
    # the 39s narrated slide from #209: the best window is 10-25s, and with a 5s gap no 15s window
    # fits on either side of it, but 0-15 and 20-35 do fit together
    loud = flat(39) + 0.5
    loud[20:50] = 2.0  # 10-25s
    sig = Signals(0.5, loud)
    opt = Options(count=2, min_len=15, max_len=25, min_gap=5)
    cands = candidates(sig, opt)
    assert len(_greedy(cands, opt)) == 1
    clips = pick(cands, opt)
    assert len(clips) == 2
    a, b = clips
    assert a.end + opt.min_gap <= b.start
    assert opt.min_len <= a.duration and opt.min_len <= b.duration


def test_greedy_picks_are_kept_when_they_already_make_count():
    rng = np.random.default_rng(3)
    for seed in range(5):
        sig = Signals(0.5, np.random.default_rng(seed).normal(size=2400))
        opt = Options(count=int(rng.integers(1, 9)), min_len=20, max_len=50, min_gap=5)
        cands = candidates(sig, opt)
        greedy = _greedy(cands, opt)
        assert len(greedy) == opt.count
        assert pick(cands, opt) == greedy


def test_short_greedy_gets_the_most_clips_that_fit_and_keeps_its_best_picks():
    # brute force over small random candidate sets: when greedy comes up short, pick finds the
    # largest set that fits (up to count), and keeps greedy's best window whenever a set that
    # large can have it
    from itertools import combinations

    rng = np.random.default_rng(7)
    filled = kept_best = 0
    for _ in range(300):
        cands = []
        for _ in range(int(rng.integers(1, 9))):
            start = float(rng.integers(0, 60))
            cands.append(Clip(start, start + float(rng.integers(5, 25)), float(rng.normal())))
        opt = Options(count=int(rng.integers(1, 5)), min_gap=float(rng.integers(0, 6)))

        def fits(group: tuple[Clip, ...], gap: float = opt.min_gap) -> bool:
            s = sorted(group, key=lambda x: x.start)
            return all(x.end + gap <= y.start for x, y in zip(s, s[1:], strict=False))

        got = pick(cands, opt)
        assert fits(tuple(got))
        greedy = _greedy(cands, opt)
        most = max(k for k in range(opt.count + 1) if any(fits(g) for g in combinations(cands, k)))
        assert len(got) == max(len(greedy), most)
        if len(got) == len(greedy):
            assert got == greedy
            continue
        filled += 1
        best = max(greedy, key=lambda c: c.score)
        if any(best in g and fits(g) for g in combinations(cands, most)):
            assert best in got
            kept_best += 1
    assert filled > 20 and kept_best > 0  # the random cases really go through both paths


def test_the_best_window_stays_when_the_clips_fit_around_it():
    # greedy takes 20-40 and then 67-87, which leaves no room for a third. Three fit with the
    # best one kept (55-75 and 80-100 after it), but 5-25, 30-50 and 67-87 add up to more and
    # would push it out
    best = Clip(20, 40, 5.0)
    cands = [best, Clip(67, 87, 4.0), Clip(5, 25, 3.0), Clip(30, 50, 3.0), Clip(55, 75, 1.0), Clip(80, 100, 1.0)]
    opt = Options(count=3, min_gap=5)
    assert len(_greedy(cands, opt)) == 2
    assert pick(cands, opt) == [best, Clip(55, 75, 1.0), Clip(80, 100, 1.0)]


def test_the_ai_shortlist_is_plain_greedy():
    # a short video where 3x -n windows don't fit: the shortlist keeps the best windows instead of
    # packing in as many as fit, so the strongest moment is always one the model sees
    rng = np.random.default_rng(4)
    loud = rng.normal(size=600) * 0.5
    loud[300:330] += 3.0  # 150-165s
    sig = Signals(0.5, loud)
    opt = Options(count=6)
    cands = candidates(sig, opt)
    short = aipick.shortlist(sig, opt, cands)
    assert len(short) < 18  # greedy came up short of 3x -n here
    assert max(cands, key=lambda c: c.score) in short
    assert short == sorted(_greedy(cands, replace(opt, count=18)), key=lambda c: c.start)


def test_no_room_for_more_than_one():
    cands = [Clip(0, 20, 1.0), Clip(10, 30, 2.0), Clip(5, 25, 0.5)]
    assert pick(cands, Options(count=3, min_gap=5)) == [Clip(10, 30, 2.0)]


def test_short_run_note_blames_the_length_when_the_clips_cant_fit():
    from clipwright.pipeline import short_run_note

    sig = frozen()  # 300 s, 80% of it a still screen
    # three 100 s clips with 5 s gaps need 310 s: the length is the reason, not the still screen
    assert short_run_note(sig, Options(count=3, min_len=100), 1) == "only 1 clip fit, not 3"
    # 12 s video, -n 2 at any --min (#282)
    short = replace(sig, loudness=np.zeros(24), motion=None, still=np.ones(24, dtype=bool))
    assert short_run_note(short, Options(count=2, min_len=5), 1) == "only 1 clip fit, not 2"
    # room for three 95 s clips (295 s): now the still screen is the reason
    note = short_run_note(sig, Options(count=3, min_len=95), 2)
    assert note.startswith("only 2 clips worth keeping, not 3 (80% of the video is a still screen")


def test_short_run_note_only_mentions_speech_with_a_transcript():
    from clipwright.pipeline import short_run_note

    sig = frozen()
    opt = Options(count=3, min_len=20)
    assert short_run_note(sig, opt, 2).endswith("still screen with nothing loud)")
    talk = np.zeros(600)
    assert short_run_note(replace(sig, speech=talk), opt, 2).endswith("still screen with no speech or sound)")
    # a moving video with room to spare just didn't have more
    assert short_run_note(replace(sig, still=None), opt, 2) == "only 2 clips fit, not 3"


def test_short_run_note_counts_jumpcut_pauses_as_no_room():
    from clipwright.pipeline import short_run_note

    # 60 s still screen with 25 s of pauses: 2 x 20 s + 5 s gap fits 60 s but not the 35 s of sound
    sig = Signals(0.5, np.zeros(120), still=np.ones(120, dtype=bool), pauses=((5.0, 20.0), (30.0, 40.0)))
    assert short_run_note(sig, Options(count=2, min_len=20), 1) == "only 1 clip fit, not 2"
    assert short_run_note(replace(sig, pauses=()), Options(count=2, min_len=20), 1).startswith(
        "only 1 clip worth keeping, not 2 (")
