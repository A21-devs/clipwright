import math
import re
from html.parser import HTMLParser

import numpy as np
import pytest

from clipwright.explain import (
    best_start_scores,
    bin_range,
    build_html,
    downsample,
    lanes,
    load_timeline,
    page,
    save_timeline,
    timeline,
)
from clipwright.segment import Clip, Options, Signals, candidates, pick


def signals(seconds: float = 600, hop: float = 0.5) -> Signals:
    n = int(seconds / hop)
    loud = np.zeros(n)
    loud[400:440] = 3.0
    return Signals(hop, loud, speech=np.full(n, 1.0), motion=np.linspace(-1, 1, n),
                   cuts=(30.0, 210.0), keywords=((205.0, "no way"),))


class Collect(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.tags: list[str] = []
        self.text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.append(tag)

    def handle_data(self, data: str) -> None:
        self.text.append(data)


def test_best_start_scores_keeps_the_highest_per_second():
    cands = [Clip(1.0, 21.0, 0.5), Clip(1.4, 31.0, 0.9), Clip(3.0, 23.0, -0.2)]
    out = best_start_scores(cands, 5.0)
    assert len(out) == 5
    assert out[1] == 0.9 and out[3] == -0.2
    assert math.isnan(out[0]) and math.isnan(out[2]) and math.isnan(out[4])


def test_downsample_keeps_peaks_and_gaps():
    v = np.zeros(10_000)
    v[5_001] = 7.0
    out = downsample(v, 100)
    assert len(out) == 100 and out.max() == 7.0
    gaps = np.full(400, np.nan)
    assert np.isnan(downsample(gaps, 100)).all()
    short = np.arange(5.0)
    assert downsample(short, 100) is short


def test_lanes_skip_signals_that_are_missing_or_flat():
    sig = signals()
    assert [lane.name for lane in lanes(sig, candidates(sig, Options()))] == ["score", "loudness", "motion", "speech"]
    silent = Signals(0.5, np.zeros(1200), cuts=(10.0,))
    assert [lane.name for lane in lanes(silent, candidates(silent, Options()))] == ["score"]


def report(sig: Signals, opt: Options, title: str) -> tuple[str, list[Clip]]:
    cands = candidates(sig, opt)
    picked = pick(cands, opt)
    return build_html(sig, opt, cands, picked, title), picked


def test_report_shows_picks_reasons_cuts_and_keywords():
    sig = signals()
    opt = Options(count=2, min_len=20, max_len=40)
    page, _picked = report(sig, opt, "my <video>.mp4")
    parser = Collect()
    parser.feed(page)
    assert parser.tags.count("svg") == 1 and "script" not in parser.tags
    assert page.count('class="pick"') == 2
    assert page.count('class="cut"') == 2
    assert '"no way"' in page
    assert "my &lt;video&gt;.mp4" in page and "<video>" not in page
    text = "".join(parser.text)
    assert "loud moment" in text  # the reason for the 200-220s pick
    assert "2 clips, 20-40s" in text
    # every path coordinate is inside the drawing
    for x, y in re.findall(r"[ML](-?[0-9.]+),(-?[0-9.]+)", page):
        assert 0 <= float(x) <= 1000 and float(y) >= 0


def test_long_videos_stay_small():
    rng = np.random.default_rng(0)
    n = 3 * 3600 * 2  # 3 hours at 0.5s
    sig = Signals(0.5, rng.normal(size=n), motion=rng.normal(size=n),
                  cuts=tuple(float(t) for t in range(0, 3 * 3600, 9)))
    opt = Options(count=6)
    page, _picked = report(sig, opt, "vod.mp4")
    assert len(page) < 600_000


def test_the_score_lane_uses_the_given_candidates():
    # one hand-made window: if the report scored the signals itself there'd be ~1700 points
    sig = signals()
    score = lanes(sig, [Clip(100.0, 130.0, 1.5)])[0]
    assert score.name == "score"
    assert np.count_nonzero(np.isfinite(score.values)) == 1 and score.values[100] == 1.5
    page = build_html(sig, Options(count=1), [Clip(100.0, 130.0, 1.5)], [], "x")
    first = re.search(r'<path class="line l0" d="([^"]*)"', page)
    assert first is not None and first.group(1).count("M") == 1 and "L" not in first.group(1)


def test_no_clips_and_a_flat_score_still_render():
    sig = Signals(0.5, np.zeros(40))  # 20s, shorter than --min
    page = build_html(sig, Options(), candidates(sig, Options()), [], "short.mp4")
    assert "no clips" in page and "<path" in page


def test_rendered_lengths_show_when_pauses_were_cut():
    sig = signals()
    opt = Options(count=2, min_len=20, max_len=40)
    cands = candidates(sig, opt)
    picked = pick(cands, opt)
    later_first = list(reversed(picked))  # lengths follow the order of `picked`, not time
    lengths = [later_first[0].duration, 12.4]
    page = build_html(sig, opt, cands, later_first, "x", lengths=lengths)
    first, second = sorted(later_first, key=lambda c: c.start)
    assert f"12s after cutting pauses, {first.duration:.0f}s range" in page
    assert f"({second.duration:.0f}s)" in page


def test_a_saved_timeline_draws_the_same_page(tmp_path):
    sig = signals(seconds=1200, hop=0.25)  # 4800 hops, so the lanes are binned
    opt = Options(count=2, min_len=20, max_len=40)
    cands = candidates(sig, opt)
    picked = pick(cands, opt)
    tl = timeline(sig, opt, cands)
    assert all(len(lane.values) <= 1500 for lane in tl.lanes)
    assert np.isnan(tl.lanes[0].values).any()  # seconds where no clip starts
    save_timeline(tl, tmp_path / "x_explain.json")
    loaded = load_timeline(tmp_path / "x_explain.json")
    assert page(loaded, picked, "x.mp4") == build_html(sig, opt, cands, picked, "x.mp4")


def test_loading_something_else_is_a_value_error(tmp_path):
    bad = tmp_path / "bad.json"
    for text in ("not json", '{"version": 2}', '{"version": 1, "lanes": [1]}', "[]"):
        bad.write_text(text)
        with pytest.raises(ValueError):
            load_timeline(bad)


def _scales(page: str) -> list[str]:
    return re.findall(r'<text class="scale"[^>]*>([^<]*)</text>', page)


def test_lanes_show_their_min_and_max():
    sig = signals()  # loudness 0..3, motion -1..1, speech flat at 1
    page = build_html(sig, Options(count=1), [Clip(100.0, 130.0, 1.5)], [], "x")
    labels = re.findall(r'<text class="scale" x="[0-9.]+" y="([0-9.]+)">([^<]*)</text>', page)
    # score (one point, flat), loudness, motion, speech (flat): a flat lane only gets one label,
    # at the bottom of the lane where its line is drawn
    bottom = [k * (70 + 14) + 66 for k in range(4)]
    assert [(float(y), v) for y, v in labels] == [
        (bottom[0], "1.5"),
        (bottom[1] - 55, "3"), (bottom[1], "0"),
        (bottom[2] - 55, "1"), (bottom[2], "-1"),
        (bottom[3], "1"),
    ]
    line = re.search(r'<path class="line l3" d="M[0-9.]+,([0-9.]+)', page)
    assert line is not None and float(line.group(1)) == bottom[3]


def test_zero_line_only_for_z_scores_that_cross_zero():
    n = 400
    sig = Signals(0.5, np.linspace(-0.3, 0.4, n), speech=np.linspace(0.0, 4.0, n), motion=np.linspace(1.0, 6.0, n))
    page = build_html(sig, Options(count=1), [Clip(10.0, 40.0, 2.0), Clip(50.0, 80.0, -0.5)], [], "x")
    zeros = re.findall(r'<line class="zero"[^>]*y1="([0-9.]+)"', page)
    # loudness crosses 0, motion (1..6) doesn't, and the score and speech lanes never get one
    assert len(zeros) == 1
    lane = 1  # loudness is the second lane
    top = lane * (70 + 14)
    # 0 is 0.3/0.7 of the way up from -0.3 to 0.4
    assert float(zeros[0]) == pytest.approx(top + 70 - 4 - 0.3 / 0.7 * 62, abs=0.1)
    assert _scales(page)[2:4] == ["0.4", "-0.3"]


def test_scale_labels_round_and_drop_minus_zero():
    from clipwright.explain import _value
    assert [_value(v) for v in (1234.5, 0.123456, -0.0, -0.0001, 2.0)] == ["1234", "0.123", "0", "-0.0001", "2"]


def frozen_signals() -> Signals:
    # 10 minutes: play for the first 2, then a frozen, silent screen to the end
    n = 1200
    loud = np.full(n, -0.5)
    loud[:240] = np.random.default_rng(1).normal(size=240) + 0.5
    still = np.ones(n, dtype=bool)
    still[:240] = False
    return Signals(0.5, loud, motion=np.where(still, -1.0, 1.0), still=still)


def test_skipped_still_stretches_are_hatched_with_a_reason():
    sig = frozen_signals()
    opt = Options(count=2, min_len=20, max_len=40)
    cands = candidates(sig, opt)
    tl = timeline(sig, opt, cands)
    # no clip starts after about 2 minutes, and the whole gap is marked, in one span
    assert len(tl.dead) == 1
    a, b = tl.dead[0]
    assert 100 <= a <= 125 and b >= 575
    scores = tl.lanes[0].values
    assert np.isnan(scores[int(a):int(b)]).all()
    html_page = page(tl, pick(cands, opt), "frozen.mp4")
    assert html_page.count('class="dead"') == 1 and 'id="dead"' in html_page
    assert "no clip starts here: still screen, no speech, nothing loud" in html_page
    parser = Collect()
    parser.feed(html_page)
    assert "script" not in parser.tags


def test_no_hatching_without_the_still_signal():
    sig = signals()
    opt = Options(count=2, min_len=20, max_len=40)
    tl = timeline(sig, opt, candidates(sig, opt))
    assert tl.dead == ()
    assert 'class="dead"' not in page(tl, [], "x.mp4") and "Hatched" not in page(tl, [], "x.mp4")


def test_the_saved_timeline_keeps_the_dead_spans(tmp_path):
    import json

    sig = frozen_signals()
    opt = Options(count=2, min_len=20, max_len=40)
    cands = candidates(sig, opt)
    tl = timeline(sig, opt, cands)
    path = tmp_path / "f_explain.json"
    save_timeline(tl, path)
    assert load_timeline(path).dead == tl.dead
    # a report saved before the spans existed still loads, with none
    data = json.loads(path.read_text(encoding="utf-8"))
    del data["dead"]
    path.write_text(json.dumps(data), encoding="utf-8")
    assert load_timeline(path).dead == ()


def test_dead_spans_close_small_gaps_but_never_over_a_scored_second():
    from clipwright.explain import dead_spans

    # 3 hours of frozen silence, so one SVG unit is about 12s
    n = 3 * 3600 * 2
    speech = np.zeros(n)
    speech[2 * 4000] = 1.0  # one word at 4000s: 4s windows over it aren't dead
    sig = Signals(0.5, np.full(n, -0.5), speech=speech, still=np.ones(n, dtype=bool))
    opt = Options(min_len=4)
    scores = np.full(3 * 3600, np.nan)
    scores[1000] = 1.0  # a clip starts here
    spans = dead_spans(sig, opt, scores)
    # the spans either side of the scored second stay apart
    assert not any(a <= 1000 < b for a, b in spans)
    assert any(b == 1000 for a, b in spans) and any(a == 1001 for a, b in spans)
    # the few live seconds before the word have no score either and are under one unit: closed
    assert not any(3990 < b < 4001 for a, b in spans)


def test_bin_range_keeps_dips_as_well_as_peaks():
    v = np.zeros(10_000)
    v[5_001] = 7.0
    v[2_000:2_003] = -4.0
    v[9_050:9_150] = np.nan  # half of bin 90 and half of 91
    low, high = bin_range(v, 100)
    assert len(low) == len(high) == 100
    assert np.nanmax(high) == 7.0 and np.nanmin(low) == -4.0
    assert np.isfinite(low[90:92]).all() and np.isfinite(high[90:92]).all()  # part-NaN bins keep their numbers
    assert np.isnan(bin_range(np.full(400, np.nan), 100)[0]).all()
    short = np.arange(5.0)
    assert bin_range(short, 100) == (short, short)
    # the same maxima as the old loop over bins
    rng = np.random.default_rng(0)
    r = rng.normal(size=7_777)
    r[rng.integers(0, 7_777, 300)] = np.nan
    edges = np.linspace(0, len(r), 1501).astype(int)
    old = [np.nanmax(r[a:b]) if not np.all(np.isnan(r[a:b])) else np.nan
           for a, b in zip(edges, edges[1:], strict=False)]
    np.testing.assert_array_equal(downsample(r), np.array(old))


def _three_hours_with_dips() -> Signals:
    n = 3 * 3600 * 2  # 0.5s hops, so a bin is 7.2s
    loud = np.full(n, 1.0)
    loud[2 * 3000:2 * 3005] = -4.0   # 5s silence at 50:00
    loud[2 * 6000:2 * 6020] = -4.0   # 20s silence at 1:40:00
    return Signals(0.5, loud)


def test_a_short_dip_on_a_long_video_shows_in_the_lane():
    sig = _three_hours_with_dips()
    opt = Options(count=2)
    tl = timeline(sig, opt, candidates(sig, opt))
    loud = next(ln for ln in tl.lanes if ln.name == "loudness")
    assert loud.low is not None and len(loud.low) == len(loud.values) == 1500
    at = int(3002 / loud.hop)  # the bin with the 5s silence
    assert loud.low[at] == -4.0 and loud.values[at] == 1.0
    assert loud.values[int(6010 / loud.hop)] == -4.0  # the 20s one covers whole bins, so it was always there
    html = page(tl, [], "vod.mp4")
    i = list(tl.lanes).index(loud)
    assert f'class="band b{i}"' in html
    # the lane's printed min is the real one, not the minimum of the bin maxima
    assert re.search(r'class="scale"[^>]*>-4</text>', html)


def test_short_lanes_have_no_band():
    sig = signals()  # 1200 hops, under MAX_POINTS
    opt = Options(count=1, min_len=20, max_len=40)
    tl = timeline(sig, opt, candidates(sig, opt))
    assert all(ln.low is None for ln in tl.lanes)
    assert 'class="band' not in page(tl, [], "x.mp4")


def test_a_saved_band_round_trips_and_an_old_timeline_still_loads(tmp_path):
    import json

    sig = _three_hours_with_dips()
    opt = Options(count=2)
    cands = candidates(sig, opt)
    tl = timeline(sig, opt, cands)
    path = tmp_path / "v_explain.json"
    save_timeline(tl, path)
    loaded = load_timeline(path)
    for a, b in zip(loaded.lanes, tl.lanes, strict=True):
        assert (a.low is None) == (b.low is None)
        if a.low is not None and b.low is not None:
            np.testing.assert_array_equal(a.low, b.low)
    assert page(loaded, [], "v.mp4") == page(tl, [], "v.mp4")
    # a version 1 file from before the bands: no "low", drawn as a line only
    data = json.loads(path.read_text(encoding="utf-8"))
    data["version"] = 1
    for lane in data["lanes"]:
        del lane["low"]
    path.write_text(json.dumps(data), encoding="utf-8")
    old = load_timeline(path)
    assert all(ln.low is None for ln in old.lanes)
    assert 'class="band' not in page(old, [], "v.mp4") and 'class="line l0"' in page(old, [], "v.mp4")
    # a low that doesn't match its values is a broken file
    data["version"] = 2
    data["lanes"][0]["low"] = [1.0]
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        load_timeline(path)
    data["version"] = 4
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown version"):
        load_timeline(path)


def jumpcut_signals() -> Signals:
    """signals() with --jumpcut: a 2s pause every 5s through the loud part (200-220s) and a 1s
    pause every 10s elsewhere."""
    from dataclasses import replace

    pauses = [(float(t) + 3, float(t) + 5) for t in range(190, 230, 5)]
    pauses += [(float(t) + 8, float(t) + 9) for t in range(0, 600, 10) if not 180 <= t < 230]
    return replace(signals(), pauses=tuple(pauses))


def test_jumpcut_pauses_shade_the_loudness_lane():
    from clipwright.explain import PAUSE_BINS
    from clipwright.jumpcut import kept_length

    sig = jumpcut_signals()
    assert sig.pauses is not None
    opt = Options(count=2, min_len=20, max_len=40)
    cands = candidates(sig, opt)
    picked = pick(cands, opt)
    ends = [b for _, b in sig.pauses]
    lengths = [kept_length(sig.pauses, ends, c.start, c.end) for c in picked]
    tl = timeline(sig, opt, cands)
    total = sum(b - a for a, b in sig.pauses)
    assert len(tl.pauses) == PAUSE_BINS and tl.paused == pytest.approx(total)
    assert sum(tl.pauses) * 600 / PAUSE_BINS == pytest.approx(total, rel=0.01)
    html_page = page(tl, picked, "talk.mp4", lengths)
    assert 'class="pause"' in html_page
    shaded = f"({total // 60:.0f}:{total % 60:02.0f} in all): pauses --jumpcut cuts out"
    assert f"Shaded in the loudness lane {shaded}" in html_page
    assert "--jumpcut" in tl.settings
    # the pauses sit inside the loudness lane, which is the second one
    ys = {float(y) for y in re.findall(r'<rect class="pause" x="[^"]*" y="([^"]*)"', html_page)}
    assert ys == {84.0}
    # every pause (1-2s, a bin is 0.68s) is under a rect at least half shaded
    from clipwright.explain import _x
    rects = [(float(x), float(x) + float(w), float(o)) for x, w, o in
             re.findall(r'<rect class="pause" x="([^"]*)" y="[^"]*" width="([^"]*)" height="[^"]*" '
                        r'fill-opacity="([^"]*)"', html_page)]
    for a, b in sig.pauses:
        mid = _x((a + b) / 2, 600.0)
        assert any(x0 <= mid <= x1 and o >= 0.5 for x0, x1, o in rects)
    # each pick's tooltip and list entry give its kept length next to its range
    for c, length in zip(picked, lengths, strict=True):
        if c.duration - length > 0.5:
            label = f"{length:.0f}s after cutting pauses, {c.duration:.0f}s range"
            assert html_page.count(label) == 2


def test_without_jumpcut_the_report_has_no_pauses():
    from dataclasses import replace

    sig = signals()
    assert sig.pauses is None
    opt = Options(count=2, min_len=20, max_len=40)
    cands = candidates(sig, opt)
    picked = pick(cands, opt)
    plain = build_html(sig, opt, cands, picked, "x.mp4")
    assert 'class="pause"' not in plain and "Shaded" not in plain and "--jumpcut" not in plain
    # --jumpcut on a video with no pauses draws the same page, only the settings line says so
    none_found = build_html(replace(sig, pauses=()), opt, cands, picked, "x.mp4")
    assert none_found.replace(", --jumpcut", "") == plain


def test_pause_share_on_a_long_video_keeps_the_talk_light():
    """#231 review: merging pauses closer than one SVG unit (12s on a 3 hour video) shaded 7683s
    as pause when 1325s were."""
    from clipwright.explain import PAUSE_BINS, pause_share

    duration = 3 * 3600.0
    rng = np.random.default_rng(1)
    pauses, t = [], 0.0
    while t < duration - 20:
        t += rng.uniform(3, 15)
        pauses.append((t, t + rng.uniform(0.5, 2.0)))
        t = pauses[-1][1]
    share = np.array(pause_share(tuple(pauses), duration))
    assert len(share) == PAUSE_BINS
    real = sum(b - a for a, b in pauses)
    assert share.sum() * duration / PAUSE_BINS == pytest.approx(real, rel=0.01)
    assert share.max() < 0.5  # no 12s stretch of this talk is mostly pause
    assert pause_share(None, duration) == () and pause_share((), duration) == ()
    # a bin entirely inside a pause is 1, one with none in it 0
    one = pause_share(((100.0, 200.0),), 880.0)
    assert one[99] == 0.0 and one[100:200] == (1.0,) * 100 and one[200] == 0.0


def test_a_long_video_draws_at_most_one_rect_per_unit():
    from clipwright.explain import PAUSE_BINS

    duration = 3 * 3600.0
    pauses = tuple((float(t), t + 0.7) for t in np.arange(0.0, duration - 1, 2.0))
    loud = np.random.default_rng(2).normal(size=int(duration / 0.5))
    sig = Signals(0.5, loud, pauses=pauses)
    opt = Options(count=2)
    html_page = build_html(sig, opt, candidates(sig, opt), [], "vod.mp4")
    assert html_page.count('class="pause"') <= PAUSE_BINS
    # 0.7s of every 2s: shaded at 30-40%, not as all pause
    opacities = {float(v) for v in re.findall(r'class="pause"[^>]*fill-opacity="([^"]*)"', html_page)}
    assert opacities and max(opacities) <= 0.4
    assert "(1:03:00 in all)" in html_page


def test_the_saved_timeline_keeps_the_pauses(tmp_path):
    import json

    sig = jumpcut_signals()
    opt = Options(count=2, min_len=20, max_len=40)
    cands = candidates(sig, opt)
    picked = pick(cands, opt)
    tl = timeline(sig, opt, cands)
    path = tmp_path / "talk_explain.json"
    save_timeline(tl, path)
    loaded = load_timeline(path)
    assert loaded.pauses == tl.pauses and loaded.paused == tl.paused
    assert page(loaded, picked, "talk.mp4") == build_html(sig, opt, cands, picked, "talk.mp4")
    # a version 2 file from before the pauses were saved loads without them
    data = json.loads(path.read_text(encoding="utf-8"))
    data["version"] = 2
    del data["pauses"], data["paused"]
    path.write_text(json.dumps(data), encoding="utf-8")
    old = load_timeline(path)
    assert old.pauses == () and 'class="pause"' not in page(old, picked, "talk.mp4")


def test_short_spread_out_pauses_still_show_on_a_long_video():
    """#231 review: 0.5s every 13s is 4% of each bin on a 3 hour video, which rounded to nothing."""
    duration = 3 * 3600.0
    pauses = tuple((float(t), t + 0.5) for t in np.arange(5.0, duration - 1, 13.0))
    sig = Signals(0.5, np.random.default_rng(3).normal(size=int(duration / 0.5)), pauses=pauses)
    opt = Options(count=2)
    tl = timeline(sig, opt, candidates(sig, opt))
    html_page = page(tl, [], "vod.mp4")
    opacities = [float(v) for v in re.findall(r'class="pause"[^>]*fill-opacity="([^"]*)"', html_page)]
    assert opacities and set(opacities) == {0.1}
    assert "(6:56 in all)" in html_page  # 831 pauses, 415.5s


def test_a_pause_past_the_last_hop_doesnt_lower_the_total():
    sig = Signals(0.5, np.random.default_rng(4).normal(size=359), pauses=((50.0, 52.0), (179.8, 180.3)))
    opt = Options(count=1)
    assert sig.duration == 179.5  # the pauses were found over the probed 180.3s
    assert timeline(sig, opt, candidates(sig, opt)).paused == pytest.approx(2.0)


@pytest.mark.parametrize("min_len", [20.0, 55.0])
def test_the_tail_covers_exactly_the_starts_where_no_clip_fits(min_len: float):
    # #266: the last --min seconds of start times have no score, and it isn't dead air
    sig = signals()
    opt = Options(count=2, min_len=min_len, max_len=min_len + 20)
    cands = candidates(sig, opt)
    tl = timeline(sig, opt, cands)
    assert tl.tail is not None
    start, why = tl.tail
    assert start == math.floor(600 - min_len) + 1
    assert why == f"no clip of {min_len:g}s fits before the end of the video"
    scores = tl.lanes[0].values
    assert not np.isnan(scores[int(start) - 1]) and np.isnan(scores[int(start):]).all()
    assert all(c.start < start for c in cands)
    html_page = page(tl, pick(cands, opt), "x.mp4")
    assert html_page.count('class="tail"') == 1 and html_page.count('class="tail-edge"') == 1
    assert f"{why}</title>" in html_page and "Lighter at the end of the score lane" in html_page
    # the note gives the same start as the tooltip
    m, sec = divmod(int(start), 60)
    assert f"(start times from {m}:{sec:02d} on)" in html_page and f"<title>{m}:{sec:02d}-10:00:" in html_page


def test_the_jumpcut_tail_starts_where_too_little_sound_is_left():
    from clipwright.jumpcut import kept_length

    sig = jumpcut_signals()
    assert sig.pauses is not None
    opt = Options(count=2, min_len=20, max_len=40)
    cands = candidates(sig, opt)
    tl = timeline(sig, opt, cands)
    assert tl.tail is not None
    start, why = tl.tail
    ends = [b for _, b in sig.pauses]
    # the second before the tail still keeps --min seconds of sound to the end, the tail doesn't
    assert kept_length(sig.pauses, ends, start - 1, 600.0) >= 20 - 0.01
    assert all(kept_length(sig.pauses, ends, t, 600.0) < 20 - 0.01 for t in range(int(start), 600))
    # pauses make it start earlier than without --jumpcut
    assert start < math.floor(600 - 20) + 1
    assert all(c.start < start for c in cands)
    assert why == "no clip keeps 20s of sound before the end of the video"


def test_no_tail_for_a_video_shorter_than_one_clip():
    sig = signals(seconds=15)
    opt = Options(count=1, min_len=20, max_len=40)
    assert timeline(sig, opt, candidates(sig, opt)).tail is None


def test_the_still_hatch_stops_where_the_tail_starts():
    sig = frozen_signals()
    opt = Options(count=2, min_len=20, max_len=40)
    tl = timeline(sig, opt, candidates(sig, opt))
    assert tl.tail is not None and tl.dead
    assert max(b for _, b in tl.dead) <= tl.tail[0]


def test_the_saved_timeline_keeps_the_tail(tmp_path):
    import json

    sig = signals()
    opt = Options(count=2, min_len=20, max_len=40)
    tl = timeline(sig, opt, candidates(sig, opt))
    path = tmp_path / "x_explain.json"
    save_timeline(tl, path)
    assert load_timeline(path).tail == tl.tail
    assert page(load_timeline(path), [], "x.mp4") == page(tl, [], "x.mp4")
    # a report saved before the tail existed still loads, with none
    data = json.loads(path.read_text(encoding="utf-8"))
    del data["tail"]
    path.write_text(json.dumps(data), encoding="utf-8")
    assert load_timeline(path).tail is None


def test_a_jumpcut_video_that_never_keeps_min_gets_the_range_tail_without_a_walk(monkeypatch):
    # less than --min seconds of sound in the whole video: candidates goes by the ranges, and the
    # tail does too, from one kept_length call instead of one per second
    from dataclasses import replace

    from clipwright import jumpcut

    sig = replace(signals(), pauses=tuple((float(t) + 0.3, float(t) + 6) for t in range(0, 600, 6)))
    opt = Options(count=2, min_len=60, max_len=80)
    calls: list[float] = []
    real = jumpcut.kept_length

    def counting(*args, **kwargs):  # type: ignore[no-untyped-def]
        calls.append(args[2])
        return real(*args, **kwargs)

    monkeypatch.setattr(jumpcut, "kept_length", counting)
    from clipwright.explain import tail_span

    scores = np.full(600, np.nan)
    scores[:10] = 1.0
    assert tail_span(sig, opt, scores) == (541.0, "no clip of 60s fits before the end of the video")
    assert calls == [0.0]
