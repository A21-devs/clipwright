import numpy as np
import pytest

from clipwright.keywords import find, parse, parse_list, tokens
from clipwright.segment import (
    KEYWORD_CAP,
    KEYWORD_WEIGHT,
    Options,
    Signals,
    _window_score,
    candidates,
    find_clips,
)
from clipwright.transcribe import Word


def said(*items: tuple[float, str]) -> list[Word]:
    return [Word(t, t + 0.3, text) for t, text in items]


def test_parse_normalises_and_dedupes():
    assert parse(" Clutch, WIN,,no  way , clutch!") == ["clutch", "win", "no way"]
    assert parse(" , ,") == []


@pytest.mark.parametrize(("text", "expected"), [
    ("No, way!", ["no", "way"]),
    ("can't", ["can't"]),
    ("can’t", ["can't"]),
    ("no-scope", ["no", "scope"]),
    ("'quoted'", ["quoted"]),
    ("Café", ["café"]),
])
def test_tokens(text: str, expected: list[str]):
    assert tokens(text) == expected


def test_find_matches_whole_words_and_phrases():
    words = said((1.0, "No,"), (1.3, "way!"), (3.0, "window"), (5.0, "no-scope"), (6.0, "Clutch."), (9.0, "wins"))
    assert find(words, parse("no way, win, no scope, clutch")) == [
        (1.0, "no way"), (5.0, "no scope"), (6.0, "clutch")]


def test_phrase_split_differently_by_whisper():
    assert find(said((2.0, "no"), (2.2, "scope")), ["no-scope".replace("-", " ")]) == [(2.0, "no scope")]
    assert find(said((2.0, "no"), (2.2, "scope")), parse("no-scope")) == [(2.0, "no scope")]


def test_overlapping_phrases_all_count():
    assert find(said((1.0, "no"), (1.3, "way")), ["no way", "way"]) == [(1.0, "no way"), (1.3, "way")]


def test_nothing_to_find():
    assert find([], ["clutch"]) == []
    assert find(said((1.0, "hello")), []) == []


def test_star_is_a_prefix_match_and_plain_words_stay_exact():
    words = said((1.0, "win"), (2.0, "wins"), (3.0, "Winning!"), (4.0, "window"), (5.0, "won"))
    assert find(words, parse("win")) == [(1.0, "win")]
    assert find(words, parse("win*")) == [(1.0, "win*"), (2.0, "win*"), (3.0, "win*"), (4.0, "win*")]


def test_star_inside_a_phrase():
    words = said((1.0, "No"), (1.3, "wayyy!"), (3.0, "no"), (3.3, "way"), (5.0, "nope"), (5.3, "way"))
    assert find(words, parse("no way*")) == [(1.0, "no way*"), (3.0, "no way*")]
    assert find(words, parse("nop* way")) == [(5.0, "nop* way")]


@pytest.mark.parametrize(("text", "expected"), [
    ("win*", ["win*"]),
    ("WIN**", ["win*"]),          # more stars are one star
    ("let's*", ["let's*"]),
    ("no-scope*", ["no scope*"]),
    ("wi*n", ["wi n"]),           # a star inside a word splits it, like any other symbol
    ("*win", ["win"]),            # a leading star means nothing
    ("*, * , **", []),            # a star on its own isn't "match everything"
    ("* clutch", ["clutch"]),
    ("win, win*", ["win", "win*"]),
])
def test_parse_keeps_a_trailing_star(text: str, expected: list[str]):
    assert parse(text) == expected


@pytest.mark.parametrize("text", ["t*", "no way, th*", "i* win"])
def test_short_prefix_is_refused(text: str):
    with pytest.raises(ValueError, match="at least 3 letters"):
        parse(text)
    with pytest.raises(ValueError, match="at least 3 letters"):
        parse_list([text])


def test_transcript_stars_are_not_wildcards():
    # whisper writes censored words with stars; on the transcript side they're separators as before
    assert tokens("f***ing") == ["f", "ing"]
    assert find(said((1.0, "wi*ning")), parse("winning")) == []


def flat(seconds: float, hop: float = 0.5) -> np.ndarray:
    return np.zeros(int(seconds / hop))


def test_no_keywords_scores_like_before():
    rng = np.random.default_rng(3)
    loud = rng.normal(size=600)
    plain = find_clips(Signals(0.5, loud), Options(count=4, min_len=20, max_len=40))
    empty = find_clips(Signals(0.5, loud, keywords=()), Options(count=4, min_len=20, max_len=40))
    assert plain == empty


def test_keyword_steers_a_flat_video():
    sig = Signals(0.5, flat(300), keywords=((150.0, "clutch"),))
    clip = find_clips(sig, Options(count=1, min_len=20, max_len=30))[0]
    assert clip.start <= 150.0 < clip.end - 1.0
    assert 'said "clutch"' in clip.reasons


def test_keyword_picks_between_equal_moments():
    loud = flat(600)
    loud[100:140] = 2.0  # 50-70s
    loud[800:840] = 2.0  # 400-420s, same shape
    sig = Signals(0.5, loud, keywords=((410.0, "no way"),))
    clip = find_clips(sig, Options(count=1, min_len=20, max_len=30))[0]
    assert clip.start <= 410 < clip.end


def test_two_hits_beat_a_loud_moment_without_any():
    loud = flat(600)
    loud[100:140] = 2.0  # loud 50-70s, nothing said
    sig = Signals(0.5, loud, keywords=((300.0, "clutch"), (305.0, "clutch")))
    clip = find_clips(sig, Options(count=1, min_len=20, max_len=30))[0]
    assert clip.start <= 300 and clip.end > 306


def test_hits_are_capped():
    many = tuple((10.0 + i, "win") for i in range(10))
    a, b = 0, 80  # 0-40s at hop 0.5
    base, _ = _window_score(Signals(0.5, flat(60)), a, b, 6)
    capped, reasons = _window_score(Signals(0.5, flat(60), keywords=many), a, b, 6)
    assert capped - base == pytest.approx(KEYWORD_WEIGHT * KEYWORD_CAP)
    assert reasons == ['said "win"']


def test_hit_in_the_last_second_does_not_count():
    a, b = 0, 40  # 0-20s
    _, reasons = _window_score(Signals(0.5, flat(60), keywords=((19.5, "clutch"),)), a, b, 6)
    assert reasons == []
    _, reasons = _window_score(Signals(0.5, flat(60), keywords=((18.5, "clutch"),)), a, b, 6)
    assert reasons == ['said "clutch"']


def test_reason_lists_each_phrase_once_in_order():
    hits = ((5.0, "no way"), (6.0, "clutch"), (7.0, "no way"))
    _, reasons = _window_score(Signals(0.5, flat(60), keywords=hits), 0, 60, 6)
    assert reasons == ['said "no way", "clutch"']


def test_one_hit_loses_to_a_much_louder_stretch():
    loud = flat(600)
    loud[100:140] = 2.0  # loud 50-70s, nothing said
    sig = Signals(0.5, loud, keywords=((300.0, "clutch"),))
    clip = find_clips(sig, Options(count=1, min_len=20, max_len=30))[0]
    assert clip.start <= 50 and clip.end >= 70


def test_hit_just_before_a_snapped_start_does_not_count():
    # the window is floored to the 0.5s hop (20.0s), the clip itself starts at the 20.3s boundary
    sig = Signals(0.5, flat(100), boundaries=(20.3, 45.3), keywords=((20.1, "clutch"),))
    snapped = [c for c in candidates(sig, Options(min_len=20, max_len=30, snap=2.5)) if c.start == 20.3]
    assert snapped and not any(c.reasons for c in snapped)
    # and a hit right at the snapped start still counts
    sig = Signals(0.5, flat(100), boundaries=(20.3, 45.3), keywords=((20.3, "clutch"),))
    snapped = [c for c in candidates(sig, Options(min_len=20, max_len=30, snap=2.5)) if c.start == 20.3]
    assert snapped and all('said "clutch"' in c.reasons for c in snapped)


def test_parse_list_keeps_each_item_whole():
    assert parse_list(["No, way", "clutch", "CLUTCH!", ""]) == ["no way", "clutch"]
