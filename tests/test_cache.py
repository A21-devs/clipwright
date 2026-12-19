import json
import os
from pathlib import Path

import pytest

from clipwright.cache import WORDS_REVISION, AnalysisCache, cache_path
from clipwright.transcribe import Word


@pytest.fixture
def video(tmp_path: Path) -> Path:
    v = tmp_path / "game.mp4"
    v.write_bytes(b"not really a video")
    return v


def test_path_sits_next_to_the_video(video: Path):
    assert cache_path(video) == video.with_name("game.mp4.clipwright.json")


def test_round_trip(video: Path):
    c = AnalysisCache(video)
    assert c.get_audio(0.5) is None and c.get_cuts(0.35, 5) is None and c.get_words("small", None) is None
    c.put_audio(0.5, [-20.123, -50.0], silent=False)
    c.put_cuts(0.35, 5, [1.5, 20.25])
    c.put_words("small", None, [Word(1.0, 1.4, "héllo")])
    assert c.save()

    again = AnalysisCache(video)
    assert again.get_audio(0.5) == ([-20.12, -50.0], False)
    assert again.get_cuts(0.35, 5) == [1.5, 20.25]
    assert again.get_words("small", None) == [Word(1.0, 1.4, "héllo")]


def test_sections_are_keyed_by_their_settings(video: Path):
    c = AnalysisCache(video)
    c.put_audio(0.5, [-20.0], False)
    c.put_cuts(0.35, 5, [3.0])
    c.put_words("small", "en", [Word(0, 1, "hi")])
    assert c.get_audio(0.25) is None
    assert c.get_cuts(0.4, 5) is None and c.get_cuts(0.35, 10) is None
    assert c.get_words("small", None) is None and c.get_words("tiny", "en") is None
    # a second model is kept alongside the first
    c.put_words("tiny", None, [Word(0, 1, "yo")])
    assert c.get_words("small", "en") == [Word(0, 1, "hi")]


def test_changed_video_invalidates_everything(video: Path):
    c = AnalysisCache(video)
    c.put_cuts(0.35, 5, [3.0])
    c.save()
    video.write_bytes(b"a different video, longer")
    assert AnalysisCache(video).get_cuts(0.35, 5) is None


def test_touched_video_invalidates(video: Path):
    c = AnalysisCache(video)
    c.put_cuts(0.35, 5, [3.0])
    c.save()
    st = video.stat()
    os.utime(video, ns=(st.st_atime_ns, st.st_mtime_ns + 10_000_000_000))
    assert AnalysisCache(video).get_cuts(0.35, 5) is None


@pytest.mark.parametrize("content", ["{broken", "[]", '{"version": 999}', ""])
def test_unreadable_cache_is_ignored(video: Path, content: str):
    cache_path(video).write_text(content, encoding="utf-8")
    c = AnalysisCache(video)
    assert c.get_audio(0.5) is None
    c.put_audio(0.5, [-1.0], True)
    assert c.save()
    assert json.loads(cache_path(video).read_text(encoding="utf-8"))["audio"]["silent"] is True


def test_damaged_sections_are_treated_as_missing(video: Path):
    c = AnalysisCache(video)
    c.data.update(audio={"hop": 0.5, "db": "nope"}, cuts={"key": "0.35@5", "times": [None]},
                  transcripts={f"small|auto|r{WORDS_REVISION}": [[1, 2]]}, motion={"fps": 5, "energy": ["x"]})
    assert c.get_audio(0.5) is None and c.get_cuts(0.35, 5) is None and c.get_words("small", None) is None
    assert c.get_motion(5) is None


def test_transcripts_from_an_older_revision_are_not_read(video: Path):
    # revision 1 keys had no suffix and its first words after a whisper window cut start early
    c = AnalysisCache(video)
    c.data["transcripts"] = {"small|auto": [[1.0, 1.4, "early"]]}
    assert c.get_words("small", None) is None
    c.put_words("small", None, [Word(1.3, 1.4, "fixed")])
    assert c.save()
    assert AnalysisCache(video).get_words("small", None) == [Word(1.3, 1.4, "fixed")]


def test_saving_a_transcript_drops_the_older_revisions_on_disk(video: Path):
    # #259: entries of an older revision were never read again but stayed in the file. They're
    # written by an earlier version of clipwright, so they come in through save()'s merge
    old = AnalysisCache(video)
    old.put_cuts(0.35, 5, [1.0])
    assert old.save()
    current = f"r{WORDS_REVISION}"
    saved = json.loads(cache_path(video).read_text(encoding="utf-8"))
    saved["transcripts"] = {
        "small|auto": [[1.0, 1.4, "r1"]],
        "small|auto|r2": [[1.0, 1.4, "r2"]],
        "medium|en|r2": [[1.0, 1.4, "other model, old"]],
        f"medium|en|{current}": [[1.0, 1.4, "other model, current"]],
    }
    cache_path(video).write_text(json.dumps(saved), encoding="utf-8")

    c = AnalysisCache(video)
    c.put_words("small", None, [Word(1.3, 1.4, "new")])
    assert c.save()
    on_disk = json.loads(cache_path(video).read_text(encoding="utf-8"))
    assert sorted(on_disk["transcripts"]) == [f"medium|en|{current}", f"small|auto|{current}"]
    assert on_disk["cuts"]  # the other sections are kept
    again = AnalysisCache(video)
    assert again.get_words("small", None) == [Word(1.3, 1.4, "new")]
    assert again.get_words("medium", "en") == [Word(1.0, 1.4, "other model, current")]


def test_a_transcript_from_a_newer_revision_is_kept(video: Path):
    # a newer clipwright on the same video wrote it; dropping it would make that install run
    # whisper again on its next run, and the two would keep deleting each other's transcripts
    newer = f"small|auto|r{WORDS_REVISION + 1}"
    seed = AnalysisCache(video)
    seed.data["transcripts"] = {newer: [[1.0, 1.4, "newer"]]}
    seed._changed.add(("transcripts", newer))
    assert seed.save()
    c = AnalysisCache(video)
    c.put_words("small", None, [Word(1.3, 1.4, "ours")])
    assert c.save()
    on_disk = json.loads(cache_path(video).read_text(encoding="utf-8"))
    assert sorted(on_disk["transcripts"]) == [f"small|auto|r{WORDS_REVISION}", newer]


def test_a_transcript_saved_by_another_run_is_kept(video: Path):
    # two runs with different models on one video: the second save keeps the first's transcript
    a, b = AnalysisCache(video), AnalysisCache(video)
    a.put_words("small", None, [Word(1.0, 1.4, "a")])
    assert a.save()
    b.put_words("medium", None, [Word(1.0, 1.4, "b")])
    assert b.save()
    again = AnalysisCache(video)
    assert again.get_words("small", None) == [Word(1.0, 1.4, "a")]
    assert again.get_words("medium", None) == [Word(1.0, 1.4, "b")]


def test_motion_round_trips_for_its_fps(video: Path):
    c = AnalysisCache(video)
    c.put_motion(5, [0.0, 1.234567, 9.0])
    assert c.save()
    again = AnalysisCache(video)
    assert again.get_motion(5) == [0.0, 1.23, 9.0]
    assert again.get_motion(10) is None


def test_save_without_changes_writes_nothing(video: Path):
    assert AnalysisCache(video).save()
    assert not cache_path(video).exists()


def test_unwritable_location_is_not_an_error(video: Path, tmp_path: Path):
    c = AnalysisCache(video, path=tmp_path / "missing-dir" / "x.json")
    c.put_cuts(0.35, 5, [1.0])
    assert c.save() is False
    assert not (tmp_path / "missing-dir").exists()


def test_two_runs_saving_keep_each_others_transcripts(video: Path):
    a, b = AnalysisCache(video), AnalysisCache(video)   # both loaded before either saved
    a.put_words("tiny", None, [Word(0, 1, "tiny")])
    b.put_words("small", None, [Word(0, 1, "small")])
    b.put_cuts(0.35, 5, [2.0])
    assert a.save() and b.save()
    c = AnalysisCache(video)
    assert c.get_words("tiny", None) == [Word(0, 1, "tiny")]
    assert c.get_words("small", None) == [Word(0, 1, "small")]
    assert c.get_cuts(0.35, 5) == [2.0]


def test_save_does_not_bring_back_a_stale_cache_for_a_changed_video(video: Path):
    c = AnalysisCache(video)
    c.put_cuts(0.35, 5, [1.0])
    c.save()
    video.write_bytes(b"replaced with a different file")
    fresh = AnalysisCache(video)
    fresh.put_audio(0.5, [-10.0], False)
    fresh.save()
    again = AnalysisCache(video)
    assert again.get_cuts(0.35, 5) is None and again.get_audio(0.5) == ([-10.0], False)


def test_no_temp_files_left_behind(video: Path):
    c = AnalysisCache(video)
    c.put_cuts(0.35, 5, [1.0])
    c.save()
    assert sorted(p.name for p in video.parent.iterdir()) == ["game.mp4", "game.mp4.clipwright.json"]


def test_reads_a_cache_saved_under_the_old_name(video: Path):
    c = AnalysisCache(video)
    c.put_cuts(0.35, 5, [4.0])
    assert c.save()
    cache_path(video).rename(video.with_name("game.mp4.autoshorts.json"))

    again = AnalysisCache(video)
    assert again.get_cuts(0.35, 5) == [4.0]
    again.put_audio(0.5, [-20.0], False)
    assert again.save()
    # written back under the new name, with the old sections kept
    assert json.loads(cache_path(video).read_text(encoding="utf-8"))["cuts"]
    assert not video.with_name("game.mp4.autoshorts.json").exists()


def test_pauses_round_trip_for_their_key(video: Path):
    c = AnalysisCache(video)
    assert c.get_pauses("0.05|0.5|55|r1") is None
    c.put_pauses("0.05|0.5|55|r1", [(1.25, 2.0), (30.5, 34.15)])
    assert c.save()
    again = AnalysisCache(video)
    assert again.get_pauses("0.05|0.5|55|r1") == [(1.25, 2.0), (30.5, 34.15)]
    assert again.get_pauses("0.05|0.5|35|r1") is None
    # an empty list is a result too (a track with no pauses), not a miss
    again.put_pauses("0.05|0.5|35|r1", [])
    assert again.get_pauses("0.05|0.5|35|r1") == []


def test_damaged_pauses_are_treated_as_missing(video: Path):
    c = AnalysisCache(video)
    c.data["pauses"] = {"k": [[1.0]], "j": None}
    assert c.get_pauses("k") is None and c.get_pauses("j") is None
    c.data["pauses"] = [[1.0, 2.0]]
    assert c.get_pauses("k") is None
    c.put_pauses("k", [(1.0, 2.0)])  # and a damaged section is replaced on the next put
    assert c.get_pauses("k") == [(1.0, 2.0)]


def test_pauses_for_two_windows_are_both_kept(video: Path):
    # --platform shorts (--max 58) and tiktok (60) runs of one video
    c = AnalysisCache(video)
    c.put_pauses("0.05|0.5|58|r1", [(1.0, 2.0)])
    assert c.save()
    other = AnalysisCache(video)
    other.put_pauses("0.05|0.5|60|r1", [(1.0, 2.5)])
    assert other.save()
    again = AnalysisCache(video)
    assert again.get_pauses("0.05|0.5|58|r1") == [(1.0, 2.0)]
    assert again.get_pauses("0.05|0.5|60|r1") == [(1.0, 2.5)]


def test_two_runs_saving_keep_each_others_pauses(video: Path):
    a, b = AnalysisCache(video), AnalysisCache(video)  # loaded before either saved
    a.put_pauses("0.05|0.5|58|r1", [(1.0, 2.0)])
    b.put_pauses("0.05|0.5|60|r1", [(3.0, 4.0)])
    assert a.save() and b.save()
    again = AnalysisCache(video)
    assert again.get_pauses("0.05|0.5|58|r1") == [(1.0, 2.0)]
    assert again.get_pauses("0.05|0.5|60|r1") == [(3.0, 4.0)]


def test_pauses_from_other_rules_are_dropped_when_new_ones_are_saved(video: Path):
    c = AnalysisCache(video)
    c.put_pauses("0.05|0.5|55|r1", [(1.0, 2.0)])
    c.put_pauses("0.05|0.5|58|r1", [(1.0, 2.0)])
    assert c.save()
    c = AnalysisCache(video)
    c.put_pauses("0.05|0.5|55|r2", [(1.5, 2.0)])
    assert c.save()
    assert set(json.loads(cache_path(video).read_text(encoding="utf-8"))["pauses"]) == {"0.05|0.5|55|r2"}


def test_audio_silent_is_read_whatever_the_hop(tmp_path: Path):
    video = tmp_path / "v.mp4"
    video.write_bytes(b"video")
    c = AnalysisCache(video)
    assert c.audio_silent() is None  # nothing saved yet
    c.put_audio(0.5, [-90.0, -90.0], silent=True)
    c.save()
    again = AnalysisCache(video)
    assert again.get_audio(0.25) is None  # the curve is per hop
    assert again.audio_silent() is True
    again.put_audio(0.25, [-20.0], silent=False)
    assert again.audio_silent() is False


def test_audio_silent_ignores_a_damaged_entry(tmp_path: Path):
    video = tmp_path / "v.mp4"
    video.write_bytes(b"video")
    c = AnalysisCache(video)
    c.data["audio"] = {"hop": 0.5, "db": [], "silent": "yes"}
    assert c.audio_silent() is None
    c.data["audio"] = ["not", "a", "dict"]
    assert c.audio_silent() is None
