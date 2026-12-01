import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from clipwright import motion, scenes
from clipwright.scenes import parse_scores


def test_parse_scores():
    stderr = (
        "[Parsed_metadata_3 @ 000001] frame:0    pts:0       pts_time:0\n"
        "[Parsed_metadata_3 @ 000001] lavfi.scene_score=0.000000\n"
        "frame=  10 fps=0.0 q=-0.0 size=N/A\n"
        "[Parsed_metadata_3 @ 000001] frame:11   pts:55000   pts_time:2.2\n"
        "[Parsed_metadata_3 @ 000001] lavfi.scene_score=0.612000\n"
        "[Parsed_metadata_3 @ 000001] frame:12   pts:60000   pts_time:2.4\n"
        "[Parsed_metadata_3 @ 000001] lavfi.scene_score=0.350000\n"  # not above the threshold
    )
    assert parse_scores(stderr, 0.35) == [2.2]
    assert parse_scores(stderr, 0.3) == [2.2, 2.4]


def test_parse_scores_ignores_other_lines():
    assert parse_scores("Input #0, mov,mp4\n  Duration: 00:14:00.00, pts_time:99\n", 0.0) == []
    # a score with no frame line before it isn't given a time
    assert parse_scores("[Parsed_metadata_3 @ 1] lavfi.scene_score=0.9\n", 0.35) == []


needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")


def _white_black_white(path: Path) -> None:
    # white, black (with a box moving on it), white: two hard cuts at 2s and 4s
    subprocess.run([shutil.which("ffmpeg") or "ffmpeg", "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", "color=white:size=160x90:rate=25:duration=2",
                    "-f", "lavfi", "-i", "color=black:size=160x90:rate=25:duration=2",
                    "-f", "lavfi", "-i", "color=gray:size=20x20:rate=25:duration=2",
                    "-f", "lavfi", "-i", "color=white:size=160x90:rate=25:duration=2",
                    "-filter_complex",
                    "[1][2]overlay=x='10+60*t':y=35[moving];[0][moving][3]concat=n=3:v=1:a=0",
                    "-c:v", "libx264", str(path)], check=True)


@pytest.mark.ffmpeg
@needs_ffmpeg
def test_scan_finds_cuts_and_motion_in_one_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    video = tmp_path / "cuts.mp4"
    _white_black_white(video)
    runs: list[list[str]] = []
    real_popen = subprocess.Popen

    def spy(cmd: list[str], *a: object, **k: object) -> subprocess.Popen[bytes]:
        runs.append(cmd)
        return real_popen(cmd, *a, **k)  # type: ignore[call-overload, no-any-return]

    monkeypatch.setattr(motion.subprocess, "Popen", spy)
    seen: list[float] = []
    cuts, moved = scenes.scan(video, 0, 160, 90, duration=6.0, on_progress=seen.append)
    assert len(runs) == 1
    assert [round(c) for c in cuts] == [2, 4]
    assert moved.fps == 5 and moved.columns.shape == (30, 1)
    energy = moved.energy
    # the box only moves in the black part, the white parts are still apart from the two cuts
    assert energy[11:19].mean() > 0.5
    assert energy[1:9].max() < 0.1 and energy[21:29].max() < 0.1
    assert seen and seen == sorted(seen) and seen[-1] == pytest.approx(1.0)
    # 30 frames: reported in steps of one frame, never more often
    assert len(seen) <= 30


@pytest.mark.ffmpeg
@needs_ffmpeg
def test_scan_matches_read_motion_and_works_without_a_duration(tmp_path: Path):
    video = tmp_path / "cuts.mp4"
    _white_black_white(video)
    seen: list[float] = []
    cuts, moved = scenes.scan(video, 0, 160, 90, on_progress=seen.append)
    assert [round(c) for c in cuts] == [2, 4] and seen == []
    alone = motion.read_motion(video, 0, 160, 90, fps=5)
    assert alone.columns.shape == (30, 96)
    assert np.allclose(moved.energy, alone.energy, atol=1e-5)


@pytest.mark.ffmpeg
@needs_ffmpeg
def test_scan_failure_names_the_file(tmp_path: Path):
    bad = tmp_path / "broken.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(RuntimeError, match="scene detection failed for broken.mp4"):
        scenes.scan(bad, 0, 160, 90)


def test_frame_scores_reads_every_frame():
    from clipwright.scenes import frame_scores
    err = ("[Parsed_metadata_2 @ 0x1] frame:0 pts:0 pts_time:0\n"
           "[Parsed_metadata_2 @ 0x1] lavfi.scene_score=0.010\n"
           "[Parsed_metadata_2 @ 0x1] frame:1 pts:512 pts_time:0.0333\n"
           "[Parsed_metadata_2 @ 0x1] lavfi.scene_score=0.870\n")
    assert frame_scores(err) == [(0.0, 0.01), (0.0333, 0.87)]
