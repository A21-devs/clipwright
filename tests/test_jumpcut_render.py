"""Renders a synthetic talk-pause-talk video with --jumpcut and checks the output for real."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from clipwright.pipeline import Job, plan_cuts, run
from clipwright.probe import probe
from clipwright.render import RenderOptions
from clipwright.segment import Options

pytestmark = [pytest.mark.ffmpeg, pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")]


def _stream_duration(path: Path, kind: str) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", kind, "-show_entries",
                          "stream=duration", "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True)
    return float(out.stdout.strip())


def test_jumpcut_removes_the_pauses_and_keeps_av_in_sync(tmp_path: Path):
    src = tmp_path / "talk.mp4"
    # tone, then 3s of silence at 8-11s and 14-17s, 24s total
    tone = "0.3*sin(2*PI*300*t)*not(between(t,8,11))*not(between(t,14,17))"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=640x360:r=30:d=24",
                    "-f", "lavfi", "-i", f"aevalsrc='{tone}':s=44100:d=24",
                    "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", str(src)], check=True)
    info = probe(src)
    keep = plan_cuts(info, 0, 24)
    assert keep is not None and len(keep) == 3
    assert keep[0][1] == pytest.approx(8.1, abs=0.1) and keep[1][0] == pytest.approx(10.9, abs=0.1)

    job = Job(source=src, out_dir=tmp_path / "out", clips=Options(count=1, min_len=20, max_len=24),
              render=RenderOptions(encoder="libx264", jumpcut=True), captions=False)
    lines: list[str] = []
    manifest = json.loads(run(job, log=lines.append).read_text())
    clip = manifest["clips"][0]
    out = tmp_path / "out" / clip["file"]
    v, a = _stream_duration(out, "v:0"), _stream_duration(out, "a:0")
    expected = clip["end"] - clip["start"] - 2 * (3.0 - 0.2)
    assert clip["length"] == pytest.approx(expected, abs=0.2)
    assert v == pytest.approx(clip["length"], abs=0.1)
    assert abs(v - a) < 0.1
    assert manifest["render"]["jumpcut"] is True
    # 20s minimum, ~18.4s left after the cuts: say so
    assert any("under --min 20s" in line for line in lines)


def test_short_video_without_jumpcut_has_no_pause_warning(tmp_path: Path):
    src = tmp_path / "short.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=10:d=12",
                    "-f", "lavfi", "-i", "sine=f=300:d=12", "-c:v", "libx264", "-preset", "ultrafast",
                    "-c:a", "aac", "-shortest", str(src)], check=True)
    job = Job(source=src, out_dir=tmp_path / "out", clips=Options(count=1, min_len=20, max_len=30),
              render=RenderOptions(encoder="libx264"), captions=False)
    lines: list[str] = []
    run(job, log=lines.append)
    assert any("whole video is shorter than one clip" in line for line in lines)
    assert not any("after cutting pauses" in line for line in lines)


def test_no_audio_means_no_cuts(tmp_path: Path):
    src = tmp_path / "mute.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=10:d=3",
                    "-c:v", "libx264", "-preset", "ultrafast", str(src)], check=True)
    assert plan_cuts(probe(src), 0, 3) is None


def test_short_clip_after_cuts_is_lengthened_to_the_minimum(tmp_path: Path):
    src = tmp_path / "talky.mp4"
    # 4s of tone, 2s of silence, over and over for 90s: every range loses a third to the cuts
    tone = "0.3*sin(2*PI*300*t)*lt(mod(t,6),4)"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=15:d=90",
                    "-f", "lavfi", "-i", f"aevalsrc='{tone}':s=44100:d=90",
                    "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", str(src)], check=True)
    job = Job(source=src, out_dir=tmp_path / "out", clips=Options(count=2, min_len=20, max_len=24),
              render=RenderOptions(encoder="libx264", jumpcut=True), captions=False)
    lines: list[str] = []
    manifest = json.loads(run(job, log=lines.append).read_text())
    clips = manifest["clips"]
    assert len(clips) == 2
    for clip in clips:
        assert 20.0 - 0.05 <= clip["length"] <= 24.0 + 0.05
        assert clip["end"] - clip["start"] > 24.0  # the range grew past --max to make up for the pauses
        out = tmp_path / "out" / clip["file"]
        assert _stream_duration(out, "v:0") == pytest.approx(clip["length"], abs=0.1)
    assert clips[0]["end"] <= clips[1]["start"]  # grew into the room between them, no overlap
    assert any("lengthened to" in line for line in lines)
    assert not any("under --min" in line for line in lines)


def test_packed_picks_grow_into_each_other_without_overlapping(tmp_path: Path):
    src = tmp_path / "talky.mp4"
    tone = "0.3*sin(2*PI*300*t)*lt(mod(t,6),4)"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=15:d=90",
                    "-f", "lavfi", "-i", f"aevalsrc='{tone}':s=44100:d=90",
                    "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", str(src)], check=True)
    job = Job(source=src, out_dir=tmp_path / "out", clips=Options(count=3, min_len=20, max_len=24),
              render=RenderOptions(encoder="libx264", jumpcut=True), captions=False, cache=False)
    lines: list[str] = []
    clips = json.loads(run(job, log=lines.append).read_text())["clips"]
    # three picks 5s apart over audio that's a third pauses. The first 53s only hold about 37s of
    # sound for two 20s clips, so one of those has to come up short. Lengthening fills the gaps
    # but never overlaps, and only one clip is left under --min.
    assert len(clips) == 3
    assert all(a["end"] <= b["start"] for a, b in zip(clips, clips[1:], strict=False))
    assert sum(c["length"] < 20.0 - 0.05 for c in clips) == 1
    assert sum("under --min" in line for line in lines) == 1


def test_analysis_pauses_match_the_per_clip_plan(tmp_path: Path):
    from clipwright import audio, jumpcut, segment
    from clipwright.pipeline import analyze

    src = tmp_path / "talky.mp4"
    tone = "0.3*sin(2*PI*300*t)*lt(mod(t,6),4)"  # the #148 repro: 4s tone, 2s silence
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=15:d=90",
                    "-f", "lavfi", "-i", f"aevalsrc='{tone}':s=44100:d=90",
                    "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", str(src)], check=True)
    info = probe(src)
    opt = Options(count=3, min_len=20, max_len=24)
    # no cache, then a fresh run that writes one, then a cache hit that decodes for the 50 ms curve
    for cache in (False, True, True):
        job = Job(source=src, clips=opt, render=RenderOptions(jumpcut=True), captions=False, cache=cache)
        sig, _words = analyze(info, job, log=lambda _m: None)
        assert sig.pauses is not None
        assert len(sig.pauses) == 15  # one per 6s, the last one runs to the end
        for clip in segment.find_clips(sig, opt):
            planned = jumpcut.dead_air(audio.decode_pcm(src, start=clip.start, duration=clip.duration))
            ours = [(max(a, clip.start) - clip.start, min(b, clip.end) - clip.start) for a, b in sig.pauses
                    if b > clip.start and a < clip.end]
            ours = [(a, b) for a, b in ours if b - a >= jumpcut.MIN_SILENCE]
            assert len(ours) == len(planned)
            for (a, b), (pa, pb) in zip(ours, planned, strict=True):
                assert a == pytest.approx(pa, abs=0.1) and b == pytest.approx(pb, abs=0.1)

    without = Job(source=src, clips=opt, captions=False, cache=False)
    assert analyze(info, without, log=lambda _m: None)[0].pauses is None
