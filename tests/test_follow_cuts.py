"""--layout follow reframes on the source's scene cuts, through run() and re-renders (#53)."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from clipwright import cache, pipeline, scenes
from clipwright.pipeline import Job, rerender_clip, run
from clipwright.render import RenderOptions, clip_cuts
from clipwright.segment import Options


def test_clip_cuts_are_on_the_clips_clock():
    assert clip_cuts([3.0, 12.5, 30.0, 47.25, 80.0], 10.0, 50.0) == [2.5, 20.0, 37.25]
    # a cut on the clip's first or last frame isn't inside it
    assert clip_cuts([10.0, 50.0], 10.0, 50.0) == []
    assert clip_cuts([], 0.0, 10.0) == []


def _box_cut_video(path: Path, cut: float = 5.0, seconds: int = 12) -> None:
    """1280x720: bars with a white box moving around the left, hard cut at `cut` to a brown
    background with the box on the right."""
    graph = (f"[0:v]format=yuv420p[a];[1:v]format=yuv420p[b];[a][b]blend=all_expr='if(lt(T,{cut}),A,B)'[bg];"
             f"[bg][2:v]overlay=x='if(lt(t,{cut}),200+80*sin(t*5),1000+80*sin(t*5))':y='300+80*cos(t*4)'")
    subprocess.run(["ffmpeg", "-v", "error", "-y",
                    "-f", "lavfi", "-i", f"smptehdbars=s=1280x720:r=30:d={seconds}",
                    "-f", "lavfi", "-i", f"color=c=0x604020:s=1280x720:r=30:d={seconds}",
                    "-f", "lavfi", "-i", f"color=c=white:s=100x100:r=30:d={seconds}",
                    "-f", "lavfi", "-i", f"sine=f=300:d={seconds}",
                    "-filter_complex", graph, "-map", "3:a",
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac",
                    "-shortest", str(path)], check=True)


def _box_frames(clip: Path, t0: float, t1: float) -> tuple[int, int]:
    """How many frames in [t0, t1) of the clip show the white box, and how many there are."""
    out = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t0}", "-t", f"{t1 - t0}", "-i", str(clip),
                          "-vf", "scale=108:192,format=gray", "-f", "rawvideo", "-"],
                         capture_output=True, check=True).stdout
    frames = np.frombuffer(out, np.uint8).reshape(-1, 192, 108)
    return sum(float((f > 245).mean()) > 0.01 for f in frames), len(frames)


@pytest.mark.ffmpeg
@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_follow_clip_is_framed_on_the_box_right_after_the_cut(tmp_path: Path):
    src = tmp_path / "box.mp4"
    _box_cut_video(src)
    job = Job(source=src, out_dir=tmp_path / "out", clips=Options(count=1, min_len=10, max_len=12),
              render=RenderOptions(layout="follow", encoder="libx264", normalize_audio=False), captions=False)
    manifest = json.loads(run(job, log=lambda _m: None).read_text())
    clip = manifest["clips"][0]
    cut = 5.0 - clip["start"]
    seen, total = _box_frames(tmp_path / "out" / clip["file"], cut + 0.05, cut + 3.0)
    # panning at 0.12 widths/s the box was out of frame for most of these 3 seconds
    assert seen == total


@pytest.mark.ffmpeg
@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_rerender_takes_the_cuts_from_the_analysis_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    src = tmp_path / "box.mp4"
    _box_cut_video(src)
    job = Job(source=src, out_dir=tmp_path / "out", clips=Options(count=1, min_len=10, max_len=12),
              render=RenderOptions(layout="follow", encoder="libx264", normalize_audio=False), captions=False)
    manifest = run(job, log=lambda _m: None)
    assert cache.AnalysisCache(src).get_cuts(scenes.THRESHOLD, scenes.FPS) == [5.0]
    seen: list[list[float]] = []
    real = pipeline.render

    def spy(*a, **k):
        seen.append(list(k.get("cuts", ())))
        return real(*a, **k)

    monkeypatch.setattr(pipeline, "render", spy)
    rerender_clip(manifest, 1, 1.0, 11.0, log=lambda _m: None)
    assert seen == [[5.0]]
    clip = json.loads(manifest.read_text())["clips"][0]
    hit, total = _box_frames(tmp_path / "out" / clip["file"], 4.05, 7.0)
    assert hit == total


def test_rerender_without_a_cache_has_no_cuts(tmp_path: Path):
    src = tmp_path / "v.mp4"
    src.write_bytes(b"not a video")
    assert pipeline._saved_cuts(src) == []
