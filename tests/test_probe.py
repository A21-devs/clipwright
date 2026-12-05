import shutil
from pathlib import Path

import pytest

from clipwright.probe import _fps, _video_rank


def test_real_video_beats_bigger_thumbnail():
    video = {"index": 0, "codec_name": "h264", "width": 912, "height": 608, "nb_frames": "23880"}
    thumb = {"index": 2, "codec_name": "mjpeg", "width": 1826, "height": 1226, "nb_frames": "1"}
    assert max([video, thumb], key=_video_rank) is video


def test_unknown_frame_count_is_not_a_picture():
    # fragmented MP4: ffprobe reports nb_frames=0 for the real video
    video = {"codec_name": "h264", "width": 1280, "height": 720, "nb_frames": "0"}
    thumb = {"codec_name": "mjpeg", "width": 1920, "height": 1080, "nb_frames": "1"}
    assert max([video, thumb], key=_video_rank) is video


def test_attached_pic_is_skipped_even_if_h264():
    cover = {"codec_name": "h264", "width": 3000, "height": 3000, "disposition": {"attached_pic": 1}}
    video = {"codec_name": "h264", "width": 1280, "height": 720}
    assert max([cover, video], key=_video_rank) is video


def test_bigger_wins_between_real_videos():
    small = {"codec_name": "h264", "width": 640, "height": 360}
    big = {"codec_name": "hevc", "width": 1920, "height": 1080}
    assert max([small, big], key=_video_rank) is big


def test_fps_parsing():
    assert _fps("30000/1001") == 30000 / 1001
    assert _fps("60/1") == 60
    assert _fps("0/0") == 30.0
    assert _fps("garbage") == 30.0


def test_duration_is_the_video_streams_when_it_ends_first():
    from clipwright.probe import _duration

    assert _duration(329.409, {"duration": "282.803000"}) == 282.803
    assert _duration(60.0, {"duration": "60.000000"}) == 60.0
    # a video stream that claims to be longer than the container: trust the container
    assert _duration(60.0, {"duration": "75.0"}) == 60.0
    # MKV and some fragmented MP4s have no per-stream duration
    for missing in ({}, {"duration": "N/A"}, {"duration": None}, {"duration": "0"}):
        assert _duration(60.0, missing) == 60.0


def audio_longer_than_video(path: Path, video_s: int, audio_s: int) -> None:
    import subprocess

    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-t", str(video_s), "-i", "testsrc2=s=320x240:r=30",
         "-f", "lavfi", "-t", str(audio_s), "-i",
         "aevalsrc='0.02*sin(2*PI*220*t) + if(gt(t,25), 0.8*sin(2*PI*660*t), 0)':s=44100",
         "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", str(path)],
        check=True)


@pytest.mark.ffmpeg
@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_no_clip_runs_past_the_picture_when_the_audio_is_longer(tmp_path: Path):
    from clipwright.pipeline import Job, analyze
    from clipwright.probe import probe
    from clipwright.segment import Options, find_clips

    src = tmp_path / "long_audio.mp4"
    # the loud part is after the video ends, so a picker that sees the whole track goes there first
    audio_longer_than_video(src, 30, 45)
    info = probe(src)
    assert 29.9 <= info.duration <= 30.1
    logs: list[str] = []
    job = Job(source=src, out_dir=tmp_path / "out", clips=Options(count=3, min_len=8, max_len=10),
              captions=False, cache=False)
    sig, _words = analyze(info, job, logs.append)
    assert sig.duration <= info.duration
    assert any("past the end of the video" in line for line in logs)
    clips = find_clips(sig, job.clips)
    assert clips and all(c.end <= info.duration for c in clips)
