import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from conftest import make_video

from clipwright.captions import build_ass
from clipwright.probe import MediaInfo, probe
from clipwright.render import RenderOptions, cover_command, render, render_cover
from clipwright.thumbnail import grab
from clipwright.transcribe import Word

INFO = MediaInfo(Path("in.mp4"), duration=600, width=1920, height=1080, fps=30, has_audio=True, video_stream=1)


def test_cover_has_no_captions_and_seeks_the_source():
    cmd = cover_command(INFO, 42.5, Path("c.jpg"), RenderOptions(layout="blur"), clip_time=2.5)
    graph = cmd[cmd.index("-filter_complex") + 1]
    assert "ass=" not in graph
    assert graph.startswith("[0:1]setpts=PTS-STARTPTS+2.500/TB,")  # the probed stream, on the clip's clock
    assert graph.endswith("[vout]scale=720:-2[cover]")
    assert cmd[cmd.index("-ss") + 1] == "42.500"
    assert cmd[cmd.index("-frames:v") + 1] == "1"


def test_cover_keeps_the_follow_window_and_the_aspect():
    opts = RenderOptions(layout="follow", aspect="4:5")
    cmd = cover_command(INFO, 10.0, Path("c.jpg"), opts, crop_x="min(t*10,iw-ow)")
    graph = cmd[cmd.index("-filter_complex") + 1]
    assert "x='min(t*10,iw-ow)'" in graph and "crop=w=1080:h=1350" in graph


def test_high_fps_sources_get_no_fps_filter():
    # the fps filter can swallow a lone frame, a cover never needs it
    info = MediaInfo(Path("in.mp4"), 600, 1920, 1080, 119.88, True, video_stream=0)
    graph = cover_command(info, 1.0, Path("c.jpg"), RenderOptions())
    assert "fps=" not in graph[graph.index("-filter_complex") + 1]


def _gray(jpg: Path) -> np.ndarray:
    info = probe(jpg)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(jpg), "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(info.height, info.width).astype(np.float32)


@pytest.mark.ffmpeg
@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_cover_matches_the_clip_without_the_caption(tmp_path: Path):
    src = tmp_path / "src.mp4"
    make_video(src, duration=20)
    info = probe(src)
    # a panning window, so a wrong clock would show up as a shifted frame
    opts = RenderOptions(layout="follow", encoder="libx264", normalize_audio=False)
    text = ["NUMBER", "SIXTEEN", "OF", "THE", "LIST"] * 2
    words = [Word(10.0 + i * 0.5, 10.4 + i * 0.5, w) for i, w in enumerate(text)]
    (tmp_path / "c.ass").write_text(build_ass(words, 10.0, 16.0), encoding="utf-8")
    crop_x = "min(t*40,iw-ow)"

    def fake_follow(*_args: object, **_kw: object) -> str:
        return crop_x

    clip = tmp_path / "c.mp4"
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("clipwright.render.follow_crop_x", fake_follow)
        used = render(info, 10.0, 16.0, clip, opts, "c.ass", workdir=tmp_path)
    assert used == crop_x

    grab(clip, 3.0, tmp_path / "from_clip.jpg")
    render_cover(info, 13.0, tmp_path / "cover.jpg", opts, crop_x, clip_time=3.0)
    a, b = _gray(tmp_path / "from_clip.jpg"), _gray(tmp_path / "cover.jpg")
    assert a.shape == b.shape == (1280, 720)
    rows = np.abs(a - b).mean(axis=1)
    caption = rows > 12  # rows where the burned-in caption is
    assert caption.any(), "the clip frame should have a caption on it"
    # everywhere else the cover is the clip's frame, give or take two encodes
    assert float(rows[~caption].mean()) < 4.0


def test_cover_burns_the_title_at_full_size_before_scaling():
    cmd = cover_command(INFO, 5.0, Path("c.jpg"), RenderOptions(), title_file="_t.ass")
    graph = cmd[cmd.index("-filter_complex") + 1]
    # at the clip's frame size, like in the clip, then scaled down with the picture
    assert graph.endswith(";[vout]ass=_t.ass[titled];[titled]scale=720:-2[cover]")


@pytest.mark.ffmpeg
@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_cover_title_matches_the_hook_in_the_clip(tmp_path: Path):
    from clipwright.captions import build_title_ass

    src = tmp_path / "src.mp4"
    make_video(src, duration=20)
    info = probe(src)
    opts = RenderOptions(layout="blur", encoder="libx264", normalize_audio=False)
    hook = "This one move won the whole round"
    (tmp_path / "c.ass").write_text(build_ass([], 10.0, 16.0, hook=hook), encoding="utf-8")
    clip = tmp_path / "c.mp4"
    render(info, 10.0, 16.0, clip, opts, "c.ass", workdir=tmp_path)

    grab(clip, 1.5, tmp_path / "from_clip.jpg")  # inside HOOK_SECONDS, after the fade-in
    title_ass = build_title_ass(hook)
    # a relative source path and a cover in another folder: ffmpeg runs in the cover's folder
    covers = tmp_path / "covers"
    covers.mkdir()
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(tmp_path)
        render_cover(probe(Path("src.mp4")), 11.5, Path("covers/titled.jpg"), opts, clip_time=1.5,
                     title_ass=title_ass)
    render_cover(info, 11.5, covers / "clean.jpg", opts, clip_time=1.5)
    assert sorted(p.name for p in covers.iterdir()) == ["clean.jpg", "titled.jpg"]  # temp .ass removed

    clip_frame, titled, clean = (_gray(p) for p in (tmp_path / "from_clip.jpg", covers / "titled.jpg",
                                                     covers / "clean.jpg"))
    title_rows = np.abs(titled - clean).mean(axis=1) > 12
    assert title_rows.any(), "the title should be on the cover"
    assert title_rows[: len(title_rows) // 3].sum() > 20  # a few lines of text in the top third
    assert not title_rows[len(title_rows) // 2:].any()  # top of the frame only, like the hook
    # and it's the clip's hook: same place and size, give or take two encodes
    assert float(np.abs(titled - clip_frame).mean()) < 4.0


def test_cover_title_temp_names_differ_per_clip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import clipwright.render as render_mod

    names: list[str] = []

    def fake_run(cmd: list[str], **kw: object) -> subprocess.CompletedProcess[str]:
        graph = cmd[cmd.index("-filter_complex") + 1]
        name = graph.split("ass=", 1)[1].split("[", 1)[0]
        assert (kw["cwd"] / name).is_file()  # type: ignore[operator]
        names.append(name)
        Path(cmd[-1]).write_bytes(b"jpg")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(render_mod.subprocess, "run", fake_run)
    for stem in ("speech_clip01.tmp", "speech_clip02.tmp"):
        render_cover(INFO, 1.0, tmp_path / f"{stem}.jpg", RenderOptions(), title_ass="x")
    assert len(set(names)) == 2, names
    assert not list(tmp_path.glob("*.ass"))


def _subtitle_name(cmd: list[str]) -> str:
    graph = cmd[cmd.index("-filter_complex") + 1] if "-filter_complex" in cmd else cmd[cmd.index("-vf") + 1]
    return graph.split("ass=", 1)[1].split("[", 1)[0].split(",", 1)[0].split(":", 1)[0]


def test_clip_subtitle_temp_names_differ_per_clip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import clipwright.render as render_mod

    names: list[str] = []

    def fake_run(cmd: list[str], length: float, on_progress: object, cwd: Path | None = None) -> object:
        name = _subtitle_name(cmd)
        assert (tmp_path / name).is_file()
        names.append(name)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(render_mod.ffprogress, "run", fake_run)
    opts = RenderOptions(normalize_audio=False)
    for n in (1, 2):
        sub = f"my speech_clip0{n}.tmp.ass"  # a space: not SAFE_NAME, so it gets a temp copy
        (tmp_path / sub).write_text("x")
        render(INFO, 1.0, 10.0, tmp_path / f"my speech_clip0{n}.tmp.mp4", opts, sub, workdir=tmp_path)
    # the old name was the hex of the stem's first 8 bytes, the same for every clip of a video
    assert len(set(names)) == 2, names
    assert not list(tmp_path.glob("_clipwright_*"))


def test_clip_subtitle_temp_copy_is_removed_when_the_analysis_fails(tmp_path: Path,
                                                                     monkeypatch: pytest.MonkeyPatch):
    import clipwright.render as render_mod

    def fail(*_a: object, **_k: object) -> None:
        raise RuntimeError("loudness pass failed")

    monkeypatch.setattr(render_mod, "fit_gain", fail)
    (tmp_path / "my speech_clip01.tmp.ass").write_text("x")
    with pytest.raises(RuntimeError, match="loudness pass"):
        render(INFO, 1.0, 10.0, tmp_path / "my speech_clip01.tmp.mp4", RenderOptions(), "my speech_clip01.tmp.ass",
               workdir=tmp_path)
    assert not list(tmp_path.glob("_clipwright_*"))
