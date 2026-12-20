"""folderlock: one holder at a time, across processes."""

import os
import socket
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from clipwright import folderlock

# A second Python process that downloads through download.download with yt-dlp replaced by a
# slow fake, and logs when it was inside. Same as serve and `clipwright mcp` both fetching a link.
# Each child writes its own log file: appends from two processes to one file aren't atomic on
# Windows and a line can be lost (#237). And each waits until the other has started too, so a slow
# Python start-up on CI can't put one download entirely before the other.
CHILD = textwrap.dedent("""
    import sys, time
    from pathlib import Path
    from clipwright import download

    folder, logs, name = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    url = sys.argv[4] if len(sys.argv) > 4 else "https://example.com/v"
    log = logs / f"{name}.log"

    def write(line):
        with open(log, "a") as f:
            f.write(line + "\\n")

    def fake_ytdlp(url, folder, log_, on_progress, subtitles):
        video = folder / f"Talk [{url.rsplit('=', 1)[-1] if '=' in url else 'abc'}].mp4"
        write(f"{name} in {time.time()} {'reuse' if video.exists() else 'fetch'}")
        if not video.exists():
            part = video.with_name(video.name + ".part")
            part.write_bytes(b"x")
            time.sleep(1.0)  # yt-dlp writing the .part file
            part.replace(video)
        write(f"{name} out {time.time()}")
        return video

    download.available = lambda: True
    download._download = fake_ytdlp
    # what yt-dlp's extractors say for these links, without needing yt-dlp installed
    download.video_key = lambda u: "Youtube-" + u.rsplit("=", 1)[-1] if "=" in u else None
    (logs / f"{name}.ready").write_text("")
    deadline = time.monotonic() + 30
    while len(list(logs.glob("*.ready"))) < 2:
        assert time.monotonic() < deadline, "the other child never started"
        time.sleep(0.01)
    waited = []
    download.download(url, folder, log=lambda m: None, on_wait=lambda: waited.append(1))
    write(f"{name} waited {len(waited)}")
""")


def _run_two(tmp_path: Path, urls: tuple[str | None, str | None]) -> tuple[list[list[str]], Path]:
    """Runs two CHILDs ("a" and "b") against one downloads folder and returns their log lines."""
    folder, logs = tmp_path / "downloads", tmp_path / "logs"
    folder.mkdir()
    logs.mkdir()
    procs = [subprocess.Popen([sys.executable, "-c", CHILD, str(folder), str(logs), name] + ([url] if url else []))
             for name, url in zip(("a", "b"), urls, strict=True)]
    for p in procs:
        assert p.wait(timeout=60) == 0
    lines = [line.split() for name in ("a", "b") for line in (logs / f"{name}.log").read_text().splitlines()]
    assert not [p.name for p in folder.iterdir() if p.suffix == ".lock"]
    return lines, folder


def _events(lines: list[list[str]]) -> list[tuple[float, str, str]]:
    return sorted((float(t), who, what) for who, what, t, *_ in (ln for ln in lines if ln[1] in ("in", "out")))


def _waited(lines: list[list[str]]) -> dict[str, int]:
    return {ln[0]: int(ln[2]) for ln in lines if ln[1] == "waited"}


def test_two_processes_download_into_one_folder_one_at_a_time(tmp_path: Path):
    lines, folder = _run_two(tmp_path, (None, None))
    events = _events(lines)
    # in, out, in, out: never both inside
    assert [what for _, _, what in events] == ["in", "out", "in", "out"]
    assert events[0][1] == events[1][1] and events[2][1] == events[3][1]
    modes = [ln[3] for ln in lines if ln[1] == "in"]
    assert sorted(modes) == ["fetch", "reuse"]  # the second one found the finished file
    assert sorted(_waited(lines).values()) == [0, 1]
    assert not (folder / ".clipwright-download.lock").exists()
    assert sorted(p.name for p in folder.iterdir()) == ["Talk [abc].mp4"]


def test_two_links_to_one_video_take_turns(tmp_path: Path):
    lines, _ = _run_two(tmp_path, ("https://m.youtube.com/watch?v=abc", "https://www.youtube.com/watch?v=abc"))
    assert [what for _, _, what in _events(lines)] == ["in", "out", "in", "out"]
    assert sorted(_waited(lines).values()) == [0, 1]


def test_two_different_videos_download_at_once(tmp_path: Path):
    lines, _ = _run_two(tmp_path, ("https://www.youtube.com/watch?v=abc", "https://www.youtube.com/watch?v=xyz"))
    # both start their 1 s fake download together, so both being inside at once shows they overlapped
    assert [what for _, _, what in _events(lines)][:2] == ["in", "in"]
    assert _waited(lines) == {"a": 0, "b": 0}


def test_lock_file_is_removed_after_an_error(tmp_path: Path):
    lock = tmp_path / "x.lock"
    with pytest.raises(RuntimeError), folderlock.hold(lock):
        assert lock.read_text().split()[0] == str(os.getpid())
        raise RuntimeError("download failed")
    assert not lock.exists()


def test_a_stale_lock_is_taken_over(tmp_path: Path):
    lock = tmp_path / "x.lock"
    lock.write_text("99999\n")
    old = time.time() - folderlock.STALE_AFTER - 5
    os.utime(lock, (old, old))
    waits: list[int] = []
    t = time.perf_counter()
    with folderlock.hold(lock, on_wait=lambda: waits.append(1)):
        assert lock.read_text().split()[0] == str(os.getpid())
    assert waits == [] and time.perf_counter() - t < 1.0


def _dead_pid() -> int:
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    return p.pid


def test_a_lock_whose_holder_died_is_taken_over_at_once(tmp_path: Path):
    lock = tmp_path / "x.lock"
    # fresh: the heartbeat alone would wait 120 s
    lock.write_text(f"{_dead_pid()} {socket.gethostname()}/{sys.platform}\n")
    waits: list[int] = []
    t = time.perf_counter()
    with folderlock.hold(lock, on_wait=lambda: waits.append(1)):
        assert lock.read_text().split() == [str(os.getpid()), f"{socket.gethostname()}/{sys.platform}"]
    assert waits == [] and time.perf_counter() - t < 1.0


@pytest.mark.parametrize("content", ["{pid} {host}/{plat}\n", "{dead} other-machine/{plat}\n",
                                     "{dead} {host}/other-platform\n", "{dead} {host}\n", "{dead}\n", "",
                                     "garbage here\n"])
def test_a_fresh_lock_is_only_taken_over_from_a_dead_holder_here(tmp_path: Path, content: str):
    """A running holder, a holder on another machine (a shared folder) or platform (WSL has the
    Windows machine name) and a file without both fields all wait for the heartbeat to go stale."""
    lock = tmp_path / "x.lock"
    lock.write_text(content.format(pid=os.getppid(), host=socket.gethostname(), plat=sys.platform, dead=_dead_pid()))
    assert not folderlock.holder_gone(lock)
    assert not folderlock._is_stale(lock, time.time())


def test_holder_and_stale_in(tmp_path: Path):
    lock = tmp_path / "x.lock"
    assert folderlock.holder(lock) is None and folderlock.stale_in(lock) is None
    with folderlock.hold(lock):
        assert folderlock.holder(lock) == (os.getpid(), f"{socket.gethostname()}/{sys.platform}")
        left = folderlock.stale_in(lock)
        assert left is not None and folderlock.STALE_AFTER - 2 < left <= folderlock.STALE_AFTER
    lock.write_text("1 x\n")
    old = time.time() - 100
    os.utime(lock, (old, old))
    assert folderlock.stale_in(lock) == pytest.approx(folderlock.STALE_AFTER - 100, abs=2)
    os.utime(lock, (old - 1000, old - 1000))
    assert folderlock.stale_in(lock) == 0.0


@pytest.mark.parametrize("ahead", [1e-6, 0.5])
def test_stale_in_never_exceeds_stale_after_for_a_hair_of_future_mtime(tmp_path: Path, ahead: float):
    """On Windows a file written a moment ago can have an mtime just after time.time() (#275)."""
    lock = tmp_path / "x.lock"
    lock.write_text("1 x\n")
    now = time.time()
    os.utime(lock, (now + ahead, now + ahead))
    assert folderlock.stale_in(lock, now) == folderlock.STALE_AFTER


def test_stale_in_agrees_with_is_stale_for_a_clock_far_ahead(tmp_path: Path):
    """A file server an hour ahead keeps the lock fresh for an hour more in _is_stale, so the
    serve message must not say it's stale in STALE_AFTER."""
    lock = tmp_path / "x.lock"
    lock.write_text("1 x\n")
    now = time.time()
    os.utime(lock, (now + 3600, now + 3600))
    left = folderlock.stale_in(lock, now)
    assert left == pytest.approx(folderlock.STALE_AFTER + 3600)
    assert left is not None
    assert not folderlock._is_stale(lock, now + left - 1)
    assert folderlock._is_stale(lock, now + left + 1)


def test_waiting_can_be_given_up(tmp_path: Path):
    lock = tmp_path / "x.lock"
    lock.write_text("someone else\n")  # fresh, so it's held
    waits: list[int] = []
    checks: list[int] = []

    class Cancelled(Exception):
        pass

    def check() -> None:
        checks.append(1)
        if len(checks) == 3:
            raise Cancelled

    with pytest.raises(Cancelled), folderlock.hold(lock, on_wait=lambda: waits.append(1), check=check):
        pass
    assert waits == [1] and len(checks) == 3
    assert lock.read_text() == "someone else\n"  # not ours to remove


def test_holder_keeps_the_lock_fresh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(folderlock, "HEARTBEAT", 0.05)
    lock = tmp_path / "x.lock"
    with folderlock.hold(lock):
        old = time.time() - 1000
        os.utime(lock, (old, old))
        time.sleep(0.3)
        assert time.time() - lock.stat().st_mtime < 1.0


def test_a_brief_permission_error_is_retried(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # what Windows does while the previous holder's file is still being deleted
    monkeypatch.setattr(folderlock, "POLL", 0.01)
    real = folderlock._try_create
    denied = [0]

    def flaky(path: Path) -> bool:
        if denied[0] < 3:
            denied[0] += 1
            raise PermissionError(13, "Permission denied", str(path))
        return real(path)

    monkeypatch.setattr(folderlock, "_try_create", flaky)
    with folderlock.hold(tmp_path / "x.lock"):
        assert (tmp_path / "x.lock").exists()
    assert denied[0] == 3


def test_a_lasting_permission_error_is_raised(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(folderlock, "POLL", 0.01)
    monkeypatch.setattr(folderlock, "DENIED_FOR", 0.2)

    def denied(path: Path) -> bool:
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(folderlock, "_try_create", denied)
    t = time.perf_counter()
    with pytest.raises(PermissionError), folderlock.hold(tmp_path / "x.lock"):
        pass
    # hold() times it with time.monotonic(), which ticks every ~16 ms on Windows
    assert 0.15 <= time.perf_counter() - t < 2.0


def test_many_threads_take_turns_without_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import threading

    monkeypatch.setattr(folderlock, "POLL", 0.001)
    lock = tmp_path / "x.lock"
    errors: list[BaseException] = []
    inside, peak, done = [0], [0], [0]
    guard = threading.Lock()

    def worker() -> None:
        for _ in range(50):
            try:
                with folderlock.hold(lock):
                    with guard:
                        inside[0] += 1
                        peak[0] = max(peak[0], inside[0])
                    with guard:
                        inside[0] -= 1
                        done[0] += 1
            except Exception as e:
                errors.append(e)

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == [] and done[0] == 300 and peak[0] == 1
