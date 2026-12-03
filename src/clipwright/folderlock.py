"""A lock file that works across processes.

`serve` and `clipwright mcp` are separate processes that can write into the same folder (both
download links into Videos/clipwright by default), so a threading.Lock in one of them doesn't
stop the other. `hold(path)` creates the lock file with O_CREAT | O_EXCL, which only one process
can do, and deletes it when done.

A process that dies while holding it can't delete the file, so the holder touches it every
HEARTBEAT seconds from a thread, and a lock file that hasn't been touched for STALE_AFTER seconds
is taken over. Between two waiters that both find the same stale file there is a short window
where both can remove it and one of them then removes the other's fresh lock; that needs a
crashed holder and two waiters at once, and is accepted here.
"""

from __future__ import annotations

import contextlib
import os
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

HEARTBEAT = 30.0     # seconds between touches of a held lock file
STALE_AFTER = 120.0  # a lock file untouched this long belongs to a process that's gone
POLL = 0.25          # seconds between tries while another process holds it
# Windows refuses to create a file while the last one by that name is still being deleted
# (another process had a handle open when it was unlinked) with PermissionError. That's over in
# moments; one that lasts this long is a folder we really can't write to.
DENIED_FOR = 5.0


def _try_create(path: Path) -> bool:
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(f"{os.getpid()}\n")
    return True


def _is_stale(path: Path, now: float) -> bool:
    try:
        return now - path.stat().st_mtime > STALE_AFTER
    except OSError:
        return False  # released meanwhile (or being deleted), the next try creates it


def _heartbeat(path: Path, stop: threading.Event) -> None:
    while not stop.wait(HEARTBEAT):
        with contextlib.suppress(OSError):
            os.utime(path)


@contextlib.contextmanager
def hold(path: Path, on_wait: Callable[[], None] | None = None,
         check: Callable[[], None] | None = None) -> Iterator[None]:
    """Holds the lock file `path` for the `with` block, waiting while another process (or thread)
    has it. on_wait is called once if it has to wait; check is called between tries and may
    raise to give up (a cancelled MCP call)."""
    waited = False
    denied_since: float | None = None
    while True:
        try:
            if _try_create(path):
                break
            denied_since = None
        except PermissionError:
            now = time.monotonic()
            if denied_since is None:
                denied_since = now
            elif now - denied_since > DENIED_FOR:
                raise
            if check is not None:
                check()
            time.sleep(POLL)
            continue
        if _is_stale(path, time.time()):
            with contextlib.suppress(OSError):
                path.unlink()
            continue
        if not waited:
            waited = True
            if on_wait is not None:
                on_wait()
        if check is not None:
            check()
        time.sleep(POLL)
    stop = threading.Event()
    beat = threading.Thread(target=_heartbeat, args=(path, stop), daemon=True)
    beat.start()
    try:
        yield
    finally:
        stop.set()
        beat.join()
        with contextlib.suppress(OSError):
            path.unlink()
