"""A lock file that works across processes.

`serve` and `clipwright mcp` are separate processes that can write into the same folder (both
download links into Videos/clipwright by default), so a threading.Lock in one of them doesn't
stop the other. `hold(path)` creates the lock file with O_CREAT | O_EXCL, which only one process
can do, and deletes it when done.

A process that dies while holding it can't delete the file. The file names the holder's process
id, machine and platform, so a waiter on the same machine and platform whose holder isn't running
any more takes it over at once. The platform is there because WSL takes the Windows machine name,
and a Linux pid inside it means nothing to Windows (and the other way round). For any other holder
(another machine on a shared folder, a file in an older format) the holder touches it every
HEARTBEAT seconds from a thread, and a lock file that hasn't been touched for STALE_AFTER seconds
is taken over. Between two waiters that both find the same stale file there is a short window
where both can remove it and one of them then removes the other's fresh lock; that needs a
crashed holder and two waiters at once, and is accepted here.
"""

from __future__ import annotations

import contextlib
import ctypes
import os
import socket
import sys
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
# how far a file's mtime can be ahead of time.time() just from the two clocks being read differently
JITTER = 1.0
# where this process runs, as written in the lock file after the pid
_HERE = f"{socket.gethostname()}/{sys.platform}"


def _try_create(path: Path) -> bool:
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(f"{os.getpid()} {_HERE}\n")
    return True


def holder(path: Path) -> tuple[int, str] | None:
    """The process id and where it runs (<machine>/<platform>) from the lock file. None if it's gone,
    unreadable, still empty (the holder created it a moment ago) or in an older format."""
    try:
        pid, where = path.read_text(encoding="utf-8").split()
        return int(pid), where
    except (OSError, ValueError, UnicodeDecodeError):
        return None


def _pid_running(pid: int) -> bool:
    """Whether a process with this id exists on this machine. Errs on the side of yes: a reused id
    only means waiting for STALE_AFTER, a wrong no means two holders."""
    if sys.platform == "win32":
        # not os.kill(pid, 0): on Windows that terminates the process
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel32.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
        kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return ctypes.get_last_error() != 87  # ERROR_INVALID_PARAMETER: no such process
        try:
            code = wintypes.DWORD()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return True
            return code.value == 259  # STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True  # exists, owned by someone else
    return True


def holder_gone(path: Path) -> bool:
    """True when the lock file names a process on this machine that isn't running."""
    who = holder(path)
    return who is not None and who[1] == _HERE and who[0] != os.getpid() and not _pid_running(who[0])


def _is_stale(path: Path, now: float) -> bool:
    try:
        if now - path.stat().st_mtime > STALE_AFTER:
            return True
    except OSError:
        return False  # released meanwhile (or being deleted), the next try creates it
    return holder_gone(path)


def stale_in(path: Path, now: float | None = None) -> float | None:
    """Seconds until a lock file held by someone else counts as stale, from its last heartbeat.
    None if it isn't there. The file's mtime is the file system's clock, not time.time(), and on
    Windows a file written a moment ago can be a fraction of a microsecond in the future (#275),
    so an mtime up to JITTER ahead counts as now. One further ahead (a file server whose clock
    runs ahead) is reported as it is, because _is_stale waits for it too."""
    now = time.time() if now is None else now
    try:
        age = now - path.stat().st_mtime
    except OSError:
        return None
    if -JITTER < age < 0:
        age = 0.0
    return max(0.0, STALE_AFTER - age)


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
        _release(path)


def _release(path: Path) -> None:
    """Deletes our lock file. On Windows a waiter reading it (holder_gone) has it open for a moment,
    and the delete fails with PermissionError meanwhile; giving up there would leave a fresh lock
    naming a process that's still running, which nobody takes over for STALE_AFTER. So retry for a
    while. Any other error (the folder went away) leaves it to the stale rule."""
    deadline = time.monotonic() + DENIED_FOR
    while True:
        try:
            path.unlink()
            return
        except FileNotFoundError:
            return
        except PermissionError:
            if time.monotonic() > deadline:
                return
            time.sleep(0.005)
        except OSError:
            return
