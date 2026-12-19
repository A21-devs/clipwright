"""Saved analysis next to the video, so re-runs skip decoding and transcription.

`<video name>.clipwright.json` holds the parts of the analysis that only depend on the video
and a few settings:

- audio: the loudness curve for a given hop (and whether the track was silent)
- cuts: scene cut times for a given threshold and fps
- motion: how much the picture changes per frame (motion.py energy) at a given fps, found in
  the same decode as the cuts
- pauses: --jumpcut's pauses over the whole track (jumpcut.track_dead_air) per window length
  and set of pause rules, so a cached --jumpcut run doesn't decode the track again
- transcripts: whisper words per (model, language)

It's tied to the video by size + modification time. If either changes, the whole file is
ignored. Each section has its own key, so turning captions on later reuses the audio and cuts
and only runs whisper.

A cache that can't be read is ignored, and one that can't be written (read-only folder, full
disk) is skipped. It's an optimisation, never a reason to fail a run.
"""

from __future__ import annotations

import contextlib
import json
import os
import threading
from pathlib import Path
from typing import Any

from .transcribe import Word

VERSION = 1
# Bumped when transcribe changes the word times it produces, so cached transcripts from before
# are transcribed again while the audio, cuts and motion entries are kept. 2: the first word of
# each whisper window starts where its sound starts (#186). 3: so does every word after a pause
# inside a window (#258).
WORDS_REVISION = 3


def cache_path(source: Path) -> Path:
    return source.with_name(f"{source.name}.clipwright.json")


def legacy_cache_path(source: Path) -> Path:
    """Where the cache lived before the rename (`<video>.autoshorts.json`)."""
    return source.with_name(f"{source.name}.autoshorts.json")


def fingerprint(source: Path) -> dict[str, int]:
    st = source.stat()
    return {"size": st.st_size, "mtime_ns": st.st_mtime_ns}


def _words_revision(key: str) -> int:
    """The revision of a transcript key: its `rN` last part, or 1 for the keys from before
    revisions had a suffix (`small|auto`)."""
    last = key.rpartition("|")[2]
    return int(last[1:]) if last[:1] == "r" and last[1:].isdigit() else 1


def _put_keyed(data: dict[str, Any], section: str, key: str, value: Any) -> None:
    """data[section][key] = value, making the section a dict if it isn't one. Entries that are
    never read again are dropped so they don't stay in the file: for "pauses" the ones from
    other pause rules (another jumpcut.REVISION, the key's last part), for "transcripts" the
    ones from an older WORDS_REVISION than `key`'s (#259). A newer transcript is kept, it's
    another install's, and dropping it would make that one run whisper again."""
    entries = data.get(section)
    if not isinstance(entries, dict):
        entries = data[section] = {}
    if section == "pauses":
        revision = key.rpartition("|")[2]
        for old in [k for k in entries if k.rpartition("|")[2] != revision]:
            del entries[old]
    elif section == "transcripts":
        current = _words_revision(key)
        for old in [k for k in entries if _words_revision(k) < current]:
            del entries[old]
    entries[key] = value


class AnalysisCache:
    def __init__(self, source: Path, path: Path | None = None) -> None:
        self.source = source
        self.path = path or cache_path(source)
        self.data: dict[str, Any] = self._load() or self._empty()
        # what this instance changed: "audio", "cuts", "motion", or (section, key) for the keyed
        # sections ("transcripts", "pauses"), which are merged one key at a time on save
        self._changed: set[str | tuple[str, str]] = set()
        # set after a save fails (read-only folder, full disk), later saves don't try again
        self.unwritable = False

    @property
    def dirty(self) -> bool:
        return bool(self._changed)

    def _empty(self) -> dict[str, Any]:
        return {"version": VERSION, "source": fingerprint(self.source)}

    def _load(self) -> dict[str, Any] | None:
        """The saved cache if it's readable and belongs to the video as it is now."""
        path = self.path
        if not path.exists() and path == cache_path(self.source):
            # analysis saved by autoshorts is still good. The next save that changes something
            # writes it under the new name and removes the old file.
            old = legacy_cache_path(self.source)
            if old.exists():
                path = old
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(saved, dict) or saved.get("version") != VERSION:
            return None
        return saved if saved.get("source") == fingerprint(self.source) else None

    # --- audio -------------------------------------------------------------------------------

    def get_audio(self, hop: float) -> tuple[list[float], bool] | None:
        a = self.data.get("audio")
        if not isinstance(a, dict) or a.get("hop") != hop:
            return None
        try:
            return [float(v) for v in a["db"]], bool(a["silent"])
        except (KeyError, TypeError, ValueError):
            return None

    def audio_silent(self) -> bool | None:
        """Whether the saved loudness curve found the track silent, whatever its hop. None when no
        curve is saved. Re-renders use it, they don't know the run's hop and don't need the curve."""
        a = self.data.get("audio")
        if not isinstance(a, dict) or not isinstance(a.get("silent"), bool):
            return None
        return bool(a["silent"])

    def put_audio(self, hop: float, db: list[float], silent: bool) -> None:
        self.data["audio"] = {"hop": hop, "db": [round(float(v), 2) for v in db], "silent": silent}
        self._changed.add("audio")

    # --- scene cuts --------------------------------------------------------------------------

    @staticmethod
    def _cuts_key(threshold: float, fps: int) -> str:
        return f"{threshold:g}@{fps}"

    def get_cuts(self, threshold: float, fps: int) -> list[float] | None:
        c = self.data.get("cuts")
        if not isinstance(c, dict) or c.get("key") != self._cuts_key(threshold, fps):
            return None
        try:
            return [float(t) for t in c["times"]]
        except (KeyError, TypeError, ValueError):
            return None

    def put_cuts(self, threshold: float, fps: int, times: list[float]) -> None:
        self.data["cuts"] = {"key": self._cuts_key(threshold, fps), "times": list(times)}
        self._changed.add("cuts")

    # --- motion ------------------------------------------------------------------------------

    def get_motion(self, fps: int) -> list[float] | None:
        m = self.data.get("motion")
        if not isinstance(m, dict) or m.get("fps") != fps:
            return None
        try:
            return [float(v) for v in m["energy"]]
        except (KeyError, TypeError, ValueError):
            return None

    def put_motion(self, fps: int, energy: list[float]) -> None:
        self.data["motion"] = {"fps": fps, "energy": [round(float(v), 2) for v in energy]}
        self._changed.add("motion")

    # --- jumpcut pauses -----------------------------------------------------------------------

    # One entry per key like the transcripts: the window is --max, which the platform presets
    # change (55 by default, 58 for Shorts, 60 for TikTok), so cutting one video for two platforms
    # would otherwise replace the other's pauses and decode again every time.

    def get_pauses(self, key: str) -> list[tuple[float, float]] | None:
        p = self.data.get("pauses")
        if not isinstance(p, dict) or key not in p:
            return None
        try:
            return [(float(a), float(b)) for a, b in p[key]]
        except (TypeError, ValueError):
            return None

    def put_pauses(self, key: str, ranges: list[tuple[float, float]]) -> None:
        _put_keyed(self.data, "pauses", key, [[a, b] for a, b in ranges])
        self._changed.add(("pauses", key))

    # --- transcripts -------------------------------------------------------------------------

    @staticmethod
    def _words_key(model: str, language: str | None) -> str:
        # revision 1 had no suffix. Entries from other revisions are dropped when a transcript
        # is saved (_put_keyed).
        return f"{model}|{language or 'auto'}|r{WORDS_REVISION}"

    def get_words(self, model: str, language: str | None) -> list[Word] | None:
        t = self.data.get("transcripts")
        if not isinstance(t, dict):
            return None
        entry = t.get(self._words_key(model, language))
        if entry is None:
            return None
        try:
            return [Word(float(a), float(b), str(text)) for a, b, text in entry]
        except (TypeError, ValueError):
            return None

    def put_words(self, model: str, language: str | None, words: list[Word]) -> None:
        key = self._words_key(model, language)
        _put_keyed(self.data, "transcripts", key, [[w.start, w.end, w.text] for w in words])
        self._changed.add(("transcripts", key))

    # --- disk --------------------------------------------------------------------------------

    def save(self) -> bool:
        """Writes the cache if anything changed. Returns False when it couldn't be written.

        Another run on the same video (a CLI run next to `serve`, or a second model) may have
        saved since this one loaded, so re-read the file and apply only this instance's changes
        on top, instead of overwriting the other run's transcript with our stale copy."""
        if not self._changed:
            return True
        merged = self._load() or self._empty()
        for change in self._changed:
            if isinstance(change, tuple):
                section, key = change
                _put_keyed(merged, section, key, self.data[section][key])
            else:
                merged[change] = self.data[change]
        # unique per process and thread, two writers must not share (and truncate) one temp file
        tmp = self.path.with_name(f"{self.path.name}.{os.getpid()}-{threading.get_ident()}.tmp")
        try:
            tmp.write_text(json.dumps(merged, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, self.path)
        except OSError:
            # the temp file may not exist, or the folder may refuse the delete too
            with contextlib.suppress(OSError):
                tmp.unlink(missing_ok=True)
            self.unwritable = True
            return False
        if self.path == cache_path(self.source):
            # everything from the old file was merged into the new one above
            with contextlib.suppress(OSError):
                legacy_cache_path(self.source).unlink(missing_ok=True)
        self.data = merged
        self._changed.clear()
        return True
