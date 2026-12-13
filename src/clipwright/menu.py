"""The settings behind the terminal menu (#222): what `clipwright` will offer when it's run with no
arguments in a terminal.

Every setting comes from the argparse parsers in cli.py, so the menu and the flags can't drift
apart: the menu only collects values and turns them back into the argv the normal command takes.
This module is that model. The screens that show it come separately (#270).
"""

from __future__ import annotations

import argparse
import contextlib
import io
import shutil
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from . import cli, download, speaker

# options the menu doesn't offer: the positional inputs, and output modes meant for scripts
SKIP = {"help", "version", "video", "folder", "json", "no_progress"}

# the order and grouping the menu shows them in. Options of `watch` and `serve` are here too, so
# one model serves all three commands
GROUPS: list[tuple[str, list[str]]] = [
    ("Clips", ["count", "platform", "min_len", "max_len", "keywords"]),
    ("Look", ["layout", "aspect", "caption_style", "no_captions", "hook", "jumpcut"]),
    ("AI", ["pick", "copy", "copy_model"]),
    ("Watching", ["settle", "interval"]),
    ("Server", ["port"]),
    ("Files", ["out", "downloads", "srt", "explain", "no_cache"]),
    ("Advanced", ["model", "language", "encoder"]),
]

LABELS = {
    "count": "Number of clips", "platform": "Platform", "min_len": "Shortest clip (s)", "max_len": "Longest clip (s)",
    "keywords": "Keywords", "layout": "Layout", "aspect": "Frame", "caption_style": "Caption style",
    "no_captions": "Captions", "hook": "Hook title", "jumpcut": "Jump cuts", "pick": "AI picks the clips",
    "copy": "AI titles and hashtags", "copy_model": "AI model", "settle": "Wait after recording (s)",
    "interval": "Check every (s)", "port": "Port", "out": "Output folder", "downloads": "Downloads folder",
    "srt": "Subtitle file", "explain": "Explain report", "no_cache": "Analysis cache", "model": "Whisper model",
    "language": "Language", "encoder": "Encoder",
}

# what an option that isn't set means, in words
UNSET = {
    "platform": "none", "min_len": "auto", "max_len": "auto", "keywords": "none", "aspect": "auto",
    "pick": "off", "copy": "off", "copy_model": "default", "out": "next to the video", "srt": "auto",
    "language": "auto detect", "downloads": "default",
}

# store_true flags shown the other way round: "Captions: on" reads better than "No captions: off"
INVERTED = {"no_captions", "no_cache"}

# free-text options that really have a short list of sensible values (from their help text)
EXTRA_CHOICES = {
    "model": ("tiny", "base", "small", "medium", "large-v3"),
    "encoder": ("auto", "h264_nvenc", "libx264"),
}

# optional extras and the install line shown next to what needs them
INSTALL = {
    "speaker": 'pip install "clipwright[speaker]"',
    "link": 'pip install "clipwright[link]"',
    "mcp": 'pip install "clipwright[mcp]"',
}


@dataclass(frozen=True)
class Setting:
    dest: str
    flag: str
    help: str
    kind: str  # "flag" (store_true), "choice" or "value"
    choices: tuple[str, ...] = ()
    default: Any = None
    convert: Callable[[str], Any] | None = None
    is_path: bool = False

    @property
    def label(self) -> str:
        return LABELS.get(self.dest, self.flag.lstrip("-").replace("-", " ").capitalize())


def settings_of(parser: argparse.ArgumentParser) -> list[Setting]:
    """The parser's options as menu settings, in GROUPS order. Anything not in GROUPS goes last,
    so a flag added later still shows up (and a test fails until it gets a label and a group)."""
    found: dict[str, Setting] = {}
    for a in parser._actions:
        if a.dest in SKIP or not a.option_strings:
            continue
        flag = max(a.option_strings, key=len)
        convert = a.type if callable(a.type) else None
        choices: tuple[str, ...]
        if isinstance(a, argparse._StoreTrueAction):
            kind, choices = "flag", ()
        elif a.choices is not None:
            kind, choices = "choice", tuple(str(c) for c in a.choices)
        elif a.dest in EXTRA_CHOICES:
            kind, choices = "choice", EXTRA_CHOICES[a.dest]
        else:
            kind, choices = "value", ()
        found[a.dest] = Setting(a.dest, flag, " ".join((a.help or "").split()), kind, choices, a.default,
                                convert, convert is Path)
    order = [d for _, dests in GROUPS for d in dests]
    return sorted(found.values(), key=lambda s: order.index(s.dest) if s.dest in order else len(order))


def group_of(dest: str) -> str:
    return next((name for name, dests in GROUPS if dest in dests), "Other")


def to_argv(positional: Sequence[str], settings: Sequence[Setting], values: dict[str, Any]) -> list[str]:
    """The command line for these values. Only what differs from the default is written out, so
    the command shown before a run stays short."""
    argv = list(positional)
    for s in settings:
        if s.dest not in values:
            continue
        v = values[s.dest]
        if s.kind == "flag":
            if v:
                argv.append(s.flag)
        elif not _is_default(s, v):
            argv += [s.flag, str(v)]
    return argv


def _is_default(s: Setting, value: Any) -> bool:
    """Whether a value means the same as the setting's default, as the parser would read it
    (`10` and `10.0` for a float option)."""
    if s.default is None:
        return False
    if s.convert is not None:
        try:
            return bool(s.convert(str(value)) == s.default)
        except (TypeError, ValueError):
            return False  # left in, so the parser says what's wrong with it
    return str(value) == str(s.default)


def shown(s: Setting, values: dict[str, Any]) -> str:
    """The value a setting has, as the menu prints it."""
    if s.kind == "flag":
        on = bool(values.get(s.dest, False))
        return ("off" if on else "on") if s.dest in INVERTED else ("on" if on else "off")
    if s.dest in values:
        return str(values[s.dest])
    if s.default is None:
        return UNSET.get(s.dest, "default")
    if s.dest == "downloads" and str(s.default) == ".":
        return "current folder"
    return str(s.default)


def missing_extra(name: str) -> str:
    """The install line for an optional extra ("speaker", "link" or "mcp") that isn't installed,
    or "" when it is."""
    if name == "speaker":
        have = speaker.available()
    elif name == "link":
        have = download.available()
    else:
        have = find_spec("mcp") is not None
    return "" if have else INSTALL[name]


def why_not(s: Setting, choice: str) -> str:
    """Why a choice can't be used on this machine, or "" when it can."""
    if s.dest == "layout" and choice == "speaker" and (line := missing_extra("speaker")):
        return f"needs OpenCV: {line}"
    if s.dest in ("pick", "copy"):
        if choice == "claude" and not shutil.which("claude"):
            return "Claude Code isn't installed"
        if choice == "ollama" and not shutil.which("ollama"):
            return "Ollama isn't installed"
    return ""


def check(argv: list[str]) -> str | None:
    """Runs the checks the command does before it starts, so a bad combination (like --copy with
    captions off) shows up in the menu instead of after it's gone."""
    # argparse prints its usage block and the error to stderr before it exits, which would land
    # on top of the menu. Keep it, and hand back just the reason
    err = io.StringIO()
    try:
        with contextlib.redirect_stderr(err):
            ns = cli.build_parser().parse_args(argv)
    except SystemExit:
        lines = [ln for ln in err.getvalue().splitlines() if ": error: " in ln]
        return lines[-1].split(": error: ", 1)[1] if lines else "those settings don't parse"
    return cli.check_job_args(ns)
