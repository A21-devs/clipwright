"""The terminal menu: what `clipwright` opens when it's run with no arguments in a terminal (#222).

Every setting comes from the argparse parsers in cli.py, so the menu and the flags can't drift
apart: the menu only collects values and turns them back into the argv the normal command takes,
and shows that command line before it runs it.

With arrow keys and escape codes (any Windows 10+ console, macOS and Linux terminals) it's a
full-screen list; without them (NO_COLOR, TERM=dumb, a key reader that isn't there) it falls back
to numbered lists and typed answers. The last settings are kept in a small JSON file in the
user's config folder.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import shlex
import shutil
import subprocess
import sys
import textwrap
import threading
import webbrowser
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from typing import Any, TextIO

from . import __version__, cli, download, speaker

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

VIDEO_TYPES = "*.mp4 *.mkv *.mov *.webm *.avi *.flv *.m4v *.ts"
CONFIG_ENV = "CLIPWRIGHT_MENU_CONFIG"  # where the remembered settings go, instead of the config folder
MAX_RECENT = 8

# optional extras and the install line shown next to what needs them
INSTALL = {
    "speaker": 'pip install "clipwright[speaker]"',
    "link": 'pip install "clipwright[link]"',
    "mcp": 'pip install "clipwright[mcp]"',
}


class Quit(Exception):
    """Leave the menu from anywhere."""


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


def _parse(parser: argparse.ArgumentParser, argv: list[str]) -> argparse.Namespace | str:
    """parse_args, or argparse's reason when it fails. argparse prints its usage block and the
    error to stderr before it exits, which would land on top of the menu, so that's kept."""
    err = io.StringIO()
    try:
        with contextlib.redirect_stderr(err):
            return parser.parse_args(argv)
    except SystemExit:
        lines = [ln for ln in err.getvalue().splitlines() if ": error: " in ln]
        return lines[-1].split(": error: ", 1)[1] if lines else "those settings don't parse"


def check(argv: list[str]) -> str | None:
    """Runs the checks the command does before it starts, so a bad combination (like --copy with
    captions off) shows up in the menu instead of after it's gone."""
    ns = _parse(cli.build_parser(), argv)
    return ns if isinstance(ns, str) else cli.check_job_args(ns)


def check_serve(argv: list[str]) -> str | None:
    """check() for `clipwright serve`."""
    ns = _parse(cli.build_serve_parser(), argv)
    if isinstance(ns, str):
        return ns
    return None if 0 <= ns.port <= 65535 else "the port must be between 0 and 65535"


def check_watch(argv: list[str]) -> str | None:
    """check() for `clipwright watch`, with its own checks of --settle and --interval."""
    ns = _parse(cli.build_watch_parser(), argv)
    if isinstance(ns, str):
        return ns
    if ns.settle < 0 or ns.interval <= 0:
        return "the wait after recording must be 0 or more, and the check interval more than 0"
    return cli.check_job_args(ns)


# --- remembered settings ---

class Store:
    """Last used settings and inputs, in a small JSON file. A broken file is ignored."""

    def __init__(self, path: Path, data: dict[str, Any]) -> None:
        self.path = path
        self.data = data

    @staticmethod
    def default_path() -> Path:
        if env := os.environ.get(CONFIG_ENV):
            return Path(env)
        if sys.platform == "win32":
            base = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
        else:
            base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
        return base / "clipwright" / "menu.json"

    @classmethod
    def load(cls, path: Path | None = None) -> Store:
        path = path or cls.default_path()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        return cls(path, data if isinstance(data, dict) else {})

    def values(self, name: str, settings: Sequence[Setting]) -> dict[str, Any]:
        raw = self.data.get(name)
        out: dict[str, Any] = {}
        if not isinstance(raw, dict):
            return out
        for s in settings:
            v = raw.get(s.dest)
            if s.kind == "flag" and isinstance(v, bool) and v:
                out[s.dest] = True
            elif isinstance(v, str) and v and (s.kind == "value" or v in s.choices):
                out[s.dest] = v
        return out

    def recent(self) -> list[str]:
        raw = self.data.get("recent")
        return [r for r in raw if isinstance(r, str)] if isinstance(raw, list) else []

    def remember(self, name: str, values: dict[str, Any], source: str | None = None) -> None:
        self.data[name] = dict(values)
        if source:
            self.data["recent"] = [source] + [r for r in self.recent() if r != source][:MAX_RECENT - 1]
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.data, indent=2), encoding="utf-8")
        except OSError:
            pass  # remembering is a convenience, not worth failing a run over


# --- the terminal ---

@dataclass
class Item:
    label: str
    value: str = ""
    help: str = ""
    note: str = ""  # set when it can't be picked: says why
    header: bool = False
    changed: bool = False

    @property
    def selectable(self) -> bool:
        return not self.header and not self.note


KeyReader = Callable[[], str]


def system_keys() -> KeyReader | None:
    """Reads one key press as "up", "down", "left", "right", "home", "end", "enter", "esc",
    "backspace" or the character. None when stdin isn't a terminal."""
    if not sys.stdin.isatty():
        return None
    if sys.platform == "win32":
        import msvcrt

        arrows = {"H": "up", "P": "down", "K": "left", "M": "right", "G": "home", "O": "end"}

        def read_win() -> str:
            ch = msvcrt.getwch()
            if ch in ("\x00", "\xe0"):
                return arrows.get(msvcrt.getwch(), "")
            return _named(ch)

        return read_win
    import select
    import termios
    import tty

    escapes = {"[A": "up", "[B": "down", "[C": "right", "[D": "left", "[H": "home", "[F": "end",
               "OA": "up", "OB": "down", "OC": "right", "OD": "left", "OH": "home", "OF": "end"}

    def read_posix() -> str:
        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        try:
            tty.setraw(fd)
            ch = os.read(fd, 1).decode(errors="ignore")
            if ch == "\x1b":
                seq = ""
                while len(seq) < 3 and select.select([fd], [], [], 0.03)[0]:
                    seq += os.read(fd, 1).decode(errors="ignore")
                return escapes.get(seq, "esc" if not seq else "")
            return _named(ch)
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)

    return read_posix


def _named(ch: str) -> str:
    if ch == "\x03":
        raise KeyboardInterrupt
    return {"\r": "enter", "\n": "enter", "\x1b": "esc", "\x08": "backspace", "\x7f": "backspace"}.get(ch, ch)


def enable_ansi(out: TextIO) -> bool:
    """Turns on escape codes (Windows 10+ consoles need asking). False when they can't be used."""
    if os.environ.get("NO_COLOR") or os.environ.get("TERM") == "dumb" or not out.isatty():
        return False
    if sys.platform == "win32":
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)
        mode = ctypes.c_uint32()
        if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return False
        return bool(mode.value & 4) or bool(kernel32.SetConsoleMode(handle, mode.value | 4))
    return True


class Term:
    """Draws menus. With a key reader and escape codes it's a full-screen list driven by the arrow
    keys; without them (an old console, NO_COLOR) it falls back to numbered lists and typed input."""

    def __init__(self, out: TextIO | None = None, keys: KeyReader | None = None,
                 ask: Callable[[str], str] | None = None, ansi: bool | None = None,
                 width: int | None = None) -> None:
        self.out = out or sys.stdout
        self.keys = keys
        self._ask = ask or input
        self.ansi = enable_ansi(self.out) if ansi is None else ansi
        self.fancy = self.ansi and self.keys is not None
        self._width = width

    @property
    def width(self) -> int:
        return self._width or max(40, shutil.get_terminal_size((80, 24)).columns)

    def write(self, text: str) -> None:
        self.out.write(text)
        self.out.flush()

    def style(self, text: str, code: str) -> str:
        return f"\x1b[{code}m{text}\x1b[0m" if self.ansi else text

    def clear(self) -> None:
        self.write("\x1b[2J\x1b[H" if self.ansi else "\n")

    def cursor(self, show: bool) -> None:
        if self.ansi:
            self.write("\x1b[?25h" if show else "\x1b[?25l")

    def choose(self, title: str, items: list[Item], start: int = 0, intro: str = "") -> int | None:
        """The picked item's index, or None to go back."""
        picks = [i for i, it in enumerate(items) if it.selectable]
        if not picks:
            return None
        if not self.fancy:
            return self._choose_typed(title, items, intro)
        sel = start if start in picks else picks[0]
        assert self.keys is not None
        while True:
            self._draw(title, items, sel, intro)
            key = self.keys()
            if key in ("up", "k", "down", "j"):
                step = -1 if key in ("up", "k") else 1
                sel = picks[(picks.index(sel) + step) % len(picks)]
            elif key == "home":
                sel = picks[0]
            elif key == "end":
                sel = picks[-1]
            elif key in ("enter", "right", " "):
                return sel
            elif key in ("esc", "left", "backspace", "q"):
                return None
            elif key.isdigit() and key != "0":
                numbered = self._numbers(items)
                if int(key) in numbered:
                    return numbered[int(key)]

    @staticmethod
    def _numbers(items: list[Item]) -> dict[int, int]:
        """Item numbers as shown on screen (headers aren't numbered) -> index."""
        out: dict[int, int] = {}
        for i, it in enumerate(items):
            if not it.header:
                out[len(out) + 1] = i
        return out

    def _draw(self, title: str, items: list[Item], sel: int, intro: str) -> None:
        w = self.width
        lines = [self.style(f"clipwright {__version__}", "2") + "  " + self.style(title, "1"), ""]
        if intro:
            lines += [*textwrap.wrap(intro, w - 2), ""]
        numbers = {i: n for n, i in self._numbers(items).items()}
        labw = min(30, max((len(it.label) for it in items if not it.header), default=0))
        for i, it in enumerate(items):
            if it.header:
                if lines[-1]:
                    lines.append("")
                if it.label:
                    lines.append(self.style(it.label, "2"))
                continue
            right = it.note or it.value
            text = f"{numbers[i]:>2}  {it.label:<{labw}}  {right}".rstrip()
            text = text[: w - 4]
            if i == sel:
                lines.append(self.style(f"> {text}", "7"))
            elif it.note:
                lines.append("  " + self.style(text, "2"))
            elif it.changed:
                lines.append("  " + f"{numbers[i]:>2}  {it.label:<{labw}}  " + self.style(it.value, "1"))
            else:
                lines.append("  " + text)
        about = items[sel].note or items[sel].help
        lines.append("")
        if about:
            lines += [self.style(line, "2") for line in textwrap.wrap(about, w - 2)[:5]]
            lines.append("")
        lines.append(self.style("Up/Down move   Enter choose   Esc back   Ctrl+C quit", "2"))
        self.cursor(False)
        self.clear()
        self.write("\n".join(lines) + "\n")

    def _choose_typed(self, title: str, items: list[Item], intro: str) -> int | None:
        numbered = self._numbers(items)
        while True:
            self.write(f"\n{title}\n")
            if intro:
                self.write(intro + "\n")
            for n, i in numbered.items():
                it = items[i]
                right = it.note or it.value
                self.write(f"  {n:>2}. {it.label}" + (f"  [{right}]" if right else "") + "\n")
            answer = self.ask("Number (Enter to go back): ")
            if answer is None or not answer.strip():
                return None
            if answer.strip().isdigit() and int(answer) in numbered and items[numbered[int(answer)]].selectable:
                return numbered[int(answer)]
            self.write("Not one of the numbers above.\n")

    def ask(self, prompt: str) -> str | None:
        """A line of text, or None if they backed out with Ctrl+C or end of input."""
        self.cursor(True)
        try:
            return self._ask(prompt)
        except (EOFError, KeyboardInterrupt):
            self.write("\n")
            return None

    def pause(self, text: str = "Press Enter to go back") -> None:
        self.write("\n" + self.style(text, "2") + "\n")
        if self.keys is not None and self.fancy:
            while self.keys() not in ("enter", "esc", "q", "left", "backspace"):
                pass
        else:
            self.ask("")

    def page(self, title: str, body: str) -> None:
        self.clear()
        self.write(self.style(title, "1") + "\n\n" + body.rstrip() + "\n")
        self.pause()


# --- helpers for paths ---

def clean_path(text: str) -> str:
    """A path as typed, pasted or dropped onto the terminal: PowerShell adds `& '...'` when a
    file is dropped, other terminals add quotes."""
    text = text.strip()
    if text.startswith("& "):
        text = text[2:].strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "'\"":
        text = text[1:-1]
    if download.is_url(text):
        return text
    return os.path.expandvars(os.path.expanduser(text))


def browse(folder: bool, title: str) -> str | None:
    """The system's file or folder picker. None if it was cancelled or there's no tkinter."""
    try:
        import tkinter
        from tkinter import filedialog
    except ImportError:
        return None
    try:
        root = tkinter.Tk()
    except tkinter.TclError:
        return None
    root.withdraw()
    root.attributes("-topmost", True)
    try:
        if folder:
            path = filedialog.askdirectory(title=title, parent=root)
        else:
            path = filedialog.askopenfilename(title=title, parent=root,
                                              filetypes=[("Videos", VIDEO_TYPES), ("All files", "*.*")])
    finally:
        root.destroy()
    return str(Path(path)) if path else None


def can_browse() -> bool:
    return find_spec("tkinter") is not None


def open_folder(path: Path) -> None:
    if sys.platform == "win32":
        os.startfile(path)
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])


def command_line(argv: list[str]) -> str:
    full = ["clipwright", *argv]
    return subprocess.list2cmdline(full) if sys.platform == "win32" else shlex.join(full)


def clips_folder(source: str, values: dict[str, Any]) -> Path | None:
    """Where a run's clips end up, to offer opening it afterwards."""
    if values.get("out"):
        return Path(values["out"])
    if download.is_url(source):
        return Path(values.get("downloads") or ".").resolve()
    p = Path(source)
    if p.is_dir():
        return p
    return p.with_name(f"{p.stem}_shorts")


# --- screens ---

class Menu:
    def __init__(self, term: Term, store: Store, run: Callable[[list[str]], int] | None = None) -> None:
        self.term = term
        self.store = store
        self.run = run or cli.main

    def main(self) -> None:
        items = [
            Item("Make clips", help="Cut a video, a folder of videos or a link into short clips."),
            Item("Watch a folder", help="Wait for new recordings in a folder (OBS and the like) and clip each "
                                        "one when it's finished."),
            Item("Review page", help="Open the review page in the browser: see the clips, trim them, change "
                                     "the layout and re-render."),
            Item("Use with an AI agent", help="How to connect clipwright's MCP server to Claude Code or another "
                                              "agent, so it can make clips for you."),
            Item("Help", help="Every option, as clipwright --help prints it."),
            Item("Quit"),
        ]
        actions: list[Callable[[], None]] = [self.make_clips, self.watch, self.review, self.agent, self.help]
        sel = 0
        while True:
            picked = self.term.choose("Main menu", items, sel, intro="Turn long videos into short clips.")
            if picked is None or picked == len(actions):
                raise Quit
            sel = picked
            actions[picked]()

    # sources

    def pick_source(self, title: str, folder_only: bool) -> str | None:
        while True:
            items = [Item("Type or paste a path" + ("" if folder_only else " or link"),
                          help="You can also drag a file or folder onto this window, then press Enter.")]
            if can_browse():
                if not folder_only:
                    items.append(Item("Browse for a video", help="Opens the file picker."))
                items.append(Item("Browse for a folder", help="Every video in the folder gets clipped."
                                  if not folder_only else "Opens the folder picker."))
            recent = [r for r in self.store.recent()
                      if (Path(r).is_dir() if folder_only else download.is_url(r) or Path(r).exists())]
            if recent:
                items.append(Item("Recent", header=True))
                items += [Item(_short(r, 60), help=r) for r in recent]
            picked = self.term.choose(title, items)
            if picked is None:
                return None
            label = items[picked].label
            if label.startswith("Type"):
                self.term.clear()
                text = self.term.ask("Folder: " if folder_only else "Video, folder or link: ")
                if not text or not text.strip():
                    continue
                source = clean_path(text)
            elif label == "Browse for a video":
                source = browse(False, "Pick a video") or ""
            elif label == "Browse for a folder":
                source = browse(True, "Pick a folder") or ""
            else:
                source = items[picked].help
            if not source:
                continue
            problem = self.source_problem(source, folder_only)
            if problem is None:
                return source
            self.term.page("Can't use that", problem)

    @staticmethod
    def source_problem(source: str, folder_only: bool) -> str | None:
        if download.is_url(source):
            if folder_only:
                return "Watching needs a folder on this computer, not a link."
            if line := missing_extra("link"):
                return f"Links need yt-dlp: {line}"
            return None
        p = Path(source)
        if folder_only:
            return None if p.is_dir() else f"{source}\n\nisn't a folder."
        return None if p.exists() else f"{source}\n\ndoesn't exist."

    # the settings screen, shared by every command

    def settings(self, title: str, name: str, parser: argparse.ArgumentParser, positional: list[str],
                 start_label: str, validate: Callable[[list[str]], str | None] | None = None,
                 source_label: str = "") -> list[str] | None:
        """Lets them change any option, then returns the argv to run (None = back)."""
        settings = settings_of(parser)
        values = self.store.values(name, settings)
        sel = 0
        while True:
            argv = to_argv(positional, settings, values)
            items = [Item(start_label, help="Runs:  " + command_line([*([name] if name != "clips" else []),
                                                                       *argv]))]
            if source_label:
                items.append(Item(source_label, _short(positional[0], 50), help=positional[0]))
            index: dict[int, Setting] = {}
            group = ""
            for s in settings:
                if group_of(s.dest) != group:
                    group = group_of(s.dest)
                    items.append(Item(group, header=True))
                index[len(items)] = s
                items.append(Item(s.label, shown(s, values), s.help, changed=s.dest in values))
            items += [Item("", header=True), Item("Reset everything to defaults", help="Forget the changes above.")]
            picked = self.term.choose(title, items, sel)
            if picked is None:
                self.store.remember(name, values)
                return None
            sel = picked
            if picked == 0:
                problem = validate(argv) if validate else None
                if problem:
                    self.term.page("Can't start yet", problem)
                    continue
                self.store.remember(name, values, positional[0] if positional else None)
                return argv
            if source_label and picked == 1:
                return ["--change-source"]
            if picked == len(items) - 1:
                values.clear()
                continue
            self.edit(index[picked], values)

    def edit(self, s: Setting, values: dict[str, Any]) -> None:
        if s.kind == "flag":
            if values.get(s.dest):
                values.pop(s.dest)
            else:
                values[s.dest] = True
            return
        if s.kind == "choice":
            options: list[tuple[str | None, Item]] = []
            if s.default is None:
                options.append((None, Item(UNSET.get(s.dest, "default"))))
            current = values.get(s.dest, s.default)
            for c in s.choices:
                tag = "default" if c == s.default else ""
                options.append((c, Item(c, tag, note=why_not(s, c))))
            start = next((i for i, (v, _) in enumerate(options) if v == current), 0)
            picked = self.term.choose(s.label, [it for _, it in options], start, intro=s.help)
            if picked is None:
                return
            value = options[picked][0]
            if value is None or value == s.default:
                values.pop(s.dest, None)
            else:
                values[s.dest] = value
            return
        if s.is_path and can_browse():
            items = [Item("Type a path"), Item("Browse"), Item("Use the default", UNSET.get(s.dest, ""))]
            picked = self.term.choose(s.label, items, intro=s.help)
            if picked is None:
                return
            if picked == 2:
                values.pop(s.dest, None)
                return
            if picked == 1:
                path = browse(s.dest != "srt", s.label)
                if path:
                    values[s.dest] = path
                return
        self.term.clear()
        self.term.write(self.term.style(s.label, "1") + "\n" + "\n".join(textwrap.wrap(s.help, self.term.width - 2))
                        + "\n\nNow: " + shown(s, values) + "   (Enter keeps it, - resets it)\n\n")
        while True:
            text = self.term.ask("> ")
            if text is None or not text.strip():
                return
            text = clean_path(text) if s.is_path else text.strip()
            if text == "-":
                values.pop(s.dest, None)
                return
            try:
                if s.convert is not None:
                    s.convert(text)
            except (TypeError, ValueError):
                self.term.write("That isn't a valid value, try again (Enter to keep the old one).\n")
                continue
            values[s.dest] = text
            return

    def run_command(self, argv: list[str]) -> int:
        self.term.cursor(True)
        self.term.clear()
        self.term.write(self.term.style("Running:", "2") + " " + command_line(argv) + "\n\n")
        try:
            return self.run(argv)
        except KeyboardInterrupt:
            self.term.write("\nstopped\n")
            return 130
        except SystemExit as e:  # argparse errors print their own message
            return e.code if isinstance(e.code, int) else 2

    # commands

    def make_clips(self) -> None:
        source = self.pick_source("Make clips: pick a video", folder_only=False)
        while source is not None:
            argv = self.settings("Make clips", "clips", cli.build_parser(), [source], "Start",
                                 validate=check, source_label="Video")
            if argv is None:
                return
            if argv == ["--change-source"]:
                source = self.pick_source("Make clips: pick a video", folder_only=False) or source
                continue
            code = self.run_command(argv)
            if not self.after_run(source, code):
                return
            source = self.pick_source("Make clips: pick the next video", folder_only=False)

    def after_run(self, source: str, code: int) -> bool:
        """True to make more clips."""
        values = self.store.values("clips", settings_of(cli.build_parser()))
        folder = clips_folder(source, values)
        items = []
        if code == 0 and folder is not None and folder.is_dir():
            items.append(Item("Open the clips folder", str(folder)))
        items += [Item("Make more clips", help="Same settings, pick another video."), Item("Main menu"),
                  Item("Quit")]
        status = "Done." if code == 0 else ("Stopped." if code == 130 else "That didn't work, see the error above.")
        self.term.pause(f"{status} Press Enter for the menu")
        while True:
            picked = self.term.choose(status, items)
            label = items[picked].label if picked is not None else "Main menu"
            if label == "Open the clips folder" and folder is not None:
                open_folder(folder)
                continue
            if label == "Quit":
                raise Quit
            return label == "Make more clips"

    def watch(self) -> None:
        folder = self.pick_source("Watch a folder: pick the folder your recorder saves to", folder_only=True)
        while folder is not None:
            argv = self.settings("Watch a folder", "watch", cli.build_watch_parser(), [folder], "Start watching",
                                 validate=check_watch, source_label="Folder")
            if argv is None:
                return
            if argv == ["--change-source"]:
                folder = self.pick_source("Watch a folder", folder_only=True) or folder
                continue
            self.run_command(["watch", *argv])
            self.term.pause()
            return

    def review(self) -> None:
        argv = self.settings("Review page", "serve", cli.build_serve_parser(), [], "Start the review page",
                             validate=check_serve)
        if argv is None:
            return
        port = cli.build_serve_parser().parse_args(argv).port
        timer: threading.Timer | None = None
        if port:  # 0 is any free port, there's no address to open yet
            timer = threading.Timer(1.5, webbrowser.open, [f"http://127.0.0.1:{port}/"])
            timer.daemon = True
            timer.start()
        self.run_command(["serve", *argv])
        if timer is not None:
            timer.cancel()  # serve gave up straight away (the port is taken): nothing to open
        self.term.pause()

    def agent(self) -> None:
        if line := missing_extra("mcp"):
            status = f"The MCP server needs the mcp extra:\n  {line}\n\n"
        else:
            status = "The MCP server is installed.\n\n"
        self.term.page("Use with an AI agent", status + (
            "clipwright can run as an MCP server, so an AI agent can make clips, list them and re-render them.\n\n"
            "Claude Code:\n  claude mcp add clipwright -- clipwright mcp\n\n"
            "Any other agent: add a stdio MCP server with the command\n  clipwright mcp\n\n"
            "The agent skill in the repo (skills/clipwright) tells an agent which options fit which video."))

    def help(self) -> None:
        self.term.page("Help", cli.build_parser().format_help())


def _short(text: str, n: int) -> str:
    return text if len(text) <= n else "..." + text[-(n - 3):]


def run_menu(term: Term | None = None, store: Store | None = None,
             run: Callable[[list[str]], int] | None = None) -> int:
    term = term or Term(keys=system_keys())
    menu = Menu(term, store or Store.load(), run)
    try:
        menu.main()
    except (Quit, KeyboardInterrupt):
        pass
    finally:
        term.cursor(True)
    if term.ansi:
        term.clear()
    return 0
