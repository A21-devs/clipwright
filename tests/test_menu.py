"""The terminal menu: its settings model, built from the argparse parsers and turned back into argv
(#269), and the screens that drive it (#270)."""

import argparse
import io
import json
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from clipwright import cli, menu

BUILDERS: list[Callable[[], argparse.ArgumentParser]] = [cli.build_parser, cli.build_watch_parser,
                                                         cli.build_serve_parser]


@pytest.mark.parametrize("build", BUILDERS)
def test_every_option_of_the_parser_is_a_setting(build: Callable[[], argparse.ArgumentParser]) -> None:
    parser = build()
    dests = {s.dest for s in menu.settings_of(parser)}
    options = {a.dest for a in parser._actions if a.option_strings} - menu.SKIP
    assert dests == options


@pytest.mark.parametrize("build", BUILDERS)
def test_every_setting_has_a_label_and_a_group(build: Callable[[], argparse.ArgumentParser]) -> None:
    # a new flag fails here until it's given a place in the menu
    for s in menu.settings_of(build()):
        assert s.dest in menu.LABELS, s.dest
        assert menu.group_of(s.dest) != "Other", s.dest


def test_settings_come_in_group_order() -> None:
    order = [menu.group_of(s.dest) for s in menu.settings_of(cli.build_parser())]
    names = [name for name, _ in menu.GROUPS]
    assert order == sorted(order, key=names.index)


def test_choice_lists_match_the_parser() -> None:
    parser = cli.build_parser()
    by = {s.dest: s for s in menu.settings_of(parser)}
    for a in parser._actions:
        if a.choices is not None and a.dest in by:
            assert by[a.dest].kind == "choice"
            assert by[a.dest].choices == tuple(str(c) for c in a.choices), a.dest
    assert by["hook"].kind == "flag" and by["count"].kind == "value"
    assert by["count"].convert is int and by["out"].is_path


def test_no_values_is_just_the_video() -> None:
    settings = menu.settings_of(cli.build_parser())
    argv = menu.to_argv(["a.mp4"], settings, {})
    assert argv == ["a.mp4"]
    ns = cli.build_parser().parse_args(argv)
    assert ns.layout == "blur" and ns.count == 6 and not ns.hook


def test_values_equal_to_the_default_are_left_out() -> None:
    settings = menu.settings_of(cli.build_parser())
    argv = menu.to_argv(["a.mp4"], settings, {"layout": "blur", "count": "6", "hook": False, "jumpcut": True})
    assert argv == ["a.mp4", "--jumpcut"]
    # the same number written another way is still the default
    watch = menu.settings_of(cli.build_watch_parser())
    assert menu.to_argv(["rec"], watch, {"settle": "10", "interval": "2.00", "count": "06"}) == ["rec"]
    assert menu.to_argv(["rec"], watch, {"settle": "4"}) == ["rec", "--settle", "4"]
    assert menu.to_argv(["a.mp4"], settings, {"downloads": "."}) == ["a.mp4"]
    # a value that doesn't convert stays, for the parser to complain about
    assert menu.to_argv(["a.mp4"], settings, {"count": "lots"}) == ["a.mp4", "--count", "lots"]


def _sample(s: menu.Setting) -> object:
    if s.kind == "flag":
        return True
    if s.kind == "choice":
        return s.choices[-1]
    return {"count": "3", "min_len": "12", "max_len": "40", "keywords": "clutch,no way", "copy_model": "qwen3",
            "language": "en", "out": "outdir", "downloads": "dl", "srt": "subs.srt", "settle": "4",
            "interval": "1.5", "port": "9000"}[s.dest]


@pytest.mark.parametrize(("build", "positional"), [(cli.build_parser, ["a.mp4"]),
                                                   (cli.build_watch_parser, ["rec"]),
                                                   (cli.build_serve_parser, [])])
def test_every_setting_round_trips_through_the_parser(build: Callable[[], argparse.ArgumentParser],
                                                      positional: list[str]) -> None:
    parser = build()
    settings = menu.settings_of(parser)
    values = {s.dest: _sample(s) for s in settings}
    ns = parser.parse_args(menu.to_argv(positional, settings, values))
    for s in settings:
        want = values[s.dest]
        if s.convert is not None and s.kind == "value":
            want = s.convert(str(want))
        assert getattr(ns, s.dest) == want, s.dest


def test_inverted_flags_read_the_right_way_round() -> None:
    s = next(s for s in menu.settings_of(cli.build_parser()) if s.dest == "no_captions")
    assert s.label == "Captions"
    assert menu.shown(s, {}) == "on"
    assert menu.shown(s, {"no_captions": True}) == "off"


def test_unset_options_say_what_happens() -> None:
    by = {s.dest: s for s in menu.settings_of(cli.build_parser())}
    assert menu.shown(by["pick"], {}) == "off"
    assert menu.shown(by["layout"], {}) == "blur"
    assert menu.shown(by["layout"], {"layout": "crop"}) == "crop"
    assert menu.shown(by["downloads"], {}) == "current folder"
    assert menu.shown(by["out"], {}) == "next to the video"


def test_check_catches_bad_combinations_before_the_run() -> None:
    assert menu.check(["a.mp4", "--copy", "ollama", "--no-captions"]) is not None
    assert menu.check(["a.mp4", "--min", "50", "--max", "20"]) is not None
    assert menu.check(["a.mp4"]) is None


def test_check_gives_the_parse_error_without_printing_usage(capsys: pytest.CaptureFixture[str]) -> None:
    assert menu.check(["a.mp4", "--count", "lots"]) == "argument -n/--count: invalid int value: 'lots'"
    assert menu.check(["a.mp4", "--layout", "sideways"]).startswith("argument --layout: invalid choice")
    out, err = capsys.readouterr()
    assert out == "" and err == ""  # nothing over the menu


def test_speaker_layout_says_why_it_cant_be_used(monkeypatch: pytest.MonkeyPatch) -> None:
    s = next(s for s in menu.settings_of(cli.build_parser()) if s.dest == "layout")
    monkeypatch.setattr(menu.speaker, "available", lambda: False)
    assert menu.why_not(s, "speaker") == 'needs OpenCV: pip install "clipwright[speaker]"'
    assert menu.why_not(s, "crop") == ""
    monkeypatch.setattr(menu.speaker, "available", lambda: True)
    assert menu.why_not(s, "speaker") == ""


def test_missing_extras_give_the_install_line(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(menu.download, "available", lambda: False)
    monkeypatch.setattr(menu, "find_spec", lambda name: None)
    assert menu.missing_extra("link") == 'pip install "clipwright[link]"'
    assert menu.missing_extra("mcp") == 'pip install "clipwright[mcp]"'
    monkeypatch.setattr(menu.download, "available", lambda: True)
    monkeypatch.setattr(menu, "find_spec", lambda name: object())
    assert menu.missing_extra("link") == "" and menu.missing_extra("mcp") == ""


def test_ai_backends_that_arent_installed_say_so(monkeypatch: pytest.MonkeyPatch) -> None:
    s = next(s for s in menu.settings_of(cli.build_parser()) if s.dest == "copy")
    monkeypatch.setattr(menu.shutil, "which", lambda name: None)
    assert menu.why_not(s, "claude") == "Claude Code isn't installed"
    assert menu.why_not(s, "ollama") == "Ollama isn't installed"
    assert menu.why_not(s, "openai") == ""  # a server URL, nothing to look for


# --- the screens ---

def keys(*presses: str) -> menu.KeyReader:
    it: Iterator[str] = iter(presses)

    def read() -> str:
        try:
            return next(it)
        except StopIteration:
            raise AssertionError("the menu asked for more keys than the test gave") from None

    return read


def answers(*lines: str) -> menu.KeyReader:
    it = iter(lines)
    return lambda _prompt="": next(it)


def make(tmp_path: Path, presses: list[str], typed: list[str] | None = None,
         store_data: dict[str, object] | None = None) -> tuple[menu.Menu, list[list[str]], io.StringIO]:
    out = io.StringIO()
    ran: list[list[str]] = []
    term = menu.Term(out=out, keys=keys(*presses), ask=answers(*(typed or [])), ansi=True, width=100)
    store = menu.Store(tmp_path / "menu.json", dict(store_data or {}))
    return menu.Menu(term, store, run=lambda argv: ran.append(argv) or 0), ran, out


@pytest.fixture
def video(tmp_path: Path) -> Path:
    v = tmp_path / "my stream.mp4"
    v.write_bytes(b"")
    return v


@pytest.fixture(autouse=True)
def no_picker(monkeypatch: pytest.MonkeyPatch) -> None:
    # the tests type paths, a real file picker would open a window
    monkeypatch.setattr(menu, "can_browse", lambda: False)


# --- paths ---

@pytest.mark.parametrize(("typed", "want"), [
    (r"& 'C:\Videos\my stream.mp4'", r"C:\Videos\my stream.mp4"),
    ('"C:\\Videos\\a b.mkv"', r"C:\Videos\a b.mkv"),
    ("  /home/me/v.mp4  ", "/home/me/v.mp4"),
    ("https://www.youtube.com/watch?v=abc", "https://www.youtube.com/watch?v=abc"),
])
def test_clean_path_handles_pasted_and_dropped_paths(typed: str, want: str) -> None:
    assert menu.clean_path(typed) == want


def test_clips_folder(tmp_path: Path, video: Path) -> None:
    assert menu.clips_folder(str(video), {}) == video.with_name("my stream_shorts")
    assert menu.clips_folder(str(tmp_path), {}) == tmp_path
    assert menu.clips_folder(str(video), {"out": "x"}) == Path("x")


# --- remembered settings ---

def test_store_round_trip_and_filters_bad_values(tmp_path: Path) -> None:
    settings = menu.settings_of(cli.build_parser())
    store = menu.Store(tmp_path / "sub" / "menu.json", {})
    store.remember("clips", {"layout": "crop", "hook": True, "count": "3"}, "a.mp4")
    again = menu.Store.load(tmp_path / "sub" / "menu.json")
    assert again.values("clips", settings) == {"layout": "crop", "hook": True, "count": "3"}
    assert again.recent() == ["a.mp4"]
    again.data["clips"] = {"layout": "sideways", "hook": "yes", "gone": 1, "count": "4"}
    assert again.values("clips", settings) == {"count": "4"}


def test_store_ignores_a_broken_file(tmp_path: Path) -> None:
    (tmp_path / "menu.json").write_text("{nope", encoding="utf-8")
    assert menu.Store.load(tmp_path / "menu.json").data == {}


def test_recent_keeps_the_newest_first_without_repeats(tmp_path: Path) -> None:
    store = menu.Store(tmp_path / "m.json", {})
    for name in ["a", "b", "a", *[str(i) for i in range(10)]]:
        store.remember("clips", {}, name)
    assert store.recent()[0] == "9"
    assert len(store.recent()) == menu.MAX_RECENT
    assert len(set(store.recent())) == len(store.recent())


# --- driving the screens ---

def test_make_clips_with_changed_settings(tmp_path: Path, video: Path) -> None:
    by = {s.dest: i for i, s in enumerate(menu.settings_of(cli.build_parser()))}
    assert by["count"] == 0  # the first setting, right under Start and Video
    presses = [
        "1",                      # main menu: Make clips
        "1",                      # source: type a path
        "down", "down", "enter",  # settings: Number of clips
        "down", "down", "down", "down", "down", "down", "enter",  # Frame: platform, min, max, keywords, layout, aspect
        "down", "down", "enter",  # auto -> 9:16 -> 1:1
        "home", "enter",          # Start
        "enter",                  # the "Done" pause
        "2",                      # Make more clips, Main menu, Quit (no clips folder in this test)
        "6",                      # main menu: Quit
    ]
    m, ran, _ = make(tmp_path, presses, typed=[f'"{video}"', "3"])
    with pytest.raises(menu.Quit):
        m.main()
    assert ran == [[str(video), "--count", "3", "--aspect", "1:1"]]
    saved = json.loads((tmp_path / "menu.json").read_text(encoding="utf-8"))
    assert saved["clips"] == {"count": "3", "aspect": "1:1"}
    assert saved["recent"] == [str(video)]


def test_bad_combination_is_shown_and_nothing_runs(tmp_path: Path, video: Path) -> None:
    store = {"clips": {"copy": "ollama", "no_captions": True}}
    presses = ["1", "1", "enter", "enter", "esc", "esc", "6"]
    m, ran, out = make(tmp_path, presses, typed=[str(video)], store_data=store)
    with pytest.raises(menu.Quit):
        m.main()
    assert ran == []
    assert "--no-captions" in out.getvalue()


def test_flags_toggle_and_reset_clears_everything(tmp_path: Path) -> None:
    m, _, _ = make(tmp_path, [])
    settings = menu.settings_of(cli.build_parser())
    hook = next(s for s in settings if s.dest == "hook")
    values: dict[str, object] = {}
    m.edit(hook, values)
    assert values == {"hook": True}
    m.edit(hook, values)
    assert values == {}


def test_typed_values_are_checked(tmp_path: Path) -> None:
    m, _, out = make(tmp_path, [], typed=["lots", "4"])
    count = next(s for s in menu.settings_of(cli.build_parser()) if s.dest == "count")
    values: dict[str, object] = {}
    m.edit(count, values)
    assert values == {"count": "4"}
    assert "isn't a valid value" in out.getvalue()


def test_minus_resets_a_typed_value(tmp_path: Path) -> None:
    m, _, _ = make(tmp_path, [], typed=["-"])
    count = next(s for s in menu.settings_of(cli.build_parser()) if s.dest == "count")
    values: dict[str, object] = {"count": "4"}
    m.edit(count, values)
    assert values == {}


def test_a_missing_file_is_refused(tmp_path: Path) -> None:
    m, ran, out = make(tmp_path, ["1", "1", "enter", "esc", "esc", "6"], typed=[str(tmp_path / "nope.mp4")])
    with pytest.raises(menu.Quit):
        m.main()
    assert ran == []
    assert "doesn't exist" in out.getvalue()


def test_watch_runs_the_watch_command(tmp_path: Path) -> None:
    presses = ["2", "1", "enter", "enter", "6"]
    m, ran, _ = make(tmp_path, presses, typed=[str(tmp_path)])
    with pytest.raises(menu.Quit):
        m.main()
    assert ran == [["watch", str(tmp_path)]]


def test_review_page_runs_serve(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    opened: list[str] = []
    monkeypatch.setattr(menu.webbrowser, "open", opened.append)
    presses = ["3", "enter", "enter", "6"]
    m, ran, _ = make(tmp_path, presses)
    with pytest.raises(menu.Quit):
        m.main()
    assert ran == [["serve"]]


def test_ctrl_c_in_the_menu_quits_cleanly(tmp_path: Path) -> None:
    def interrupted() -> str:
        raise KeyboardInterrupt

    term = menu.Term(out=io.StringIO(), keys=interrupted, ansi=True)
    assert menu.run_menu(term, menu.Store(tmp_path / "m.json", {}), run=lambda a: 0) == 0


def test_ctrl_c_during_a_run_comes_back_to_the_menu(tmp_path: Path, video: Path) -> None:
    def stopped(_argv: list[str]) -> int:
        raise KeyboardInterrupt

    out = io.StringIO()
    term = menu.Term(out=out, keys=keys("1", "1", "enter", "enter", "3", "6"), ask=answers(str(video)), ansi=True)
    assert menu.run_menu(term, menu.Store(tmp_path / "m.json", {}), run=stopped) == 0
    assert "stopped" in out.getvalue()


def test_typed_fallback_without_arrow_keys(tmp_path: Path, video: Path) -> None:
    out = io.StringIO()
    ran: list[list[str]] = []
    term = menu.Term(out=out, keys=None, ask=answers("1", "1", str(video), "1", "", "3", "6"), ansi=False)
    menu.run_menu(term, menu.Store(tmp_path / "m.json", {}), run=lambda a: ran.append(a) or 0)
    assert ran == [[str(video)]]


# --- how cli.main gets there ---

def test_no_arguments_without_a_terminal_is_still_a_usage_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    with pytest.raises(SystemExit) as e:
        cli.main([])
    assert e.value.code == 2


def test_menu_subcommand_opens_the_menu(monkeypatch: pytest.MonkeyPatch) -> None:
    called: list[bool] = []
    monkeypatch.setattr(menu, "run_menu", lambda: called.append(True) or 0)
    assert cli.main(["menu"]) == 0
    assert called == [True]


def test_a_bad_port_is_refused_before_serve_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    opened: list[str] = []
    monkeypatch.setattr(menu.webbrowser, "open", opened.append)
    # Review page, Port, type 99999, Start: refused; then back out and quit
    presses = ["3", "2", "1", "enter", "esc", "6"]
    m, ran, out = make(tmp_path, presses, typed=["99999"])
    with pytest.raises(menu.Quit):
        m.main()
    assert ran == [] and opened == []
    assert "the port must be between 0 and 65535" in out.getvalue()
    assert menu.check_serve(["--port", "8765"]) is None and menu.check_serve(["--port", "0"]) is None


def test_no_browser_when_serve_gives_up_at_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # the port is taken: serve returns 2 straight away, before the browser would open
    opened: list[str] = []
    monkeypatch.setattr(menu.webbrowser, "open", opened.append)
    out = io.StringIO()
    term = menu.Term(out=out, keys=keys("1", "enter"), ask=answers(), ansi=True, width=100)
    menu.Menu(term, menu.Store(tmp_path / "m.json", {}), run=lambda argv: 2).review()
    import time

    time.sleep(2.0)
    assert opened == []
