"""The menu's settings model (#269): built from the argparse parsers and turned back into argv."""

import argparse
from collections.abc import Callable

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
