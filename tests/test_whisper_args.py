"""--model and --language are checked against faster-whisper's own lists before a run (#256)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from clipwright import cli, transcribe

MODELS = '_MODELS = {\n    "tiny": "Systran/faster-whisper-tiny",\n    "small": "Systran/faster-whisper-small",\n}\n'
CODES = '_LANGUAGE_CODES = (\n    "de",\n    "en",\n    "fr",\n)\n'


@pytest.fixture
def whisper_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A faster_whisper package whose import would fail, with the two lists in its source. CI's
    test env has no faster-whisper, and the check must not import it anyway."""
    pkg = tmp_path / "fake_site" / "faster_whisper"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("raise ImportError('the check must not import faster_whisper')\n")
    (pkg / "utils.py").write_text("import ctranslate2\n\n" + MODELS + "\n\ndef available_models():\n"
                                  "    return list(_MODELS.keys())\n")
    (pkg / "tokenizer.py").write_text("import tokenizers\n\n" + CODES)
    for name in ("faster_whisper", "faster_whisper.utils", "faster_whisper.tokenizer"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.syspath_prepend(str(pkg.parent))
    transcribe._whisper_list.cache_clear()
    yield pkg
    transcribe._whisper_list.cache_clear()


def test_models_and_languages_are_read_without_importing(whisper_source: Path):
    assert transcribe._whisper_list("utils", "_MODELS") == ("tiny", "small")
    assert transcribe._whisper_list("tokenizer", "_LANGUAGE_CODES") == ("de", "en", "fr")
    assert "faster_whisper" not in sys.modules


def test_check_model(whisper_source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    assert transcribe.check_model("small") is None
    err = transcribe.check_model("smal")
    assert err == "'smal' isn't a whisper model (one of tiny, small, a model folder or a Hugging Face repo id)"
    # what faster-whisper loads besides its sizes: a converted model folder, or a repo id it downloads
    (tmp_path / "my-model").mkdir()
    monkeypatch.chdir(tmp_path)
    assert transcribe.check_model("my-model") is None
    assert transcribe.check_model(str(tmp_path / "my-model")) is None
    assert transcribe.check_model("Systran/faster-distil-whisper-large-v3") is None
    # sizes only, for the review page and the MCP tool
    assert transcribe.check_model("small", paths=False) is None
    assert transcribe.check_model("my-model", paths=False) == "'my-model' isn't a whisper model (one of tiny, small)"
    assert transcribe.check_model("Systran/faster-distil-whisper-large-v3", paths=False) is not None


def test_check_language(whisper_source: Path):
    assert transcribe.check_language("en") == "en"
    assert transcribe.check_language("EN") == "en"  # whisper only takes lowercase
    assert transcribe.check_language(" Fr ") == "fr"
    with pytest.raises(ValueError, match=r"^'xx' isn't a language code whisper knows \(one of de, en, fr\)$"):
        transcribe.check_language("xx")
    with pytest.raises(ValueError):
        transcribe.check_language("english")


def test_without_faster_whisper_nothing_is_checked(monkeypatch: pytest.MonkeyPatch):
    for name in ("faster_whisper", "faster_whisper.utils", "faster_whisper.tokenizer"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr(transcribe.importlib.util, "find_spec", lambda _name: None)
    transcribe._whisper_list.cache_clear()
    try:
        assert transcribe.check_model("smal") is None
        assert transcribe.check_language("XX") == "XX"
    finally:
        transcribe._whisper_list.cache_clear()


def test_a_list_that_isnt_a_literal_any_more_skips_the_check(whisper_source: Path):
    (whisper_source / "utils.py").write_text("_MODELS = dict(tiny='x')\n")
    (whisper_source / "tokenizer.py").write_text("LANGUAGES = ('en',)\n")
    assert transcribe.check_model("anything") is None
    assert transcribe.check_language("xx") == "xx"


def test_lists_match_the_installed_faster_whisper(monkeypatch: pytest.MonkeyPatch):
    utils = pytest.importorskip("faster_whisper.utils")
    tokenizer = pytest.importorskip("faster_whisper.tokenizer")
    transcribe._whisper_list.cache_clear()
    for name in ("faster_whisper", "faster_whisper.utils", "faster_whisper.tokenizer"):
        # read from the source, as a run that hasn't loaded whisper does. Put back afterwards
        monkeypatch.delitem(sys.modules, name)
    try:
        assert transcribe._whisper_list("utils", "_MODELS") == tuple(utils.available_models())
        assert transcribe._whisper_list("tokenizer", "_LANGUAGE_CODES") == tuple(tokenizer._LANGUAGE_CODES)
        assert "faster_whisper" not in sys.modules
    finally:
        transcribe._whisper_list.cache_clear()


@pytest.fixture
def no_run(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    jobs: list[Any] = []

    def run(job: Any, log: Any = print, progress: Any = None) -> Path:
        jobs.append(job)
        out = job.out_dir or job.source.with_name(f"{job.source.stem}_shorts")
        out.mkdir(parents=True, exist_ok=True)
        (out / "manifest.json").write_text(json.dumps({"source": str(job.source), "clips": []}))
        return out / "manifest.json"

    monkeypatch.setattr(cli, "run", run)
    return jobs


@pytest.mark.parametrize(("args", "message"), [
    (["--language", "xx"], "error: --language 'xx' isn't a language code whisper knows (one of de, en, fr)"),
    (["--model", "smal"], "error: --model 'smal' isn't a whisper model (one of tiny, small, "),
])
def test_cli_refuses_them_before_opening_the_video(whisper_source: Path, no_run: list[Any], tmp_path: Path,
                                                   capsys: pytest.CaptureFixture[str], args: list[str], message: str):
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")
    assert cli.main([str(video), "--no-progress", *args]) == 2
    assert capsys.readouterr().err.startswith(message)
    assert no_run == []


def test_a_folder_run_stops_before_the_first_video(whisper_source: Path, no_run: list[Any], tmp_path: Path,
                                                    capsys: pytest.CaptureFixture[str]):
    folder = tmp_path / "in"
    folder.mkdir()
    for name in ("a.mp4", "b.mp4"):
        (folder / name).write_bytes(b"x")
    assert cli.main([str(folder), "--no-progress", "--language", "xx"]) == 2
    assert "--language 'xx'" in capsys.readouterr().err
    assert no_run == []


def test_cli_lowercases_the_language(whisper_source: Path, no_run: list[Any], tmp_path: Path):
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")
    assert cli.main([str(video), "--no-progress", "--language", "EN"]) == 0
    assert no_run[0].language == "en"


@pytest.mark.parametrize("extra", [["--no-captions"], ["--srt", "SRT"]])
def test_not_checked_when_whisper_wont_run(whisper_source: Path, no_run: list[Any], tmp_path: Path,
                                           extra: list[str]):
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")
    srt = tmp_path / "v.srt"
    srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nhi\n", encoding="utf-8")
    extra = [str(srt) if a == "SRT" else a for a in extra]
    assert cli.main([str(video), "--no-progress", "--model", "smal", "--language", "xx", *extra]) == 0
    assert len(no_run) == 1


def test_offered_models_are_ones_faster_whisper_downloads():
    # every model offered has a download size for the log line, and faster-whisper knows its name
    assert set(transcribe.OFFERED) <= set(transcribe.MODEL_MB)
    transcribe._whisper_list.cache_clear()  # the fixture above leaves a fake list behind
    sizes = transcribe._whisper_list("utils", "_MODELS")
    if sizes is None:
        pytest.skip("faster-whisper isn't installed")
    assert set(transcribe.OFFERED) <= set(sizes)


def test_cli_and_menu_offer_the_same_models():
    from clipwright import menu

    help_text = cli.build_parser().format_help()
    assert ", ".join(transcribe.OFFERED) in " ".join(help_text.split())
    assert menu.EXTRA_CHOICES["model"] == transcribe.OFFERED
