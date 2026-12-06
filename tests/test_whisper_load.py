import logging
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from clipwright import transcribe


class NotCached(Exception):
    """Stands in for huggingface_hub's LocalEntryNotFoundError."""


def install(monkeypatch: pytest.MonkeyPatch, cached: bool,
            tmp_path: Path) -> tuple[list[tuple[str, bool]], list[str]]:
    """A fake faster_whisper with utils.download_model. Returns the download_model calls and
    what WhisperModel was given."""
    calls: list[tuple[str, bool]] = []
    folder = tmp_path / "models--Systran--faster-whisper-tiny"

    def download_model(size: str, local_files_only: bool = False) -> str:
        calls.append((size, local_files_only))
        if size not in ("tiny", "small"):
            raise ValueError(f"Invalid model size '{size}'")
        if local_files_only and not cached:
            raise NotCached("not in the cache")
        return str(folder)

    loaded: list[str] = []

    class WhisperModel:
        def __init__(self, path: str, device: str, compute_type: str) -> None:
            loaded.append(path)

        def transcribe(self, _audio, **_kw):
            return iter(()), None

    pkg = types.ModuleType("faster_whisper")
    pkg.WhisperModel = WhisperModel  # type: ignore[attr-defined]
    utils = types.ModuleType("faster_whisper.utils")
    utils.download_model = download_model  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "faster_whisper", pkg)
    monkeypatch.setitem(sys.modules, "faster_whisper.utils", utils)
    monkeypatch.setattr(transcribe, "_add_cuda_dll_dirs", lambda: None)
    return calls, loaded


SILENCE = np.zeros(transcribe.SAMPLE_RATE, dtype=np.float32)


def test_first_run_says_it_is_downloading(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    calls, loaded = install(monkeypatch, cached=False, tmp_path=tmp_path)
    logs: list[str] = []
    transcribe.transcribe(SILENCE, "small", device="cpu", log=logs.append)
    assert calls == [("small", True), ("small", False)]
    assert logs[0] == "loading whisper small on the CPU"
    assert logs[1] == "downloading whisper small (about 485 MB), only needed once"
    assert logs[2].startswith("downloaded whisper small in ")
    assert logs[3].startswith("whisper ready in ")
    # the downloaded folder is what gets loaded, so it isn't looked up a second time
    assert loaded == [str(tmp_path / "models--Systran--faster-whisper-tiny")]


def test_cached_model_is_just_loaded(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    calls, _ = install(monkeypatch, cached=True, tmp_path=tmp_path)
    logs: list[str] = []
    transcribe.transcribe(SILENCE, "tiny", device="cpu", log=logs.append)
    assert calls == [("tiny", True)]
    assert [m.split(" in ")[0] for m in logs] == ["loading whisper tiny on the CPU", "whisper ready"]


def test_unknown_size_and_local_folders_go_straight_to_whisper(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    calls, _ = install(monkeypatch, cached=False, tmp_path=tmp_path)
    logs: list[str] = []
    assert transcribe.ensure_model("Someone/custom-whisper", logs.append) == "Someone/custom-whisper"
    assert transcribe.ensure_model(str(tmp_path), logs.append) == str(tmp_path)
    assert calls == [("Someone/custom-whisper", True)]  # the folder isn't looked up at all
    assert logs == []


def test_without_faster_whisper_utils_nothing_is_checked(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(sys.modules, "faster_whisper", types.ModuleType("faster_whisper"))
    monkeypatch.setitem(sys.modules, "faster_whisper.utils", None)  # import fails
    assert transcribe.ensure_model("small", print) == "small"


def test_offline_mode_says_so_instead_of_downloading(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    calls, _ = install(monkeypatch, cached=False, tmp_path=tmp_path)
    monkeypatch.setattr(transcribe, "_offline", lambda: True)
    logs: list[str] = []
    with pytest.raises(RuntimeError, match="HF_HUB_OFFLINE is set"):
        transcribe.ensure_model("small", logs.append)
    assert calls == [("small", True)]  # never tried to download
    assert logs == []


def test_load_time_does_not_include_the_download(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    install(monkeypatch, cached=False, tmp_path=tmp_path)
    clock = iter([0.0, 30.0, 30.0, 31.5])  # download start/end, load start/end

    monkeypatch.setattr(transcribe.time, "perf_counter", lambda: next(clock))
    logs: list[str] = []
    transcribe.transcribe(SILENCE, "small", device="cpu", log=logs.append)
    assert "downloaded whisper small in 30s" in logs
    assert "whisper ready in 1.5s" in logs


def test_symlink_warning_is_turned_off_unless_the_user_chose(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    install(monkeypatch, cached=True, tmp_path=tmp_path)
    constants = types.SimpleNamespace(HF_HUB_DISABLE_SYMLINKS_WARNING=False)
    monkeypatch.setitem(sys.modules, "huggingface_hub.constants", constants)
    monkeypatch.delenv(transcribe.SYMLINKS_WARNING, raising=False)
    transcribe.ensure_model("tiny", print)
    assert transcribe.os.environ[transcribe.SYMLINKS_WARNING] == "1"
    assert constants.HF_HUB_DISABLE_SYMLINKS_WARNING is True  # already imported, so set directly too

    constants.HF_HUB_DISABLE_SYMLINKS_WARNING = False
    monkeypatch.setenv(transcribe.SYMLINKS_WARNING, "0")  # the user wants to see it
    transcribe.ensure_model("tiny", print)
    assert transcribe.os.environ[transcribe.SYMLINKS_WARNING] == "0"
    assert constants.HF_HUB_DISABLE_SYMLINKS_WARNING is False


def test_download_drops_only_the_token_notice(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                              caplog: pytest.LogCaptureFixture):
    install(monkeypatch, cached=False, tmp_path=tmp_path)
    import faster_whisper.utils as fw_utils  # the fake from install()

    http = logging.getLogger("huggingface_hub.utils._http")
    real = fw_utils.download_model

    def noisy(size: str, local_files_only: bool = False) -> str:
        if not local_files_only:
            http.warning("Warning: You are sending unauthenticated requests to the HF Hub. "
                         "Please set a HF_TOKEN to enable higher rate limits and faster downloads.")
            http.warning("Retrying in 1s [Retry 1/5].")
        return real(size, local_files_only)

    monkeypatch.setattr(fw_utils, "download_model", noisy)
    with caplog.at_level(logging.WARNING, logger="huggingface_hub"):
        transcribe.ensure_model("small", lambda _m: None)
    assert [r.getMessage() for r in caplog.records] == ["Retrying in 1s [Retry 1/5]."]
    assert http.filters == []  # removed again after the download
