"""The review page (web/index.html) in a real browser: headless Chromium through Playwright.

Needs the `ui` dependency group and its browser:

    uv sync --group ui
    uv run playwright install chromium

Without them these tests are skipped, so `uv run pytest -q` works on a plain dev install. CI's
browser job sets CLIPWRIGHT_BROWSER_TESTS=required, which turns those skips into failures, so a
broken install there can't pass by skipping everything.
The server runs for real (make_server on a free port); only the pipeline is faked, so the page
talks to the same API it does in `clipwright serve`.
"""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Callable, Iterator
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest

from clipwright import server, transcribe
from clipwright.pipeline import Job, RenderOptions
from clipwright.server import App, make_server

REQUIRED = os.environ.get("CLIPWRIGHT_BROWSER_TESTS") == "required"


def _missing(why: str) -> None:
    if REQUIRED:
        pytest.fail(f"{why} (CLIPWRIGHT_BROWSER_TESTS=required)", pytrace=False)
    pytest.skip(why, allow_module_level=True)


try:
    from playwright import sync_api
except ImportError:
    _missing("needs the ui group: uv sync --group ui")

Page = Any  # playwright.sync_api.Page, not typed here so the module loads without playwright


def fake_run(job: Job, log: Callable[[str], None], progress: Callable[[str, float], None]) -> Path:
    """Two clips, each with captions (.ass burned in, .srt for upload) and a cover, the transcript,
    and a manifest with every field pipeline.run writes: among them the video's duration (the end
    nudge is capped at it), the render options (layout and aspect), the transcript Write title
    reads, the run's --copy backend (None here) and each clip's kept length."""
    log("reading audio")
    progress("audio", 1.0)
    assert job.out_dir is not None
    job.out_dir.mkdir(parents=True, exist_ok=True)
    clips = []
    for i in (1, 2):
        base = f"talk_clip{i:02d}"
        (job.out_dir / f"{base}.mp4").write_bytes(b"\0" * 64)
        (job.out_dir / f"{base}.srt").write_text(f"1\n00:00:00,000 --> 00:00:01,000\nclip {i}\n", encoding="utf-8")
        (job.out_dir / f"{base}.ass").write_text("[Script Info]\n", encoding="utf-8")
        (job.out_dir / f"{base}.jpg").write_bytes(b"\xff\xd8\xff\xd9")
        clips.append({"start": i * 30.0, "end": i * 30.0 + 20, "length": 20.0, "score": 2.0 / i,
                      "reasons": ["loud moment"], "file": f"{base}.mp4", "srt": f"{base}.srt",
                      "subtitles": f"{base}.ass", "thumbnail": f"{base}.jpg"})
        progress("render", i / 2)
    manifest = job.out_dir / "manifest.json"
    words = [transcribe.Word(c["start"] + k, c["start"] + k + 0.5, f"word{k}") for c in clips for k in range(20)]
    transcribe.save_words(words, job.out_dir / "talk_words.json")
    data = {"source": str(job.source), "duration": 120.0, "platform": None, "url": None, "pick": None,
            "copy": None, "copy_model": None, "render": asdict(RenderOptions()), "keywords": [],
            "words": "talk_words.json", "explain": None, "clips": clips}
    manifest.write_text(json.dumps(data), encoding="utf-8")
    progress("done", 1.0)
    return manifest


@pytest.fixture(scope="module")
def browser() -> Iterator[Any]:
    with sync_api.sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except sync_api.Error as e:  # the package is there but `playwright install chromium` wasn't run
            _missing(f"no Chromium for Playwright ({str(e).splitlines()[0]})")
        yield b
        b.close()


@pytest.fixture
def page_url(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """The review page's URL, served with the fake pipeline."""
    monkeypatch.setattr(server, "run", fake_run)
    s = make_server(port=0, app=App())
    t = threading.Thread(target=s.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{s.server_address[1]}/"
    s.shutdown()
    s.server_close()


@pytest.fixture
def page(browser: Any, page_url: str) -> Iterator[Page]:
    context = browser.new_context()
    pg = context.new_page()
    errors: list[str] = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.goto(page_url)
    yield pg
    context.close()
    assert not errors, f"script errors on the page: {errors}"


def test_a_submitted_job_shows_its_clips_with_their_files(page: Page, tmp_path: Path):
    video = tmp_path / "talk.mp4"
    video.write_bytes(b"\0")
    page.fill("input[name=video]", str(video))
    page.click("button[type=submit]")

    cards = page.locator("#clips .files")
    cards.first.wait_for(timeout=10_000)
    assert cards.count() == 2
    sync_api.expect(page.locator("#summary")).to_be_visible()
    sync_api.expect(page.locator("#summary-text")).to_have_text("2 clips")
    # the cards take the run's frame from manifest["render"]["aspect"]
    assert page.locator("#clips").evaluate("e => e.style.getPropertyValue('--clip-aspect')") == "9 / 16"
    for i, files in enumerate(cards.all(), 1):
        links = files.locator("a")
        assert links.all_inner_texts() == ["download mp4", "download srt", "download cover"]
        names = [links.nth(k).get_attribute("download") for k in range(3)]
        assert names == [f"talk_clip{i:02d}.mp4", f"talk_clip{i:02d}.srt", f"talk_clip{i:02d}.jpg"]
        # the links point at the job's files and the server sends what the fake run wrote
        href = links.nth(1).get_attribute("href")
        assert href is not None and href.startswith("/api/jobs/") and href.endswith(f"/files/talk_clip{i:02d}.srt")
        body = page.evaluate("href => fetch(href).then(r => r.text())", href)
        assert f"clip {i}" in body
