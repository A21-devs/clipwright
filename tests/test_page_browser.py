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


def start_job(page: Page, tmp_path: Path) -> Any:
    """Submits a job for a dummy talk.mp4 and waits for the fake run's cards. Returns their locator."""
    video = tmp_path / "talk.mp4"
    video.write_bytes(b"\0")
    page.fill("input[name=video]", str(video))
    page.click("button[type=submit]")
    cards = page.locator("#clips article.clip")
    cards.first.wait_for(timeout=10_000)
    return cards


def recording_rerender(calls: list[tuple[int, float, float, str | None]]) -> Callable[..., dict[str, Any]]:
    """Stands in for pipeline.rerender_clip: records (n, start, end, layout) and updates the
    manifest entry the way the real one does, so the page gets a changed manifest back: `edited`
    only once the range moved (a layout change keeps the score's range) and the new `length`."""
    def fake(manifest: Path, n: int, start: float, end: float, log: Callable[[str], None],
             layout: str | None = None) -> dict[str, Any]:
        calls.append((n, start, end, layout))
        data = json.loads(manifest.read_text(encoding="utf-8"))
        entry = data["clips"][n - 1]
        moved = abs(start - entry["start"]) > 0.005 or abs(end - entry["end"]) > 0.005
        entry.update(start=start, end=end, length=round(end - start, 2),
                     edited=bool(entry.get("edited")) or moved)
        if layout is not None:
            entry["layout"] = layout
        manifest.write_text(json.dumps(data), encoding="utf-8")
        return dict(entry)
    return fake


def test_a_submitted_job_shows_its_clips_with_their_files(page: Page, tmp_path: Path):
    start_job(page, tmp_path)
    cards = page.locator("#clips .files")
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


def _rows(card: Any) -> tuple[Any, Any, Any]:
    """A card's start, end and layout rows."""
    rows = card.locator(".nudge")
    return rows.nth(0), rows.nth(1), rows.nth(2)


def _posts(page: Page) -> list[Any]:
    """The JSON bodies of every clip edit the page sends from now on."""
    bodies: list[Any] = []
    page.on("request", lambda r: bodies.append(r.post_data_json)
            if r.method == "POST" and "/clips/" in r.url else None)
    return bodies


def test_nudges_and_rerender_send_the_new_range_without_a_layout(page: Page, tmp_path: Path,
                                                                  monkeypatch: pytest.MonkeyPatch):
    calls: list[tuple[int, float, float, str | None]] = []
    monkeypatch.setattr(server, "rerender_clip", recording_rerender(calls))
    card = start_job(page, tmp_path).nth(0)  # clip 1 runs 30-50s
    bodies = _posts(page)
    start_row, end_row, _ = _rows(card)
    rerender = card.get_by_role("button", name="Re-render", exact=True)
    sync_api.expect(rerender).to_be_disabled()

    start_row.get_by_role("button", name="+1s").click()
    start_row.get_by_role("button", name="+1s").click()
    end_row.get_by_role("button", name="-1s").click()
    sync_api.expect(card.locator(".times")).to_have_text("0:32.0 - 0:49.0  (17.0s)  edited")
    rerender.click()

    # the cards are rebuilt from the new manifest, so look the first one up again
    card = page.locator("#clips article.clip").nth(0)
    sync_api.expect(card.locator(".times")).to_have_text("0:32.0 - 0:49.0  (17.0s)")
    assert bodies == [{"start": 32, "end": 49}]
    assert calls == [(1, 32, 49, None)]
    sync_api.expect(card.get_by_role("button", name="Re-render", exact=True)).to_be_disabled()


def test_rerender_refuses_a_range_under_a_second_without_sending_it(page: Page, tmp_path: Path):
    card = start_job(page, tmp_path).nth(0)  # clip 1 runs 30-50s
    bodies = _posts(page)
    _, end_row, _ = _rows(card)
    for _ in range(20):
        end_row.get_by_role("button", name="-1s").click()
    sync_api.expect(card.locator(".times")).to_have_text("0:30.0 - 0:30.0  (0.0s)  edited")
    card.get_by_role("button", name="Re-render", exact=True).click()
    sync_api.expect(card.locator(".error")).to_have_text("a clip has to be at least 1s long")
    page.wait_for_timeout(300)  # a request it shouldn't have sent would show up by now
    assert bodies == []


def test_the_start_nudge_stops_at_zero(page: Page, tmp_path: Path):
    card = start_job(page, tmp_path).nth(0)  # clip 1 starts at 30s
    start_row, _, _ = _rows(card)
    for _ in range(32):
        start_row.get_by_role("button", name="-1s").click()
    sync_api.expect(card.locator(".times")).to_have_text("0:00.0 - 0:50.0  (50.0s)  edited")


def test_the_end_nudge_stops_at_the_video_duration(page: Page, tmp_path: Path):
    card = start_job(page, tmp_path).nth(1)  # clip 2 runs 60-80s of a 120s video
    _, end_row, _ = _rows(card)
    for _ in range(45):
        end_row.get_by_role("button", name="+1s").click()
    sync_api.expect(card.locator(".times")).to_have_text("1:00.0 - 2:00.0  (60.0s)  edited")


def test_reset_puts_the_card_back_and_sends_nothing(page: Page, tmp_path: Path,
                                                    monkeypatch: pytest.MonkeyPatch):
    calls: list[tuple[int, float, float, str | None]] = []
    monkeypatch.setattr(server, "rerender_clip", recording_rerender(calls))
    card = start_job(page, tmp_path).nth(0)
    bodies = _posts(page)
    start_row, _, layout_row = _rows(card)
    start_row.get_by_role("button", name="-1s").click()
    layout_row.locator("select").select_option("fit")
    sync_api.expect(card.locator(".times")).to_contain_text("edited")

    card.get_by_role("button", name="Reset").click()
    sync_api.expect(card.locator(".times")).to_have_text("0:30.0 - 0:50.0  (20.0s)")
    sync_api.expect(layout_row.locator("select")).to_have_value("blur")
    sync_api.expect(card.get_by_role("button", name="Re-render", exact=True)).to_be_disabled()
    sync_api.expect(card.get_by_role("button", name="Reset")).to_be_disabled()
    assert bodies == [] and calls == []


def test_changing_only_the_layout_sends_only_the_layout(page: Page, tmp_path: Path,
                                                        monkeypatch: pytest.MonkeyPatch):
    calls: list[tuple[int, float, float, str | None]] = []
    monkeypatch.setattr(server, "rerender_clip", recording_rerender(calls))
    card = start_job(page, tmp_path).nth(1)
    bodies = _posts(page)
    _, _, layout_row = _rows(card)
    layout_row.locator("select").select_option("crop")
    card.get_by_role("button", name="Re-render", exact=True).click()

    card = page.locator("#clips article.clip").nth(1)
    sync_api.expect(_rows(card)[2].locator("select")).to_have_value("crop")
    assert bodies == [{"layout": "crop"}]
    # the server re-renders it over the range it already had, so the score still fits it
    assert calls == [(2, 60, 80, "crop")]
    sync_api.expect(card.locator(".meta > div").nth(1)).to_have_text("score 1.00")
    # the other card keeps the run's layout
    sync_api.expect(_rows(page.locator("#clips article.clip").nth(0))[2].locator("select")).to_have_value("blur")


def test_speaker_is_disabled_without_opencv_but_a_speaker_clip_still_shows_it(
        page: Page, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    real_check = server.check_layout

    def no_opencv(layout: object) -> Any:
        if layout == "speaker":
            raise ValueError("the speaker layout needs OpenCV: pip install 'clipwright[speaker]'")
        return real_check(layout)

    def run_with_a_speaker_clip(job: Job, log: Callable[[str], None],
                                progress: Callable[[str, float], None]) -> Path:
        manifest = fake_run(job, log, progress)
        data = json.loads(manifest.read_text(encoding="utf-8"))
        data["clips"][1]["layout"] = "speaker"  # rendered by an install that had OpenCV
        manifest.write_text(json.dumps(data), encoding="utf-8")
        return manifest

    monkeypatch.setattr(server, "check_layout", no_opencv)
    monkeypatch.setattr(server, "run", run_with_a_speaker_clip)
    page.reload()  # /api/info is read on load

    form_option = page.locator('select[name="layout"] option[value="speaker"]')
    sync_api.expect(form_option).to_be_disabled()
    sync_api.expect(form_option).to_have_text("speaker (not installed)")
    assert "needs OpenCV" in (form_option.get_attribute("title") or "")

    cards = start_job(page, tmp_path)
    for i, current in ((0, "blur"), (1, "speaker")):
        select = _rows(cards.nth(i))[2].locator("select")
        sync_api.expect(select).to_have_value(current)
        sync_api.expect(select.locator('option[value="speaker"]')).to_be_disabled()
