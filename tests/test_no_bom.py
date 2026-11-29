"""No source or text file in the repo starts with a UTF-8 byte order mark.

Editors on Windows (and PowerShell 5's Set-Content) add one silently. Python doesn't mind, but it
shows up as a stray character in sed/head output and on line 1 of diffs. Checks the files that
ship or get edited by hand; generated and cache folders are skipped.
"""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SUFFIXES = {".py", ".md", ".yml", ".yaml", ".toml", ".json", ".txt", ".cfg", ".ini", ".ps1", ".sh"}
SKIP = {".git", ".venv", "venv", ".mypy_cache", ".pytest_cache", ".ruff_cache", "__pycache__", "build", "dist",
        "node_modules"}
BOM = b"\xef\xbb\xbf"


def text_files() -> list[Path]:
    found = []
    for path in ROOT.rglob("*"):
        rel = path.relative_to(ROOT)
        if any(part in SKIP or part.endswith(".egg-info") for part in rel.parts):
            continue
        if path.is_file() and (path.suffix in SUFFIXES or path.name in {"Dockerfile", ".gitattributes"}):
            found.append(path)
    return found


def test_finds_the_files_it_should_check():
    names = {p.relative_to(ROOT).as_posix() for p in text_files()}
    # a sanity check on the walk itself, so an empty list can't pass the real test
    assert {"pyproject.toml", "README.md", "src/clipwright/pipeline.py", ".github/workflows/ci.yml"} <= names


@pytest.mark.parametrize("path", text_files(), ids=lambda p: p.relative_to(ROOT).as_posix())
def test_no_byte_order_mark(path: Path):
    with path.open("rb") as f:
        assert f.read(3) != BOM, f"{path.relative_to(ROOT)} starts with a UTF-8 BOM, save it as plain UTF-8"
