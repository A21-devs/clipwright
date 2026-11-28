"""--keywords: find where given words or phrases are said in the transcript.

Matching is on whole words, ignoring case and punctuation, so "no way" matches whisper's
"No," + "way!" but "win" doesn't match "window" or "wins". A phrase can span words that whisper
split differently ("no-scope" in the transcript matches the keyword "no scope" and the other way
round), because both sides are broken into the same tokens.
"""

from __future__ import annotations

import re

from .transcribe import Word

Hit = tuple[float, str]  # (time the phrase starts, the phrase as normalised)

# anything that isn't a letter, digit or an apostrophe inside a word splits tokens
_SPLIT = re.compile(r"[^\w']+|_")


def tokens(text: str) -> list[str]:
    # whisper sometimes writes a curly apostrophe (can’t), people type a straight one
    text = text.lower().replace("’", "'")
    return [t.strip("'") for t in _SPLIT.split(text) if t.strip("'")]


def parse(text: str) -> list[str]:
    """Comma separated keywords to normalised phrases, without duplicates or empty entries."""
    return parse_list(text.split(","))


def parse_list(items: list[str]) -> list[str]:
    """Each item is one phrase (commas in it don't split it), normalised and deduped."""
    out: list[str] = []
    for item in items:
        phrase = " ".join(tokens(item))
        if phrase and phrase not in out:
            out.append(phrase)
    return out


def find(words: list[Word], phrases: list[str]) -> list[Hit]:
    """Every place a phrase is said, by the start time of its first word, in time order.

    Overlapping matches of different phrases all count ("no way" and "way" both hit on "no way")."""
    flat: list[tuple[str, float]] = []  # (token, start of the word it came from)
    for w in words:
        flat.extend((t, w.start) for t in tokens(w.text))
    seqs = [(p, p.split(" ")) for p in phrases]
    hits: list[Hit] = []
    for i in range(len(flat)):
        for phrase, seq in seqs:
            if i + len(seq) <= len(flat) and all(flat[i + k][0] == s for k, s in enumerate(seq)):
                hits.append((flat[i][1], phrase))
    return sorted(hits)
