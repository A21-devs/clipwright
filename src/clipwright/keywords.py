"""--keywords: find where given words or phrases are said in the transcript.

Matching is on whole words, ignoring case and punctuation, so "no way" matches whisper's
"No," + "way!" but "win" doesn't match "window" or "wins". A phrase can span words that whisper
split differently ("no-scope" in the transcript matches the keyword "no scope" and the other way
round), because both sides are broken into the same tokens.

A keyword word ending in `*` matches any transcript word starting with it, so "win*" finds "wins"
and "winning" (and "window": it's a plain prefix, no stemming). It's opt-in per word and works
inside a phrase ("no way*"). A `*` on its own, or in the middle of a word, is just a separator.
"""

from __future__ import annotations

import re

from .transcribe import Word

Hit = tuple[float, str]  # (time the phrase starts, the phrase as normalised)

# anything that isn't a letter, digit or an apostrophe inside a word splits tokens
_SPLIT = re.compile(r"[^\w']+|_")
# a keyword word: same characters as a token, plus an optional `*` right after it (not followed by
# more of the word, so "wi*n" is two words like it was before `*` meant anything)
_KEY_WORD = re.compile(r"((?:[^\W_]|')+)(\*(?![\w']))?")
PREFIX = "*"


def _normalise(text: str) -> str:
    # whisper sometimes writes a curly apostrophe (can’t), people type a straight one
    return text.lower().replace("’", "'")


def tokens(text: str) -> list[str]:
    return [t.strip("'") for t in _SPLIT.split(_normalise(text)) if t.strip("'")]


def keyword_tokens(text: str) -> list[str]:
    """tokens() for a keyword: the same words, but one typed with a trailing `*` keeps it."""
    out: list[str] = []
    for m in _KEY_WORD.finditer(_normalise(text)):
        word = m.group(1).strip("'")
        if word:
            out.append(word + (PREFIX if m.group(2) else ""))
    return out


def parse(text: str) -> list[str]:
    """Comma separated keywords to normalised phrases, without duplicates or empty entries."""
    return parse_list(text.split(","))


def parse_list(items: list[str]) -> list[str]:
    """Each item is one phrase (commas in it don't split it), normalised and deduped."""
    out: list[str] = []
    for item in items:
        phrase = " ".join(keyword_tokens(item))
        if phrase and phrase not in out:
            out.append(phrase)
    return out


def find(words: list[Word], phrases: list[str]) -> list[Hit]:
    """Every place a phrase is said, by the start time of its first word, in time order.

    Overlapping matches of different phrases all count ("no way" and "way" both hit on "no way").
    A phrase word ending in `*` matches transcript words that start with the rest of it."""
    flat: list[tuple[str, float]] = []  # (token, start of the word it came from)
    for w in words:
        flat.extend((t, w.start) for t in tokens(w.text))
    seqs = [(p, p.split(" ")) for p in phrases]
    hits: list[Hit] = []
    for i in range(len(flat)):
        for phrase, seq in seqs:
            if i + len(seq) <= len(flat) and all(_matches(flat[i + k][0], s) for k, s in enumerate(seq)):
                hits.append((flat[i][1], phrase))
    return sorted(hits)


def _matches(said: str, word: str) -> bool:
    if word.endswith(PREFIX):
        return said.startswith(word[:-1])
    return said == word
