"""Quote matching for the imozuru mode: is a quote really in the saved
original, at the line it claims?

The functions ``norm``, ``verify``, ``_in_order`` and ``_after_minus`` and
the constants they use are ported from ``skills/imozuru/scripts/report.py``
of the imozuru skill (https://github.com/MaryCache/imozuru). Changes made
here: comments and docstrings translated to English, ``verify`` returns
the same tuple but the HTML-only context length is kept as a constant of
this module; the matching rules are unchanged.

The ported portion is used under the MIT License:

    MIT License

    Copyright (c) 2026 MaryCache

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

See also ``deep_research_tool/THIRD_PARTY_NOTICES.md``.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path, PureWindowsPath
from typing import List, Tuple

# Lines of context returned around a quote (for a reader who wants to see
# the flow the quote was cut from).
CONTEXT_LINES = 6

# Characters treated as a minus sign. PDFs use U+2212, Japanese text the
# full-width U+FF0D, typeset English an en dash (U+2013).
MINUS = ("-", "−", "－", "–")
# Start of a signed number. A lone "." is not a number (the ".NET" of
# "- .NET 8" must not be read as following a minus sign).
SIGNED_NUMBER = re.compile(r"[.．]?\d")
# When one of these characters directly precedes the minus, it is a hyphen
# inside a word or a range (COVID-19, 18-65, 50%–60%). Kana and kanji are
# left out on purpose so that "気温は－5度" keeps its sign. Accented Latin,
# Greek and Cyrillic letters count as word characters; the multiplication
# and division signs (U+00D7, U+00F7) do not.
WORD_CHAR = re.compile(
    r"[A-Za-z0-9０-９Ａ-Ｚａ-ｚ%％°À-ÖØ-öø-ɏ"
    r"Ḁ-ỿͰ-ϿЀ-ӿ]")


def norm(s: str) -> str:
    """Normalise whitespace, line breaks and list bullets for matching
    without changing the meaning of any character.

    A leading "- " followed by a number is kept: it may be a minus sign.
    NFC (not NFKC) is applied first: decomposed accents must match their
    composed form, but full-width / half-width or superscript digits must
    stay different characters."""
    s = unicodedata.normalize("NFC", s)
    s = re.sub(r"(?m)^\s*(?:\*|-(?!\s*[.．]?\d))\s+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def verify(src_dir: Path, q: dict) -> Tuple[bool, List[str], int, int]:
    """Is the quote ``q["text"]`` in ``src_dir / q["file"]`` at ``q["line"]``
    (optionally up to ``q["end"]``), allowing two lines either side?

    Returns ``(ok, context_lines, first_context_line, last_context_line)``.
    A file outside ``src_dir``, an absolute path, a missing file or a line
    outside the file all give ``(False, [], 0, 0)``."""
    try:
        name = q["file"]
        relative = Path(name)
        if relative.is_absolute() or PureWindowsPath(name).is_absolute() or ".." in relative.parts:
            return False, [], 0, 0
        root = src_dir.resolve()
        topic = src_dir.parent.resolve()
        path = (src_dir / relative).resolve()
    except (OSError, RuntimeError, ValueError, TypeError, KeyError):
        return False, [], 0, 0
    if root == topic or not root.is_relative_to(topic):
        return False, [], 0, 0
    if not path.is_relative_to(root) or not path.is_file():
        return False, [], 0, 0
    # splitlines() also breaks on form feeds, which shifts line numbers
    # against grep / sed: count newlines only.
    lines = path.read_text(encoding="utf-8", errors="replace").split("\n")
    # Line 0, negative lines or an end before the start would be pulled to
    # the head of the file by the two-line allowance and pass as "verified"
    # for a line nobody pointed at: accept lines inside the file only.
    first = q.get("line")
    last = first if q.get("end") is None else q["end"]
    if not all(type(n) is int for n in (first, last)) or not 1 <= first <= last <= len(lines):
        return False, [], 0, 0
    text = q.get("text")
    if not isinstance(text, str):
        return False, [], 0, 0
    start = max(1, first - 2)
    end = min(len(lines), last + 2)
    # Joining with spaces first strips only the first line's bullet. For
    # Markdown sources the window is also matched with every line's bullet
    # stripped (a quote that spans list items). norm() never strips a
    # "- " in front of a number and _in_order() refuses a quote that
    # starts right after a minus sign, so a dropped sign cannot pass.
    window = lines[start - 1:end]
    regions = [norm(" ".join(window))]
    if path.suffix.lower() == ".md":
        regions.append(norm("\n".join(window)))
    # Two-column PDFs mix both columns into one line; a quote split with
    # "…" is matched piece by piece, in order.
    pieces = [norm(p) for p in text.split("…") if norm(p)]
    ok = bool(pieces) and any(_in_order(pieces, region) for region in regions)
    c0 = max(1, first - CONTEXT_LINES)
    c1 = min(len(lines), last + CONTEXT_LINES)
    return ok, lines[c0 - 1:c1], c0, c1


def _in_order(pieces: List[str], region: str) -> bool:
    """Does every piece occur in ``region`` after the previous one?
    A piece that starts with a number is not counted at a position right
    after a minus sign ("5 mg" must not match inside "- 5 mg")."""
    signed = [bool(SIGNED_NUMBER.match(p)) for p in pieces]
    pos = 0
    for piece, number in zip(pieces, signed):
        at = region.find(piece, pos)
        while at >= 0 and number and _after_minus(region, at):
            at = region.find(piece, at + 1)
        if at < 0:
            return False
        pos = at + len(piece)
    return True


def _after_minus(region: str, at: int) -> bool:
    """Is the character before ``at`` (spaces skipped) a minus sign?
    A hyphen right after a word character belongs to the word."""
    head = region[:at].rstrip()
    if not head.endswith(MINUS):
        return False
    # An en dash with a space after it is a range (2019 – 2020) or a
    # parenthetical dash; a minus en dash touches the number (–0.5).
    # A hyphen counts as a minus even with a space ("- 5 mg").
    if head.endswith("–") and len(head) != at:
        return False
    return not WORD_CHAR.fullmatch(head[-2:-1] or " ")
