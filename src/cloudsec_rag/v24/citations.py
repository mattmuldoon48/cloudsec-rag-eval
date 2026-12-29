"""Structural checks for short, line-oriented answers with numbered citations."""

from __future__ import annotations

import re

_ABSTAIN = re.compile(r"insufficient\s+evidence\s*[.!?…,:;]*", re.IGNORECASE)
# Match a standalone group such as [2][3]. Exclude array indices, nested
# brackets, escaped text and Markdown links. Bound integer parsing on bad input.
_GROUP = re.compile(r"(?:^|(?<=[\s.,;:!?(-]))(?:\[(?:0|[1-9][0-9]{0,8})\])+(?=$|[\s.,;:!?)])")
_NUMBER = re.compile(r"[0-9]+")
_TERM = re.compile(r"[^\W_]")
_LIST_PREFIX = re.compile(r"^\s*(?:[-*•]|[0-9]+[.)])\s+")


def inspect_answer(text: str, count: int = 5) -> dict:
    """Require a valid packet citation on each substantive line.

    This checks syntax and range only. It cannot detect unsupported claims,
    multiple claims sharing one line, or citations to irrelevant passages.
    The uncited list includes lines with only out-of-range references.
    """
    if type(count) is not int or count < 0:
        raise ValueError("Expected a nonnegative number of notes")
    text = text.strip()
    abstained = not text or bool(_ABSTAIN.fullmatch(text))
    cited, invalid = set(), set()
    uncited = []
    malformed = False
    if not abstained:
        for raw in text.splitlines():
            line = raw.strip()
            if not line:
                continue
            numbers = {int(n) for group in _GROUP.findall(line) for n in _NUMBER.findall(group)}
            valid = {n for n in numbers if 1 <= n <= count}
            cited.update(valid)
            invalid.update(numbers - valid)
            body = _GROUP.sub(" ", _LIST_PREFIX.sub("", line)).strip()
            has_term = bool(_TERM.search(body))
            if "[" in body or "]" in body or not has_term or _ABSTAIN.fullmatch(body):
                malformed = True
            if has_term and not valid:
                uncited.append(line)
    return {
        "valid": bool(cited) and not (abstained or invalid or uncited or malformed),
        "abstained": abstained,
        "cited": sorted(cited),
        "invalid": sorted(invalid),
        "uncited": uncited,
        "malformed": malformed,
    }
