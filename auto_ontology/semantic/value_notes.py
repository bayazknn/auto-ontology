# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a query has to know about a column's values, in short sentences.

`semantic.column_profile` measures the rows and asks this module how to say what
it found: how numbers are written as text, which values stand for a missing one,
what a code means. A note states only what the rows show. What a name already
says, such as the unit in ``depth_m``, gets none.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

NO_VALUE = "no row has a value"
SHARE = "a share from 0 to 1, not a percentage from 0 to 100"
PERCENT_NAMES = {"pct", "percent", "percentage"}

#: Texts that stand for a missing value in any column.
_MISSING = {
    "n/a", "na", "n.a.", "null", "nan", "nil", "-", "--", "?", "unknown",
    "not recorded", "not provided", "undefined", "unspecified", "tbd",
}  # fmt: skip
#: Texts that are an answer in many columns: "Missing" of an emergency plan,
#: "Not applicable" of a warranty, "None" of allergies. Only among values that
#: otherwise hold numbers do they stand for a gap.
_MISSING_AMONG_NUMBERS = _MISSING | {
    "missing", "none", "not available", "not applicable",
}  # fmt: skip
_NEGATION = re.compile(r"^(?:not |un)")

_LOW = {-1.0, -9.0, -99.0, -999.0, -9999.0, -99999.0}
_HIGH = {999.0, 9999.0, 99999.0, 999999.0}
#: Fewer other values, and the number is more likely a code with a meaning.
_MIN_OTHERS = 10
_MIN_ROWS = 3

_MAX_CODES = 12
#: Words of a name that say "code" or "label" and not what the column is about.
_ROLE_WORDS = {
    "code", "cd", "id", "key", "num", "no", "abbr", "short", "flag",
    "name", "label", "desc", "description", "text", "title", "long", "full",
}  # fmt: skip
_ANSWERS = {"Y", "N", "T", "F", "YES", "NO", "TRUE", "FALSE"}


def _quoted(counts: Mapping[str, int], limit: int = 5) -> str:
    shown = [f'"{t[:40]}" ({n})' for t, n in Counter(counts).most_common(limit)]
    return ", ".join(shown)


def numbers_as_text(examples: Mapping[str, str], rows: Mapping[str, int]) -> str:
    """How the numbers of a text column are written: a stored text of each way."""
    ways = ", ".join(f'"{examples[n][:40]}" ({rows[n]} rows)' for n in rows)
    several = " in more than one way" if len(rows) > 1 else ""
    return f"numbers stored as text{several}, like {ways}"


def not_numbers(others: Mapping[str, int]) -> str:
    return f"rows with a text and no number: {_quoted(others)}"


def missing_texts(written: Mapping[str, int]) -> str | None:
    """The texts of a column that probably stand for a missing value.

    Spellings that differ in case and spaces are one text. One whose opposite is
    a value too ("Unknown" beside "Known") is a state and not a gap.
    """
    spellings: dict[str, Counter[str]] = {}
    for text, rows in written.items():
        if plain := " ".join(text.split()).lower():
            spellings.setdefault(plain, Counter())[text] += rows
    others = spellings.keys() - _MISSING_AMONG_NUMBERS
    if not others:
        return None
    numeric = all(re.search(r"\d", text) for text in others)
    gaps = _MISSING_AMONG_NUMBERS if numeric else _MISSING
    found = {
        seen.most_common(1)[0][0]: seen.total()
        for plain, seen in spellings.items()
        if plain in gaps
        and not (_NEGATION.match(plain) and _NEGATION.sub("", plain) in spellings)
    }
    if not found:
        return None
    vary = any(len(spellings[" ".join(t.split()).lower()]) > 1 for t in found)
    return f"probably a missing value: {_quoted(found)}" + (
        ", case and spaces vary" if vary else ""
    )


def placeholder_number(known: Sequence[float]) -> str | None:
    """A number far off all others that probably stands for a missing value.

    *known* is sorted. Only a column of measurements counts: where few numbers
    are stored, -1 can be a code of its own, such as reverse gear.
    """
    for end, codes in ((known[0], _LOW), (known[-1], _HIGH)):
        if end not in codes:
            continue
        others = [v for v in known if v != end]
        rows = len(known) - len(others)
        if rows < _MIN_ROWS or len(set(others)) < _MIN_OTHERS:
            continue
        if others[0] >= 0 if end < 0 else others[-1] * 5 < end:
            return f"probably a missing value: {end:g} ({rows} rows)"
    return None


def code_notes(short: Mapping[str, Sequence[Any]]) -> dict[str, str]:
    """What the codes of a column stand for, read from a column beside it.

    *short* is the values by row of each column with few values. ``status_code``
    is explained by ``status_name`` when their names share what they are about
    and each code goes with one text and each text with one code.
    """
    from auto_ontology.semantic.column_profile import name_words

    about = {n: set(name_words(n)) - _ROLE_WORDS for n in short}
    found: dict[str, str] = {}
    for name, values in short.items():
        if not about[name] or not _are_codes(values):
            continue
        for other, texts in short.items():
            if other == name or about[other] != about[name]:
                continue
            pairs = {(str(c), t) for c, t in zip(values, texts) if c is not None and t}
            if (
                len(pairs) < 2
                or not all(
                    isinstance(t, str) and re.search("[a-z]", t) for _, t in pairs
                )
                or len({c for c, _ in pairs}) < len(pairs)
                or len({t for _, t in pairs}) < len(pairs)
            ):
                continue
            listed = sorted(pairs)[:_MAX_CODES]
            more = ", …" if len(pairs) > _MAX_CODES else ""
            stands = ", ".join(f"{c} = {t[:40]}" for c, t in listed)
            found[name] = f"codes, by `{other.rsplit('.', 1)[-1]}`: {stands}{more}"
            break
    return found


def _are_codes(values: Sequence[Any]) -> bool:
    known = {v for v in values if v is not None and not isinstance(v, (list, dict))}
    if len(known) < 2 or any(isinstance(v, bool) for v in known):
        return False
    texts = {str(v).strip() for v in known}
    if {t.upper() for t in texts} <= _ANSWERS:
        return False
    return all(re.fullmatch(r"[A-Z0-9_.+-]{1,8}", t) for t in texts)
