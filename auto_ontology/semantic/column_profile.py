# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What each column and JSON key stores, measured on the rows themselves.

A few samples do not show a unit, a scale or how often a value is missing. This
reads every row of a table (a random part of a very large one) and reports, for
each column and each key inside its JSON: the share that is missing, the range,
the notation of numbers stored as text, the whole list of values when it is
short, and which number columns are computed from two others. ``notes`` says in
plain words what a query on the column has to know (`semantic.value_notes`).
No model is called.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import re
from collections import Counter
from collections.abc import Collection, Iterator, Sequence
from dataclasses import asdict, dataclass, field
from decimal import Decimal
from itertools import combinations
from typing import Any

import numpy as np

from auto_ontology.connectors.base import SQLDatabase
from auto_ontology.retrieval.text_to_sql.react.jsonb_render import is_json_type
from auto_ontology.semantic import value_notes
from auto_ontology.utils.sql_identifiers import qualified_name, quoted_identifier

#: Tables with more rows than this are profiled on a random part of them.
MAX_ROWS = 100_000
#: A column with at most this many values gets all of them listed.
MAX_VALUES = 30
_TIMEOUT_S = 300.0
_CLIP = 80

_NUMBER_TEXT = re.compile(
    r"""\s*(?P<sign>[-+]?)\s*(?P<prefix>[$€£¥₺]|[A-Z]{3}\s)?\s*
    (?P<digits>[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?)
    \s*(?P<suffix>%|[°A-Za-z][A-Za-z°/%²³^0-9]{0,11})?\s*""",
    re.VERBOSE,
)
#: Texts of digits that name something: a zero in front carries meaning.
_CODE = re.compile(r"\s*0\d+\s*")
_NUMBER_SHARE = 0.9
_MAX_NOTATIONS = 6

#: Units a name can carry, by the way the stored texts write them.
_NAME_UNITS = {
    "pct": "%",
    "percent": "%",
    "percentage": "%",
    "kmh": "km/h",
    "kph": "km/h",
    "mph": "mph",
    "usd": "$",
    "eur": "€",
    "gbp": "£",
    "celsius": "°c",
    "fahrenheit": "°f",
    **{
        u: u
        for u in "mm cm km kg lb kpa hpa mpa psi bar kw kwh mw hz khz mhz kb mb gb tb".split()
    },
}
_SAME_UNIT = {"usd": "$", "eur": "€", "gbp": "£", "c": "°c", "f": "°f", "kph": "km/h"}

_MIN_RELATION_ROWS = 20
#: Stored numbers are often rounded twice, once before and once after a step.
_SLACK = 1.5
_RELATION_SHARE = 0.99
_MAX_RELATION_COLUMNS = 60


@dataclass
class ColumnProfile:
    """One column or JSON key. Shares are of the rows read."""

    name: str
    type: str
    rows: int
    missing: float
    distinct: int
    #: The stored kind: number, number as text, text, date, boolean, list, mixed.
    kind: str
    min: Any = None
    median: Any = None
    max: Any = None
    #: How numbers stored as text are written, such as ``#%`` or ``$#``, with rows.
    notations: dict[str, int] = field(default_factory=dict)
    #: Texts among numbers stored as text, such as "N/A".
    not_numbers: list[str] = field(default_factory=list)
    #: Every value with its rows, only when there are few.
    values: dict[str, int] | None = None
    notes: list[str] = field(default_factory=list)
    #: Row numbers without a hole, or texts that never repeat: names of rows.
    key: bool = False


@dataclass
class Relation:
    """``result = factor × (left operator right)`` on *share* of *rows* rows."""

    result: str
    left: str
    operator: str
    right: str
    factor: float
    rows: int
    share: float

    def __str__(self) -> str:
        scale = "" if self.factor == 1 else f"{self.factor:g} × "
        read = f"{self.left} {self.operator} {self.right}" if self.right else self.left
        body = f"({read})" if scale and self.right else read
        return f"{self.result} = {scale}{body}"


@dataclass
class TableProfile:
    table: str
    rows: int
    rows_read: int
    columns: list[ColumnProfile]
    relations: list[Relation]

    def as_dict(self) -> dict[str, Any]:
        found = asdict(self)
        found["relations"] = [
            {"formula": str(r), "rows": r.rows, "share": r.share}
            for r in self.relations
        ]
        return found


def profile_table(
    connector: SQLDatabase,
    table: dict[str, Any],
    max_rows: int = MAX_ROWS,
    withheld: Collection[str] = (),
) -> TableProfile:
    """Profile *table*, shaped as ``fetch_tables_by_ids`` returns it.

    The columns named in *withheld* (tagged ``PII``) are never selected.
    """
    dialect = getattr(connector, "dialect", None) or "postgres"
    source = qualified_name(table.get("schema_name"), table["name"], dialect=dialect)
    count = f"SELECT COUNT(*) AS n FROM {source}"
    total = int(
        connector.execute(count, timeout_s=_TIMEOUT_S, read_only=True).iloc[0, 0]
    )
    columns = [c for c in table["columns"] if c["name"] not in withheld]
    if not columns:
        return TableProfile(table["name"], total, 0, [], [])
    selected = "*"
    if withheld:
        selected = ", ".join(quoted_identifier(c["name"], dialect) for c in columns)
    query = f"SELECT {selected} FROM {source}"
    if total > max_rows:
        # Other engines spell sampling differently; their first rows must do.
        query += (
            f" TABLESAMPLE BERNOULLI ({100 * max_rows / total:.6f})"
            if dialect == "postgres"
            else f" LIMIT {max_rows}"
        )
    frame = connector.execute(query, timeout_s=_TIMEOUT_S, read_only=True)
    by_name = {str(c).lower(): i for i, c in enumerate(frame.columns)}
    profiles: list[ColumnProfile] = []
    numbers: dict[str, list[float | None]] = {}
    short: dict[str, list[Any]] = {}
    for column in columns:
        position = by_name.get(column["name"].lower())
        if position is None:
            continue
        name = f"{table['name']}.{column['name']}"
        stored = [_present(v) for v in frame.iloc[:, position].tolist()]
        data_type = column.get("data_type") or ""
        entries = flatten(name, stored) if is_json_type(data_type) else {name: stored}
        for entry, values in entries.items():
            found, read = profile_values(
                entry, "json key" if entry != name else data_type, values
            )
            profiles.append(found)
            if found.kind == "empty" and len(frame) == total > 0:
                found.notes.append(value_notes.NO_VALUE)
            if found.values is not None:
                short[entry] = values
            if read is not None:
                numbers[entry] = read
    by_entry = {p.name: p for p in profiles}
    for entry, note in value_notes.code_notes(short).items():
        by_entry[entry].notes.append(note)
    return TableProfile(
        table["name"], total, len(frame), profiles, find_relations(numbers)
    )


# -- values ------------------------------------------------------------------


def _present(value: Any) -> Any:
    """*value*, or ``None`` when the database stores nothing."""
    try:
        return None if value is None or value != value else value
    except (TypeError, ValueError, ArithmeticError):
        return value


def _leaves(value: Any, prefix: str) -> Iterator[tuple[str, Any]]:
    if isinstance(value, dict):
        for key, inner in value.items():
            yield from _leaves(inner, f"{prefix}.{key}")
    else:
        yield prefix, value


def flatten(name: str, stored: Sequence[Any]) -> dict[str, list[Any]]:
    """The values of each key path of a JSON column, ``None`` where a row lacks it."""
    found: dict[str, list[Any]] = {}
    for row, value in enumerate(stored):
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except ValueError:
                pass
        for path, leaf in _leaves(value, name):
            if path == name and leaf is None:
                continue
            found.setdefault(path, [None] * len(stored))[row] = _present(leaf)
    return found or {name: list(stored)}


def as_number(text: str) -> tuple[float, str] | None:
    """The number *text* writes and how it writes it: ``"$1,200"`` → 1200, ``$#``."""
    match = _NUMBER_TEXT.fullmatch(text)
    if match is None or _CODE.fullmatch(text):
        return None
    number = float(match["digits"].replace(",", ""))
    if match["sign"] == "-":
        number = -number
    if not math.isfinite(number):
        return None
    notation = f"{(match['prefix'] or '').strip()}#{match['suffix'] or ''}"
    return number, notation


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float, Decimal, np.number)) and not isinstance(
        value, (bool, np.bool_)
    )


def profile_values(
    name: str, data_type: str, stored: Sequence[Any]
) -> tuple[ColumnProfile, list[float | None] | None]:
    """The profile of *stored*, and its numbers by row when it stores numbers."""
    filled = [v for v in stored if v is not None]
    blank = sum(isinstance(v, str) and not v.strip() for v in filled)
    counts = Counter(_shown(v) for v in filled)
    profile = ColumnProfile(
        name=name,
        type=data_type,
        rows=len(stored),
        missing=round(1 - len(filled) / len(stored), 4) if stored else 0.0,
        distinct=len(counts),
        kind="empty",
    )
    if not filled:
        return profile, None
    if len(counts) <= MAX_VALUES and len(counts) < max(2, len(filled)):
        profile.values = {v[:_CLIP]: n for v, n in counts.most_common()}
    if blank:
        profile.notes.append(f"{blank} rows store an empty text")

    once = len(counts) == len(filled) > 5
    if all(_is_number(v) for v in filled):
        profile.kind = "number"
        numbers = [None if v is None else float(v) for v in stored]
    elif all(isinstance(v, str) for v in filled):
        numbers = _read_texts(profile, stored)
        profile.key = once and profile.kind == "text"
    else:
        numbers = None
        if all(isinstance(v, (bool, np.bool_)) for v in filled):
            profile.kind = "boolean"
        elif all(isinstance(v, (dt.date, dt.time)) for v in filled):
            profile.kind = "date"
            try:
                profile.min, profile.max = str(min(filled)), str(max(filled))
            except TypeError:  # with and without a time zone
                pass
        elif all(isinstance(v, (list, tuple)) for v in filled):
            profile.kind = "list"
        else:
            profile.kind = "mixed"
            types = Counter(type(v).__name__ for v in filled)
            profile.notes.append(
                "stores several types: "
                + ", ".join(f"{t} ({n})" for t, n in types.most_common())
            )
    if numbers is None:
        return profile, None
    known = sorted(v for v in numbers if v is not None)
    if once and profile.kind == "number":
        whole = all(v == int(v) for v in known)
        profile.key = whole and known[-1] - known[0] == len(known) - 1
    middle = len(known) // 2
    profile.min, profile.max = _plain(known[0]), _plain(known[-1])
    profile.median = _plain(
        known[middle] if len(known) % 2 else (known[middle - 1] + known[middle]) / 2
    )
    if 0 <= known[0] and known[-1] <= 1 and len(set(known)) > 2:
        named = value_notes.PERCENT_NAMES & set(name_words(name))
        percent = profile.kind == "number" and named
        profile.notes.append(
            value_notes.SHARE if percent else "every value is between 0 and 1"
        )
    if note := value_notes.placeholder_number(known):
        profile.notes.append(note)
    return profile, numbers


def _read_texts(
    profile: ColumnProfile, stored: Sequence[Any]
) -> list[float | None] | None:
    """Fill in a text column; its numbers when nearly all its texts are numbers."""
    read = [as_number(v) if isinstance(v, str) else None for v in stored]
    notations = Counter(r[1] for r in read if r is not None)
    texts = sum(isinstance(v, str) and bool(v.strip()) for v in stored)
    known = sum(notations.values())
    # "7A" and "12B" are codes: a unit is one of a few, each on many rows.
    units = [n for n in notations if n != "#"]
    if (
        not known
        or known < _NUMBER_SHARE * texts
        or len(notations) > _MAX_NOTATIONS
        or (units and known < 5 * len(units))
    ):
        profile.kind = "text"
        written = Counter(v.strip() for v in stored if isinstance(v, str))
        if note := value_notes.missing_texts(written):
            profile.notes.append(note)
        return None
    profile.kind = "number as text"
    profile.notations = dict(notations.most_common())
    others = Counter(
        v.strip()
        for v, r in zip(stored, read, strict=True)
        if isinstance(v, str) and r is None and v.strip()
    )
    profile.not_numbers = [t[:_CLIP] for t, _ in others.most_common(5)]
    examples = {
        r[1]: v.strip() for v, r in zip(stored, read, strict=True) if r is not None
    }
    # Plain digits show in the samples, and are often ids that nobody adds up.
    if set(notations) != {"#"}:
        profile.notes.append(value_notes.numbers_as_text(examples, profile.notations))
    if others:
        profile.notes.append(value_notes.not_numbers(others))
    named = next(
        (_NAME_UNITS[w] for w in name_words(profile.name) if w in _NAME_UNITS), None
    )
    units = [n.replace("#", "").lower() for n in notations]
    other = [u for u in units if u and _SAME_UNIT.get(u, u) != named]
    if named and other:
        profile.notes.append(
            f"the name says {named} but the texts are written in {', '.join(other)}"
        )
    return [None if r is None else r[0] for r in read]


def name_words(name: str) -> list[str]:
    """The words of the last part of *name*: ``t.netSpeed_kmh`` → net, speed, kmh."""
    last = name.rsplit(".", 1)[-1]
    split = re.sub(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", last)
    return [w.lower() for w in re.findall(r"[A-Za-z]+", split)]


def _shown(value: Any) -> str:
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False, default=str, sort_keys=True)
    return str(value)


def _plain(number: float) -> int | float:
    return int(number) if number == int(number) else float(f"{number:.6g}")


# -- relations ---------------------------------------------------------------


@dataclass
class _Series:
    name: str
    values: np.ndarray
    #: The most a stored value can differ from the exact one it was rounded from.
    error: np.ndarray
    #: Whole numbers that never repeat, as row numbers are.
    key: bool


def _series(name: str, values: Sequence[float | None]) -> _Series | None:
    array = np.array([math.nan if v is None else v for v in values], dtype=float)
    known = array[~np.isnan(array)]
    if len(known) < _MIN_RELATION_ROWS or len(np.unique(known)) < 5:
        return None
    exact = bool(np.all(known == np.round(known)))
    key = exact and len(np.unique(known)) == len(known)
    digits = 0 if exact else max(_decimals(v) for v in known[:2000])
    rounding = 0.0 if exact else 0.5 * 10.0**-digits
    return _Series(name, array, rounding + np.abs(array) * 1e-9, key)


def _decimals(value: float) -> int:
    return max(0, -int(Decimal(repr(float(value))).normalize().as_tuple().exponent))


def find_relations(numbers: dict[str, list[float | None]]) -> list[Relation]:
    """Number columns that equal a sum, product or multiple of others of their row.

    A match has to hold as closely as the stored decimals allow, on nearly every
    row, so that two prices close to each other do not pass for a formula.
    """
    series = [s for n, v in numbers.items() if (s := _series(n, v)) is not None]
    series = series[:_MAX_RELATION_COLUMNS]
    found: list[Relation] = []
    copies: set[str] = set()
    with np.errstate(all="ignore"):
        for a, b in combinations(series, 2):
            if a.name in copies or b.name in copies:
                continue
            if relation := _multiple(b, a):
                copies.add(b.name)
                # Row numbers that run in step are keys, not a calculation.
                if not (a.key and b.key):
                    found.append(relation)
        kept = [s for s in series if s.name not in copies]
        for trio in combinations(kept, 3):
            for i in range(3):
                result = trio[i]
                left, right = (s for j, s in enumerate(trio) if j != i)
                if relation := _sum(result, left, right) or _product(
                    result, left, right
                ):
                    found.append(relation)
                    break
    return found


def _holds(
    result: _Series, expected: np.ndarray, error: np.ndarray
) -> tuple[int, float] | None:
    """Rows compared and the share that agree, when that is proof enough."""
    both = ~np.isnan(result.values) & np.isfinite(expected)
    rows = int(both.sum())
    if rows < _MIN_RELATION_ROWS:
        return None
    actual = result.values[both]
    allowed = (result.error + error)[both] * _SLACK
    share = float(np.mean(np.abs(actual - expected[both]) <= allowed))
    # A tolerance as wide as the values themselves would accept anything.
    if share < _RELATION_SHARE or np.median(allowed) > 0.02 * np.std(actual):
        return None
    return rows, round(share, 4)


def _factor(result: _Series, base: np.ndarray, error: np.ndarray) -> float | None:
    """The constant between *result* and *base*, read where rounding matters least."""
    both = ~np.isnan(result.values) & np.isfinite(base) & (base != 0)
    if both.sum() < _MIN_RELATION_ROWS or not np.any(result.values[both]):
        return None
    ratio = result.values[both] / base[both]
    noise = result.error[both] / np.abs(base[both]) + np.abs(ratio) * error[
        both
    ] / np.abs(base[both])
    if not np.any(noise > 0):
        return None
    clear = noise <= np.quantile(noise, 0.25)
    factor = float(np.median(ratio[clear]))
    if factor == 0:
        return None
    for digits in (1, 2, 3):
        rounded = float(f"{factor:.{digits}g}")
        if abs(rounded - factor) <= max(float(np.median(noise[clear])), 1e-9):
            return rounded
    return None


def _multiple(result: _Series, base: _Series) -> Relation | None:
    factor = _factor(result, base.values, base.error)
    if factor is None:
        return None
    held = _holds(result, factor * base.values, abs(factor) * base.error)
    return held and Relation(result.name, base.name, "", "", factor, *held)


def _sum(result: _Series, left: _Series, right: _Series) -> Relation | None:
    error = left.error + right.error
    held = _holds(result, left.values + right.values, error)
    # Without this a term too small to see would "add up" with anything.
    if held is None or _adds_nothing(left, error) or _adds_nothing(right, error):
        return None
    return Relation(result.name, left.name, "+", right.name, 1, *held)


def _adds_nothing(term: _Series, error: np.ndarray) -> bool:
    known = ~np.isnan(term.values)
    return bool(np.median(np.abs(term.values[known])) <= 3 * np.median(error[known]))


def _product(result: _Series, left: _Series, right: _Series) -> Relation | None:
    base = left.values * right.values
    error = np.abs(left.values) * right.error + np.abs(right.values) * left.error
    factor = _factor(result, base, error)
    if factor is None:
        return None
    held = _holds(result, factor * base, abs(factor) * error)
    return held and Relation(result.name, left.name, "×", right.name, factor, *held)
