# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Find the quantities a stored formula speaks of but is linked to nothing for.

`link_formulas` asks a model which columns a formula reads and keeps only those
that exist, so what it left out or made up disappears without a word. This reads
each definition again, by rule and without a model, and lists every quantity no
linked column, no entry it builds on and no constant accounts for, with the
columns and entries whose words come closest. Where one column is clearly the
closest and fits the data, `propose_links` offers it as an unconfirmed link.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from auto_ontology.retrieval.fetch.formula_search import words
from auto_ontology.semantic.column_profile import name_words

#: How the meaning of a link nobody checked begins.
UNCONFIRMED = "unconfirmed"

#: The share of a quantity's words an input or entry must carry to cover it.
_COVERED = 0.6
#: The share a column or entry must carry to be suggested.
_SUGGESTED = 0.5
#: A column is proposed when it scores this much, and this much above the next.
_CLEAR = 0.8
_MARGIN = 0.04
#: Words that begin with this many equal letters are forms of one word.
_SAME_START = 5
_OTHER_FORM = 0.3
_NUMBERS = ("number", "number as text")
_MAX_WORDS = 7
_MAX_SUGGESTIONS = 3

# Words that say how much of a quantity, but not which one it is.
_HOW_MUCH = frozenset(
    words(
        """number total count amount sum average value values overall current given
        per unit units each calculated measure measured data record records"""
    )
)
# Words for the form of a quantity: "operating hours" is not "operating status".
_FORM = frozenset(
    words(
        """rate rating ratio percentage level score index days day hours constant factor
        weight type status state"""
    )
)
_VAGUE = _HOW_MUCH | _FORM
_FORM_GROUPS = (
    frozenset(words("rate rating ratio percentage")),
    frozenset([*words("rating score index grade level"), "idx"]),
    frozenset(words("days hours")),
    frozenset(words("status state type")),
)
# Words of prose and mathematics around the quantities.
_PROSE = frozenset(
    words(
        """if otherwise else where when then end considered defined calculated
        computed represents indicates indicating means meaning equal equals greater
        less higher lower above below least most exceeds zero one two three plus
        minus times divided multiplied product weighted individual true false null
        not no yes only both either any same different next previous present high
        medium low max min log ln sqrt exp abs round case cases avg mean median std
        coalesce nullif similarly etc example range ranges adjusted using used
        formula scoring system conditions following made"""
    )
)

_LATEX_TEXT = re.compile(r"\\(?:text|mathrm|mathit|textbf|operatorname)\s*\{([^{}]*)\}")
_LATEX_COMMAND = re.compile(r"\\[A-Za-z]+|\\.")
_QUOTED = re.compile(r"(?<!\w)'[^']*'|\"[^\"]*\"|“[^”]*”|‘[^’]*’")
#: ``(kg)``, ``(m/s)``, ``(°C)`` after a word: a unit, not a quantity.
_UNIT = re.compile(r"(?<=\w) \((?:[A-Za-z%$€£]{1,3}|[^\s()]*[/%^°²³][^\s()]*)\)")
_SYMBOL = re.compile(
    r"\$([^$]{1,40})\$\s*(?:is|are|=|denotes|represents|stands for)\s+"
    r"(?:the\s+)?([^$.;,()]{3,80}?)(?=\s+and\s+\$|[.;,()$]|$)"
)
_SPLIT = re.compile(
    r"""[=+×÷*/^<>≤≥,;:(){}\[\]|&$\n]|\s[-−–]\s
    |\b(?:divided\ by|multiplied\ by|plus|minus|times|if|otherwise|when|while
    |where|and|or|for|with|is|are|as|to|than|exceeds|equals|has|have|over|between
    |from|by|that|which|whose)\b""",
    re.IGNORECASE | re.VERBOSE,
)
_OPERATOR = re.compile(
    r"[=+×÷*/^,;(){}]|\s[-−–]\s|\b(?:divided by|multiplied by|plus|minus|times)\b"
)
_COUNT_OF = re.compile(r"(?:total\s+)?(?:number|count)\s+of\b", re.I)
_WHERE = re.compile(r"[,.;]?\s*\b(?:where|such that|providing|indicating)\b", re.I)
_CALCULATED = re.compile(r"\b(?:calculated|computed|defined|measured) as\b", re.I)
#: The quantity right before a comparison: "leverage exceeds 5", "status = 'Open'".
_COMPARED = re.compile(
    r"""(?P<left>[\w][\w\s/%-]{2,70}?)\s*
    (?:>=|<=|≥|≤|>|<|=|\bIN\b|\bexceeds?\b|\bequals?\b
    |\b(?:is|are|of|falls?|remains?|stays?)\s+(?:at\s+least|at\s+most|above|below|over|under
      |greater|less|more|higher|lower|between|equal|either)\b
    |\b(?:above|below|greater\s+than|less\s+than|more\s+than|at\s+least|at\s+most)\s+[$€£]?\d
    |\b(?:is|are|not)\s+(?=['"“‘]))""",
    re.VERBOSE,
)


@dataclass
class Column:
    """A column or JSON key, and its whole list of values when it is short."""

    name: str
    description: str = ""
    kind: str = ""
    values: Mapping[str, int] | None = None
    #: Row numbers or names of single rows: nothing a formula calculates with.
    key: bool = False


@dataclass
class Gap:
    """A quantity of a definition that nothing linked accounts for."""

    quantity: str
    columns: list[str] = field(default_factory=list)
    entries: list[str] = field(default_factory=list)
    #: The one column, and entry, clear enough to propose as a link.
    proposed_column: str | None = None
    proposed_entry: str | None = None


@dataclass
class TextInput:
    """An input a calculation uses as a number, linked to a column of texts."""

    name: str
    column: str
    stores: list[str]
    #: The one column of numbers that fits the same words, if any.
    number_column: str | None = None


@dataclass
class FormulaReview:
    id: int
    name: str
    #: No column, and nothing it builds on: the reader gets only its text.
    linked_to_nothing: bool
    gaps: list[Gap]
    #: Inputs a calculation reads from a text column, with no rule for its texts.
    text_inputs: list[TextInput]

    def __bool__(self) -> bool:
        return bool(self.linked_to_nothing or self.gaps or self.text_inputs)


def review_formulas(
    formulas: Sequence[Mapping[str, Any]], columns: Sequence[Column]
) -> list[FormulaReview]:
    """What is left open in each of *formulas*, rows as ``fetch_formulas`` returns."""
    names = {f["position"]: f["name"] for f in formulas}
    index = [(c, _column_words(c), set(words(c.description))) for c in columns]
    by_name = {c.name.lower(): c for c in columns}
    stored = {" ".join(v.casefold().split()) for c in columns for v in c.values or ()}
    vocabulary = {
        w
        for f in formulas
        for text in (f["name"], f["description"], f["definition"])
        for w in words(text)
    }
    reviews = []
    for formula in formulas:
        built_on = [names[p] for p in formula["builds_on"] if p in names]
        parts = [_Known.of_name(n) for n in built_on]
        others = [n for n in names.values() if n not in {*built_on, formula["name"]}]
        gaps = []
        for quantity in _uncovered(
            quantities(formula["kind"], formula["definition"]),
            [_Known.of_input(i) for i in formula["inputs"]],
            parts,
            _Known.of_name(formula["name"]),
        ):
            if " ".join(quantity.casefold().split()) in stored:
                continue
            scored = _score_columns(quantity, index, formula, vocabulary)
            entries = _closest_entries(quantity, others)
            gap = Gap(
                quantity,
                [c.name for _, c in scored[:_MAX_SUGGESTIONS]],
                entries,
                _clear_column(formula["kind"], scored, _is_operand(quantity, formula)),
                next(
                    (
                        e
                        for e in entries
                        if _same_quantity(quantity, e, formula["name"])
                    ),
                    None,
                ),
            )
            # "number of late orders" with no such column is a count of rows.
            if gap.columns or not _COUNT_OF.match(quantity):
                gaps.append(gap)
        reviews.append(
            FormulaReview(
                id=formula["position"],
                name=formula["name"],
                linked_to_nothing=not formula["inputs"] and not built_on,
                gaps=gaps,
                text_inputs=_text_inputs(formula, by_name, parts, index, vocabulary),
            )
        )
    return reviews


def propose_links(
    reviews: Sequence[FormulaReview], columns: Sequence[Column]
) -> dict[str, dict[str, Any]]:
    """The unconfirmed links of *reviews*, by formula name.

    Each says so in its meaning, which is what every reader of a formula sees.
    An entry comes along only with a column, since it has no place for the mark.
    """
    by_name = {c.name: c for c in columns}
    proposed: dict[str, dict[str, Any]] = {}
    for review in reviews:
        for gap in review.gaps:
            if gap.proposed_column is None:
                continue
            meaning = f"{UNCONFIRMED}, matched by name"
            column = by_name[gap.proposed_column]
            if column.kind == "text" and column.values:
                meaning += f"; stores {', '.join(list(column.values)[:8])}"
            if gap.proposed_entry:
                meaning += f"; see {gap.proposed_entry}"
            links = proposed.setdefault(review.name, _no_links())
            links["inputs"].append(
                {"name": gap.quantity, "column": column.name, "meaning": meaning}
            )
            if gap.proposed_entry:
                links["builds_on"].append(gap.proposed_entry)
        for given in review.text_inputs:
            if given.number_column is None:
                continue
            links = proposed.setdefault(review.name, _no_links())
            links["replaces"].append({"name": given.name, "column": given.column})
            links["inputs"].append(
                {
                    "name": given.name,
                    "column": given.number_column,
                    "meaning": f"{UNCONFIRMED}, matched by name; a number, where "
                    f"{given.column} stores texts",
                }
            )
    return proposed


def _no_links() -> dict[str, Any]:
    return {"inputs": [], "builds_on": [], "replaces": []}


# -- the quantities of a definition ------------------------------------------


def quantities(kind: str, definition: str) -> list[str]:
    """The quantities *definition* speaks of, in its own words."""
    text = " ".join(_LATEX_TEXT.sub(r" { \1 } ", definition).split())
    symbols = [m[2] for m in _SYMBOL.finditer(text)]
    if "calculation" in kind:
        found = symbols or _SPLIT.split(_calculation(text))
    else:
        found = symbols + _compared(text)
    kept: dict[tuple[str, ...], str] = {}
    for phrase in found:
        phrase = _tidy(phrase)
        said = _content(phrase)
        if (
            not said
            or len(said) > _MAX_WORDS
            or not any(len(w) > 2 for w in said)
            or set(said) <= _PROSE | _VAGUE
        ):
            continue
        kept.setdefault(tuple(sorted(set(said))), phrase)
    return list(kept.values())


def _content(phrase: str) -> list[str]:
    return [w for w in words(phrase) if not w.isdigit()]


def _tidy(phrase: str) -> str:
    phrase = " ".join(phrase.replace("_", " ").split()).strip(" .'\"-–")
    return re.sub(r"^(?:the|a|an|its|their|of|in|at|on)\s+", "", phrase, flags=re.I)


def _calculation(text: str) -> str:
    """The calculating part of a definition, without the prose around it."""
    text = _UNIT.sub("", _QUOTED.sub(" , ", text))
    text = _WHERE.split(text, maxsplit=1)[0]
    if (said := _CALCULATED.search(text)) is not None:
        text = text[said.end() :]
    elif "=" in text[:80]:
        text = text.split("=", 1)[1]
    # Sentences after the calculation explain it.
    text = re.split(r"(?<=[a-z)%}])\.\s+(?=[A-Z])", text, maxsplit=1)[0]
    return _LATEX_COMMAND.sub(" , ", text)


def _compared(text: str) -> list[str]:
    """What a rule compares: the last words before each comparison."""
    text = _UNIT.sub("", _LATEX_COMMAND.sub(" ", text)).replace("{", " ")
    found = []
    for match in _COMPARED.finditer(text.replace("}", " ")):
        last = [p for p in _SPLIT.split(match["left"]) if p and p.strip()]
        if last:
            found.append(" ".join(last[-1].split()[-5:]))
    return found


# -- what accounts for them --------------------------------------------------


@dataclass
class _Known:
    """An input or entry: its words, and its name's alone."""

    said: set[str]
    name: set[str]
    abbreviation: str = ""

    @classmethod
    def of_input(cls, given: Mapping[str, str]) -> _Known:
        stored = given["column"].split(".", 1)[-1]
        said = {
            *words(given["name"]),
            *words(given.get("meaning", "")),
            *words(" ".join(name_words(stored))),
        }
        return cls(said, set(_content(given["name"])))

    @classmethod
    def of_name(cls, name: str) -> _Known:
        short = re.search(r"\(([A-Za-z][\w-]{1,11})\)\s*$", name)
        full = set(_content(re.sub(r"\([^()]*\)\s*$", "", name)))
        return cls(full, full, short[1].casefold() if short else "")

    def fit(self, quantity: str) -> float:
        """How well this accounts for *quantity*: 0 not, 3 its exact words."""
        said = set(_content(quantity))
        if said == self.name or (
            self.abbreviation and self.abbreviation in quantity.casefold().split()
        ):
            return 3.0
        # "bid" is part of the input "quantity at best bid".
        if said <= self.name or (self.name and self.name <= said):
            return 2.0
        form = said & _FORM
        if form and self.name & _FORM and not form & self.name:
            return 0.0
        telling = _telling(said)
        if (share := _share(telling, self.name)) >= _COVERED:
            return share
        return _COVERED if telling <= self.said else 0.0


def _uncovered(
    asked: list[str], inputs: list[_Known], built_on: list[_Known], own: _Known
) -> list[str]:
    """The quantities nothing accounts for.

    Each input stands for the quantity it fits best, so that a linked bid price
    does not hide that the ask price is linked to nothing.
    """
    covered = {q for q in asked if own.fit(q) == 3 or any(k.fit(q) for k in built_on)}
    for known in inputs:
        fits = {q: known.fit(q) for q in asked}
        best = max(fits.values(), default=0.0)
        covered |= {q for q, fit in fits.items() if fit and fit == best}
    return [q for q in asked if q not in covered]


def _telling(said: set[str]) -> set[str]:
    """The words of *said* that name the quantity."""
    return said - _PROSE - _VAGUE or said - _PROSE or said


def _share(wanted: set[str], given: Iterable[str]) -> float:
    given = set(given)
    return len(wanted & given) / len(wanted) if wanted else 0.0


def _column_words(column: Column) -> set[str]:
    return {w for part in column.name.split(".")[1:] for w in name_words(part)}


def _alike(word: str, given: set[str]) -> bool:
    """Whether a column's name has *word*, also cut short: ``sec`` for security."""
    return any(
        word == g
        or (len(g) >= 3 and word.startswith(g))
        or (len(word) >= 4 and g.startswith(word))
        for g in given
    )


def _score_columns(
    quantity: str,
    index: Sequence[tuple[Column, set[str], set[str]]],
    formula: Mapping[str, Any],
    vocabulary: set[str],
) -> list[tuple[float, Column]]:
    """The columns whose words come closest to *quantity*, best first."""
    said = set(_content(quantity)) - _PROSE
    telling = _telling(said)
    tables = {i["column"].split(".", 1)[0].lower() for i in formula["inputs"]}
    scored = []
    for column, name, described in index:
        leaf = set(name_words(column.name))
        hits = sum(
            max(
                _likeness(w, leaf, vocabulary),
                0.8 if w in described else 0.0,
                # Every key of "risk_profile" has "risk" in its path.
                0.6 * _alike(w, name),
            )
            for w in telling
        ) / len(telling)
        if hits < _SUGGESTED:
            continue
        extra = sum(_alike(w, name) or w in described for w in said - telling)
        if _other_form(said, leaf):
            hits -= _OTHER_FORM
        near = column.name.split(".", 1)[0].lower() in tables
        # A longer name that says more than asked is a less exact answer.
        scored.append((hits + 0.1 * extra + 0.05 * near, -len(name), column))
    scored.sort(key=lambda s: (-s[0], -s[1], s[2].name))
    return [(score, column) for score, _, column in scored]


def _clear_column(
    kind: str, scored: Sequence[tuple[float, Column]], operand: bool
) -> str | None:
    """The one column that has every telling word and fits the data, if any.

    For an *operand*, a quantity the formula calculates with, a column of
    numbers goes before one of texts such as High and Low.
    """
    fit = [
        (score, c)
        for score, c in scored
        if not c.key
        and c.kind not in ("empty", "list", "mixed")
        and not (
            "calculation" in kind
            and (c.kind == "date" or (c.kind == "text" and not c.values))
        )
    ]
    if operand:
        numbers = [(score, c) for score, c in fit if c.kind in _NUMBERS]
        if numbers and numbers[0][0] >= _CLEAR:
            fit = numbers
    if not fit or fit[0][0] < _CLEAR:
        return None
    if len(fit) > 1 and fit[0][0] - fit[1][0] < _MARGIN:
        return None
    return fit[0][1].name


def _same_quantity(quantity: str, entry: str, formula: str) -> bool:
    """Whether *entry* defines *quantity* itself.

    Not when it is a ratio or score of it, nor when it is about another subject:
    in a formula on ovens, "reliability index" is not the "Van Reliability Index".
    """
    known, said = _Known.of_name(entry), set(_content(quantity))
    if known.name & _FORM - said:
        return False
    return known.name - _FORM <= said | set(_content(formula))


def _other_form(said: set[str], name: set[str]) -> bool:
    """Whether a quantity and a column are of different forms: a percentage is
    not an index, while a rate may be stored as a percentage."""
    asked = [group for group in _FORM_GROUPS if said & group]
    name = name | set(words(" ".join(name)))
    given = [group for group in _FORM_GROUPS if name & group]
    return bool(asked and given) and not any(g in given for g in asked)


def _likeness(word: str, given: set[str], vocabulary: set[str]) -> float:
    """How far a column's name has *word*: half when what it has is cut so short
    that another word of the organization fits it too, as ``vol`` does volume."""
    if not _alike(word, given):
        return 0.0
    if any(g == word or (len(word) >= 4 and g.startswith(word)) for g in given):
        return 1.0
    cuts = [g for g in given if len(g) >= 3 and word.startswith(g)]
    clear = any(
        all(
            v[:_SAME_START] == word[:_SAME_START] for v in vocabulary if v.startswith(g)
        )
        for g in cuts
    )
    return 1.0 if clear else 0.5


def _closest_entries(quantity: str, names: Sequence[str]) -> list[str]:
    said = set(_content(quantity))
    telling = _telling(said)
    scored = []
    for name in names:
        entry = _Known.of_name(name)
        if entry.abbreviation and entry.abbreviation in quantity.casefold().split():
            scored.append((-2.0, name))
        elif (share := _share(telling, entry.name)) >= _COVERED:
            back = _share(entry.name, said)
            if back >= _SUGGESTED:
                scored.append((-(share + back) / 2, name))
    return [name for _, name in sorted(scored)[:_MAX_SUGGESTIONS]]


# -- links that do not fit the data ------------------------------------------


def _is_operand(quantity: str, formula: Mapping[str, Any]) -> bool:
    """Whether the calculation adds or multiplies *quantity*, not only tests it."""
    if "calculation" not in formula["kind"]:
        return False
    text = " ".join(_LATEX_TEXT.sub(r" { \1 } ", formula["definition"]).split())
    said = set(_content(quantity))
    return any(set(_content(p)) == said for p in _OPERATOR.split(_calculation(text)))


def _text_inputs(
    formula: Mapping[str, Any],
    columns: Mapping[str, Column],
    parts: list[_Known],
    index: Sequence[tuple[Column, set[str], set[str]]],
    vocabulary: set[str],
) -> list[TextInput]:
    """Texts used as a number, when neither the rule nor its parts give one."""
    text = formula["definition"].casefold()
    found = []
    for given in formula["inputs"]:
        column = columns.get(given["column"].lower())
        if column is None or column.kind != "text" or not column.values:
            continue
        name = given["name"]
        if not _is_operand(name, formula) or any(p.fit(name) for p in parts):
            continue
        if len(column.values) > 1 and not any(
            re.search(rf"(?<!\w){re.escape(v.casefold())}(?!\w)", text)
            for v in column.values
        ):
            numbers = [
                (score, c)
                for score, c in _score_columns(name, index, formula, vocabulary)
                if c.kind in _NUMBERS
            ]
            found.append(
                TextInput(
                    name,
                    column.name,
                    list(column.values)[:6],
                    _clear_column(formula["kind"], numbers, True),
                )
            )
    return found
