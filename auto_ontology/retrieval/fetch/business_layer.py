# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Which formulas and agreed values of a database concern one question.

The layer stands next to the request's external_knowledge and the catalog. A
formula says which columns its definition reads; a value dictionary says which
stored texts mean the same, and the spelling to show. Both are built by
:mod:`auto_ontology.retrieval.fetch.business_layer_build`.
"""

from __future__ import annotations

import json
import logging
import os
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from auto_ontology.dal.business_layer import fetch_formulas, fetch_value_dictionaries
from auto_ontology.retrieval.fetch import formula_search
from auto_ontology.retrieval.fetch.contract import (
    BusinessLayer,
    ColumnValue,
    FetchFilter,
    FetchTable,
    Formula,
    FormulaInput,
    KnowledgeEntry,
    ValueDictionary,
)

logger = logging.getLogger(__name__)

_WORD = re.compile(r"\w+")
_ABBREVIATION = re.compile(r"\s*\([^()]*\)\s*$")
#: A value this many columns store says nothing about which one is meant.
_COMMON = 3
_MIN_VALUE = 4


def tidy(text: str) -> str:
    """*text* in lower case with single spaces: how texts are compared here."""
    return " ".join(text.split()).casefold()


def _phrase(text: str) -> str:
    folded = unicodedata.normalize("NFKC", text).casefold()
    return f" {' '.join(_WORD.findall(folded))} "


#: Formula vectors by database and texts, kept for the process's life.
_VECTORS: dict[tuple[str, tuple[str, ...]], list[list[float] | None]] = {}


def _proposed_links(database: str) -> dict[str, Any]:
    """The unconfirmed links `context_review` wrote; none unless switched on."""
    folder = os.environ.get("PROPOSED_LINKS_DIR")
    if not folder:
        return {}
    path = Path(folder) / f"{database}.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        logger.warning("Could not read %s", path, exc_info=True)
        return {}


def with_proposed(
    rows: list[dict[str, Any]], proposed: dict[str, Any]
) -> list[dict[str, Any]]:
    """*rows* of formulas with the links *proposed* for them, by formula name."""
    positions = {r["name"]: r["position"] for r in rows}
    found = []
    for row in rows:
        if links := proposed.get(row["name"]):
            dropped = [(r["name"], r["column"]) for r in links.get("replaces", [])]
            kept = [i for i in row["inputs"] if (i["name"], i["column"]) not in dropped]
            named = {i["name"].casefold() for i in kept}
            parts = [positions[n] for n in links["builds_on"] if n in positions]
            row = {
                **row,
                "inputs": [
                    *kept,
                    *(i for i in links["inputs"] if i["name"].casefold() not in named),
                ],
                "builds_on": list(dict.fromkeys([*row["builds_on"], *parts])),
            }
        found.append(row)
    return found


@dataclass
class StoredLayer:
    """Everything stored for one database, by physical table names."""

    formulas: list[Formula] = field(default_factory=list)
    values: list[ValueDictionary] = field(default_factory=list)
    database: str = ""

    @classmethod
    def load(cls, database: str) -> StoredLayer:
        try:
            rows = fetch_formulas(database)
            dictionaries = fetch_value_dictionaries(database)
        except Exception:  # noqa: BLE001 — a fetch works without the layer
            logger.warning("No business layer for %s", database, exc_info=True)
            return cls()
        names = {r["position"]: r["name"] for r in rows}
        rows = with_proposed(rows, _proposed_links(database))
        return cls(
            [
                Formula(
                    id=r["position"],
                    name=r["name"],
                    kind=r["kind"],
                    description=r["description"],
                    definition=r["definition"],
                    inputs=[FormulaInput(**i) for i in r["inputs"]],
                    builds_on=[names[p] for p in r["builds_on"] if p in names],
                )
                for r in rows
            ],
            [
                ValueDictionary(
                    column=".".join(
                        p for p in (d["table"], d["column"], d["json_path"]) if p
                    ),
                    untidy=d["untidy"],
                    values=[ColumnValue(**v) for v in d["entries"]],
                )
                for d in dictionaries
            ],
            database,
        )

    def formulas_for(
        self,
        question: str,
        knowledge: list[KnowledgeEntry],
        search: bool = False,
        all_up_to: int = 0,
    ) -> list[Formula]:
        """Those the request brings along or the question names, and what they use.

        The text of one the request brings along is left out: the reader has it.
        *search*: when the request brings none, also those `formula_search` finds
        by the words of their names, and the two closest in meaning (embeddings). *all_up_to*: when the request brings none,
        every formula, if their text is at most this many tokens.
        """
        if all_up_to and not knowledge and self.tokens() <= all_up_to:
            return list(self.formulas)
        given = {tidy(e.name): e.id for e in knowledge}
        asked = _phrase(question)
        chosen = {
            f.name
            for f in self.formulas
            if tidy(f.name) in given or _phrase(_ABBREVIATION.sub("", f.name)) in asked
        }
        if search and not knowledge:
            entries = [
                formula_search.Entry(i, f.name, f.description, list(f.builds_on))
                for i, f in enumerate(self.formulas)
            ]
            chosen |= {
                self.formulas[h.id].name
                for h in formula_search.search(question, entries)
            }
            chosen |= {self.formulas[i].name for i in self._by_meaning(question)}
        while (
            more := {
                name for f in self.formulas if f.name in chosen for name in f.builds_on
            }
            - chosen
        ):
            chosen |= more
        found = []
        for formula in self.formulas:
            if formula.name not in chosen:
                continue
            if (known := given.get(tidy(formula.name))) is not None:
                formula = formula.model_copy(
                    update={
                        "id": known,
                        "description": "",
                        "definition": "",
                        "given": True,
                    }
                )
            found.append(formula)
        return found

    def _by_meaning(self, question: str) -> list[int]:
        """The formulas closest in meaning to the question; none when embedding fails.

        Two, or as many as ``FORMULAS_BY_MEANING`` says.
        """
        try:
            from auto_ontology.utils.embedding import embed_texts, get_embed_params

            params = get_embed_params()
            texts = [f"{f.name}: {f.description}" for f in self.formulas]
            key = (self.database, tuple(texts))
            if key not in _VECTORS:
                _VECTORS[key] = embed_texts(texts, params, "passage")
            (asked,) = embed_texts([question], params, "query")
        except Exception:  # noqa: BLE001 — the search by words still stands
            logger.warning("Formula search by meaning failed", exc_info=True)
            return []
        vectors = {i: v for i, v in enumerate(_VECTORS[key]) if v}
        if not asked or not vectors:
            return []
        top = os.environ.get("FORMULAS_BY_MEANING", "")
        return formula_search.by_meaning(
            asked, vectors, int(top) if top.isdigit() else 2
        )

    def tokens(self) -> int:
        """About how many tokens every formula takes as the fetch shows them."""
        return len("\n\n".join(map(describe_formula, self.formulas))) // 5

    def values_for(
        self, question: str, formulas: list[Formula], tables: set[str] | None = None
    ) -> list[ValueDictionary]:
        """The dictionaries of the columns *formulas* read and of those storing a
        value the question names; with *tables*, only theirs, and also every
        column of theirs where two stored texts mean the same."""
        read = {i.column for f in formulas for i in f.inputs}
        asked = _phrase(question)
        texts = {
            d.column: {_phrase(t) for v in d.values for t in (v.value, *v.also)}
            for d in self.values
        }
        common = Counter(t for found in texts.values() for t in found)
        named = {
            column
            for column, found in texts.items()
            if any(
                t in asked and len(t.strip()) >= _MIN_VALUE and common[t] <= _COMMON
                for t in found
            )
        }
        return [
            d
            for d in self.values
            if (tables is None or d.column.split(".", 1)[0] in tables)
            and (
                d.column in read
                or d.column in named
                or (tables is not None and (d.untidy or any(v.also for v in d.values)))
            )
        ]


def layer_for(
    database: str,
    question: str,
    knowledge: list[KnowledgeEntry],
    tables: list[FetchTable],
    search: bool = False,
    all_up_to: int = 0,
) -> BusinessLayer:
    """The layer for a fetch that reads *tables*, named as its columns are.

    *search*, *all_up_to*: as in `StoredLayer.formulas_for`.
    """
    stored = StoredLayer.load(database)
    formulas = stored.formulas_for(
        question, knowledge, search=search, all_up_to=all_up_to
    )
    values = stored.values_for(question, formulas, {t.table for t in tables})
    roles: dict[str, list[str]] = {}
    for table in tables:
        roles.setdefault(table.table, []).append(table.name)

    def renamed(column: str) -> list[str]:
        table, rest = column.split(".", 1)
        return [f"{role}.{rest}" for role in roles.get(table, [table])]

    return BusinessLayer(
        formulas=[
            f.model_copy(
                update={
                    "inputs": [
                        i.model_copy(update={"column": column})
                        for i in f.inputs
                        for column in renamed(i.column)
                    ]
                }
            )
            for f in formulas
        ],
        values=[
            d.model_copy(update={"column": column})
            for d in values
            for column in renamed(d.column)
        ],
    )


def spelling_issues(layer: BusinessLayer, filters: list[FetchFilter]) -> list[str]:
    """Equality filters that miss stored texts of the same meaning."""
    by_column = {d.column: d for d in layer.values}
    issues = []
    for f in filters:
        dictionary = by_column.get(f.column or "")
        if dictionary is None or f.op not in ("=", "in"):
            continue
        values = f.value if isinstance(f.value, list) else [f.value]
        listed = {tidy(v) for v in values if isinstance(v, str)}
        missed = sorted(
            {
                text
                for v in dictionary.values
                if listed & {tidy(v.value), *v.also}
                for text in (tidy(v.value), *v.also)
            }
            - listed
        )
        if missed:
            issues.append(
                f"{f.column} also stores {', '.join(map(repr, missed))} with the "
                "same meaning as your value. Include them."
            )
        if dictionary.untidy:
            issues.append(
                f"{f.column} stores the same text with different case and spaces. "
                f"Compare LOWER(REGEXP_REPLACE(TRIM(x), '\\s+', ' ', 'g')), where x "
                "is the column, with lower-case values."
            )
    return issues


def layer_tables(formulas: list[Formula]) -> set[str]:
    """The physical tables *formulas* read."""
    return {i.column.split(".", 1)[0] for f in formulas for i in f.inputs}


def describe_formula(formula: Formula) -> str:
    lines = [f"[{formula.id}] {formula.name}"]
    lines += [f"  {t}" for t in (formula.description, formula.definition) if t]
    for entry in formula.inputs:
        meaning = f" ({entry.meaning})" if entry.meaning else ""
        lines.append(f"  reads {entry.name} = {entry.column}{meaning}")
    if formula.builds_on:
        lines.append(f"  builds on: {', '.join(formula.builds_on)}")
    return "\n".join(lines)


def describe_values(dictionary: ValueDictionary, limit: int = 25) -> str:
    shown = []
    for v in dictionary.values[:limit]:
        also = f" (also stored as {', '.join(map(repr, v.also))})" if v.also else ""
        shown.append(f"{v.value!r}{also}")
    more = len(dictionary.values) - limit
    note = "; case and spaces vary" if dictionary.untidy else ""
    rest = f", and {more} more" if more > 0 else ""
    return f"{dictionary.column}{note}: {', '.join(shown)}{rest}"


def as_row(dictionary: ValueDictionary, column_id: str, path: str) -> dict[str, Any]:
    return {
        "column_id": column_id,
        "json_path": path,
        "untidy": dictionary.untidy,
        "entries": [v.model_dump() for v in dictionary.values],
    }
