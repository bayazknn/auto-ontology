# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a database's business layer from its knowledge base and its data.

Formulas come from the knowledge base as they are; the model only says which
columns each one reads, and a column it makes up is dropped. Values come from
the data: texts that differ in case or spaces are one value by rule, and the
model says which of the rest mean the same.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from pydantic import BaseModel

from auto_ontology.connectors.base import SQLDatabase
from auto_ontology.dal import business_layer as dal
from auto_ontology.retrieval.fetch.bundle import column_entries
from auto_ontology.retrieval.fetch.business_layer import as_row, tidy
from auto_ontology.retrieval.fetch.contract import (
    ColumnValue,
    KnowledgeEntry,
    ValueDictionary,
)
from auto_ontology.retrieval.text_to_sql.chat_sql import execute_chat_sql
from auto_ontology.retrieval.text_to_sql.react.jsonb_render import (
    access_expression,
    is_json_type,
)
from auto_ontology.utils.llm_invoke import invoke_with_structured_output
from auto_ontology.utils.sql_identifiers import quoted_identifier

logger = logging.getLogger(__name__)

_WORKERS = 16
_BATCH = 3
#: A column with more tidied values than this holds names or notes, not a list.
_MAX_VALUES = 60
_TEXT_TYPE = re.compile(r"char|text|string|user-defined|enum", re.IGNORECASE)
_NUMBER_OR_DATE = re.compile(r"[-+\d.,:/\sTZ]+")

_LINK = """\
Below are the tables of the {database} database and some entries of its \
organization's knowledge base. For each entry, say which columns its definition \
reads.

- inputs: one for each variable, quantity or stored value the definition speaks \
of. name is the word of the definition; column is the exact name of the column \
or JSON key below that stores it, such as orders.details.shipping.fee; meaning \
is short and only says what a calculation must know: the unit (a fraction or a \
percentage), the stored values the rule names, or that a missing value has a \
meaning.
- A quantity that another entry of the knowledge base defines is calculated, \
not read: leave it out, also when a column has a similar name. A constant is \
not an input either.
- When two columns could store the same input, such as a customer's email in two \
tables, give both as inputs of the same name and say in meaning how they differ.
- When no column stores it, leave it out. Never guess a column.

TABLES
{tables}

ALL ENTRIES OF THE KNOWLEDGE BASE
{all_names}

ENTRIES TO LINK
{entries}"""

_SAME = """\
The text column {column} of a database stores these values, each with its \
number of rows. Case and spaces were already made equal.
{description}

{values}

Which of them mean exactly the same, so that a report should show them as one \
value? Examples: "y" and "yes"; "apt" and "apartment"; "2005-2009" and "2005 to \
2009". A value that is more specific, or only similar, is not the same. Give one \
group for each set of two or more; an empty list is a common answer."""


class _Input(BaseModel):
    name: str
    column: str
    meaning: str = ""


class _Link(BaseModel):
    id: int
    inputs: list[_Input]


class FormulaLinks(BaseModel):
    """The columns each knowledge entry reads."""

    entries: list[_Link]


class SameMeaning(BaseModel):
    """Groups of values with the same meaning."""

    groups: list[list[str]]


@dataclass
class _Column:
    """A text column or JSON key whose values can be listed."""

    name: str
    column_id: str
    path: str
    description: str
    table: dict[str, Any]
    expression: str


# -- formulas ----------------------------------------------------------------


def schema_text(tables: list[dict[str, Any]]) -> tuple[str, dict[str, str]]:
    """The tables as the prompt shows them, and every column by lower-case name."""
    lines, names = [], {}
    for table in tables:
        lines.append(f"{table['name']}: {table.get('description') or ''}".strip())
        for column in table["columns"]:
            for entry in column_entries(table["name"], column):
                names[entry.name.lower()] = entry.name
                samples = ", ".join(str(v)[:30] for v in entry.sample_values[:4])
                about = " ".join(entry.description.split())[:220]
                example = f" e.g. {samples}" if samples else ""
                lines.append(f"  {entry.name} {entry.type} - {about}{example}")
    return "\n".join(lines), names


def _known_as(name: str) -> set[str]:
    """``Equipment Efficiency Rating (EER)`` is also known as each of its parts."""
    parts = [name, *re.split(r"[()]", name)]
    return {" ".join(p.split()).casefold() for p in parts if p.strip()}


def link_formulas(
    llm: BaseChatModel,
    database: str,
    tables: list[dict[str, Any]],
    knowledge: list[KnowledgeEntry],
) -> list[dict[str, Any]]:
    """Rows of ``business_formula`` for *knowledge*."""
    shown, names = schema_text(tables)
    all_names = "; ".join(e.name for e in knowledge)

    def ask(batch: list[KnowledgeEntry]) -> dict[int, list[_Input]]:
        entries = "\n".join(
            f"[{e.id}] {e.name}: {e.description} Definition: {e.definition}"
            for e in batch
        )
        prompt = _LINK.format(
            database=database, tables=shown, all_names=all_names, entries=entries
        )
        reply = invoke_with_structured_output(llm, [HumanMessage(prompt)], FormulaLinks)
        if reply is None:
            logger.warning("No links for entries %s", [e.id for e in batch])
        return {link.id: link.inputs for link in reply.entries} if reply else {}

    batches = [knowledge[i : i + _BATCH] for i in range(0, len(knowledge), _BATCH)]
    links: dict[int, list[_Input]] = {}
    with ThreadPoolExecutor(_WORKERS) as pool:
        for found in pool.map(ask, batches):
            links |= found
    rows = []
    for entry in knowledge:
        inputs, seen = [], set()
        calculated = {
            name
            for e in knowledge
            if e.id in entry.children and "calculation" in e.kind
            for name in _known_as(e.name)
        }
        for i in links.get(entry.id, []):
            column = names.get(i.column.strip().lower())
            if _known_as(i.name) & calculated:
                logger.info("[%s] %s: %s is calculated", entry.id, entry.name, i.name)
            elif column is None:
                logger.info("[%s] %s: no column %s", entry.id, entry.name, i.column)
            elif (i.name, column) not in seen:
                seen.add((i.name, column))
                inputs.append(
                    {"name": i.name, "column": column, "meaning": i.meaning.strip()}
                )
        rows.append(
            {
                "position": entry.id,
                "name": entry.name,
                "kind": entry.kind,
                "description": entry.description,
                "definition": entry.definition,
                "inputs": inputs,
                "builds_on": entry.children,
            }
        )
    return rows


# -- values ------------------------------------------------------------------


def _text_columns(tables: list[dict[str, Any]], dialect: str) -> list[_Column]:
    found = []
    for table in tables:
        for column in table["columns"]:
            quoted = quoted_identifier(column["name"], dialect)
            for entry in column_entries(table["name"], column):
                path = entry.name.split(".")[2:]
                if path:
                    expression = access_expression(column["name"], tuple(path), None)
                elif is_json_type(column["data_type"]):
                    continue
                elif _TEXT_TYPE.search(column["data_type"] or ""):
                    expression = f"CAST({quoted} AS TEXT)"
                else:
                    continue
                found.append(
                    _Column(
                        entry.name,
                        str(column["id"]),
                        ".".join(path),
                        entry.description,
                        table,
                        expression,
                    )
                )
    return found


def stored_values(
    column: _Column, connector: SQLDatabase, dialect: str
) -> ValueDictionary | None:
    """The values of a column that stores a short list of texts, else ``None``."""
    table = ".".join(
        quoted_identifier(n, dialect)
        for n in (column.table.get("schema_name") or "public", column.table["name"])
    )
    frame = execute_chat_sql(
        connector,
        f"SELECT {column.expression} AS v, COUNT(*) AS n FROM {table} "
        f"WHERE {column.expression} IS NOT NULL GROUP BY 1 ORDER BY 2 DESC LIMIT 2000",
        kind="value dictionary",
    )
    spelled: dict[str, Counter[str]] = {}
    for value, count in frame.itertuples(index=False):
        spelled.setdefault(tidy(str(value)), Counter())[str(value)] += int(count)
    spelled.pop("", None)
    if not spelled or len(frame) == 2000 or len(spelled) > _MAX_VALUES:
        return None
    if all(_NUMBER_OR_DATE.fullmatch(t) or t[0] in "[{" for t in spelled):
        return None
    total = sum(sum(c.values()) for c in spelled.values())
    if len(spelled) > 12 and total / len(spelled) < 2:
        return None  # nearly every row has its own: names, not categories
    values = [
        ColumnValue(
            value=" ".join(_most_common(c).split()), also=[], rows=sum(c.values())
        )
        for c in spelled.values()
    ]
    return ValueDictionary(
        column=column.name,
        untidy=any(len(c) > 1 for c in spelled.values()),
        values=sorted(values, key=lambda v: (-v.rows, v.value)),
    )


def _most_common(spellings: Counter[str]) -> str:
    return min(spellings, key=lambda text: (-spellings[text], len(text), text))


def merge_same(dictionary: ValueDictionary, groups: list[list[str]]) -> ValueDictionary:
    """*dictionary* with each group shown by its most frequent member."""
    left = {tidy(v.value): v for v in dictionary.values}
    merged = []
    for group in groups:
        members = [left.pop(t) for t in dict.fromkeys(map(tidy, group)) if t in left]
        members.sort(key=lambda v: -v.rows)
        if members:
            merged.append(
                ColumnValue(
                    value=members[0].value,
                    also=[tidy(v.value) for v in members[1:]],
                    rows=sum(v.rows for v in members),
                )
            )
    values = sorted([*merged, *left.values()], key=lambda v: (-v.rows, v.value))
    return dictionary.model_copy(update={"values": values})


def build_dictionaries(
    llm: BaseChatModel, tables: list[dict[str, Any]], connector: SQLDatabase
) -> list[dict[str, Any]]:
    """Rows of ``business_value_dictionary`` for the text columns of *tables*."""
    dialect = getattr(connector, "dialect", None) or "postgres"

    def build(column: _Column) -> dict[str, Any] | None:
        try:
            found = stored_values(column, connector, dialect)
        except Exception:  # noqa: BLE001 — one odd column must not stop the build
            logger.warning("Could not list %s", column.name, exc_info=True)
            return None
        if found is None:
            return None
        if len(found.values) > 1:
            listed = "\n".join(f"- {tidy(v.value)} ({v.rows})" for v in found.values)
            prompt = _SAME.format(
                column=column.name, description=column.description, values=listed
            )
            reply = invoke_with_structured_output(
                llm, [HumanMessage(prompt)], SameMeaning
            )
            if reply is not None:
                found = merge_same(found, reply.groups)
        return as_row(found, column.column_id, column.path)

    with ThreadPoolExecutor(_WORKERS) as pool:
        rows = pool.map(build, _text_columns(tables, dialect))
        return agree([row for row in rows if row is not None])


def agree(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One spelling of a text in the whole database: the one most rows have.

    A key and the column it references often store different ones.
    """
    best: dict[str, tuple[int, str]] = {}
    for entry in (e for row in rows for e in row["entries"]):
        text = tidy(entry["value"])
        best[text] = max(best.get(text, (0, "")), (entry["rows"], entry["value"]))
    return [
        {
            **row,
            "entries": [
                {**e, "value": best[tidy(e["value"])][1]} for e in row["entries"]
            ],
        }
        for row in rows
    ]


# -- JSON keys ---------------------------------------------------------------


def document_json(
    tables: list[dict[str, Any]], meanings: dict[str, dict[str, str]]
) -> int:
    """Describe JSON columns key by key. *meanings*: ``table.column`` → path → text.

    Written as :mod:`jsonb_render` reads it: a summary line, then a line per key.
    """
    wanted = {name.lower(): keys for name, keys in meanings.items()}
    written = 0
    for table in tables:
        for column in table["columns"]:
            keys = wanted.get(f"{table['name']}.{column['name']}".lower())
            if not keys:
                continue
            first = (column.get("description") or "JSON object.").splitlines()[0]
            lines = [f"{path}: {' '.join(text.split())}" for path, text in keys.items()]
            dal.set_column_description(str(column["id"]), "\n".join([first, *lines]))
            written += 1
    return written
