# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The context bundle: what the catalog knows about the fetched tables."""

from __future__ import annotations

import re
from typing import Any

from auto_ontology.dal.sql_attributes import (
    fetch_sql_attributes_by_term_id,
    fetch_sql_attributes_with_sql,
)
from auto_ontology.dal.terms import fetch_terms_representing
from auto_ontology.retrieval.fetch.catalog import FetchCatalog
from auto_ontology.retrieval.fetch.contract import (
    BusinessLayer,
    ContextBundle,
    ContextColumn,
    ContextTable,
    FetchTable,
    ForeignKey,
    GlossaryTerm,
    JoinPath,
    KnowledgeEntry,
    OtherTable,
    SqlAttributeDefinition,
)
from auto_ontology.retrieval.fetch.documentation import DOCUMENTED, split
from auto_ontology.retrieval.fetch.prompts import CHECKS
from auto_ontology.retrieval.fetch.structure import Source
from auto_ontology.retrieval.text_to_sql.react.jsonb_render import is_json_type, parse

#: How ingestion notes a JSON key in ``sample_values``:
#: ``wage.to [unit: wage.unit]``, ``year [e.g. 'after 2014', '2010 TO 2013']``.
_KEY_PATH = re.compile(r"^(?P<path>[^\s\[\]]+)(?P<notes>(?: \[.*\])?)$")
_NOTE = re.compile(r"\[(unit|e\.g\.|date format):? (.*?)\](?= \[|$)")
_QUOTED = re.compile(r"'((?:[^']|'')*)'")
#: Term names are unique across databases, so a repeated one carries its table:
#: ``Product (sales.public.products)``.
_QUALIFIER = re.compile(r" \([^\s()]+\.[^\s()]+\.[^\s()]+\)$")
#: More would crowd out the rest of the reader's prompt.
MAX_OTHER_TABLES = 40
_WARNING = re.compile(r"^\[WARNING (.*)\]$")


def fetch_tables(
    sources: list[Source], catalog: FetchCatalog, terms: list[dict[str, Any]]
) -> list[FetchTable]:
    """The query's tables; one row is one of the term the table represents."""
    term = {str(t["table_id"]): t["name"] for t in terms}
    tables = []
    for source in sources:
        row = catalog.tables[source.table]
        tables.append(
            FetchTable(
                name=source.name,
                table=source.table,
                db_schema=row.get("schema_name") or "public",
                grain=f"one row per {term.get(str(row['id'])) or source.table}",
                row_key=[f"{source.name}.{c}" for c in catalog.row_key(source.table)],
            )
        )
    return tables


def represented_terms(
    sources: list[Source], catalog: FetchCatalog
) -> list[dict[str, Any]]:
    ids = {str(catalog.tables[s.table]["id"]): None for s in sources}
    terms = fetch_terms_representing(list(ids))
    return [{**t, "name": _QUALIFIER.sub("", t["name"])} for t in terms]


def build_bundle(
    database: str,
    catalog: FetchCatalog,
    tables: list[FetchTable],
    terms: list[dict[str, Any]],
    knowledge: list[KnowledgeEntry],
    layer: BusinessLayer | None = None,
    path: JoinPath | None = None,
) -> ContextBundle:
    return ContextBundle(
        database=database,
        tables=[_table(t, catalog.tables[t.table], terms) for t in tables],
        foreign_keys=_foreign_keys(catalog, tables),
        definitions=_definitions(terms),
        external_knowledge=knowledge,
        business_layer=layer or BusinessLayer(),
        join_path=path,
    )


def other_tables(
    sources: list[Source], tables: list[dict[str, Any]]
) -> list[OtherTable]:
    """What else the database holds, for a caller that plans another fetch.

    *tables* is every table, in :func:`fetch_tables_by_ids`'s shape. The ones a
    key links to a fetched table come first: they join without a detour.
    """
    fetched = {s.table.lower() for s in sources}
    keys = {
        t["name"].lower(): {
            str(c["semantic_fk"]).split(".")[-2].lower()
            for c in t["columns"]
            if str(c.get("semantic_fk") or "").count(".") >= 1
        }
        for t in tables
    }
    referenced = set().union(*(keys.get(name, set()) for name in fetched))
    others = [
        OtherTable(
            table=t["name"],
            description=t.get("description") or "",
            linked=bool(keys[t["name"].lower()] & fetched)
            or t["name"].lower() in referenced,
            columns=[c["name"] for c in t["columns"] if not c.get("is_not_useful")],
        )
        for t in tables
        if t["name"].lower() not in fetched
    ]
    return sorted(others, key=lambda t: (not t.linked, t.table))[:MAX_OTHER_TABLES]


def _table(
    table: FetchTable, row: dict[str, Any], terms: list[dict[str, Any]]
) -> ContextTable:
    return ContextTable(
        name=table.name,
        table=table.table,
        db_schema=table.db_schema,
        description=row.get("description") or "",
        grain=table.grain,
        row_key=table.row_key,
        terms=[
            GlossaryTerm(
                name=t["name"],
                description=t["description"] or "",
                synonyms=t["synonyms"] or [],
            )
            for t in terms
            if str(t["table_id"]) == str(row["id"])
        ],
        columns=[
            entry
            for c in row["columns"]
            for entry in (
                with_value_notes(table.name, c, column_entries(table.name, c))
                if "value_notes" in CHECKS.get()
                else column_entries(table.name, c)
            )
        ],
    )


def with_value_notes(
    table: str, column: dict[str, Any], entries: list[ContextColumn]
) -> list[ContextColumn]:
    """*entries* of *column* with what profiling noted on their values.

    A key the catalog does not know yet gets an entry when it has a note.
    """
    whole = f"{table}.{column['name']}"
    notes = {
        (f"{whole}.{path}" if path else whole): texts
        for path, texts in (column.get("value_notes") or {}).items()
    }
    by_name = {name.lower(): texts for name, texts in notes.items()}
    noted = [
        e.model_copy(update={"value_notes": by_name.pop(e.name.lower(), [])})
        for e in entries
    ]
    return noted + [
        ContextColumn(name=name, type="json", value_notes=texts)
        for name, texts in notes.items()
        if name.lower() in by_name
    ]


def column_entries(table: str, column: dict[str, Any]) -> list[ContextColumn]:
    """The column and, for JSON, one entry per key the catalog knows."""
    name = f"{table}.{column['name']}"
    samples = list(column.get("sample_values") or [])
    description = column.get("description") or ""
    if DOCUMENTED in (own := column.get("own_description") or ""):
        # The owner's words come before an attribute's, which a model wrote.
        beside = split(own).other or is_json_type(column.get("data_type"))
        if not beside and DOCUMENTED not in description:
            own = f"{own} {description}".strip()
        column, description = {**column, "description": own}, own
    if column.get("format"):
        description = f"{description} Format: {column['format']}.".strip()
    for note in [s for s in samples if isinstance(s, str) and _WARNING.match(s)]:
        samples.remove(note)
        description = f"{description} Warning: {_WARNING.match(note)[1]}.".strip()
    data_type = column.get("data_type") or ""
    if not is_json_type(data_type):
        return [
            ContextColumn(
                name=name,
                type=data_type,
                description=description,
                sample_values=samples,
            )
        ]
    keys = [_json_key(name, s) for s in samples if isinstance(s, str)]
    # The keys are documented in the column's own description. The one shown is
    # an attribute's one-line summary as soon as the semantic layer has one.
    shown = parse(column.get("description"), data_type)
    if parsed := shown or parse(column.get("own_description"), data_type):
        description = parsed.summary if shown or not description else description
        profiled = {k.name.lower(): k for k in keys if k is not None}
        keys = []
        for key in parsed.keys:
            full = ".".join([name, *key.path])
            seen = profiled.pop(full.lower(), None)
            keys.append(
                ContextColumn(
                    name=seen.name if seen else full,
                    type=key.type or "json",
                    description=" ".join(
                        filter(None, [key.meaning, seen and seen.description])
                    ),
                    unit=seen.unit if seen else None,
                    sample_values=_QUOTED.findall(key.values)
                    or (seen.sample_values if seen else []),
                )
            )
        keys += profiled.values()
    whole = ContextColumn(name=name, type=data_type, description=description)
    return [whole, *(k for k in keys if k is not None)]


def _json_key(column: str, sample: str) -> ContextColumn | None:
    match = _KEY_PATH.match(sample)
    if match is None:
        return None
    notes = dict(_NOTE.findall(match["notes"]))
    unit = notes.get("unit")
    described = f"Format: {notes['date format']}." if "date format" in notes else ""
    return ContextColumn(
        name=f"{column}.{match['path']}",
        type="json",
        description=described,
        unit=f"in {column}.{unit}" if unit else None,
        sample_values=_QUOTED.findall(notes.get("e.g.", "")),
    )


def _foreign_keys(catalog: FetchCatalog, tables: list[FetchTable]) -> list[ForeignKey]:
    """The catalog's keys between fetched tables, once per role."""
    return [
        ForeignKey(
            left=f"{source.name}.{edge.source[1]}",
            right=f"{target.name}.{edge.target[1]}",
            verified=edge.verified,
        )
        for edge in catalog.edges
        for source in tables
        if source.table == edge.source[0]
        for target in tables
        if target.table == edge.target[0]
    ]


def _definitions(terms: list[dict[str, Any]]) -> list[SqlAttributeDefinition]:
    ids = [
        str(attribute["id"])
        for term_id in dict.fromkeys(str(t["term_id"]) for t in terms)
        for attribute in fetch_sql_attributes_by_term_id(term_id)
    ]
    return [
        SqlAttributeDefinition(
            name=a["name"],
            term=a["term_name"] or None,
            description=a["description"],
            sql=a["expression"] or a["sql"],
        )
        for a in fetch_sql_attributes_with_sql(ids)
    ]
