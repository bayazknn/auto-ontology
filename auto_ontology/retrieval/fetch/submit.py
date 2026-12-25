# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``submit_fetch``: check the final query and turn it into a structured fetch."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from sqlglot import exp
from sqlglot.errors import SqlglotError

from auto_ontology.connectors.base import SQLDatabase
from auto_ontology.retrieval.fetch import rules
from auto_ontology.retrieval.fetch.business_layer import (
    StoredLayer,
    spelling_issues,
)
from auto_ontology.retrieval.fetch.catalog import FetchCatalog, load_catalog
from auto_ontology.retrieval.fetch.contract import (
    BusinessLayer,
    FetchFilter,
    JoinPath,
    ValueDictionary,
)
from auto_ontology.retrieval.fetch.join_graph import join_path
from auto_ontology.retrieval.fetch.prompts import CHECKS
from auto_ontology.retrieval.fetch.prompts import describe_path
from auto_ontology.retrieval.fetch.structure import (
    FetchStructure,
    match_sources,
    read_structure,
    to_filter,
)
from auto_ontology.retrieval.text_to_sql.agents.sql_execution import QueryResponse
from auto_ontology.retrieval.text_to_sql.chat_sql import execute_chat_sql
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext
from auto_ontology.retrieval.text_to_sql.react.empty_result import (
    empty_result_rejection,
)
from auto_ontology.retrieval.text_to_sql.react.loop import Submission
from auto_ontology.retrieval.text_to_sql.react.run_sql import (
    check_query,
    connector_for,
    no_database_error,
)

logger = logging.getLogger(__name__)

_REFUSED = "Not accepted. Fix these first:\n- "
_RAISED = (
    "Not accepted yet. Check these, then submit again; what you leave as it is "
    "will be accepted:\n- "
)


@dataclass
class AcceptedFetch:
    sql: str
    structure: FetchStructure
    catalog: FetchCatalog
    filters: list[FetchFilter]
    assumptions: list[str]
    warnings: list[str]
    path: JoinPath | None = None
    left_to_analyst: list[str] = field(default_factory=list)


@dataclass
class FetchSubmitter:
    """The handler of one episode's ``submit_fetch`` calls.

    *knowledge_ids* are the entries a ``kb`` filter may cite: the request's
    knowledge and the formulas the model was shown. ``accepted`` is the fetch
    that ended the episode. *tables* are all the tables of the database, which
    join paths may lead through.
    """

    knowledge_ids: set[int] = field(default_factory=set)
    tables: list[dict[str, Any]] = field(default_factory=list)
    accepted: AcceptedFetch | None = None
    _raised: set[str] = field(default_factory=set)

    def __call__(
        self,
        ctx: ToolContext,
        sql: str = "",
        filters: list[dict[str, Any]] | None = None,
        assumptions: list[str] | str | None = None,
        left_to_analyst: list[str] | str | None = None,
    ) -> tuple[str, Submission | None]:
        sql = (sql or "").strip().rstrip(";")
        if not sql:
            return "Error: sql is empty.", None
        connector = connector_for(ctx, sql)
        if connector is None:
            return no_database_error(ctx, sql), None
        check = check_query(ctx, connector, sql)
        if problems := check.problems or rules.shape_problems(check.statement):
            return _REFUSED + "\n- ".join(problems), None

        statement = check.statement
        dialect = getattr(connector, "dialect", None) or None
        read = {t.name for t in statement.find_all(exp.Table)}
        catalog = load_catalog(ctx, connector, read)
        try:
            structure = read_structure(statement, catalog, dialect)
        except (SqlglotError, KeyError) as error:
            logger.info("submit_fetch could not read the query: %s", error)
            return f"Not accepted. The query could not be read: {error}", None
        names = [s.name for s in structure.sources]
        if repeated := sorted({n for n in names if names.count(n) > 1}):
            return _REFUSED + f"Give {', '.join(repeated)} one alias per role.", None
        if problems := rules.key_problems(structure, catalog):
            return _REFUSED + "\n- ".join(problems), None

        declared = [f for f in filters or [] if isinstance(f, dict)]
        sources = match_sources(structure, statement, declared, catalog, dialect)
        found, unsourced = self._filters(structure, sources, dialect)
        database = connector.database_name
        read_tables = [s.table for s in structure.sources]
        path = join_path(database, read_tables, self.tables, connector)
        issues = [
            *rules.width_issues(structure, catalog),
            *rules.name_issues(structure, catalog),
            *unsourced,
            *spelling_issues(BusinessLayer(values=_values(database, structure)), found),
            *rules.join_issues(structure, path, describe_path(path) if path else []),
            *(
                _unstored_values(connector, structure, dialect)
                if "stored_values" in CHECKS.get()
                else []
            ),
        ]
        new = [i for i in issues if i not in self._raised]
        if new and not ctx.last_answer_attempt:
            self._raised.update(new)
            return _RAISED + "\n- ".join(new), None

        try:
            rows = _count_rows(connector, statement, dialect)
        except Exception as error:  # noqa: BLE001 — the model must see the failure
            reason = " ".join(str(error).split())
            return f"Not accepted. The database returned an error: {reason}", None
        if rows == 0:
            empty = QueryResponse(result=["[]"], sliced=False)
            if refusal := empty_result_rejection(ctx, connector, statement, empty):
                return refusal, None
            issues.append("The query returns no rows.")

        if isinstance(assumptions, str):
            assumptions = [assumptions]
        self.accepted = AcceptedFetch(
            sql=sql,
            structure=structure,
            catalog=catalog,
            filters=found,
            assumptions=[a for a in map(str, assumptions or []) if a.strip()],
            left_to_analyst=[
                a
                for a in map(
                    str,
                    [left_to_analyst]
                    if isinstance(left_to_analyst, str)
                    else left_to_analyst or [],
                )
                if a.strip()
            ],
            warnings=issues,
            path=path,
        )
        ctx.submitted_database = getattr(connector, "database_name", None)
        return f"Accepted: {rows} rows.", Submission(sql, "", "", None)

    def _filters(
        self,
        structure: FetchStructure,
        sources: list[dict[str, Any] | None],
        dialect: str | None,
    ) -> tuple[list[FetchFilter], list[str]]:
        """The query's filters, and those whose source the model did not give."""
        found, unsourced = [], []
        for condition, entry in zip(structure.conditions, sources, strict=True):
            source = (entry or {}).get("source")
            knowledge_id = (entry or {}).get("knowledge_id")
            text = condition.sql(dialect)
            if source not in ("question", "kb", "assumption"):
                unsourced.append(f"Say in filters where this comes from: {text}")
                source = "assumption"
            if source != "kb":
                knowledge_id = None
            elif knowledge_id not in self.knowledge_ids:
                unsourced.append(
                    "Give the knowledge_id of the external_knowledge or business_layer "
                    f"entry behind this, or another source if none states it: {text}"
                )
                knowledge_id = None
            found.append(
                to_filter(condition, structure.names, dialect, source, knowledge_id)
            )
        return found, unsourced


def _values(database: str, structure: FetchStructure) -> list[ValueDictionary]:
    """The value dictionaries of the tables read, under their names in the query."""
    stored = StoredLayer.load(database).values
    return [
        d.model_copy(update={"column": f"{s.name}.{d.column.split('.', 1)[1]}"})
        for s in structure.sources
        for d in stored
        if d.column.split(".", 1)[0] == s.table
    ]


_MAX_VALUE_CHECKS = 8


def _unstored_values(
    connector: SQLDatabase, structure: FetchStructure, dialect: str | None
) -> list[str]:
    """Conditions on one table that compare with a text no row of it has.

    Each is run alone on its own table; a condition that keeps no row is
    usually a value spelled another way than it is stored.
    """
    tables = {s.alias: s.table for s in structure.sources}
    issues = []
    for condition in structure.conditions[:_MAX_VALUE_CHECKS]:
        aliases = {c.table for c in condition.find_all(exp.Column)}
        if len(aliases) != 1 or not any(
            lit.is_string for lit in condition.find_all(exp.Literal)
        ):
            continue
        (alias,) = aliases
        if alias not in tables:
            continue
        probe = (
            exp.select(exp.Literal.number(1))
            .from_(
                exp.alias_(
                    exp.Table(this=exp.to_identifier(tables[alias], quoted=True)),
                    exp.to_identifier(alias, quoted=True),
                    table=True,
                )
            )
            .where(condition.copy())
            .limit(1)
        )
        try:
            found = execute_chat_sql(connector, probe.sql(dialect), kind="value check")
        except Exception:  # noqa: BLE001 — the check only advises
            continue
        if found.empty:
            issues.append(
                f"No row of {tables[alias]} has {condition.sql(dialect)}. Look with "
                "run_sql at how the value is stored, and filter on the stored spelling."
            )
    return issues


def _count_rows(
    connector: SQLDatabase, statement: exp.Select, dialect: str | None
) -> int:
    """How many rows the query returns, counted instead of fetched."""
    counted = statement.copy()
    counted.set("expressions", [exp.alias_(exp.Count(this=exp.Star()), "n")])
    counted.set("order", None)
    frame = execute_chat_sql(connector, counted.sql(dialect), kind="fetch row count")
    return int(frame.iloc[0, 0])
