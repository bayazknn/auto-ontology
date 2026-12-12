# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a fetch query must look like: raw rows, wide, with their keys.

A broken shape rule is refused every time. The others are judgements the model
may have a reason to overrule: each is raised once, and the fetch is then let
through with a warning.
"""

from __future__ import annotations

import re

from sqlglot import exp

from auto_ontology.retrieval.fetch.catalog import FetchCatalog
from auto_ontology.retrieval.fetch.contract import FetchJoin, JoinPath, JoinStep
from auto_ontology.retrieval.fetch.structure import (
    FetchStructure,
    from_tables,
    json_path,
)

_NAME_LIKE = re.compile(r"(?:^|_)(?:name|title|label)s?$|[a-z]name$", re.IGNORECASE)
_CLAUSES = {
    "group": "GROUP BY",
    "having": "HAVING",
    "distinct": "DISTINCT",
    "limit": "LIMIT",
    "offset": "OFFSET",
    "qualify": "QUALIFY",
}


def shape_problems(statement: exp.Expression) -> list[str]:
    """Why *statement* is not a plain SELECT / JOIN / WHERE of base tables."""
    if not isinstance(statement, exp.Select):
        return ["Submit a single SELECT, without UNION, INTERSECT or EXCEPT."]
    problems = []
    if statement.args.get("with_") or statement.args.get("with"):
        problems.append("No CTE: join the base tables directly.")
    if used := [name for key, name in _CLAUSES.items() if statement.args.get(key)]:
        problems.append(
            f"Remove {', '.join(used)}: the analyst groups and ranks the raw rows."
        )
    if math := sorted(
        {n.sql()[:60] for n in statement.find_all(exp.AggFunc, exp.Window)}
    ):
        problems.append(
            f"Remove {'; '.join(math[:3])}: aggregates and window functions are the "
            "analyst's, conditions on them too. Return the rows they read."
        )
    if statement.args.get("laterals") or any(
        not isinstance(t, exp.Table) or not isinstance(t.this, exp.Identifier)
        for t in from_tables(statement)
    ):
        problems.append(
            "FROM and JOIN may only name base tables: no subquery, LATERAL or "
            "set-returning function. JSON lists are unpacked by the analyst."
        )
    if not from_tables(statement):
        problems.append("The query reads no table.")
    for join in statement.args.get("joins") or []:
        explicit = join.args.get("on") or join.args.get("using")
        if (join.args.get("method") or "").upper() == "NATURAL" or (
            not explicit and (join.kind or "").upper() != "CROSS"
        ):
            problems.append(
                f"Join {join.this.sql()[:60]} with JOIN ... ON and its key columns."
            )
    computed = [
        e.sql()[:60]
        for e in statement.expressions
        if not isinstance(e.unalias(), (exp.Star, exp.Column))
        and json_path(e.unalias()) is None
        and e.find(exp.AggFunc, exp.Window) is None
    ]
    if computed:
        problems.append(
            f"Return the columns themselves instead of {'; '.join(computed[:3])}: "
            "the analyst does the calculation."
        )
    return problems


def key_problems(structure: FetchStructure, catalog: FetchCatalog) -> list[str]:
    """Tables whose columns are listed without the key that identifies their rows."""
    problems = []
    for source in structure.sources:
        shown = structure.outputs[source.alias]
        missing = [c for c in catalog.row_key(source.table) if c not in shown]
        if shown and missing:
            problems.append(
                f"Select {source.alias}.*: its row key ({', '.join(missing)}) is "
                "not in the result."
            )
    return problems


def width_issues(structure: FetchStructure, catalog: FetchCatalog) -> list[str]:
    """Tables that leave useful columns out of the result."""
    issues = []
    for source in structure.sources:
        useful = [
            c["name"]
            for c in catalog.tables[source.table]["columns"]
            if not c.get("is_not_useful")
        ]
        missing = [c for c in useful if c not in structure.outputs[source.alias]]
        if missing:
            issues.append(
                f"{source.name} leaves out {len(missing)} of {len(useful)} columns "
                f"({', '.join(missing[:6])}); select {source.alias}.* so the "
                "analyst has them."
            )
    return issues


def name_issues(structure: FetchStructure, catalog: FetchCatalog) -> list[str]:
    """Ids whose names are in a table the query does not join."""
    read = {s.table for s in structure.sources}
    issues = {}
    for edge in catalog.edges:
        table = edge.target[0]
        if not edge.verified or edge.source[0] not in read or table in read:
            continue
        names = [
            c["name"]
            for c in catalog.tables[table]["columns"]
            if _NAME_LIKE.search(c["name"])
        ]
        if names:
            issues[table] = (
                f"{'.'.join(edge.source)} is an id; {table} holds its name "
                f"({', '.join(names[:3])}). LEFT JOIN {table} if the question "
                "reports or filters by it."
            )
    return list(issues.values())


#: A key that matches fewer rows than this makes an inner join worth a thought.
_FULL = 0.995


def join_issues(
    structure: FetchStructure, path: JoinPath | None, described: list[str]
) -> list[str]:
    """Joins off the cheapest path, and inner joins that drop rows.

    *described* is *path* as the model reads it.
    """
    if path is None:
        return []
    table = {s.name: s.table for s in structure.sources}
    steps = {_step_key(s): s for s in path.steps}
    issues, off_path = [], False
    for join in structure.joins:
        step = steps.get(_join_key(join, table))
        if step is None:
            # A key the two tables both lead to is as good as the key itself.
            off_path = off_path or not join.verified or bool(path.via)
            continue
        if join.kind != "inner":
            continue
        share = (
            step.left_matched if table[join.left] == step.left else step.right_matched
        )
        if share < _FULL:
            issues.append(
                f"The inner join of {join.right} keeps only {share:.0%} of the "
                f"{join.left} rows. Use LEFT JOIN if the question is about all of "
                f"them; keep the inner join if it needs a {join.right} record."
            )
    if off_path and not path.unreachable:
        issues.append(
            "The query does not join the tables along their keys. The shortest way "
            "through the keys is: " + "; ".join(described) + "."
        )
    return issues


def _step_key(step: JoinStep) -> frozenset[frozenset[str]]:
    return frozenset(frozenset((k.left.lower(), k.right.lower())) for k in step.on)


def _join_key(join: FetchJoin, table: dict[str, str]) -> frozenset[frozenset[str]]:
    def physical(column: str) -> str:
        name, rest = column.split(".", 1)
        return f"{table[name]}.{rest}".lower()

    return frozenset(frozenset((physical(k.left), physical(k.right))) for k in join.on)
