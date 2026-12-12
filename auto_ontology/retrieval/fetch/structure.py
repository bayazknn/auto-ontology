# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read the tables, joins and filters out of a fetch query.

They are derived from the SQL rather than asked of the model, so they cannot
disagree with the query that runs. Only where a filter comes from is the
model's to say.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import sqlglot
from sqlglot import exp
from sqlglot.optimizer.qualify import qualify
from sqlglot.schema import MappingSchema

from auto_ontology.retrieval.fetch.catalog import FetchCatalog
from auto_ontology.retrieval.fetch.contract import FetchFilter, FetchJoin, JoinKey

_JSON_READ = (exp.JSONExtract, exp.JSONExtractScalar)
_OPS = {
    exp.EQ: "=",
    exp.NEQ: "!=",
    exp.LT: "<",
    exp.LTE: "<=",
    exp.GT: ">",
    exp.GTE: ">=",
    exp.Like: "like",
    exp.ILike: "ilike",
}


@dataclass
class Source:
    """One table in FROM or JOIN: its name in the result and its SQL alias."""

    name: str
    alias: str
    table: str


@dataclass
class FetchStructure:
    statement: exp.Select  # qualified: stars expanded, every column with its alias
    sources: list[Source]
    joins: list[FetchJoin]
    conditions: list[exp.Expression]  # WHERE and one-table ON conditions, ANDed
    outputs: dict[str, set[str]] = field(default_factory=dict)  # alias → plain columns

    @property
    def names(self) -> dict[str, str]:
        return {s.alias: s.name for s in self.sources}


def json_path(node: exp.Expression) -> tuple[exp.Column, tuple[str, ...]] | None:
    """The column and keys of one ``col -> 'a' ->> 'b'`` read, maybe cast."""
    while isinstance(node, (exp.Paren, exp.Cast)):
        node = node.this
    keys: list[str] = []
    while isinstance(node, (*_JSON_READ, exp.Paren)):
        if isinstance(node, _JSON_READ):
            path = node.expression
            if isinstance(path, exp.JSONPath):
                parts = path.find_all(exp.JSONPathKey, exp.JSONPathSubscript)
                keys = [str(p.this) for p in parts] + keys
            else:
                keys = [path.name, *keys]
        node = node.this
    if isinstance(node, exp.Column) and keys and all(keys):
        return node, tuple(keys)
    return None


def conjuncts(node: exp.Expression | None) -> list[exp.Expression]:
    if node is None:
        return []
    inner = node.unnest()
    if isinstance(inner, exp.And):
        return [*conjuncts(inner.left), *conjuncts(inner.right)]
    return [inner]


def from_tables(statement: exp.Select) -> list[exp.Expression]:
    from_ = statement.args.get("from_") or statement.args.get("from")
    joins = statement.args.get("joins") or []
    return [*([from_.this] if from_ else []), *(j.this for j in joins)]


def _qualified(
    statement: exp.Select, catalog: FetchCatalog, dialect: str | None
) -> exp.Select:
    tree = statement.copy()
    for table in tree.find_all(exp.Table):
        table.set("db", None)
        table.set("catalog", None)
    schema = MappingSchema(
        {
            name: {c["name"]: c["data_type"] or "text" for c in table["columns"]}
            for name, table in catalog.tables.items()
        },
        dialect=dialect,
        normalize=False,
    )
    return qualify(tree, schema=schema, dialect=dialect, validate_qualify_columns=False)


def _sources(tree: exp.Select, catalog: FetchCatalog) -> list[Source]:
    spelled = {name.lower(): name for name in catalog.tables}
    read = [(t.alias_or_name, spelled[t.name.lower()]) for t in from_tables(tree)]
    tables = [table for _, table in read]
    return [
        Source(alias if tables.count(table) > 1 else table, alias, table)
        for alias, table in read
    ]


def read_structure(
    statement: exp.Select, catalog: FetchCatalog, dialect: str | None
) -> FetchStructure:
    """The parts of *statement*, which passed the shape rules."""
    tree = _qualified(statement, catalog, dialect)
    sources = _sources(tree, catalog)
    by_alias = {s.alias: s for s in sources}
    conditions = conjuncts(tree.args["where"].this) if tree.args.get("where") else []
    joins = []
    for position, join in enumerate(tree.args.get("joins") or [], start=1):
        kind = (join.side or join.kind or "inner").lower()
        on = conjuncts(join.args.get("on"))
        if kind == "inner":
            # On an inner join these pick rows just as WHERE does.
            conditions += [c for c in on if len(_aliases(c) & set(by_alias)) == 1]
            on = [c for c in on if len(_aliases(c) & set(by_alias)) != 1]
        joins.append(
            _join(kind, on, sources[:position], sources[position], catalog, dialect)
        )
    outputs: dict[str, set[str]] = {s.alias: set() for s in sources}
    for item in tree.expressions:
        value = item.unalias()
        if isinstance(value, exp.Column) and value.table in outputs:
            outputs[value.table].add(value.name)
    return FetchStructure(tree, sources, joins, conditions, outputs)


def _aliases(node: exp.Expression) -> set[str]:
    return {c.table for c in node.find_all(exp.Column)}


def _join(
    kind: str,
    on: list[exp.Expression],
    before: list[Source],
    right: Source,
    catalog: FetchCatalog,
    dialect: str | None,
) -> FetchJoin:
    earlier = {s.alias: s for s in before}
    pairs: list[tuple[Source, str, str]] = []
    plain = True
    for condition in on:
        pair = None
        if isinstance(condition, exp.EQ):
            a, b = condition.left.unnest(), condition.right.unnest()
            if isinstance(a, exp.Column) and isinstance(b, exp.Column):
                if a.table == right.alias:
                    a, b = b, a
                if a.table in earlier and b.table == right.alias:
                    pair = (earlier[a.table], a.name, b.name)
        if pair and (not pairs or pairs[0][0] is pair[0]):
            pairs.append(pair)
        else:
            plain = False
    if pairs:
        left = pairs[0][0]
    else:
        read = {a for c in on for a in _aliases(c)}
        left = next((s for s in before if s.alias in read), before[-1])
    names = {s.alias: s.name for s in [*before, right]}
    condition_sql = " AND ".join(
        _renamed(c, names).sql(dialect=dialect)
        for c in (exp.paren(c) if isinstance(c, exp.Or) else c for c in on)
    )
    cardinality = "unknown"
    if pairs:
        one_left = catalog.is_unique(left.table, {a for _, a, _ in pairs})
        one_right = catalog.is_unique(right.table, {b for _, _, b in pairs})
        cardinality = {
            (True, True): "1:1",
            (True, False): "1:N",
            (False, True): "N:1",
        }.get((one_left, one_right), "unknown")
    return FetchJoin(
        left=left.name,
        right=right.name,
        kind=kind,
        on=[
            JoinKey(left=f"{left.name}.{a}", right=f"{right.name}.{b}")
            for _, a, b in pairs
        ],
        condition=None if plain or not on else condition_sql,
        cardinality=cardinality,
        verified=bool(pairs)
        and all(
            catalog.is_verified((left.table, a), (right.table, b)) for _, a, b in pairs
        ),
    )


def _renamed(node: exp.Expression, names: dict[str, str]) -> exp.Expression:
    """*node* with each table alias replaced by the table's name in the result."""
    node = node.copy()
    for column in node.find_all(exp.Column):
        if column.table in names:
            column.set("table", exp.to_identifier(names[column.table], quoted=True))
    return node


# -- filters -----------------------------------------------------------------


def _literal(node: exp.Expression) -> Any:
    """The value of a literal; ``ValueError`` for anything else."""
    node = node.unnest()
    if isinstance(node, exp.Cast):  # DATE '2024-01-01'
        node = node.this
    if isinstance(node, exp.Neg):
        value = _literal(node.this)
        if isinstance(value, str):
            raise ValueError(node)
        return -value
    if isinstance(node, exp.Boolean):
        return node.this
    if not isinstance(node, exp.Literal):
        raise ValueError(node)
    if node.is_string:
        return node.this
    return int(node.this) if node.this.isdigit() else float(node.this)


def _column(node: exp.Expression, names: dict[str, str]) -> str:
    """``table.column[.key]``; ``ValueError`` when *node* is not one column."""
    node = node.unnest()
    if isinstance(node, exp.Column) and node.table in names:
        return f"{names[node.table]}.{node.name}"
    if (path := json_path(node)) and path[0].table in names:
        return ".".join([names[path[0].table], path[0].name, *path[1]])
    raise ValueError(node)


def _fields(node: exp.Expression, names: dict[str, str]) -> dict[str, Any]:
    negated = isinstance(node, exp.Not)
    inner = node.this.unnest() if negated else node
    if inner.args.get("negate"):  # how sqlglot reads IS NOT NULL and NOT LIKE
        negated = not negated
    if isinstance(inner, exp.Is) and isinstance(inner.expression, exp.Null):
        op = "is_not_null" if negated else "is_null"
        return {"column": _column(inner.this, names), "op": op}
    if isinstance(inner, exp.In) and not inner.args.get("query"):
        values = [_literal(v) for v in inner.expressions]
        op = "not_in" if negated else "in"
        return {"column": _column(inner.this, names), "op": op, "value": values}
    if negated:
        raise ValueError(node)
    if isinstance(inner, exp.Between):
        bounds = [_literal(inner.args["low"]), _literal(inner.args["high"])]
        return {"column": _column(inner.this, names), "op": "between", "value": bounds}
    if type(inner) in _OPS:
        return {
            "column": _column(inner.this, names),
            "op": _OPS[type(inner)],
            "value": _literal(inner.expression),
        }
    raise ValueError(node)


def to_filter(
    condition: exp.Expression,
    names: dict[str, str],
    dialect: str | None,
    source: str,
    knowledge_id: int | None = None,
) -> FetchFilter:
    try:
        fields = _fields(condition, names)
    except ValueError:
        fields = {"op": "expr", "value": _renamed(condition, names).sql(dialect)}
    return FetchFilter(**fields, source=source, knowledge_id=knowledge_id)


def match_sources(
    structure: FetchStructure,
    statement: exp.Select,
    declared: list[dict[str, Any]],
    catalog: FetchCatalog,
    dialect: str | None,
) -> list[dict[str, Any] | None]:
    """For each of the structure's conditions, the *declared* entry about it.

    Matched as SQL, then by the columns read: the model may trim a cast or an
    alias when it repeats a condition.
    """
    candidates: list[tuple[str, frozenset[str], dict[str, Any]]] = []
    for entry in declared:
        probe = statement.copy()
        try:
            probe.set(
                "where",
                exp.Where(
                    this=sqlglot.parse_one(
                        str(entry.get("condition") or ""), dialect=dialect
                    )
                ),
            )
            where = _qualified(probe, catalog, dialect).args["where"]
        except sqlglot.errors.SqlglotError:
            continue
        candidates += [
            (c.sql().lower(), _columns(c), entry) for c in conjuncts(where.this)
        ]
    matched: list[dict[str, Any] | None] = []
    for condition in structure.conditions:
        key, columns = condition.sql().lower(), _columns(condition)
        same = [e for sql, _, e in candidates if sql == key]
        close = [e for _, read, e in candidates if read == columns]
        matched.append(next(iter([*same, *close]), None))
    return matched


def _columns(node: exp.Expression) -> frozenset[str]:
    return frozenset(c.sql().lower() for c in node.find_all(exp.Column))
