# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The cheapest joins that connect a set of tables: a Steiner tree in Neo4j.

Neo4j holds a copy of each database's join graph: a node per table, and a
``JOINS`` relationship per key with the share of rows on both sides that have a
match. The catalog stays the source; :func:`sync` rebuilds the copy. The tree
comes from the Graph Data Science library.

A join costs 1, plus the share of referencing rows without a match, plus half
the share of referenced rows nothing points at, plus 1 when no data backs the
key. So the fewest joins win, and between equals the one that loses fewer rows.

Without ``NEO4J_URI`` there are no join paths, and a fetch works as before.
"""

from __future__ import annotations

import logging
import os
import threading
from functools import cache
from typing import Any

from auto_ontology.connectors.base import SQLDatabase
from auto_ontology.dal.attributes import (
    fetch_direct_join_edges,
    semantic_fk_is_data_backed,
)
from auto_ontology.retrieval.fetch.contract import JoinKey, JoinPath, JoinStep
from auto_ontology.retrieval.text_to_sql.chat_sql import execute_chat_sql
from auto_ontology.utils.sql_identifiers import quoted_identifier

logger = logging.getLogger(__name__)

_sync_lock = threading.Lock()

_PROJECT = """
MATCH (a:Table {database: $database})-[j:JOINS]->(b:Table)
WITH gds.graph.project($graph, a, b, {relationshipProperties: {cost: j.cost}},
                       {undirectedRelationshipTypes: ['*']}) AS g
RETURN g.graphName AS name
"""
_TREE = """
MATCH (t:Table {database: $database}) WHERE t.name IN $tables
WITH collect(id(t)) AS ids
UNWIND ids AS source
CALL (ids, source) {
  CALL gds.steinerTree.stream($graph, {
    sourceNode: source, targetNodes: [i IN ids WHERE i <> source],
    relationshipWeightProperty: 'cost', applyRerouting: true})
  YIELD nodeId, parentId, weight
  RETURN collect([gds.util.asNode(nodeId).name, gds.util.asNode(parentId).name]) AS pairs,
         sum(weight) AS cost
}
RETURN pairs, cost ORDER BY cost, size(pairs) LIMIT 1
"""


@cache
def _driver() -> Any | None:
    uri = os.environ.get("NEO4J_URI")
    if not uri:
        return None
    try:
        import neo4j
    except ImportError:
        logger.warning("NEO4J_URI is set but the graph extra is not installed")
        return None
    user = os.environ.get("NEO4J_USER", "neo4j")
    return neo4j.GraphDatabase.driver(
        uri,
        auth=(user, os.environ.get("NEO4J_PASSWORD", "")),
        notifications_min_severity="OFF",
    )


def _run(statement: str, **parameters: Any) -> list[dict[str, Any]]:
    records, _, _ = _driver().execute_query(statement, parameters_=parameters)
    return [r.data() for r in records]


def table_edges(tables: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The keys between *tables*, the column pairs of a composite key together."""
    pk = {t["name"]: {str(c).lower() for c in t.get("pk") or []} for t in tables}
    by_pair: dict[tuple[str, str, bool], list[dict[str, str]]] = {}
    for edge in fetch_direct_join_edges([str(t["id"]) for t in tables]):
        verified = edge["kind"] == "declared" or semantic_fk_is_data_backed(
            edge.get("method")
        )
        key = (edge["source_table"], edge["target_table"], verified)
        by_pair.setdefault(key, []).append(edge)
    edges = []
    for (source, target, verified), pairs in by_pair.items():
        columns = [(e["source_column"], e["target_column"]) for e in pairs]
        targets = {b.lower() for _, b in columns}
        composite = (
            len(columns) > 1
            and len(targets) == len(columns)
            and targets == pk.get(target)
        )
        for on in [columns] if composite else [[c] for c in columns]:
            edges.append(
                {"source": source, "target": target, "on": on, "verified": verified}
            )
    return edges


def _matched(
    connector: SQLDatabase, edge: dict[str, Any], schemas: dict[str, str]
) -> tuple[float, float]:
    """The share of rows with a match, of the referencing and referenced table."""
    dialect = getattr(connector, "dialect", None) or "postgres"

    def quoted(name: str) -> str:
        return quoted_identifier(name, dialect)

    def named(table: str) -> str:
        return f"{quoted(schemas[table])}.{quoted(table)}"

    source, target = named(edge["source"]), named(edge["target"])
    on = " AND ".join(f"s.{quoted(a)} = t.{quoted(b)}" for a, b in edge["on"])
    sql = (
        f"SELECT (SELECT COUNT(*) FROM {source}) AS a, "
        f"(SELECT COUNT(*) FROM {source} s WHERE EXISTS "
        f"(SELECT 1 FROM {target} t WHERE {on})) AS b, "
        f"(SELECT COUNT(*) FROM {target}) AS c, "
        f"(SELECT COUNT(*) FROM {target} t WHERE EXISTS "
        f"(SELECT 1 FROM {source} s WHERE {on})) AS d"
    )
    a, b, c, d = map(int, execute_chat_sql(connector, sql, kind="join match").iloc[0])
    return (b / a if a else 0.0), (d / c if c else 0.0)


def join_cost(left_matched: float, right_matched: float, verified: bool) -> float:
    return 1 + (1 - left_matched) + (1 - right_matched) / 2 + (0 if verified else 1)


def sync(database: str, tables: list[dict[str, Any]], connector: SQLDatabase) -> int:
    """Rebuild *database*'s join graph from its catalog *tables*."""
    schemas = {t["name"]: t.get("schema_name") or "public" for t in tables}
    rows = []
    for edge in table_edges(tables):
        left, right = _matched(connector, edge, schemas)
        if not left:
            continue  # a key no row uses joins nothing
        rows.append(
            {
                "source": edge["source"],
                "target": edge["target"],
                "left_columns": [a for a, _ in edge["on"]],
                "right_columns": [b for _, b in edge["on"]],
                "left_matched": round(left, 4),
                "right_matched": round(right, 4),
                "verified": edge["verified"],
                "cost": join_cost(left, right, edge["verified"]),
            }
        )
    _run("MATCH (t:Table {database: $database}) DETACH DELETE t", database=database)
    _run(
        "UNWIND $names AS name CREATE (:Table {database: $database, name: name})",
        database=database,
        names=list(schemas),
    )
    _run(
        "UNWIND $rows AS r "
        "MATCH (a:Table {database: $database, name: r.source}) "
        "MATCH (b:Table {database: $database, name: r.target}) "
        "CREATE (a)-[j:JOINS]->(b) "
        "SET j = {left_columns: r.left_columns, right_columns: r.right_columns, "
        "left_matched: r.left_matched, right_matched: r.right_matched, "
        "verified: r.verified, cost: r.cost}",
        database=database,
        rows=rows,
    )
    _run("CALL gds.graph.drop($graph, false) YIELD graphName", graph=_graph(database))
    return len(rows)


def _graph(database: str) -> str:
    return f"joins-{database}"


def _ready(database: str, tables: list[dict[str, Any]], connector: SQLDatabase) -> bool:
    """Make sure the graph and its in-memory projection exist."""
    with _sync_lock:
        known = _run(
            "MATCH (t:Table {database: $database}) RETURN t.name AS name",
            database=database,
        )
        if {r["name"] for r in known} != {t["name"] for t in tables}:
            sync(database, tables, connector)
        graph = _graph(database)
        if not _run("RETURN gds.graph.exists($graph) AS found", graph=graph)[0][
            "found"
        ]:
            return bool(_run(_PROJECT, database=database, graph=graph)[0]["name"])
    return True


def join_path(
    database: str,
    names: list[str],
    tables: list[dict[str, Any]],
    connector: SQLDatabase,
) -> JoinPath | None:
    """The cheapest joins between the tables called *names*.

    *tables* are all the tables of the database. ``None`` for fewer than two
    names, and when there is no graph database to ask.
    """
    names = sorted(set(names))
    if len(names) < 2 or _driver() is None:
        return None
    try:
        if not _ready(database, tables, connector):
            return None
        found = _run(_TREE, database=database, graph=_graph(database), tables=names)
        pairs = [tuple(p) for p in found[0]["pairs"] if p[0] != p[1]] if found else []
        steps = [_step(database, a, b) for a, b in pairs]
    except Exception:  # noqa: BLE001 — a fetch must not fail for want of a hint
        logger.warning("No join path for %s", names, exc_info=True)
        return None
    joined = {t for pair in pairs for t in pair}
    return JoinPath(
        tables=names,
        via=sorted(joined - set(names)),
        steps=steps,
        unreachable=[n for n in names if n not in joined],
    )


def _step(database: str, a: str, b: str) -> JoinStep:
    """The cheapest key between two tables the tree connects."""
    row = _run(
        "MATCH (x:Table {database: $database, name: $a})-[j:JOINS]-"
        "(y:Table {database: $database, name: $b}) "
        "RETURN startNode(j).name AS left, endNode(j).name AS right, "
        "properties(j) AS j ORDER BY j.cost, j.left_columns LIMIT 1",
        database=database,
        a=a,
        b=b,
    )[0]
    key = row["j"]
    return JoinStep(
        left=row["left"],
        right=row["right"],
        on=[
            JoinKey(left=f"{row['left']}.{x}", right=f"{row['right']}.{y}")
            for x, y in zip(key["left_columns"], key["right_columns"], strict=True)
        ],
        left_matched=key["left_matched"],
        right_matched=key["right_matched"],
    )
