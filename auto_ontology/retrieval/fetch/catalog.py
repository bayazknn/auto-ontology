# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The catalog facts a fetch is checked against and described with."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from auto_ontology.connectors.base import SQLDatabase
from auto_ontology.dal.attributes import (
    fetch_direct_join_edges,
    semantic_fk_is_data_backed,
)
from auto_ontology.dal.datasources import fetch_table_key_profile, fetch_tables_by_ids
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext
from auto_ontology.retrieval.text_to_sql.react.fanout import KeyProfile
from auto_ontology.retrieval.text_to_sql.react.run_sql import catalog_for

#: (table name, column name), as the catalog spells them.
ColumnId = tuple[str, str]


@dataclass(frozen=True)
class Edge:
    """A foreign key: *source* references *target*."""

    source: ColumnId
    target: ColumnId
    verified: bool


@dataclass
class FetchCatalog:
    """Tables by physical name, in :func:`fetch_tables_by_ids`'s shape.

    Holds the tables a query reads and the ones their foreign keys point at.
    """

    tables: dict[str, dict[str, Any]]
    edges: list[Edge] = field(default_factory=list)
    profiles: dict[str, KeyProfile] = field(default_factory=dict)

    def row_key(self, table: str) -> list[str]:
        """The primary key, else a column profiled unique, else nothing."""
        columns = [c["name"] for c in self.tables[table]["columns"]]
        if pk := self.tables[table].get("pk"):
            spelled = {c.lower(): c for c in columns}
            return [spelled.get(str(c).lower(), str(c)) for c in pk]
        unique = self.profiles.get(table, KeyProfile()).unique
        return next(([c] for c in columns if c.lower() in unique), [])

    def is_unique(self, table: str, columns: set[str]) -> bool:
        """Whether one value of *columns* is known to pick at most one row."""
        profile = self.profiles.get(table, KeyProfile())
        lowered = {c.lower() for c in columns}
        return bool(lowered & profile.unique) or bool(
            profile.pk and set(profile.pk) <= lowered
        )

    def is_verified(self, left: ColumnId, right: ColumnId) -> bool:
        """Whether data-backed keys connect the two columns.

        Directly, or through a key both lead to: two child tables joined on
        the parent's id they share.
        """
        reached, queue = {left}, [left]
        while queue:
            column = queue.pop()
            for edge in self.edges:
                if edge.verified and column in (edge.source, edge.target):
                    other = edge.target if column == edge.source else edge.source
                    if other not in reached:
                        reached.add(other)
                        queue.append(other)
        return right in reached


def _table_ids(ctx: ToolContext, connector: SQLDatabase) -> dict[str, str]:
    """The ids of the database's tables, by lower-case name."""
    catalog_for(ctx, connector)  # fills ctx.schemas
    ids: dict[str, str] = {}
    for owner in (ctx.schemas.get(connector.database_name) or {}).values():
        frame = getattr(owner, "tables_df", None)
        if frame is not None and "id" in frame and "table_name" in frame:
            ids.update(zip(frame["table_name"].str.lower(), frame["id"].astype(str)))
    return ids


def all_tables(ctx: ToolContext, connector: SQLDatabase) -> list[dict[str, Any]]:
    """Every table of the database, in :func:`fetch_tables_by_ids`'s shape."""
    return fetch_tables_by_ids(list(_table_ids(ctx, connector).values()))


def load_catalog(
    ctx: ToolContext, connector: SQLDatabase, names: set[str]
) -> FetchCatalog:
    """The catalog of the tables called *names*, and of those they reference."""
    ids = _table_ids(ctx, connector)
    read = fetch_tables_by_ids([ids[n.lower()] for n in names if n.lower() in ids])
    targets = {
        str(c["semantic_fk"]).split(".")[-2].lower()
        for t in read
        for c in t["columns"]
        if str(c.get("semantic_fk") or "").count(".") >= 1
    } - {t["name"].lower() for t in read}
    tables = [*read, *fetch_tables_by_ids([ids[t] for t in targets if t in ids])]
    edges = [
        Edge(
            (e["source_table"], e["source_column"]),
            (e["target_table"], e["target_column"]),
            e["kind"] == "declared" or semantic_fk_is_data_backed(e.get("method")),
        )
        for e in fetch_direct_join_edges([str(t["id"]) for t in tables])
    ]
    profiles = {
        t["name"]: KeyProfile.from_catalog(row)
        for t in read
        if (row := fetch_table_key_profile(str(t["id"])))
    }
    return FetchCatalog({t["name"]: t for t in tables}, edges, profiles)
