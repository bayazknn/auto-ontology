# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measure a database's columns on their rows and keep what readers need.

The full profile goes to whoever asked (the review list). Two facts go into the
catalog: the value notes of each column and JSON key, and whether a column is
unique over the whole table. Both hold for any database in the catalog, compiled
or not, and cost no model call.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

from auto_ontology.connectors.base import SQLDatabase
from auto_ontology.dal.datasources import (
    store_column_distinct_ratios,
    store_column_uniqueness,
    store_column_value_notes,
)
from auto_ontology.retrieval.text_to_sql.react.jsonb_render import is_json_type
from auto_ontology.semantic.column_profile import MAX_ROWS, TableProfile, profile_table
from auto_ontology.semantic.visit_enter import (
    UNIQUE_RATIO,
    pii_column_names,
    table_distinct_ratios,
)

logger = logging.getLogger(__name__)


def profile_tables(
    connector: SQLDatabase, tables: Sequence[dict[str, Any]], max_rows: int = MAX_ROWS
) -> tuple[list[TableProfile], dict[str, str]]:
    """The profile of each of *tables*, and why the others have none.

    Columns tagged ``PII`` are not read.
    """
    profiles: list[TableProfile] = []
    skipped: dict[str, str] = {}
    for table in tables:
        try:
            withheld = pii_column_names(table["columns"])
            profiles.append(profile_table(connector, table, max_rows, withheld))
        except Exception as error:  # noqa: BLE001 — one odd table must not stop the rest
            logger.warning("Could not profile %s", table["name"], exc_info=True)
            skipped[table["name"]] = f"{type(error).__name__}: {error}"[:300]
    return profiles, skipped


def store_facts(
    connector: SQLDatabase,
    tables: Sequence[dict[str, Any]],
    profiles: Sequence[TableProfile],
) -> int:
    """Keep the value notes and the uniqueness of *profiles*; how many columns have a note."""
    by_name = {t["name"]: t for t in tables}
    noted = 0
    for profile in profiles:
        table = by_name[profile.table]
        notes = column_notes(table, profile)
        store_column_value_notes(table["id"], notes)
        noted += sum(map(bool, notes.values()))
        ratios = whole_table_ratios(connector, table, profile)
        store_column_distinct_ratios(table["id"], ratios)
        store_column_uniqueness(
            table["id"], {c: ratio >= UNIQUE_RATIO for c, ratio in ratios.items()}
        )
    return noted


def column_notes(
    table: dict[str, Any], profile: TableProfile
) -> dict[str, dict[str, list[str]]]:
    """By column, its notes by key path; the column itself is the path ``""``.

    A measured column without a note is in it too: what an earlier run said
    about it no longer holds.
    """
    found: dict[str, dict[str, list[str]]] = {}
    for column in table["columns"]:
        whole = f"{table['name']}.{column['name']}"
        entries = [
            c
            for c in profile.columns
            if c.name == whole
            or (
                is_json_type(column.get("data_type")) and c.name.startswith(f"{whole}.")
            )
        ]
        if entries:
            found[column["name"]] = {
                c.name[len(whole) + 1 :]: c.notes for c in entries if c.notes
            }
    return found


def whole_table_ratios(
    connector: SQLDatabase, table: dict[str, Any], profile: TableProfile
) -> dict[str, float]:
    """The share of distinct values of each column that is not JSON.

    One that looks unique in the rows read is counted by the database, over the
    whole table and by its own idea of equal; without that count it gets none.
    """
    plain = {
        f"{table['name']}.{c['name']}": c["name"]
        for c in table["columns"]
        if not is_json_type(c.get("data_type"))
    }
    ratios = {
        plain[c.name]: c.distinct / filled
        for c in profile.columns
        if c.name in plain and (filled := round(c.rows * (1 - c.missing)))
    }
    candidates = [name for name, ratio in ratios.items() if ratio >= UNIQUE_RATIO]
    counted = table_distinct_ratios(
        connector,
        table["name"],
        connector.qualify(table.get("schema_name"), table["name"]),
        candidates,
    )
    repeated = {n: r for n, r in ratios.items() if r < UNIQUE_RATIO}
    return repeated | counted
