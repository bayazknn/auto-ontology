# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reads and writes of the business layer: formulas, and agreed value spellings.

A database's rows are replaced together, so a reload leaves nothing stale.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import delete, insert, select, update

from auto_ontology.dal import schema as s
from auto_ontology.dal.session import store, write_transaction


def _columns_of(database: str):
    return (
        select(s.catalog_column.c.id)
        .join(s.catalog_table, s.catalog_table.c.id == s.catalog_column.c.table_id)
        .join(s.catalog_schema, s.catalog_schema.c.id == s.catalog_table.c.schema_id)
        .join(
            s.catalog_database,
            s.catalog_database.c.id == s.catalog_schema.c.database_id,
        )
        .where(s.catalog_database.c.name == database)
    )


def replace_formulas(database: str, formulas: list[dict[str, Any]]) -> None:
    """*formulas* hold the columns of ``business_formula`` except its ids."""
    owner = select(s.catalog_database.c.id).where(s.catalog_database.c.name == database)
    with write_transaction():
        found = store().query_read(owner)
        if not found:
            raise KeyError(database)
        database_id = found[0]["id"]
        store().query_write(
            delete(s.business_formula).where(
                s.business_formula.c.database_id == database_id
            )
        )
        if formulas:
            store().query_write(
                insert(s.business_formula).values(
                    [{"database_id": database_id, **f} for f in formulas]
                )
            )


def replace_value_dictionaries(
    database: str, dictionaries: list[dict[str, Any]]
) -> None:
    """*dictionaries* hold the columns of ``business_value_dictionary``."""
    with write_transaction():
        store().query_write(
            delete(s.business_value_dictionary).where(
                s.business_value_dictionary.c.column_id.in_(_columns_of(database))
            )
        )
        if dictionaries:
            store().query_write(
                insert(s.business_value_dictionary).values(dictionaries)
            )


def set_column_description(column_id: str, description: str) -> None:
    """Document a column, such as a JSON column key by key."""
    with write_transaction():
        store().query_write(
            update(s.catalog_column)
            .where(s.catalog_column.c.id == column_id)
            .values(description=description)
        )


def fetch_formulas(database: str) -> list[dict[str, Any]]:
    formula = s.business_formula
    return [
        dict(row)
        for row in store().query_read(
            select(
                formula.c.position,
                formula.c.name,
                formula.c.kind,
                formula.c.description,
                formula.c.definition,
                formula.c.inputs,
                formula.c.builds_on,
            )
            .join(s.catalog_database, s.catalog_database.c.id == formula.c.database_id)
            .where(s.catalog_database.c.name == database)
            .order_by(formula.c.position)
        )
    ]


def fetch_value_dictionaries(database: str) -> list[dict[str, Any]]:
    """Each with its ``table`` and ``column`` name."""
    values = s.business_value_dictionary
    return [
        dict(row)
        for row in store().query_read(
            select(
                s.catalog_table.c.name.label("table"),
                s.catalog_column.c.name.label("column"),
                values.c.json_path,
                values.c.untidy,
                values.c.entries,
            )
            .join(s.catalog_column, s.catalog_column.c.id == values.c.column_id)
            .join(s.catalog_table, s.catalog_table.c.id == s.catalog_column.c.table_id)
            .where(values.c.column_id.in_(_columns_of(database)))
            .order_by(
                s.catalog_table.c.name, s.catalog_column.c.name, values.c.json_path
            )
        )
    ]
