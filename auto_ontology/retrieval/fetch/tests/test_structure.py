# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import sqlglot
import pytest

from auto_ontology.retrieval.fetch.contract import FetchFilter
from auto_ontology.retrieval.fetch.structure import (
    FetchStructure,
    match_sources,
    read_structure,
    to_filter,
)
from auto_ontology.retrieval.fetch.tests.fakes import sales_catalog


def _read(sql: str) -> FetchStructure:
    return read_structure(
        sqlglot.parse_one(sql, dialect="postgres"), sales_catalog(), "postgres"
    )


def _filters(where: str) -> list[FetchFilter]:
    structure = _read(f"SELECT o.* FROM orders o WHERE {where}")
    return [
        to_filter(c, structure.names, "postgres", "question")
        for c in structure.conditions
    ]


def test_a_table_is_named_by_its_role_only_when_read_twice() -> None:
    structure = _read(
        "SELECT * FROM orders o JOIN customers buyer ON buyer.id = o.customer "
        "JOIN customers manager ON manager.id = buyer.boss"
    )

    assert [s.name for s in structure.sources] == ["orders", "buyer", "manager"]
    assert structure.outputs["buyer"] == {"id", "region", "boss"}


def test_a_join_has_its_keys_cardinality_and_backing() -> None:
    structure = _read(
        "SELECT * FROM orders o LEFT JOIN customers c ON c.id = o.customer "
        "JOIN refunds r ON o.id = r.order_id"
    )

    customers, refunds = structure.joins
    assert (customers.left, customers.kind, customers.right) == (
        "orders",
        "left",
        "customers",
    )
    assert customers.on[0].model_dump() == {
        "left": "orders.customer",
        "right": "customers.id",
    }
    assert (customers.cardinality, customers.verified) == ("N:1", True)
    assert (refunds.cardinality, refunds.condition) == ("1:N", None)


def test_children_of_one_parent_are_a_verified_join() -> None:
    join = _read(
        "SELECT * FROM refunds r JOIN notes n ON n.order_id = r.order_id"
    ).joins[0]

    assert join.verified
    assert join.cardinality == "unknown"


def test_a_join_no_key_backs_is_not_verified() -> None:
    join = _read("SELECT * FROM orders o JOIN refunds r ON r.id = o.id").joins[0]

    assert not join.verified


def test_an_inner_on_condition_about_one_table_is_a_filter() -> None:
    sql = "SELECT * FROM orders o {} JOIN customers c ON c.id = o.customer AND c.region = 'EU'"

    inner, left = _read(sql.format("")), _read(sql.format("LEFT"))

    assert len(inner.conditions) == 1 and inner.joins[0].condition is None
    assert left.conditions == []
    assert "'EU'" in (left.joins[0].condition or "")


@pytest.mark.parametrize(
    ("where", "column", "op", "value"),
    [
        ("o.amount > -5", "orders.amount", ">", -5),
        ("o.day >= DATE '2024-01-01'", "orders.day", ">=", "2024-01-01"),
        ("o.amount NOT IN (1, 2.5)", "orders.amount", "not_in", [1, 2.5]),
        ("o.amount BETWEEN 1 AND 2", "orders.amount", "between", [1, 2]),
        ("o.day IS NULL", "orders.day", "is_null", None),
        ("o.day IS NOT NULL", "orders.day", "is_not_null", None),
        ("NOT o.day IS NULL", "orders.day", "is_not_null", None),
        ("(o.extra->'a'->>'b')::numeric > 3", "orders.extra.a.b", ">", 3),
        ("o.extra->>'k' ILIKE 'x%'", "orders.extra.k", "ilike", "x%"),
    ],
)
def test_a_simple_condition_is_read_field_by_field(
    where: str, column: str, op: str, value: object
) -> None:
    (found,) = _filters(where)

    assert (found.column, found.op, found.value) == (column, op, value)


@pytest.mark.parametrize(
    "where",
    ["o.amount > 1 OR o.amount < 0", "o.extra->>'k' NOT LIKE 'x%'", "o.id = o.amount"],
)
def test_any_other_condition_is_an_expression_over_result_names(where: str) -> None:
    (found,) = _filters(where)

    assert (found.op, found.column) == ("expr", None)
    assert '"orders".' in found.value


def test_a_filter_finds_its_declared_source_by_sql_then_by_columns() -> None:
    sql = (
        "SELECT o.* FROM orders o "
        "WHERE (o.extra->>'k')::numeric > 3 AND o.day IS NOT NULL AND o.amount = 1"
    )
    statement = sqlglot.parse_one(sql, dialect="postgres")
    declared = [
        {"condition": "o.day is not null", "source": "question"},
        {"condition": "o.extra->>'k' > 3", "source": "kb"},
        {"condition": "((", "source": "kb"},
    ]

    matched = match_sources(
        _read(sql), statement, declared, sales_catalog(), "postgres"
    )

    assert [m and m["source"] for m in matched] == ["kb", "question", None]
