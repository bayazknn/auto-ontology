# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest
import sqlglot

from auto_ontology.retrieval.fetch import rules
from auto_ontology.retrieval.fetch.structure import read_structure
from auto_ontology.retrieval.fetch.tests.fakes import sales_catalog


def _shape(sql: str) -> str:
    return " ".join(rules.shape_problems(sqlglot.parse_one(sql, dialect="postgres")))


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT o.*, c.* FROM orders o JOIN customers c ON c.id = o.customer WHERE o.amount > 1",
        "SELECT * FROM public.orders ORDER BY day",
        "SELECT o.id, (o.extra->>'k')::numeric AS k FROM orders o",
        "SELECT o.* FROM orders o WHERE EXISTS (SELECT 1 FROM refunds r WHERE r.order_id = o.id)",
        "SELECT o.* FROM orders o JOIN refunds USING (id)",
    ],
)
def test_raw_rows_pass(sql: str) -> None:
    assert _shape(sql) == ""


@pytest.mark.parametrize(
    ("sql", "says"),
    [
        ("SELECT count(*) FROM orders", "aggregates"),
        ("SELECT id, rank() OVER (ORDER BY day) FROM orders", "window"),
        ("SELECT customer FROM orders GROUP BY customer", "GROUP BY"),
        ("SELECT DISTINCT customer FROM orders LIMIT 5", "DISTINCT, LIMIT"),
        ("SELECT amount * 2 FROM orders", "the columns themselves"),
        (
            "SELECT * FROM orders WHERE amount > (SELECT avg(amount) FROM orders)",
            "aggregates",
        ),
        ("WITH a AS (SELECT * FROM orders) SELECT * FROM a", "No CTE"),
        ("SELECT * FROM (SELECT * FROM orders) o", "base tables"),
        (
            "SELECT * FROM orders o, jsonb_array_elements(o.extra) e",
            "base tables",
        ),
        ("SELECT * FROM orders o, customers c WHERE c.id = o.customer", "JOIN ... ON"),
        ("SELECT * FROM orders NATURAL JOIN customers", "JOIN ... ON"),
        ("SELECT id FROM orders UNION SELECT id FROM refunds", "single SELECT"),
        ("SELECT 1", "no table"),
    ],
)
def test_anything_calculated_or_nested_is_refused(sql: str, says: str) -> None:
    assert says in _shape(sql)


def test_listed_columns_need_the_row_key_and_should_be_wide() -> None:
    catalog = sales_catalog()

    def read(sql: str):
        return read_structure(sqlglot.parse_one(sql), catalog, "postgres")

    narrow = read("SELECT amount FROM orders")
    keyed = read("SELECT id, amount FROM orders")
    wide = read("SELECT * FROM orders")

    assert "row key (id)" in rules.key_problems(narrow, catalog)[0]
    assert rules.key_problems(keyed, catalog) == []
    assert "3 of 5 columns" in rules.width_issues(keyed, catalog)[0]
    assert rules.width_issues(wide, catalog) == []


def test_an_id_whose_name_is_elsewhere_is_pointed_out() -> None:
    catalog = sales_catalog()
    alone = read_structure(
        sqlglot.parse_one("SELECT * FROM customers"), catalog, "postgres"
    )
    joined = read_structure(
        sqlglot.parse_one(
            "SELECT * FROM customers c LEFT JOIN regions r ON r.code = c.region"
        ),
        catalog,
        "postgres",
    )

    assert "region_name" in rules.name_issues(alone, catalog)[0]
    assert rules.name_issues(joined, catalog) == []
