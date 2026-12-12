# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A small sales catalog for the fetch tests."""

from __future__ import annotations

from typing import Any

from auto_ontology.retrieval.fetch.catalog import Edge, FetchCatalog
from auto_ontology.retrieval.text_to_sql.react.fanout import KeyProfile


def table(name: str, pk: list[str], **columns: str) -> dict[str, Any]:
    return {
        "id": f"id-{name}",
        "name": name,
        "schema_name": "public",
        "description": f"About {name}.",
        "pk": pk,
        "columns": [
            {"name": c, "data_type": t, "sample_values": [], "is_not_useful": False}
            for c, t in columns.items()
        ],
    }


def sales_catalog() -> FetchCatalog:
    tables = [
        table(
            "orders",
            ["id"],
            id="integer",
            customer="integer",
            amount="numeric",
            day="date",
            extra="jsonb",
        ),
        table("customers", ["id"], id="integer", region="text", boss="integer"),
        table("refunds", ["id"], id="integer", order_id="integer", total="numeric"),
        table("notes", [], order_id="integer", body="text"),
        table("regions", ["code"], code="text", region_name="text"),
    ]
    return FetchCatalog(
        {t["name"]: t for t in tables},
        [
            Edge(("orders", "customer"), ("customers", "id"), True),
            Edge(("refunds", "order_id"), ("orders", "id"), True),
            Edge(("notes", "order_id"), ("orders", "id"), True),
            Edge(("customers", "boss"), ("customers", "id"), False),
            Edge(("customers", "region"), ("regions", "code"), True),
        ],
        {
            t["name"]: KeyProfile(
                pk=tuple(t["pk"]), unique=frozenset(t["pk"]), repeats=frozenset()
            )
            for t in tables
        },
    )
