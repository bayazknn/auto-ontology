# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
from typing import Any

import pandas as pd
import pytest

from auto_ontology.retrieval.kumo.predictor import (
    _apply_join_paths,
    _split_json_columns,
    _deduplicate_inferred_links,
)


@dataclass(frozen=True)
class _Column:
    name: str


@dataclass(frozen=True)
class _Table:
    primary_key: _Column


@dataclass(frozen=True)
class _Edge:
    src_table: str
    fkey: str
    dst_table: str


class _Graph:
    def __init__(self) -> None:
        self.edges = [
            _Edge("JOB_OUTCOMES", "restart_of_job_id", "JOBS"),
            _Edge("JOB_OUTCOMES", "job_id", "JOBS"),
            _Edge("JOBS", "project_id", "PROJECTS"),
        ]
        self.tables = {
            "JOBS": _Table(_Column("job_id")),
            "PROJECTS": _Table(_Column("project_id")),
        }

    def __getitem__(self, table: str) -> _Table:
        return self.tables[table]

    def unlink(self, src_table: str, fkey: str, dst_table: str) -> None:
        self.edges.remove(_Edge(src_table, fkey, dst_table))


def test_deduplicate_inferred_links_prefers_destination_primary_key_name() -> None:
    graph = _Graph()

    assert _deduplicate_inferred_links(graph) == 1
    assert graph.edges == [
        _Edge("JOB_OUTCOMES", "job_id", "JOBS"),
        _Edge("JOBS", "project_id", "PROJECTS"),
    ]


def test_json_columns_become_one_column_per_key() -> None:
    frame = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "doc": [
                {"fee": 2.5, "geo": {"City Name": "Oslo"}, "tags": ["a"]},
                None,
                {},
            ],
            "note": ["x", None, "y"],
        },
        index=[7, 8, 9],
    )

    split = _split_json_columns(frame)

    assert list(split.columns) == ["id", "doc__fee", "doc__geo__City_Name", "note"]
    assert list(split.index) == [7, 8, 9]
    assert split["doc__fee"].iloc[0] == 2.5
    assert split["doc__fee"].isna().tolist() == [False, True, True]
    assert _split_json_columns(frame[["id", "note"]]).equals(frame[["id", "note"]])


def test_one_to_one_join_links_to_the_table_with_more_joins() -> None:
    rfm = pytest.importorskip("kumo_relational_client.relational")
    frames = {
        "returns": pd.DataFrame({"casenum": ["a", "b"], "item": [1, 2]}),
        "quality": pd.DataFrame({"inspectref": ["a", "b"], "score": [1.5, 2.5]}),
        "products": pd.DataFrame({"code": [1, 2], "price": [3.5, 4.5]}),
    }
    graph = rfm.Graph.from_data(frames, edges=[], verbose=False)
    for table, key in [
        ("returns", "casenum"),
        ("quality", "inspectref"),
        ("products", "code"),
    ]:
        graph[table].primary_key = key

    def join(source: str, column: str, target: str, key: str) -> dict[str, Any]:
        hop = {"source_table": source, "source_column": column}
        return {"path": [{**hop, "target_table": target, "target_column": key}]}

    covered = _apply_join_paths(
        graph,
        [
            join("returns", "casenum", "quality", "inspectref"),
            join("returns", "item", "products", "code"),
        ],
    )

    assert covered == 2
    assert {(e.src_table, e.fkey, e.dst_table) for e in graph.edges} == {
        ("quality", "inspectref", "returns"),
        ("returns", "item", "products"),
    }
    graph.validate()
