# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from httpx import Response

from auto_ontology.retrieval.fetch.contract import (
    ContextBundle,
    ContextRequest,
    FetchResponse,
    FetchResult,
)
from auto_ontology.server.fetch import router as fetch_router


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(
        fetch_router, "get_connectors", lambda: [SimpleNamespace(database_name="shop")]
    )
    monkeypatch.setattr(fetch_router, "get_llm_client", lambda: object())
    monkeypatch.setattr(
        fetch_router,
        "run_fetch",
        lambda request, connector, llm: FetchResponse(
            fetch=FetchResult(status="no_submission", model=connector.database_name)
        ),
    )
    app = FastAPI()
    app.include_router(fetch_router.router, prefix="/api")
    return TestClient(app)


def test_a_fetch_runs_on_the_database_it_names(client: TestClient) -> None:
    reply = client.post("/api/fetch", json={"question": "q", "database": "shop"})

    assert reply.status_code == 200
    assert reply.json()["fetch"]["model"] == "shop"
    assert reply.json()["context"] is None


def test_an_unknown_database_is_not_found(client: TestClient) -> None:
    reply = client.post("/api/fetch", json={"question": "q", "database": "nope"})

    assert reply.status_code == 404


def test_an_unknown_field_is_refused(client: TestClient) -> None:
    body = {"question": "q", "database": "shop", "quesiton": "typo"}

    assert client.post("/api/fetch", json=body).status_code == 422


def test_the_context_of_an_unknown_table_is_not_found(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def describe(request: ContextRequest, connector: object) -> ContextBundle:
        if request.tables[0].table != "orders":
            raise KeyError(request.tables[0].table)
        return ContextBundle(database=request.database, tables=[])

    monkeypatch.setattr(fetch_router, "describe_tables", describe)

    def post(table: str) -> Response:
        body = {"database": "shop", "tables": [{"name": "t", "table": table}]}
        return client.post("/api/fetch/context", json=body)

    assert post("orders").json()["database"] == "shop"
    assert post("refunds").status_code == 404
    assert "'refunds'" in post("refunds").json()["detail"]
