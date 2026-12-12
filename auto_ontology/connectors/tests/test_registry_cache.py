# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from auto_ontology.connectors import registry


def test_callers_that_find_the_cache_empty_together_fill_it_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[str] = []

    def create(connection_string: str, **_: object) -> SimpleNamespace:
        time.sleep(0.02)
        created.append(connection_string)
        return SimpleNamespace(database_name=connection_string)

    monkeypatch.setattr(registry, "_connectors", None)
    monkeypatch.setattr(registry, "create_connector", create)
    monkeypatch.setattr("auto_ontology.dal.connections.list_connections", lambda: [])
    monkeypatch.setenv("CONNECTION_STRINGS", "one,two")

    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda _: registry.get_connectors(), range(4)))

    assert created == ["one", "two"]
    assert all(r == results[0] for r in results)
