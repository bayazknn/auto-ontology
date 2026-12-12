# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""API route handler for fetch mode: raw rows for a question, not its answer."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from auto_ontology.connectors.registry import get_connectors
from auto_ontology.retrieval.fetch.contract import FetchRequest, FetchResponse
from auto_ontology.retrieval.fetch.episode import run_fetch
from auto_ontology.utils.llm_invoke import get_llm_client

router = APIRouter()


@router.post("/fetch", response_model=FetchResponse)
def fetch(request: FetchRequest) -> FetchResponse:
    """Choose the tables, joins and filters that answer a question.

    Returns the SQL for their raw rows, its structure, the agent's trajectory
    and what the catalog knows about the tables. The SQL calculates nothing.
    An episode that ends without a query is a 200 with another ``status``.
    """
    connector = next(
        (c for c in get_connectors() if c.database_name == request.database), None
    )
    if connector is None:
        raise HTTPException(
            status_code=404, detail=f"No connection to database {request.database!r}"
        )
    return run_fetch(request, connector, get_llm_client())
