# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""API route handler for fetch mode: raw rows for a question, not its answer."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from auto_ontology.connectors.base import SQLDatabase
from auto_ontology.connectors.registry import get_connectors
from auto_ontology.retrieval.fetch.contract import (
    ContextBundle,
    ContextRequest,
    FetchRequest,
    FetchResponse,
)
from auto_ontology.retrieval.fetch.episode import describe_tables, run_fetch
from auto_ontology.utils.llm_invoke import get_llm_client

router = APIRouter()


@router.post("/fetch", response_model=FetchResponse)
def fetch(request: FetchRequest) -> FetchResponse:
    """Choose the tables, joins and filters that answer a question.

    Returns the SQL for their raw rows, its structure, the agent's trajectory
    and what the catalog knows about the tables. The SQL calculates nothing.
    An episode that ends without a query is a 200 with another ``status``.
    """
    return run_fetch(request, _connector(request.database), get_llm_client())


@router.post("/fetch/context", response_model=ContextBundle)
def fetch_context(request: ContextRequest) -> ContextBundle:
    """What the catalog knows about tables the caller chose itself.

    The same bundle a fetch returns, without a question or a model call.
    """
    connector = _connector(request.database)
    try:
        return describe_tables(request, connector)
    except KeyError as error:
        raise HTTPException(
            status_code=404,
            detail=f"No table {error.args[0]!r} in {request.database!r}",
        ) from error


def _connector(database: str) -> SQLDatabase:
    found = next((c for c in get_connectors() if c.database_name == database), None)
    if found is None:
        raise HTTPException(
            status_code=404, detail=f"No connection to database {database!r}"
        )
    return found
