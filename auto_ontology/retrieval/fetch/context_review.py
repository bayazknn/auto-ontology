# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check a database's stored context against its rows, and write what is open.

Profiles every column on all rows (`semantic.column_profile`) and lists the
formula quantities linked to no column (`formula_gaps`). It calls no model. This
command changes nothing in the store; the setup of a database also keeps the
value notes and the uniqueness the profiles found (`semantic.column_facts`)::

    uv run python -m auto_ontology.retrieval.fetch.context_review sales --out sales.json

With ``--propose <folder>`` it also writes the links it is clear about there. A
server started with ``PROPOSED_LINKS_DIR=<folder>`` adds them to the stored
formulas, marked as unconfirmed; without that variable nothing reads them.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from auto_ontology.connectors.base import SQLDatabase
from auto_ontology.retrieval.fetch.bundle import column_entries
from auto_ontology.retrieval.fetch.formula_gaps import (
    Column,
    propose_links,
    review_formulas,
)
from auto_ontology.semantic.column_facts import profile_tables
from auto_ontology.semantic.column_profile import MAX_ROWS, TableProfile


def review(
    connector: SQLDatabase,
    tables: Sequence[dict[str, Any]],
    formulas: Sequence[Mapping[str, Any]],
    max_rows: int = MAX_ROWS,
) -> dict[str, Any]:
    """The report on *tables* and *formulas*, both as the store returns them."""
    return report(tables, formulas, *profile_tables(connector, tables, max_rows))


def report(
    tables: Sequence[dict[str, Any]],
    formulas: Sequence[Mapping[str, Any]],
    profiles: Sequence[TableProfile],
    skipped: Mapping[str, str],
) -> dict[str, Any]:
    """The report from profiles that were made before."""
    described = {
        entry.name.lower(): entry.description
        for table in tables
        for column in table["columns"]
        for entry in column_entries(table["name"], column)
    }
    columns = [
        Column(c.name, described.get(c.name.lower(), ""), c.kind, c.values, c.key)
        for profile in profiles
        for c in profile.columns
    ]
    reviews = review_formulas(formulas, columns)
    return {
        "formulas": [asdict(r) for r in reviews if r],
        "proposed links": propose_links(reviews, columns),
        "column notes": {
            c.name: c.notes for p in profiles for c in p.columns if c.notes
        },
        "calculated columns": [str(r) for p in profiles for r in p.relations],
        "tables not profiled": dict(skipped),
        "tables": [p.as_dict() for p in profiles],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("database", help="a database already in the catalog")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--propose", type=Path, help="folder for the proposed links")
    parser.add_argument("--max-rows", type=int, default=MAX_ROWS)
    args = parser.parse_args()
    load_dotenv(".env", override=True)

    # These read the environment when they are imported.
    from auto_ontology.connectors.registry import get_connectors
    from auto_ontology.dal.business_layer import fetch_formulas
    from auto_ontology.retrieval.fetch.catalog import all_tables
    from auto_ontology.retrieval.text_to_sql.react.context import ToolContext

    connectors = {c.database_name: c for c in get_connectors()}
    if args.database not in connectors:
        parser.error(f"no connection to {args.database}; known: {sorted(connectors)}")
    connector = connectors[args.database]
    context = ToolContext(connectors=[connector], database_name=args.database)
    found = review(
        connector,
        all_tables(context, connector),
        fetch_formulas(args.database),
        args.max_rows,
    )
    args.out.write_text(
        json.dumps(found, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    proposed = found["proposed links"]
    if args.propose:
        args.propose.mkdir(parents=True, exist_ok=True)
        (args.propose / f"{args.database}.json").write_text(
            json.dumps(proposed, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    print(
        f"{args.database}: {len(found['tables'])} tables profiled, "
        f"{len(found['column notes'])} columns with a note, "
        f"{len(found['calculated columns'])} calculated columns, "
        f"{len(found['formulas'])} formulas with something open, "
        f"{sum(len(p['inputs']) for p in proposed.values())} links proposed; {args.out}"
    )


if __name__ == "__main__":
    main()
