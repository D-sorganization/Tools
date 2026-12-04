"""Source identities observed in the private corpus rows themselves."""

from __future__ import annotations

from typing import Any

__all__ = ["row_source_ids"]


def row_source_ids(dataset: Any) -> set[str]:
    """Return the ``source_id`` values the corpus rows actually carry.

    Partition directory names alone cannot vouch for the rows: an empty
    declared partition plus a stray fragment of undeclared rows keeps both the
    directory set and the row count intact. A row with no ``source_id`` is
    refused outright rather than attributed to any source.
    """
    if "source_id" not in dataset.schema.names:
        raise ValueError("Private corpus rows carry no source_id")
    column = dataset.to_table(columns=["source_id"]).column("source_id")
    if column.null_count:
        raise ValueError("Private corpus rows without a source_id are not allowed")
    return {str(value) for value in column.unique().to_pylist()}
