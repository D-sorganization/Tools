"""Open the hive-partitioned private corpus and filter it by source.

``pyarrow`` is imported lazily by the caller, which passes ``pyarrow.dataset``
in, so this module stays importable without it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

__all__ = ["open_corpus_dataset", "source_filter"]


def open_corpus_dataset(pyarrow_dataset: Any, dataset_dir: Path) -> Any:
    """Open the hive corpus with string partitions and a fragment-unified schema.

    pyarrow's defaults take the schema from the first fragment only, so a
    metric that appears in a later fragment would be silently dropped, and
    they infer partition types, so ``source_id=001`` and ``source_id=1`` would
    both become the integer ``1``. The ``source_id`` partition is pinned to a
    string and the schema is unified across every fragment; fragments whose
    column types cannot be reconciled are refused.
    """
    import pyarrow as pa

    partitioning = pyarrow_dataset.partitioning(
        pa.schema([("source_id", pa.string())]), flavor="hive"
    )
    discovered = pyarrow_dataset.dataset(
        dataset_dir, format="parquet", partitioning=partitioning
    )
    schemas = [fragment.physical_schema for fragment in discovered.get_fragments()]
    try:
        unified = pa.unify_schemas(
            [*schemas, partitioning.schema], promote_options="permissive"
        )
    except (pa.ArrowInvalid, pa.ArrowTypeError) as exc:
        raise ValueError(
            f"Private corpus fragments have conflicting schemas: {exc}"
        ) from exc
    return pyarrow_dataset.dataset(
        dataset_dir, format="parquet", partitioning=partitioning, schema=unified
    )


def source_filter(
    pyarrow_dataset: Any, available: set[str], sources: list[str] | None
) -> Any:
    """Build the partition filter for a ``source_id`` allowlist, if any."""
    if sources is None:
        return None
    unknown = set(sources) - available
    if unknown:
        raise ValueError(f"Unknown corpus sources requested: {sorted(unknown)}")
    return pyarrow_dataset.field("source_id").isin(sources)
