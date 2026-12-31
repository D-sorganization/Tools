"""Exercise the public bulk facade on small, local, synthetic tables."""

from __future__ import annotations

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import pandas as pd

from shared.python.data_processor_io import RustBulkDataEngine, rust_engine
from shared.python.data_processor_io.bulk_facade import (
    BulkConversionReport,
    DatasetMetadata,
    PreviewTable,
)

HEADER = "time_s,length_mm,length_m,temp_°C,note\n"
TABLE = HEADER + '0.0,1000,1.0,21.5,"sample, α"\n1.5,250,0.25,-5.0,β\n'
COLUMNS = ["time_s", "length_mm", "length_m", "temp_°C", "note"]


def _records(path: Path) -> list[list[str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.reader(stream))


class TestBulkFacadeLocalTables(TestCase):
    """Pin only these tests to the fallback, restoring module state afterward."""

    def setUp(self) -> None:
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.source = self.root / "sample.CSV"
        self.source.write_bytes(TABLE.encode("utf-8"))
        self.target = self.root / "nested" / "result.csv"
        self.enterContext(patch.object(rust_engine, "_RUST_AVAILABLE", False))
        self.enterContext(
            patch.object(rust_engine, "_global_token", rust_engine.CancellationToken())
        )
        self.engine = RustBulkDataEngine.from_repo_root(self.root)

    def test_public_inspection_counts_encoded_bytes(self) -> None:
        """The byte count includes the multibyte degree sign and Greek labels."""
        self.assertIs(RustBulkDataEngine, rust_engine.RustBulkDataEngine)
        self.assertEqual(self.engine.repo_root, self.root)
        self.assertTrue(self.engine.is_available())
        expected = DatasetMetadata("csv", 2, COLUMNS, len(TABLE.encode("utf-8")))
        self.assertEqual(self.engine.inspect(str(self.source)), expected)
        self.assertEqual(self.engine.inspect(self.source), expected)

    def test_preview_limits_rows_and_preserves_unit_labels_and_values(self) -> None:
        """Project in request order, keeping meters distinct from millimeters."""
        columns = ["length_m", "length_mm", "note"]
        preview = self.engine.preview(self.source, rows=1, columns=columns)
        row = {"length_m": "1.0", "length_mm": "1000", "note": "sample, α"}
        self.assertEqual(preview, PreviewTable(columns, [row], 1))
        self.assertEqual(list(preview.rows[0]), columns)
        all_rows = self.engine.preview(str(self.source))
        self.assertEqual(all_rows.columns, COLUMNS)
        self.assertEqual(all_rows.rows_returned, len(all_rows.rows))
        self.assertEqual(all_rows.rows_returned, 2)
        self.assertEqual(all_rows.rows[1]["temp_°C"], "-5.0")
        self.assertEqual(all_rows.rows[1]["length_m"], "0.25")
        self.assertEqual(all_rows.rows[1]["length_mm"], "250")

    def test_preview_normalizes_nonstring_provider_labels_and_cells(self) -> None:
        """An integer column label must become a string in both representations."""
        frame = pd.DataFrame({7: [42, 0], "ok": [True, False]})
        with patch.object(
            rust_engine, "preview", autospec=True, return_value=frame
        ) as read:
            table = self.engine.preview(self.source, rows=2)
        read.assert_called_once_with(self.source, nrows=2, columns=None)
        self.assertEqual(table.columns, ["7", "ok"])
        self.assertEqual(
            table.rows, [{"7": "42", "ok": "True"}, {"7": "0", "ok": "False"}]
        )
        self.assertEqual(table.rows_returned, 2)

    def test_complete_csv_round_trip_and_report(self) -> None:
        """Compare actual records using an independent CSV reader."""
        report = self.engine.convert(str(self.source), str(self.target))
        self.assertEqual(_records(self.target), _records(self.source))
        self.assertEqual(
            report,
            BulkConversionReport(
                input=str(self.source),
                output=str(self.target),
                output_format="csv",
                rows_read=2,
                rows_written=2,
                columns=COLUMNS,
                bytes_written=len(self.target.read_bytes()),
            ),
        )

    def test_projection_reorders_fields_without_an_index_column(self) -> None:
        """Projected headers, quoted commas and multibyte labels round trip."""
        selected = ["note", "temp_°C", "time_s"]
        report = self.engine.convert(self.source, self.target, columns=selected)
        self.assertEqual(
            _records(self.target),
            [selected, ["sample, α", "21.5", "0.0"], ["β", "-5.0", "1.5"]],
        )
        self.assertEqual(report.columns, selected)
        self.assertEqual((report.rows_read, report.rows_written), (2, 2))
        self.assertEqual(report.bytes_written, self.target.stat().st_size)
        self.assertEqual(report.input, str(self.source))
        self.assertEqual(report.output, str(self.target))
        self.assertEqual(report.output_format, "csv")

    def test_projection_extends_past_the_default_preview_window(self) -> None:
        """The last record just beyond the 100-row preview must be exported."""
        self.source.write_text(
            "row,value\n" + "".join(f"{i},{2 * i}\n" for i in range(101)),
            encoding="utf-8",
        )
        self.assertEqual(self.engine.preview(self.source).rows_returned, 100)
        report = self.engine.convert(self.source, self.target, columns=["value"])
        self.assertEqual((report.rows_read, report.rows_written), (101, 101))
        self.assertEqual(_records(self.target)[-1], ["200"])

    def test_selected_parquet_writer_receives_only_the_requested_columns(self) -> None:
        """Verify writer handoff and accounting without requiring a Parquet codec."""
        target = self.target.with_suffix(".parquet")
        selected = ["length_mm", "note"]
        payload = b"test writer output"

        def write(frame: pd.DataFrame, path: Path, *, index: bool) -> None:
            self.assertEqual(path, target)
            self.assertFalse(index)
            self.assertEqual(list(frame.columns), selected)
            self.assertEqual(frame["length_mm"].tolist(), [1000, 250])
            path.write_bytes(payload)

        with patch.object(
            pd.DataFrame, "to_parquet", autospec=True, side_effect=write
        ) as writer:
            report = self.engine.convert(
                self.source, target, output_format="parquet", columns=selected
            )
        writer.assert_called_once()
        self.assertEqual(target.read_bytes(), payload)
        self.assertEqual(report.output_format, "parquet")
        self.assertEqual(report.columns, selected)
        self.assertEqual((report.rows_read, report.rows_written), (2, 2))
        self.assertEqual(report.bytes_written, len(payload))

    def test_header_only_input_retains_its_schema(self) -> None:
        """Zero records are valid when column names exist."""
        self.source.write_bytes(HEADER.encode("utf-8"))
        self.assertEqual(self.engine.inspect(self.source).row_count, 0)
        self.assertEqual(self.engine.preview(self.source), PreviewTable(COLUMNS, [], 0))
        for columns in (None, ["length_m", "time_s"]):
            with self.subTest(columns=columns):
                report = self.engine.convert(self.source, self.target, columns=columns)
                self.assertEqual(_records(self.target), [columns or COLUMNS])
                self.assertEqual((report.rows_read, report.rows_written), (0, 0))
                self.assertEqual(report.columns, columns or COLUMNS)
                self.assertEqual(report.bytes_written, self.target.stat().st_size)

    def test_zero_byte_input_reports_no_columns(self) -> None:
        """An empty byte stream differs from a valid header-only table."""
        self.source.write_bytes(b"")
        with self.assertRaises(pd.errors.EmptyDataError):
            self.engine.inspect(self.source)
        with self.assertRaises(pd.errors.EmptyDataError):
            self.engine.preview(self.source)
        for columns in (None, ["note"]):
            with (
                self.subTest(columns=columns),
                self.assertRaises(pd.errors.EmptyDataError),
            ):
                self.engine.convert(self.source, self.target, columns=columns)
        self.assertFalse(self.target.exists())

    def test_bad_source_and_row_limit_errors_propagate(self) -> None:
        """Exercise path and limit guards using only the temporary directory."""
        with self.assertRaisesRegex(ValueError, "path must not be empty"):
            self.engine.inspect("")
        with self.assertRaises(FileNotFoundError):
            self.engine.preview(self.root / "missing.csv")
        unsupported = self.root / "sample.txt"
        unsupported.write_bytes(HEADER.encode("utf-8"))
        with self.assertRaisesRegex(ValueError, "unsupported format"):
            self.engine.inspect(unsupported)
        for rows in (0, -1):
            with self.subTest(rows=rows), self.assertRaisesRegex(ValueError, "nrows"):
                self.engine.preview(self.source, rows=rows)

    def test_missing_column_preserves_existing_destination(self) -> None:
        """A failed projection must leave the existing local output intact."""
        existing = self.root / "previous.csv"
        before = b"row\n7\n"
        existing.write_bytes(before)
        with self.assertRaisesRegex(ValueError, "column not found: absent"):
            self.engine.preview(self.source, columns=["note", "absent"])
        with self.assertRaisesRegex(ValueError, "column not found: absent"):
            self.engine.convert(self.source, existing, columns=["absent"])
        self.assertEqual(existing.read_bytes(), before)

    def test_unsupported_output_format_never_writes_a_file(self) -> None:
        """Both conversion branches must reject an unknown requested format."""
        for columns in (None, ["time_s"]):
            with self.subTest(columns=columns):
                target = self.target.with_suffix(".tsv")
                with self.assertRaisesRegex(ValueError, "unsupported output format"):
                    self.engine.convert(
                        self.source, target, output_format="tsv", columns=columns
                    )
                self.assertFalse(target.exists())

    def test_writer_failure_does_not_return_a_success_report(self) -> None:
        """An I/O error must reach the caller on either conversion path."""
        with patch.object(pd.DataFrame, "to_csv", side_effect=OSError("writer failed")):
            for columns in (None, ["length_m"]):
                with (
                    self.subTest(columns=columns),
                    self.assertRaisesRegex(OSError, "writer failed"),
                ):
                    self.engine.convert(self.source, self.target, columns=columns)
        self.assertFalse(self.target.exists())
