import csv
import stat

import pytest

from repeatbench.csvlog import FIELDS, CsvWriter
from repeatbench.errors import ConfigError


def test_header_and_row_are_flushed_immediately(tmp_path):
    path = tmp_path / "live.csv"
    writer = CsvWriter(path)
    writer.write({"status": "ok", "response": "one"})

    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 1
    assert rows[0]["status"] == "ok"
    assert rows[0]["run_index"] == "1"
    assert set(rows[0]) == set(FIELDS)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    writer.close()


def test_append_continues_numbering_without_duplicate_header(tmp_path):
    path = tmp_path / "append.csv"
    with CsvWriter(path) as writer:
        writer.write({"status": "ok", "response": "one"})
    with CsvWriter(path, append=True) as writer:
        writer.write({"status": "ok", "response": "two"})

    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["run_index"] for row in rows] == ["1", "2"]
    assert [row["response"] for row in rows] == ["one", "two"]
    assert path.read_text(encoding="utf-8").count(",".join(FIELDS)) == 1


def test_existing_file_requires_append(tmp_path):
    path = tmp_path / "exists.csv"
    path.write_text("x", encoding="utf-8")
    with pytest.raises(ConfigError, match="already exists"):
        CsvWriter(path)


def test_append_to_empty_file_writes_header(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("", encoding="utf-8")
    with CsvWriter(path, append=True) as writer:
        writer.write({"status": "ok"})

    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["run_index"] == "1"


def test_append_rejects_incompatible_header(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="header"):
        CsvWriter(path, append=True)
