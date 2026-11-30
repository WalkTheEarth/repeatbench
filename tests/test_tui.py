from __future__ import annotations

import csv

import pytest

import repeatbench.cli as cli
from repeatbench.csvlog import FIELDS
from repeatbench.errors import ConfigError
from repeatbench.tui import read_run_file


def write_run(path, *, rows=1, provider="custom", model="mock-model"):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for index in range(rows):
            row = {field: "" for field in FIELDS}
            row.update(
                {
                    "run_id": "abc",
                    "run_index": index + 1,
                    "status": "ok",
                    "provider": provider,
                    "model": model,
                }
            )
            writer.writerow(row)
    return path


def test_read_run_file_reports_provider_and_model(tmp_path):
    path = write_run(tmp_path / "run.csv", rows=3)
    run_file = read_run_file(path)
    assert run_file.provider == "custom"
    assert run_file.model == "mock-model"
    assert run_file.rows == 3
    assert run_file.path == path


def test_read_run_file_rejects_foreign_csv(tmp_path):
    path = tmp_path / "other.csv"
    path.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="not a repeatbench CSV"):
        read_run_file(path)


def test_read_run_file_requires_rows(tmp_path):
    path = write_run(tmp_path / "empty.csv", rows=0)
    with pytest.raises(ConfigError, match="no rows"):
        read_run_file(path)


def test_read_run_file_requires_existing_file(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        read_run_file(tmp_path / "missing.csv")


@pytest.fixture
def captured_tui(monkeypatch):
    calls = []

    def fake_run_tui(run_file, provider, **options):
        calls.append((run_file, provider, options))
        return 0

    monkeypatch.setattr(cli, "run_tui", fake_run_tui)
    return calls


@pytest.mark.parametrize(
    "argv",
    [
        ["--file", "{path}", "--base-url", "http://127.0.0.1:1/v1", "tui"],
        ["tui", "--file", "{path}", "--base-url", "http://127.0.0.1:1/v1"],
    ],
)
def test_tui_subcommand_both_orders(tmp_path, captured_tui, argv):
    path = write_run(tmp_path / "run.csv", rows=2)
    code = cli.main([part.format(path=path) for part in argv])

    assert code == 0
    assert len(captured_tui) == 1
    run_file, provider, options = captured_tui[0]
    assert run_file.rows == 2
    assert provider.name == "custom"
    assert provider.model == "mock-model"
    assert options["max_tokens"] == 1024


def test_tui_reads_override_model(tmp_path, captured_tui):
    path = write_run(tmp_path / "run.csv")
    code = cli.main(
        [
            "tui",
            "--file",
            str(path),
            "--base-url",
            "http://127.0.0.1:1/v1",
            "--model",
            "other-model",
        ]
    )
    assert code == 0
    assert captured_tui[0][1].model == "other-model"


def test_tui_requires_file(captured_tui):
    assert cli.main(["tui"]) == 2
    assert captured_tui == []


def test_tui_rejects_non_run_csv(tmp_path, captured_tui):
    path = tmp_path / "notes.csv"
    path.write_text("hello,world\n", encoding="utf-8")
    assert cli.main(["tui", "--file", str(path)]) == 2
    assert captured_tui == []


def test_prompt_named_tui_is_not_the_subcommand(tmp_path, monkeypatch):
    from repeatbench.runner import RunSummary

    calls = []
    monkeypatch.setattr(cli, "run_tui", lambda *a, **k: calls.append("tui") or 0)
    monkeypatch.setattr(
        cli,
        "run_experiment",
        lambda *a, **k: RunSummary(
            stop_reason="max_runs",
            rows=1,
            ok=1,
            prompt_tokens=1,
            completion_tokens=1,
            total_tokens=2,
            output_path=tmp_path / "out.csv",
        ),
    )

    code = cli.main(
        [
            "-p",
            "tui",
            "--provider",
            "custom",
            "--base-url",
            "http://127.0.0.1:1/v1",
            "--model",
            "mock-model",
            "--no-auth",
            "--max-runs",
            "1",
            "--output",
            str(tmp_path / "out.csv"),
        ]
    )

    assert code == 0
    assert calls == []
