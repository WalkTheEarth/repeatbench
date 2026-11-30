from __future__ import annotations

import csv
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from repeatbench.errors import ConfigError

FIELDS = (
    "run_id",
    "run_index",
    "status",
    "provider",
    "model",
    "started_at",
    "finished_at",
    "latency_ms",
    "ttft_ms",
    "attempts",
    "http_status",
    "prompt_sha256",
    "system_sha256",
    "response_id",
    "finish_reason",
    "response",
    "reasoning",
    "prompt_tokens",
    "completion_tokens",
    "reasoning_tokens",
    "cached_tokens",
    "cache_hit_tokens",
    "cache_miss_tokens",
    "total_tokens",
    "error_type",
    "error_message",
)


def _slug(value: str, limit: int = 48) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-._")
    return (slug or "model")[:limit]


def default_output_path(provider: str, model: str) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base = Path.cwd() / f"repeatbench-{_slug(provider)}-{_slug(model)}-{timestamp}.csv"
    if not base.exists():
        return base
    for index in range(2, 1000):
        candidate = base.with_name(f"{base.stem}-{index}{base.suffix}")
        if not candidate.exists():
            return candidate
    raise ConfigError(f"Could not choose a new output filename near {base}")


class CsvWriter:
    def __init__(self, path: Path, *, append: bool = False):
        self.path = path
        self._rows_written = 0
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            raise ConfigError(
                f"Could not create output directory {path.parent}: {error}"
            ) from error

        existed = path.exists()
        has_content = existed and path.stat().st_size > 0
        self._next_index = 1

        if existed and not append:
            raise ConfigError(
                f"Output file already exists: {path}. Use --append or choose another --output."
            )

        if append and has_content:
            self._validate_existing(path)
            try:
                fd = os.open(path, os.O_WRONLY | os.O_APPEND)
            except OSError as error:
                raise ConfigError(
                    f"Could not open output CSV {path}: {error}"
                ) from error
            self._fh = os.fdopen(fd, "a", newline="", encoding="utf-8")
            self._writer = csv.DictWriter(self._fh, fieldnames=FIELDS)
        else:
            flags = os.O_WRONLY | os.O_CREAT
            if not existed:
                flags |= os.O_EXCL
            else:
                flags |= os.O_APPEND
            try:
                fd = os.open(path, flags, 0o600)
            except OSError as error:
                raise ConfigError(
                    f"Could not create output CSV {path}: {error}"
                ) from error
            self._fh = os.fdopen(
                fd, "a" if existed else "w", newline="", encoding="utf-8"
            )
            self._writer = csv.DictWriter(self._fh, fieldnames=FIELDS)
            self._writer.writeheader()
            self._sync()

    def __enter__(self):
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()

    @property
    def next_index(self) -> int:
        return self._next_index

    @property
    def rows_written(self) -> int:
        return self._rows_written

    def _validate_existing(self, path: Path) -> None:
        last_index = 0
        try:
            with path.open(newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                if reader.fieldnames != list(FIELDS):
                    raise ConfigError(
                        f"Cannot append to {path}: its CSV header does not match this version."
                    )
                for row in reader:
                    value = row.get("run_index")
                    try:
                        index = int(value) if value not in (None, "") else 0
                    except ValueError:
                        index = 0
                    last_index = max(last_index, index)
        except OSError as error:
            raise ConfigError(f"Could not read existing CSV {path}: {error}") from error
        self._next_index = last_index + 1

    def write(self, row: dict[str, Any]) -> int:
        row = dict(row)
        row["run_index"] = self._next_index
        self._writer.writerow(row)
        self._sync()
        written = self._next_index
        self._next_index += 1
        self._rows_written += 1
        return written

    def _sync(self) -> None:
        self._fh.flush()
        os.fsync(self._fh.fileno())

    def close(self) -> None:
        if not self._fh.closed:
            self._sync()
            self._fh.close()
