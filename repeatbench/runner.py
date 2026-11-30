from __future__ import annotations

import hashlib
import sys
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from repeatbench.client import ApiClient, Completion
from repeatbench.csvlog import CsvWriter
from repeatbench.providers import ResolvedProvider, StreamState


@dataclass
class RunConfig:
    prompt: str
    system: str | None
    temperature: float | None
    max_tokens: int
    max_runs: int
    output_path: Path
    append: bool
    rpm: float
    tpm: float
    quiet: bool
    mode: str = "single"


@dataclass
class RunSummary:
    stop_reason: str
    rows: int
    ok: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    output_path: Path
    error_message: str | None = None


def _utc_now() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def _sha256(text: str | None) -> str:
    if not text:
        return ""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _make_notifier(quiet: bool) -> Callable[[str], None]:
    if quiet:
        return lambda _message: None

    def notify(message: str) -> None:
        print(message, file=sys.stderr, flush=True)

    return notify


def _completion_row(
    completion: Completion,
    *,
    run_id: str,
    provider: ResolvedProvider,
    prompt: str,
    system: str | None,
    started_at: str,
    finished_at: str,
) -> dict[str, object]:
    usage = completion.state.usage
    error = completion.error
    return {
        "run_id": run_id,
        "run_index": "",
        "status": completion.status,
        "provider": provider.name,
        "model": provider.model,
        "started_at": started_at,
        "finished_at": finished_at,
        "latency_ms": round(completion.latency_ms, 1),
        "ttft_ms": round(completion.ttft_ms, 1)
        if completion.ttft_ms is not None
        else "",
        "attempts": completion.attempts,
        "http_status": completion.http_status
        if completion.http_status is not None
        else "",
        "prompt_sha256": _sha256(prompt),
        "system_sha256": _sha256(system),
        "response_id": completion.state.response_id or "",
        "finish_reason": completion.state.finish_reason or "",
        "response": completion.state.text,
        "reasoning": completion.state.reasoning,
        "prompt_tokens": usage.prompt_tokens if usage.prompt_tokens is not None else "",
        "completion_tokens": (
            usage.completion_tokens if usage.completion_tokens is not None else ""
        ),
        "reasoning_tokens": (
            usage.reasoning_tokens if usage.reasoning_tokens is not None else ""
        ),
        "cached_tokens": usage.cached_tokens if usage.cached_tokens is not None else "",
        "cache_hit_tokens": (
            usage.cache_hit_tokens if usage.cache_hit_tokens is not None else ""
        ),
        "cache_miss_tokens": (
            usage.cache_miss_tokens if usage.cache_miss_tokens is not None else ""
        ),
        "total_tokens": usage.effective_total
        if usage.effective_total is not None
        else "",
        "error_type": error.error_type if error and error.error_type else "",
        "error_message": error.message if error else "",
    }


def run_experiment(
    provider: ResolvedProvider,
    client: ApiClient,
    config: RunConfig,
) -> RunSummary:
    notify = _make_notifier(config.quiet)
    run_id = uuid.uuid4().hex
    multi = config.mode == "multi"
    history: list[dict[str, str]] = []
    stop_reason = "max_runs"
    error_message: str | None = None
    ok_count = 0
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    rows = 0

    notify(f"repeatbench: {provider.name}/{provider.model}")
    notify(
        f"rate limit: {config.rpm:g} req/min"
        + (f", {config.tpm:g} tok/min" if config.tpm else "")
    )
    notify(f"output: {config.output_path}")
    if multi:
        notify("mode: multi-turn (each response is kept in the conversation)")
    notify("press Ctrl+C to stop")

    with CsvWriter(config.output_path, append=config.append) as writer:
        try:
            while config.max_runs == 0 or rows < config.max_runs:
                started_at = _utc_now()
                started_clock = time.monotonic()
                try:
                    completion = client.run(
                        config.prompt,
                        system=config.system,
                        temperature=config.temperature,
                        max_tokens=config.max_tokens,
                        history=history or None,
                    )
                except KeyboardInterrupt:
                    completion = Completion(
                        state=StreamState(),
                        http_status=None,
                        latency_ms=(time.monotonic() - started_clock) * 1000,
                        ttft_ms=None,
                        attempts=0,
                        interrupted=True,
                    )

                finished_at = _utc_now()
                row = _completion_row(
                    completion,
                    run_id=run_id,
                    provider=provider,
                    prompt=config.prompt,
                    system=config.system,
                    started_at=started_at,
                    finished_at=finished_at,
                )
                index = writer.write(row)
                rows += 1

                if multi and completion.status == "ok" and completion.state.text:
                    history.append({"role": "user", "content": config.prompt})
                    history.append(
                        {"role": "assistant", "content": completion.state.text}
                    )

                usage = completion.state.usage
                prompt_tokens += usage.prompt_tokens or 0
                completion_tokens += usage.completion_tokens or 0
                total_tokens += usage.effective_total or 0

                if completion.status == "ok":
                    ok_count += 1
                    token_text = (
                        usage.effective_total
                        if usage.effective_total is not None
                        else "?"
                    )
                    notify(
                        f"#{index} ok {completion.latency_ms / 1000:.2f}s "
                        f"{token_text} tok {len(completion.state.text)} chars"
                    )
                else:
                    detail = (
                        completion.error.message if completion.error else "interrupted"
                    )
                    notify(f"#{index} {completion.status}: {detail}")
                    if completion.error:
                        error_message = completion.error.message

                if completion.interrupted:
                    stop_reason = "user_interrupt"
                    break
                if completion.error is not None:
                    stop_reason = completion.status
                    break

            if (
                config.max_runs > 0
                and rows >= config.max_runs
                and stop_reason == "max_runs"
            ):
                stop_reason = "max_runs"
        except KeyboardInterrupt:
            stop_reason = "user_interrupt"
            notify("interrupt received; closing CSV")

    if stop_reason == "max_runs":
        notify(f"stopped after reaching --max-runs ({rows})")
    elif stop_reason == "user_interrupt":
        notify(f"stopped by user after {rows} requests")
    else:
        notify(
            f"stopped: {stop_reason}" + (f" - {error_message}" if error_message else "")
        )
    notify(
        f"wrote {rows} rows to {config.output_path} "
        f"({ok_count} ok, {total_tokens} tokens)"
    )

    return RunSummary(
        stop_reason=stop_reason,
        rows=rows,
        ok=ok_count,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        output_path=config.output_path,
        error_message=error_message,
    )
