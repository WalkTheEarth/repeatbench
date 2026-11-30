from __future__ import annotations

import json
import random
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import httpx

from repeatbench.errors import (
    ApiError,
    ProviderStreamError,
    classify_http_error,
    classify_stream_error,
)
from repeatbench.providers import (
    AnthropicAdapter,
    OpenAIAdapter,
    RequestSpec,
    StreamState,
)
from repeatbench.ratelimit import RateLimiter


def estimate_tokens(text: str | None) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


@dataclass
class Completion:
    state: StreamState
    http_status: int | None
    latency_ms: float
    ttft_ms: float | None
    attempts: int
    error: ApiError | None = None
    interrupted: bool = False

    @property
    def status(self) -> str:
        if self.interrupted:
            return "interrupted"
        if self.error is None:
            return "ok"
        if self.error.kind == "credit":
            return "credit_exhausted"
        if self.error.kind in ("auth", "forbidden"):
            return "auth_error"
        if self.error.kind in ("request", "not_found"):
            return "request_error"
        if self.error.kind == "provider":
            return "provider_error"
        return "api_unavailable"

    @property
    def should_stop(self) -> bool:
        return self.interrupted or self.error is not None


class ApiClient:
    def __init__(
        self,
        adapter: OpenAIAdapter | AnthropicAdapter,
        limiter: RateLimiter,
        *,
        timeout: float = 180.0,
        max_retries: int = 6,
        max_retry_wait: float = 300.0,
        notify: Callable[[str], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
        rng: random.Random | None = None,
    ):
        self.adapter = adapter
        self.limiter = limiter
        self.max_retries = max(max_retries, 0)
        self.max_retry_wait = max(max_retry_wait, 0.0)
        self._notify = notify or (lambda _message: None)
        self._clock = clock
        self._rng = rng or random.Random()
        self._http = httpx.Client(
            timeout=httpx.Timeout(timeout, connect=min(timeout, 30.0)),
            headers={"Accept-Encoding": "identity"},
        )
        self._include_usage = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()

    def close(self) -> None:
        self._http.close()

    def run(
        self,
        prompt: str,
        *,
        system: str | None = None,
        temperature: float | None = None,
        max_tokens: int = 1024,
        history: list[dict[str, str]] | None = None,
        on_update: Callable[[StreamState], None] | None = None,
    ) -> Completion:
        estimated_next = estimate_tokens(prompt) + estimate_tokens(system) + max_tokens
        if history:
            estimated_next += estimate_tokens(
                "".join(message["content"] for message in history)
            )
        attempts = 0

        while True:
            attempts += 1
            self.limiter.acquire(estimated_next)
            attempt_started = self._clock()
            spec = self.adapter.prepare(
                prompt,
                system,
                temperature,
                max_tokens,
                include_usage=self._include_usage,
                history=history,
            )

            try:
                completion = self._attempt(
                    spec, estimated_next, attempt_started, on_update
                )
                completion.attempts = attempts
                usage_total = completion.state.usage.effective_total
                if usage_total is None:
                    usage_total = (
                        estimate_tokens(prompt)
                        + estimate_tokens(system)
                        + estimate_tokens(completion.state.text)
                        + estimate_tokens(completion.state.reasoning)
                    )
                self.limiter.record_tokens(usage_total)
                return completion
            except ApiError as error:
                latency_ms = max((self._clock() - attempt_started) * 1000, 0.0)

                if self._should_retry_without_usage(error):
                    self._include_usage = False
                    self._notify(
                        "provider rejected stream_options; retrying without usage chunks"
                    )
                    if attempts <= self.max_retries:
                        continue

                if not error.retryable or attempts > self.max_retries:
                    return self._error_completion(error, latency_ms, attempts)

                delay = self._retry_delay(error, attempts)
                blocked = self.limiter.blocked_for()
                effective_delay = max(delay, blocked)
                if effective_delay > self.max_retry_wait:
                    error.message = (
                        f"{error.message} (required wait {effective_delay:.1f}s exceeds "
                        f"--max-retry-wait {self.max_retry_wait:.1f}s)"
                    )
                    return self._error_completion(error, latency_ms, attempts)

                self._notify(
                    f"{error.status_code or 'network'} {error.kind}; "
                    f"retry {attempts}/{self.max_retries + 1} in {effective_delay:.1f}s"
                )
                self.limiter.pause(effective_delay)

    def _attempt(
        self,
        spec: RequestSpec,
        estimated_next: int,
        attempt_started: float,
        on_update: Callable[[StreamState], None] | None = None,
    ) -> Completion:
        state = StreamState()
        first_token_at: float | None = None
        response_status: int | None = None

        try:
            with self._http.stream(
                "POST",
                spec.url,
                headers=spec.headers,
                json=spec.payload,
            ) as response:
                response_status = response.status_code
                self.limiter.observe_headers(response.headers, estimated_next)

                if response.status_code >= 400:
                    body = response.read().decode("utf-8", errors="replace")
                    raise classify_http_error(
                        response.status_code, body, response.headers
                    )

                for event in self._events(response):
                    before = len(state.text_parts) + len(state.reasoning_parts)
                    try:
                        self.adapter.handle_event(event, state)
                    except ProviderStreamError as error:
                        api_error = classify_stream_error(error.error_type, str(error))
                        api_error.status_code = response.status_code
                        api_error.partial_text = state.text
                        api_error.partial_reasoning = state.reasoning
                        raise api_error from error
                    after = len(state.text_parts) + len(state.reasoning_parts)
                    if first_token_at is None and after > before:
                        first_token_at = self._clock()
                    if on_update is not None:
                        on_update(state)

        except ApiError:
            raise
        except httpx.TimeoutException as error:
            raise ApiError(
                f"Request timed out: {error}",
                kind="timeout",
                status_code=response_status,
                partial_text=state.text or None,
                partial_reasoning=state.reasoning or None,
            ) from error
        except httpx.HTTPError as error:
            raise ApiError(
                f"Network error: {error}",
                kind="network",
                status_code=response_status,
                partial_text=state.text or None,
                partial_reasoning=state.reasoning or None,
            ) from error
        except json.JSONDecodeError as error:
            raise ApiError(
                f"Invalid JSON in API response: {error}",
                kind="provider",
                status_code=response_status,
            ) from error
        except ProviderStreamError as error:
            api_error = classify_stream_error(error.error_type, str(error))
            api_error.status_code = response_status
            api_error.partial_text = state.text
            api_error.partial_reasoning = state.reasoning
            raise api_error from error

        finished = self._clock()
        ttft_ms = (
            max((first_token_at - attempt_started) * 1000, 0.0)
            if first_token_at is not None
            else None
        )
        return Completion(
            state=state,
            http_status=response_status,
            latency_ms=max((finished - attempt_started) * 1000, 0.0),
            ttft_ms=ttft_ms,
            attempts=1,
        )

    @staticmethod
    def _sse_payloads(response: httpx.Response) -> Iterator[str]:
        data_lines: list[str] = []

        for raw_line in response.iter_lines():
            line = raw_line.rstrip("\r")
            if line == "":
                if data_lines:
                    yield "\n".join(data_lines)
                    data_lines = []
                continue
            if line.startswith(":"):
                continue
            if line.startswith("data:"):
                data_lines.append(line[5:].lstrip(" "))
                continue
            if not data_lines and line.lstrip().startswith("{"):
                yield line.strip()

        if data_lines:
            yield "\n".join(data_lines)

    def _events(self, response: httpx.Response) -> Iterator[dict[str, Any]]:
        content_type = response.headers.get("content-type", "").casefold()
        if "application/json" in content_type and "event-stream" not in content_type:
            body = response.read().decode("utf-8", errors="replace")
            if not body.strip():
                raise ProviderStreamError("The API returned an empty response body.")
            try:
                payload = json.loads(body)
            except json.JSONDecodeError as error:
                raise ProviderStreamError(f"Invalid JSON response: {error}") from error
            if not isinstance(payload, dict):
                raise ProviderStreamError(
                    "The API returned a non-object JSON response."
                )
            yield payload
            return

        saw_payload = False
        for data in self._sse_payloads(response):
            if data.strip() == "[DONE]":
                return
            try:
                payload = json.loads(data)
            except json.JSONDecodeError as error:
                raise ProviderStreamError(
                    f"Invalid JSON in stream: {error}; payload={data[:300]!r}"
                ) from error
            if not isinstance(payload, dict):
                raise ProviderStreamError("The API returned a non-object stream event.")
            saw_payload = True
            yield payload

        if not saw_payload:
            raise ProviderStreamError("The API returned an empty stream.")

    def _retry_delay(self, error: ApiError, attempts: int) -> float:
        if error.retry_after is not None:
            return max(error.retry_after, 0.0) + 0.1
        base = min(60.0, 2.0 * (2 ** max(attempts - 1, 0)))
        return base + self._rng.uniform(0, base * 0.25)

    def _should_retry_without_usage(self, error: ApiError) -> bool:
        if not self._include_usage or self.adapter.kind != "openai":
            return False
        if error.status_code != 400:
            return False
        text = f"{error.message} {error.body or ''}".casefold()
        return "stream_options" in text or "include_usage" in text

    @staticmethod
    def _error_completion(
        error: ApiError, latency_ms: float, attempts: int
    ) -> Completion:
        state = StreamState()
        if error.partial_text:
            state.text_parts.append(error.partial_text)
        if error.partial_reasoning:
            state.reasoning_parts.append(error.partial_reasoning)
        return Completion(
            state=state,
            http_status=error.status_code,
            latency_ms=latency_ms,
            ttft_ms=None,
            attempts=attempts,
            error=error,
        )
