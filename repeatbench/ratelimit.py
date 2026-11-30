from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable, Mapping
from typing import Any

from repeatbench.errors import header_value, parse_reset_time

WINDOW_SECONDS = 60.0


def _parse_int(value: str | None) -> int | None:
    if value is None:
        return None
    try:
        return int(float(value.strip()))
    except ValueError:
        return None


class RateLimiter:
    def __init__(
        self,
        rpm: float,
        tpm: float = 0,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self._clock = clock
        self._sleep = sleep
        self._rpm = max(float(rpm), 0.0)
        self._tpm = max(float(tpm), 0.0)
        self._interval = (WINDOW_SECONDS / self._rpm + 0.02) if self._rpm > 0 else 0.0
        self._next_request_at = 0.0
        self._last_request_at: float | None = None
        self._blocked_until = 0.0
        self._token_events: deque[tuple[float, int]] = deque()

    @property
    def interval(self) -> float:
        return self._interval

    @property
    def tpm(self) -> float:
        return self._tpm

    def acquire(self, estimated_tokens: int = 0) -> None:
        while True:
            now = self._clock()
            self._prune_tokens(now)
            wait = max(self._next_request_at, self._blocked_until) - now
            wait = max(wait, self._token_wait(now, estimated_tokens))
            if wait <= 0:
                break
            self._sleep(wait)

        now = self._clock()
        self._last_request_at = now
        self._next_request_at = now + self._interval

    def pause(self, seconds: float) -> None:
        if seconds <= 0:
            return
        self._blocked_until = max(self._blocked_until, self._clock() + seconds)

    def blocked_for(self) -> float:
        return max(self._blocked_until - self._clock(), 0.0)

    def record_tokens(self, total_tokens: int | None, at: float | None = None) -> None:
        if self._tpm <= 0 or not total_tokens or total_tokens <= 0:
            return
        timestamp = self._clock() if at is None else at
        self._token_events.append((timestamp, int(total_tokens)))

    def observe_headers(
        self,
        headers: Mapping[str, str] | None,
        estimated_next_tokens: int = 0,
    ) -> None:
        limit_requests = _parse_int(
            header_value(
                headers,
                "x-ratelimit-limit-requests",
                "anthropic-ratelimit-requests-limit",
                "ratelimit-limit-requests",
            )
        )
        if limit_requests and limit_requests > 0:
            server_interval = WINDOW_SECONDS / limit_requests
            if server_interval > self._interval:
                self._interval = server_interval
                if self._last_request_at is not None:
                    self._next_request_at = max(
                        self._next_request_at,
                        self._last_request_at + server_interval,
                    )

        remaining_requests = _parse_int(
            header_value(
                headers,
                "x-ratelimit-remaining-requests",
                "anthropic-ratelimit-requests-remaining",
                "ratelimit-remaining-requests",
            )
        )
        requests_reset = self._reset_seconds(
            headers,
            "x-ratelimit-reset-requests",
            "anthropic-ratelimit-requests-reset",
            "ratelimit-reset-requests",
        )
        if remaining_requests is not None and remaining_requests <= 0:
            self.pause(
                (requests_reset if requests_reset is not None else WINDOW_SECONDS)
                + 0.25
            )

        remaining_tokens = _parse_int(
            header_value(
                headers,
                "x-ratelimit-remaining-tokens",
                "anthropic-ratelimit-tokens-remaining",
                "ratelimit-remaining-tokens",
            )
        )
        tokens_reset = self._reset_seconds(
            headers,
            "x-ratelimit-reset-tokens",
            "anthropic-ratelimit-tokens-reset",
            "ratelimit-reset-tokens",
        )
        tokens_exhausted = remaining_tokens is not None and (
            remaining_tokens <= 0
            or (estimated_next_tokens > 0 and remaining_tokens < estimated_next_tokens)
        )
        if tokens_exhausted:
            self.pause(
                (tokens_reset if tokens_reset is not None else WINDOW_SECONDS) + 0.25
            )

    @staticmethod
    def _reset_seconds(headers: Mapping[str, str] | None, *names: str) -> float | None:
        value = header_value(headers, *names)
        if value is None:
            return None
        return parse_reset_time(value)

    def _prune_tokens(self, now: float) -> None:
        cutoff = now - WINDOW_SECONDS
        while self._token_events and self._token_events[0][0] <= cutoff:
            self._token_events.popleft()

    def _token_wait(self, now: float, estimated_tokens: int) -> float:
        if self._tpm <= 0 or estimated_tokens <= 0:
            return 0.0
        used = sum(tokens for _, tokens in self._token_events)
        excess = used + estimated_tokens - self._tpm
        if excess <= 0 or not self._token_events:
            return 0.0
        accumulated = 0
        for timestamp, tokens in self._token_events:
            accumulated += tokens
            if accumulated >= excess:
                return max(timestamp + WINDOW_SECONDS - now, 0.0)
        return WINDOW_SECONDS

    def token_usage_in_window(self) -> int:
        self._prune_tokens(self._clock())
        return sum(tokens for _, tokens in self._token_events)

    def snapshot(self) -> dict[str, Any]:
        return {
            "interval": self._interval,
            "blocked_for": self.blocked_for(),
            "tokens_in_window": self.token_usage_in_window(),
        }
