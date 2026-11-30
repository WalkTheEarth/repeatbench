from __future__ import annotations

import json
import re
from collections.abc import Mapping
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any


class ConfigError(Exception):
    pass


class ProviderStreamError(Exception):
    def __init__(self, message: str, error_type: str | None = None):
        super().__init__(message)
        self.error_type = error_type


class ApiError(Exception):
    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_type: str | None = None,
        kind: str = "unknown",
        retry_after: float | None = None,
        body: str | None = None,
        partial_text: str | None = None,
        partial_reasoning: str | None = None,
    ):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_type = error_type
        self.kind = kind
        self.retry_after = retry_after
        self.body = body
        self.partial_text = partial_text
        self.partial_reasoning = partial_reasoning

    @property
    def retryable(self) -> bool:
        return self.kind in {
            "rate_limit",
            "transient",
            "network",
            "timeout",
            "unknown_status",
        }


_CREDIT_HINTS = (
    "insufficient balance",
    "insufficient_quota",
    "insufficient quota",
    "insufficient credits",
    "credit balance",
    "billing hard limit",
    "billing_hard_limit",
    "out of credits",
    "no credits remaining",
    "no credit remaining",
    "not enough credits",
    "exceeded your current quota",
    "payment required",
)

_BILLING_CODES = {
    "insufficient_quota",
    "billing_hard_limit_reached",
    "billing_not_active",
    "payment_required",
}


def _as_text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float, bool)):
        return str(value)
    if isinstance(value, dict):
        for key in ("message", "detail", "reason", "type", "status"):
            if key in value:
                text = _as_text(value[key])
                if text:
                    return text
    if isinstance(value, list):
        parts = [_as_text(item) for item in value]
        return " ".join(part for part in parts if part)
    return None


def extract_error_info(body: str) -> tuple[str, str | None, str | None]:
    text = (body or "").strip()
    if not text:
        return "The API returned an empty error response.", None, None
    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return text[:1000], None, None

    if not isinstance(payload, dict):
        return text[:1000], None, None

    error = payload.get("error")
    message = None
    error_type = None
    code = None

    if isinstance(error, dict):
        message = _as_text(error.get("message")) or _as_text(error.get("detail"))
        error_type = _as_text(error.get("type"))
        code = _as_text(error.get("code"))
    elif error is not None:
        message = _as_text(error)
        error_type = _as_text(payload.get("type"))

    if message is None:
        message = (
            _as_text(payload.get("message"))
            or _as_text(payload.get("detail"))
            or _as_text(payload.get("error_description"))
        )
    if error_type is None:
        error_type = _as_text(payload.get("type")) or _as_text(payload.get("status"))
    if code is None:
        code = _as_text(payload.get("code"))

    if message is None:
        message = text[:1000]
    return message[:1000], error_type, code


def looks_like_credit_error(
    message: str, error_type: str | None, code: str | None
) -> bool:
    haystack = " ".join(part for part in (message, error_type, code) if part).casefold()
    if any(hint in haystack for hint in _CREDIT_HINTS):
        return True
    return any(part in _BILLING_CODES for part in (error_type, code) if part)


def header_value(headers: Mapping[str, str] | None, *names: str) -> str | None:
    if not headers:
        return None
    wanted = {name.casefold() for name in names}
    for key, value in headers.items():
        if key.casefold() in wanted and value is not None:
            return str(value)
    return None


_DURATION_PART = re.compile(r"(\d+(?:\.\d+)?)(ms|h|m|s)")
_DURATION_MULTIPLIERS = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}


def parse_duration(value: str) -> float | None:
    text = value.strip().casefold()
    if not text:
        return None
    try:
        number = float(text)
    except ValueError:
        pass
    else:
        return number if number >= 0 else None

    matches = list(_DURATION_PART.finditer(text))
    if not matches:
        return None
    total = sum(
        float(match.group(1)) * _DURATION_MULTIPLIERS[match.group(2)]
        for match in matches
    )
    return max(total, 0.0)


def parse_reset_time(value: str, now: datetime | None = None) -> float | None:
    text = value.strip()
    if not text:
        return None

    duration = parse_duration(text)
    if duration is not None:
        return duration

    current = now or datetime.now(timezone.utc)
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return max((parsed - current).total_seconds(), 0.0)
    except ValueError:
        pass

    try:
        parsed = parsedate_to_datetime(text)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return max((parsed - current).total_seconds(), 0.0)
    except (TypeError, ValueError):
        return None


def retry_after_from_headers(headers: Mapping[str, str] | None) -> float | None:
    value = header_value(headers, "retry-after")
    if value is None:
        return None
    return parse_reset_time(value)


def classify_http_error(
    status_code: int,
    body: str,
    headers: Mapping[str, str] | None,
) -> ApiError:
    message, error_type, code = extract_error_info(body)
    combined_type = error_type or code
    retry_after = retry_after_from_headers(headers)

    if status_code == 402 or looks_like_credit_error(message, error_type, code):
        kind = "credit"
    elif status_code == 401:
        kind = "auth"
    elif status_code == 403:
        kind = "forbidden"
    elif status_code == 404:
        kind = "not_found"
    elif status_code in (408, 409):
        kind = "transient"
    elif status_code == 429:
        kind = "rate_limit"
    elif 400 <= status_code < 500:
        kind = "request"
    elif 500 <= status_code < 600:
        kind = "transient"
    else:
        kind = "unknown_status"

    return ApiError(
        message,
        status_code=status_code,
        error_type=combined_type,
        kind=kind,
        retry_after=retry_after,
        body=body[:8000],
    )


def classify_stream_error(error_type: str | None, message: str) -> ApiError:
    combined = " ".join(part for part in (error_type, message) if part)
    kind = (
        "credit" if looks_like_credit_error(message, error_type, None) else "provider"
    )
    return ApiError(
        message,
        error_type=error_type,
        kind=kind,
        body=combined[:8000],
    )
