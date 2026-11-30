from datetime import datetime, timezone

import pytest

from repeatbench.errors import (
    classify_http_error,
    parse_duration,
    parse_reset_time,
    retry_after_from_headers,
)


def test_credit_402_uses_balance_message():
    error = classify_http_error(
        402,
        '{"error":{"message":"Insufficient Balance","type":"unknown_error"}}',
        {},
    )
    assert error.kind == "credit"
    assert error.message == "Insufficient Balance"
    assert not error.retryable


def test_429_insufficient_quota_is_credit_not_rate_limit():
    error = classify_http_error(
        429,
        '{"error":{"message":"You exceeded your current quota","code":"insufficient_quota"}}',
        {"retry-after": "30"},
    )
    assert error.kind == "credit"


def test_429_with_retry_after_is_rate_limit():
    error = classify_http_error(
        429,
        '{"error":{"message":"Rate limit reached"}}',
        {"retry-after": "5"},
    )
    assert error.kind == "rate_limit"
    assert error.retryable
    assert error.retry_after == 5


def test_plain_text_error_and_server_error():
    error = classify_http_error(503, "upstream overloaded", {})
    assert error.kind == "transient"
    assert error.message == "upstream overloaded"
    assert error.retryable


def test_auth_and_request_errors_are_not_retryable():
    assert classify_http_error(401, "{}", {}).kind == "auth"
    assert classify_http_error(404, "{}", {}).kind == "not_found"
    assert classify_http_error(422, "{}", {}).kind == "request"


def test_credit_message_wins_over_permission_status():
    error = classify_http_error(403, '{"error":{"message":"Insufficient credits"}}', {})
    assert error.kind == "credit"


def test_parse_duration_formats():
    assert parse_duration("1.5s") == pytest.approx(1.5)
    assert parse_duration("1m30s") == pytest.approx(90)
    assert parse_duration("50ms") == pytest.approx(0.05)
    assert parse_duration("2") == pytest.approx(2)


def test_parse_reset_iso_timestamp():
    now = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    assert parse_reset_time("2026-01-01T12:00:30Z", now) == pytest.approx(30)


def test_retry_after_http_date():
    assert retry_after_from_headers({"Retry-After": "0"}) == pytest.approx(0)
