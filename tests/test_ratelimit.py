import pytest

from repeatbench.ratelimit import RateLimiter


class FakeClock:
    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def test_minimum_spacing_between_requests():
    clock = FakeClock()
    limiter = RateLimiter(2, clock=clock.clock, sleep=clock.sleep)

    limiter.acquire()
    clock.now = 1.0
    limiter.acquire()

    assert clock.sleeps
    assert clock.sleeps[0] == pytest.approx(29.02)


def test_server_request_limit_tightens_interval():
    clock = FakeClock()
    limiter = RateLimiter(60, clock=clock.clock, sleep=clock.sleep)
    limiter.acquire()
    limiter.observe_headers(
        {
            "x-ratelimit-limit-requests": "30",
            "x-ratelimit-remaining-requests": "29",
        }
    )

    assert limiter.interval == pytest.approx(2.0)
    clock.now = 0.5
    limiter.acquire()
    assert clock.sleeps[0] == pytest.approx(1.5)


def test_zero_remaining_requests_pauses_until_reset():
    clock = FakeClock()
    limiter = RateLimiter(0, clock=clock.clock, sleep=clock.sleep)
    limiter.observe_headers(
        {
            "anthropic-ratelimit-requests-remaining": "0",
            "anthropic-ratelimit-requests-reset": "1.5s",
            "x-ratelimit-remaining-tokens": "1000",
        }
    )
    assert limiter.blocked_for() == pytest.approx(1.75)


def test_token_budget_waits_for_window():
    clock = FakeClock()
    limiter = RateLimiter(0, 100, clock=clock.clock, sleep=clock.sleep)
    limiter.record_tokens(80, at=0)
    clock.now = 10

    limiter.acquire(estimated_tokens=30)

    assert clock.now == pytest.approx(60)
    assert limiter.token_usage_in_window() == 0


def test_zero_rpm_disables_spacing():
    clock = FakeClock()
    limiter = RateLimiter(0, clock=clock.clock, sleep=clock.sleep)
    limiter.acquire()
    limiter.acquire()
    assert clock.sleeps == []
