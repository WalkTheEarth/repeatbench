from __future__ import annotations

import csv
import json
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from repeatbench.cli import main
from repeatbench.client import ApiClient
from repeatbench.csvlog import FIELDS
from repeatbench.providers import create_adapter, resolve_provider
from repeatbench.ratelimit import RateLimiter


@dataclass
class MockRequest:
    path: str
    headers: dict[str, str]
    payload: dict


@dataclass
class MockResponse:
    status: int = 200
    headers: dict[str, str] = field(default_factory=dict)
    body: bytes = b""


class MockApiServer:
    def __init__(self, responder):
        self.responder = responder
        self.requests: list[MockRequest] = []
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def _handler(self):
        app = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("content-length", "0"))
                raw = self.rfile.read(length)
                payload = json.loads(raw or b"{}")
                request = MockRequest(self.path, dict(self.headers), payload)
                app.requests.append(request)
                response = app.responder(request, len(app.requests))
                self.send_response(response.status)
                for name, value in response.headers.items():
                    self.send_header(name, value)
                self.send_header("Content-Length", str(len(response.body)))
                self.end_headers()
                self.wfile.write(response.body)

            def log_message(self, format, *args):
                return

        return Handler

    @property
    def base_url(self) -> str:
        host, port = self._server.server_address
        return f"http://{host}:{port}"

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2)


def openai_sse(index: int) -> bytes:
    events = [
        {
            "id": f"chat-{index}",
            "choices": [
                {
                    "index": 0,
                    "delta": {"reasoning_content": "thinking"},
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": f"chat-{index}",
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": f"hello {index}"},
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": f"chat-{index}",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        },
        {
            "id": f"chat-{index}",
            "choices": [],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
                "prompt_cache_hit_tokens": 4,
                "prompt_cache_miss_tokens": 6,
                "completion_tokens_details": {"reasoning_tokens": 2},
            },
        },
    ]
    chunks = [f"data: {json.dumps(event)}\n\n" for event in events]
    chunks.append("data: [DONE]\n\n")
    return "".join(chunks).encode()


def anthropic_sse() -> bytes:
    events = [
        (
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": "msg_1",
                    "usage": {"input_tokens": 7, "output_tokens": 1},
                },
            },
        ),
        (
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "thinking_delta", "thinking": "pondering"},
            },
        ),
        (
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "Hello from Claude"},
            },
        ),
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn"},
                "usage": {"output_tokens": 5},
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    ]
    return "".join(
        f"event: {name}\ndata: {json.dumps(payload)}\n\n" for name, payload in events
    ).encode()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == list(FIELDS)
        return list(reader)


def test_openai_compatible_stream_writes_each_row(tmp_path):
    output = tmp_path / "results.csv"

    def responder(request: MockRequest, index: int) -> MockResponse:
        return MockResponse(
            headers={"Content-Type": "text/event-stream"},
            body=openai_sse(index),
        )

    with MockApiServer(responder) as server:
        code = main(
            [
                "ping",
                "--provider",
                "custom",
                "--base-url",
                f"{server.base_url}/v1",
                "--model",
                "mock-model",
                "--no-auth",
                "--rpm",
                "0",
                "--max-runs",
                "2",
                "--output",
                str(output),
                "--quiet",
            ]
        )

    assert code == 0
    assert len(server.requests) == 2
    assert server.requests[0].path == "/v1/chat/completions"
    assert "authorization" not in {key.casefold() for key in server.requests[0].headers}
    assert server.requests[0].payload["stream_options"] == {"include_usage": True}

    rows = read_csv(output)
    assert len(rows) == 2
    assert [row["run_index"] for row in rows] == ["1", "2"]
    assert [row["response"] for row in rows] == ["hello 1", "hello 2"]
    assert all(row["reasoning"] == "thinking" for row in rows)
    assert all(row["status"] == "ok" for row in rows)
    assert all(row["finish_reason"] == "stop" for row in rows)
    assert rows[0]["prompt_tokens"] == "10"
    assert rows[0]["completion_tokens"] == "5"
    assert rows[0]["total_tokens"] == "15"
    assert rows[0]["reasoning_tokens"] == "2"
    assert rows[0]["cache_hit_tokens"] == "4"
    assert rows[0]["cache_miss_tokens"] == "6"
    assert rows[0]["attempts"] == "1"
    assert rows[0]["http_status"] == "200"
    assert len(rows[0]["prompt_sha256"]) == 64


def test_multi_mode_grows_one_conversation(tmp_path):
    output = tmp_path / "multi.csv"

    def responder(request: MockRequest, index: int) -> MockResponse:
        return MockResponse(
            headers={"Content-Type": "text/event-stream"},
            body=openai_sse(index),
        )

    with MockApiServer(responder) as server:
        code = main(
            [
                "ping",
                "--provider",
                "custom",
                "--base-url",
                f"{server.base_url}/v1",
                "--model",
                "mock-model",
                "--no-auth",
                "--system",
                "be brief",
                "--mode",
                "multi",
                "--rpm",
                "0",
                "--max-runs",
                "3",
                "--output",
                str(output),
                "--quiet",
            ]
        )

    assert code == 0
    assert len(server.requests) == 3
    assert server.requests[0].payload["messages"] == [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "ping"},
    ]
    assert server.requests[1].payload["messages"] == [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "ping"},
        {"role": "assistant", "content": "hello 1"},
        {"role": "user", "content": "ping"},
    ]
    assert len(server.requests[2].payload["messages"]) == 6
    assert len(read_csv(output)) == 3


def test_single_mode_sends_no_history(tmp_path):
    output = tmp_path / "single.csv"

    def responder(request: MockRequest, index: int) -> MockResponse:
        return MockResponse(
            headers={"Content-Type": "text/event-stream"},
            body=openai_sse(index),
        )

    with MockApiServer(responder) as server:
        code = main(
            [
                "ping",
                "--provider",
                "custom",
                "--base-url",
                f"{server.base_url}/v1",
                "--model",
                "mock-model",
                "--no-auth",
                "--rpm",
                "0",
                "--max-runs",
                "3",
                "--output",
                str(output),
                "--quiet",
            ]
        )

    assert code == 0
    for request in server.requests:
        assert request.payload["messages"] == [{"role": "user", "content": "ping"}]


def test_multi_mode_anthropic_keeps_history(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_ANTHROPIC_KEY", "secret-key")
    output = tmp_path / "anthropic-multi.csv"

    def responder(request: MockRequest, index: int) -> MockResponse:
        return MockResponse(
            headers={"Content-Type": "text/event-stream"},
            body=anthropic_sse(),
        )

    with MockApiServer(responder) as server:
        code = main(
            [
                "ping",
                "--provider",
                "anthropic",
                "--base-url",
                f"{server.base_url}/v1",
                "--model",
                "claude-test",
                "--api-key-env",
                "TEST_ANTHROPIC_KEY",
                "--system",
                "be brief",
                "--mode",
                "multi",
                "--rpm",
                "0",
                "--max-runs",
                "2",
                "--output",
                str(output),
                "--quiet",
            ]
        )

    assert code == 0
    second = server.requests[1].payload
    assert second["system"] == "be brief"
    assert second["messages"] == [
        {"role": "user", "content": "ping"},
        {"role": "assistant", "content": "Hello from Claude"},
        {"role": "user", "content": "ping"},
    ]


def test_anthropic_native_stream(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_ANTHROPIC_KEY", "secret-key")
    output = tmp_path / "anthropic.csv"
    captured = {}

    def responder(request: MockRequest, index: int) -> MockResponse:
        captured["request"] = request
        return MockResponse(
            headers={"Content-Type": "text/event-stream"},
            body=anthropic_sse(),
        )

    with MockApiServer(responder) as server:
        code = main(
            [
                "ping",
                "--provider",
                "anthropic",
                "--base-url",
                f"{server.base_url}/v1",
                "--model",
                "claude-test",
                "--api-key-env",
                "TEST_ANTHROPIC_KEY",
                "--rpm",
                "0",
                "--max-runs",
                "1",
                "--output",
                str(output),
                "--quiet",
            ]
        )

    assert code == 0
    request = captured["request"]
    assert request.path == "/v1/messages"
    assert request.headers["x-api-key"] == "secret-key"
    assert request.headers["anthropic-version"] == "2023-06-01"
    assert request.payload["max_tokens"] == 1024
    assert request.payload["stream"] is True

    rows = read_csv(output)
    assert len(rows) == 1
    assert rows[0]["provider"] == "anthropic"
    assert rows[0]["response"] == "Hello from Claude"
    assert rows[0]["reasoning"] == "pondering"
    assert rows[0]["finish_reason"] == "end_turn"
    assert rows[0]["prompt_tokens"] == "7"
    assert rows[0]["completion_tokens"] == "5"
    assert rows[0]["total_tokens"] == "12"
    assert "secret-key" not in output.read_text(encoding="utf-8")


def test_credit_exhaustion_stops_immediately(tmp_path):
    output = tmp_path / "credits.csv"
    calls = 0

    def responder(request: MockRequest, index: int) -> MockResponse:
        nonlocal calls
        calls += 1
        return MockResponse(
            status=402,
            headers={"Content-Type": "application/json"},
            body=json.dumps(
                {"error": {"message": "Insufficient Balance", "type": "unknown_error"}}
            ).encode(),
        )

    with MockApiServer(responder) as server:
        code = main(
            [
                "ping",
                "--provider",
                "custom",
                "--base-url",
                f"{server.base_url}/v1",
                "--model",
                "mock-model",
                "--no-auth",
                "--rpm",
                "0",
                "--max-runs",
                "5",
                "--output",
                str(output),
                "--quiet",
            ]
        )

    assert code == 1
    assert calls == 1
    rows = read_csv(output)
    assert len(rows) == 1
    assert rows[0]["status"] == "credit_exhausted"
    assert rows[0]["error_message"] == "Insufficient Balance"
    assert rows[0]["attempts"] == "1"


def test_429_waits_and_retries(tmp_path):
    output = tmp_path / "retry.csv"
    calls = 0

    def responder(request: MockRequest, index: int) -> MockResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            return MockResponse(
                status=429,
                headers={"Content-Type": "application/json", "Retry-After": "0.15"},
                body=b'{"error":{"message":"Rate limit reached"}}',
            )
        return MockResponse(
            headers={"Content-Type": "text/event-stream"},
            body=openai_sse(1),
        )

    with MockApiServer(responder) as server:
        started = time.monotonic()
        code = main(
            [
                "ping",
                "--provider",
                "custom",
                "--base-url",
                f"{server.base_url}/v1",
                "--model",
                "mock-model",
                "--no-auth",
                "--rpm",
                "0",
                "--max-runs",
                "1",
                "--max-retries",
                "2",
                "--output",
                str(output),
                "--quiet",
            ]
        )
        elapsed = time.monotonic() - started

    assert code == 0
    assert calls == 2
    assert elapsed >= 0.2
    rows = read_csv(output)
    assert rows[0]["status"] == "ok"
    assert rows[0]["attempts"] == "2"


def test_persistent_rate_limit_stops(tmp_path):
    output = tmp_path / "ratelimit.csv"

    def responder(request: MockRequest, index: int) -> MockResponse:
        return MockResponse(
            status=429,
            headers={"Content-Type": "application/json", "Retry-After": "0"},
            body=b'{"error":{"message":"Rate limit reached"}}',
        )

    with MockApiServer(responder) as server:
        code = main(
            [
                "ping",
                "--provider",
                "custom",
                "--base-url",
                f"{server.base_url}/v1",
                "--model",
                "mock-model",
                "--no-auth",
                "--rpm",
                "0",
                "--max-runs",
                "10",
                "--max-retries",
                "1",
                "--output",
                str(output),
                "--quiet",
            ]
        )

    assert code == 1
    rows = read_csv(output)
    assert len(rows) == 1
    assert rows[0]["status"] == "api_unavailable"
    assert rows[0]["attempts"] == "2"


def test_stream_error_preserves_partial_response(tmp_path):
    output = tmp_path / "stream-error.csv"
    body = (
        b'data: {"id":"x","choices":[{"delta":{"content":"partial"},"finish_reason":null}]}\n\n'
        b'data: {"error":{"message":"upstream died","type":"server_error"}}\n\n'
    )

    def responder(request: MockRequest, index: int) -> MockResponse:
        return MockResponse(
            headers={"Content-Type": "text/event-stream"},
            body=body,
        )

    with MockApiServer(responder) as server:
        code = main(
            [
                "ping",
                "--provider",
                "custom",
                "--base-url",
                f"{server.base_url}/v1",
                "--model",
                "mock-model",
                "--no-auth",
                "--rpm",
                "0",
                "--max-runs",
                "2",
                "--output",
                str(output),
                "--quiet",
            ]
        )

    assert code == 1
    rows = read_csv(output)
    assert len(rows) == 1
    assert rows[0]["status"] == "provider_error"
    assert rows[0]["response"] == "partial"
    assert rows[0]["error_message"] == "upstream died"
    assert rows[0]["attempts"] == "1"


def test_stream_options_rejection_falls_back(tmp_path):
    output = tmp_path / "fallback.csv"
    calls = 0

    def responder(request: MockRequest, index: int) -> MockResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            return MockResponse(
                status=400,
                headers={"Content-Type": "application/json"},
                body=(
                    b'{"error":{"message":"Unrecognized request argument supplied: '
                    b'stream_options"}}'
                ),
            )
        return MockResponse(
            headers={"Content-Type": "text/event-stream"},
            body=openai_sse(1),
        )

    with MockApiServer(responder) as server:
        code = main(
            [
                "ping",
                "--provider",
                "custom",
                "--base-url",
                f"{server.base_url}/v1",
                "--model",
                "mock-model",
                "--no-auth",
                "--rpm",
                "0",
                "--max-runs",
                "1",
                "--output",
                str(output),
                "--quiet",
            ]
        )

    assert code == 0
    assert calls == 2
    assert "stream_options" in server.requests[0].payload
    assert "stream_options" not in server.requests[1].payload
    rows = read_csv(output)
    assert rows[0]["status"] == "ok"
    assert rows[0]["attempts"] == "2"


def test_csv_is_written_before_next_request_finishes(tmp_path):
    output = tmp_path / "live.csv"
    release = threading.Event()
    calls = 0

    def responder(request: MockRequest, index: int) -> MockResponse:
        nonlocal calls
        calls += 1
        if calls == 2:
            release.wait(timeout=5)
        return MockResponse(
            headers={"Content-Type": "text/event-stream"},
            body=openai_sse(index),
        )

    with MockApiServer(responder) as server:
        result = {}

        def run():
            result["code"] = main(
                [
                    "ping",
                    "--provider",
                    "custom",
                    "--base-url",
                    f"{server.base_url}/v1",
                    "--model",
                    "mock-model",
                    "--no-auth",
                    "--rpm",
                    "0",
                    "--max-runs",
                    "2",
                    "--output",
                    str(output),
                    "--quiet",
                ]
            )

        thread = threading.Thread(target=run)
        thread.start()
        rows = []
        deadline = time.monotonic() + 5
        try:
            while time.monotonic() < deadline:
                if output.exists():
                    rows = read_csv(output)
                    if rows:
                        break
                time.sleep(0.02)
            assert len(rows) == 1
            assert thread.is_alive()
        finally:
            release.set()
            thread.join(timeout=5)

    assert result["code"] == 0
    assert len(read_csv(output)) == 2


def _mock_client(base_url: str, **kwargs) -> ApiClient:
    provider = resolve_provider(
        "custom",
        base_url=f"{base_url}/v1",
        model="mock-model",
        api_key_env=None,
        no_auth=True,
    )
    return ApiClient(create_adapter(provider), RateLimiter(0), **kwargs)


def test_client_reports_streamed_updates():
    def responder(request: MockRequest, index: int) -> MockResponse:
        return MockResponse(
            headers={"Content-Type": "text/event-stream"},
            body=openai_sse(1),
        )

    with MockApiServer(responder) as server:
        updates = []
        with _mock_client(server.base_url) as client:
            completion = client.run("ping", on_update=lambda state: updates.append(state.text))

    assert completion.status == "ok"
    assert completion.state.text == "hello 1"
    assert updates
    assert updates[-1] == "hello 1"


def test_client_on_update_can_abort_the_stream():
    class Stop(Exception):
        pass

    def responder(request: MockRequest, index: int) -> MockResponse:
        return MockResponse(
            headers={"Content-Type": "text/event-stream"},
            body=openai_sse(1),
        )

    def abort(state):
        raise Stop()

    with MockApiServer(responder) as server:
        with _mock_client(server.base_url) as client:
            try:
                client.run("ping", on_update=abort)
            except Stop:
                pass
            else:
                raise AssertionError("expected the callback's exception to propagate")
