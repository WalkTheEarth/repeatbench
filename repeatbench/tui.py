from __future__ import annotations

import csv
import queue
import sys
import textwrap
import threading
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from repeatbench.client import ApiClient, Completion
from repeatbench.csvlog import FIELDS
from repeatbench.errors import ConfigError
from repeatbench.providers import ResolvedProvider, create_adapter
from repeatbench.ratelimit import RateLimiter

try:  # POSIX only; run_tui reports a clean error when it is missing.
    import curses
except ImportError:  # pragma: no cover - exercised only on platforms without curses
    curses = None  # type: ignore[assignment]


@dataclass
class RunFile:
    path: Path
    provider: str
    model: str
    rows: int


def read_run_file(path: Path) -> RunFile:
    """Read the provider/model of a finished repeatbench run from its CSV."""
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"Run file not found: {path}")
    first: dict[str, str] | None = None
    rows = 0
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != list(FIELDS):
                raise ConfigError(
                    f"{path} is not a repeatbench CSV (unexpected header). "
                    "Point --file at a CSV written by a repeatbench run."
                )
            for row in reader:
                rows += 1
                if first is None:
                    first = row
    except OSError as error:
        raise ConfigError(f"Could not read run file {path}: {error}") from error

    if first is None:
        raise ConfigError(
            f"{path} has no rows yet, so its provider and model are unknown. "
            "Pass --provider and --model."
        )
    return RunFile(
        path=path,
        provider=first.get("provider", ""),
        model=first.get("model", ""),
        rows=rows,
    )


def _char_width(char: str) -> int:
    if unicodedata.combining(char):
        return 0
    return 2 if unicodedata.east_asian_width(char) in ("W", "F") else 1


def _display_width(text: str) -> int:
    return sum(_char_width(char) for char in text)


def _wrap(text: str, width: int) -> list[str]:
    width = max(width, 1)
    lines: list[str] = []
    for paragraph in (text or "").splitlines() or [""]:
        wrapped = textwrap.wrap(
            paragraph,
            width=width,
            replace_whitespace=False,
            drop_whitespace=True,
            break_long_words=True,
            break_on_hyphens=False,
        )
        lines.extend(wrapped or [""])
    return lines


@dataclass
class _Message:
    role: str
    text: str
    reasoning: str = ""
    streaming: bool = False
    meta: str = ""


class _Cancelled(Exception):
    """Raised inside the streaming callback to abort a request."""


class ChatTui:
    def __init__(
        self,
        screen,
        *,
        provider: ResolvedProvider,
        run_file: RunFile,
        system: str | None,
        temperature: float | None,
        max_tokens: int,
        rpm: float,
        tpm: float,
        timeout: float,
        max_retries: int,
        max_retry_wait: float,
    ):
        self.screen = screen
        self.provider = provider
        self.run_file = run_file
        self.system = system
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.limiter = RateLimiter(rpm, tpm)
        self.queue: queue.Queue[tuple] = queue.Queue()
        self.cancel = threading.Event()
        self.worker: threading.Thread | None = None
        self.messages: list[_Message] = []
        self.history: list[dict[str, str]] = []
        self.input = ""
        self.cursor = 0
        self.input_history: list[str] = []
        self.history_pos = 0
        self.scroll = 0
        self.quit = False
        self.stream_started: float | None = None
        self.notice: str | None = None
        self._init_styles()
        self.client = ApiClient(
            create_adapter(provider),
            self.limiter,
            timeout=timeout,
            max_retries=max_retries,
            max_retry_wait=max_retry_wait,
            notify=lambda message: self.queue.put(("notice", message)),
        )

    # -- curses setup ----------------------------------------------------

    def _init_styles(self) -> None:
        self.color = curses.has_colors()
        if not self.color:
            self.attr_user = curses.A_BOLD
            self.attr_ai = 0
            self.attr_error = curses.A_BOLD | curses.A_REVERSE
            self.attr_dim = curses.A_DIM
            self.attr_status = curses.A_REVERSE
            return

        curses.start_color()
        bg = -1
        try:
            curses.use_default_colors()
        except curses.error:
            bg = getattr(curses, "COLOR_BLACK", 0)
        curses.init_pair(1, curses.COLOR_CYAN, bg)
        curses.init_pair(2, curses.COLOR_GREEN, bg)
        curses.init_pair(3, curses.COLOR_RED, bg)
        curses.init_pair(4, curses.COLOR_YELLOW, bg)
        self.attr_user = curses.color_pair(1) | curses.A_BOLD
        self.attr_ai = curses.color_pair(2)
        self.attr_error = curses.color_pair(3) | curses.A_BOLD
        self.attr_dim = curses.A_DIM
        self.attr_status = curses.color_pair(4) | curses.A_REVERSE

    # -- main loop -------------------------------------------------------

    def run(self) -> None:
        self.screen.keypad(True)
        self.screen.timeout(50)
        try:
            curses.curs_set(1)
        except curses.error:
            pass
        try:
            while not self.quit:
                try:
                    self._drain()
                    self._draw()
                    key = self.screen.get_wch()
                except curses.error:
                    continue
                except KeyboardInterrupt:
                    self._interrupt()
                    continue
                self._handle_key(key)
        finally:
            self.client.close()

    def _drain(self) -> None:
        while True:
            try:
                event = self.queue.get_nowait()
            except queue.Empty:
                return
            kind = event[0]
            if kind == "update":
                self._streaming_message().text = event[1]
                self._streaming_message().reasoning = event[2]
            elif kind == "done":
                self.worker = None
                self.stream_started = None
                self._finish(event[1])
            elif kind == "cancelled":
                self.worker = None
                self.stream_started = None
                self._finish_cancelled()
            elif kind == "error":
                self.worker = None
                self.stream_started = None
                self._finish_error(event[1])
            elif kind == "notice":
                self.notice = event[1]

    # -- request lifecycle ----------------------------------------------

    def _submit(self) -> None:
        if self.worker is not None:
            return
        text = self.input.strip()
        if not text:
            return

        self.input = ""
        self.cursor = 0
        self.scroll = 0
        self.notice = None

        if text.casefold() in ("/exit", "/quit", "exit", "quit"):
            self.quit = True
            return

        self.input_history.append(text)
        self.history_pos = len(self.input_history)
        self.messages.append(_Message("user", text))
        self.messages.append(_Message("assistant", "", streaming=True))
        self.history.append({"role": "user", "content": text})

        self.cancel.clear()
        self.stream_started = time.monotonic()
        prior_turns = self.history[:-1]
        self.worker = threading.Thread(
            target=self._request, args=(text, prior_turns), daemon=True
        )
        self.worker.start()

    def _request(self, prompt: str, prior_turns: list[dict[str, str]]) -> None:
        def on_update(state) -> None:
            if self.cancel.is_set():
                raise _Cancelled()
            self.queue.put(("update", state.text, state.reasoning))

        try:
            completion = self.client.run(
                prompt,
                system=self.system,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                history=prior_turns or None,
                on_update=on_update,
            )
        except _Cancelled:
            self.queue.put(("cancelled",))
            return
        except Exception as error:  # keep the UI alive on unexpected failures
            self.queue.put(("error", f"{type(error).__name__}: {error}"))
            return
        self.queue.put(("done", completion))

    def _finish(self, completion: Completion) -> None:
        message = self._streaming_message()
        message.streaming = False
        message.text = completion.state.text
        message.reasoning = completion.state.reasoning

        if completion.status == "ok" and message.text:
            self.history.append({"role": "assistant", "content": message.text})
            usage = completion.state.usage
            tokens = usage.effective_total
            elapsed = f"{completion.latency_ms / 1000:.2f}s"
            message.meta = elapsed + (f" · {tokens} tok" if tokens else "")
            return

        self._drop_pending_turn()
        message.role = "error"
        detail = completion.error.message if completion.error else "request failed"
        prefix = f"{message.text}\n\n" if message.text else ""
        message.text = f"{prefix}[error] {completion.status}: {detail}"

    def _finish_cancelled(self) -> None:
        message = self._streaming_message()
        message.streaming = False
        self._drop_pending_turn()
        if message.text or message.reasoning:
            message.meta = "stopped"
            message.text = f"{message.text}\n[stopped]"
        else:
            self.messages.pop()
            self.messages.append(_Message("note", "Response stopped."))

    def _finish_error(self, detail: str) -> None:
        message = self._streaming_message()
        message.streaming = False
        message.role = "error"
        prefix = f"{message.text}\n\n" if message.text else ""
        message.text = f"{prefix}[error] {detail}"
        self._drop_pending_turn()

    def _drop_pending_turn(self) -> None:
        if self.history and self.history[-1]["role"] == "user":
            self.history.pop()

    def _streaming_message(self) -> _Message:
        return self.messages[-1]

    # -- input handling --------------------------------------------------

    def _handle_key(self, key) -> None:
        if key == curses.KEY_RESIZE:
            return
        if isinstance(key, int):
            if key in (curses.KEY_ENTER,):
                self._submit()
            elif key == curses.KEY_BACKSPACE:
                self._backspace()
            elif key == curses.KEY_LEFT:
                self.cursor = max(self.cursor - 1, 0)
            elif key == curses.KEY_RIGHT:
                self.cursor = min(self.cursor + 1, len(self.input))
            elif key == curses.KEY_HOME:
                self.cursor = 0
            elif key == curses.KEY_END:
                self.cursor = len(self.input)
            elif key == curses.KEY_UP:
                self._recall(-1)
            elif key == curses.KEY_DOWN:
                self._recall(1)
            elif key == curses.KEY_PPAGE:
                self.scroll += max(self._body_height(), 1)
            elif key == curses.KEY_NPAGE:
                self.scroll = max(self.scroll - max(self._body_height(), 1), 0)
            elif key == curses.KEY_DC:
                if self.cursor < len(self.input):
                    self.input = self.input[: self.cursor] + self.input[self.cursor + 1 :]
            return

        if key in ("\n", "\r"):
            self._submit()
        elif key == "\x03":  # Ctrl+C (usually arrives as KeyboardInterrupt)
            self._interrupt()
        elif key == "\x11":  # Ctrl+Q, when the terminal does not eat it
            self.quit = True
        elif key == "\x04":  # Ctrl+D
            if not self.input:
                self.quit = True
        elif key == "\x1b":  # Esc
            if self.input:
                self.input = ""
                self.cursor = 0
            else:
                self.quit = True
        elif key in ("\x7f", "\b"):
            self._backspace()
        elif key == "\x15":  # Ctrl+U
            self.input = ""
            self.cursor = 0
        elif key == "\x01":  # Ctrl+A
            self.cursor = 0
        elif key == "\x05":  # Ctrl+E
            self.cursor = len(self.input)
        elif key == "\t":
            return
        elif key.isprintable():
            if len(self.input) < 4000:
                self.input = self.input[: self.cursor] + key + self.input[self.cursor :]
                self.cursor += len(key)

    def _interrupt(self) -> None:
        if self.worker is not None:
            self.cancel.set()
            self.notice = "stopping…"
        else:
            self.quit = True

    def _backspace(self) -> None:
        if self.cursor > 0:
            self.input = self.input[: self.cursor - 1] + self.input[self.cursor :]
            self.cursor -= 1

    def _recall(self, delta: int) -> None:
        if not self.input_history:
            return
        self.history_pos = min(
            max(self.history_pos + delta, 0), len(self.input_history)
        )
        self.input = (
            "" if self.history_pos == len(self.input_history)
            else self.input_history[self.history_pos]
        )
        self.cursor = len(self.input)

    # -- rendering -------------------------------------------------------

    def _body_height(self) -> int:
        return max(self.screen.getmaxyx()[0] - 2, 1)

    def _draw(self) -> None:
        screen = self.screen
        height, width = screen.getmaxyx()
        screen.erase()

        lines = self._build_lines(max(width - 1, 1))
        body_height = max(height - 2, 1)
        max_scroll = max(len(lines) - body_height, 0)
        self.scroll = min(self.scroll, max_scroll)
        end = len(lines) - self.scroll
        start = max(end - body_height, 0)
        for row, (text, attr) in enumerate(lines[start:end]):
            self._put(row, 0, text, width - 1, attr)

        if self.scroll:
            marker = f" ↑{self.scroll} "
            self._put(
                0, max(width - 1 - len(marker), 0), marker, len(marker), self.attr_status
            )

        if height >= 2:
            self._put(
                height - 2, 0, self._status_line(width), width - 1, self.attr_status
            )

        prompt = "you> "
        available = max(width - 1 - len(prompt), 1)
        offset = 0
        while (
            offset < self.cursor
            and _display_width(self.input[offset : self.cursor]) > available - 1
        ):
            offset += 1
        self._put(height - 1, 0, prompt + self.input[offset:], width - 1, 0)

        column = len(prompt) + _display_width(self.input[offset : self.cursor])
        try:
            screen.move(height - 1, min(column, width - 2))
        except curses.error:
            pass
        screen.refresh()

    def _put(self, row: int, column: int, text: str, limit: int, attr: int) -> None:
        if limit <= 0 or not text:
            return
        try:
            self.screen.addnstr(row, column, text.replace("\t", "    "), limit, attr)
        except curses.error:
            pass

    def _status_line(self, width: int) -> str:
        left = f" repeatbench tui · {self.provider.name}/{self.provider.model} "
        if self.worker is not None:
            started = self.stream_started or time.monotonic()
            right = f" streaming {time.monotonic() - started:.1f}s · Ctrl+C stops "
        elif self.notice:
            right = f" {self.notice} "
        else:
            name = self.run_file.path.name
            right = f" {name} · {self.run_file.rows} rows · Ctrl+D/Esc quits "
        gap = width - 1 - _display_width(left) - _display_width(right)
        if gap < 0:
            return (left + right)[: width - 1]
        return left + " " * gap + right

    def _build_lines(self, width: int) -> list[tuple[str, int]]:
        lines: list[tuple[str, int]] = []
        if not self.messages:
            intro = [
                f"Connected to {self.provider.name}/{self.provider.model}.",
                f"Run file: {self.run_file.path} ({self.run_file.rows} rows).",
                "This is a fresh conversation: ask anything.",
                "Enter sends · ↑/↓ recall previous input · Ctrl+C stops a reply "
                "· Ctrl+D or Esc quits.",
            ]
            for text in intro:
                lines.extend((line, self.attr_dim) for line in _wrap(text, width))
            return lines

        for message in self.messages:
            if message.role == "user":
                prefix = "you> "
                body = _wrap(message.text, width - len(prefix))
                lines.append((prefix + body[0], self.attr_user))
                lines.extend(
                    (" " * len(prefix) + line, self.attr_user) for line in body[1:]
                )
            elif message.role == "assistant":
                prefix = "ai> "
                if message.reasoning:
                    for index, line in enumerate(_wrap(message.reasoning, width - 6)):
                        lead = "  ... " if index == 0 else "      "
                        lines.append((lead + line, self.attr_dim))
                body = message.text or ("…" if message.streaming else "")
                wrapped = _wrap(body, width - len(prefix))
                lines.append((prefix + wrapped[0], self.attr_ai))
                lines.extend(
                    (" " * len(prefix) + line, self.attr_ai) for line in wrapped[1:]
                )
                if message.meta:
                    lines.append((" " * len(prefix) + message.meta, self.attr_dim))
            elif message.role == "error":
                lines.extend((line, self.attr_error) for line in _wrap(message.text, width))
            else:
                lines.extend((line, self.attr_dim) for line in _wrap(message.text, width))
            lines.append(("", 0))
        return lines


def run_tui(
    run_file: RunFile,
    provider: ResolvedProvider,
    *,
    system: str | None = None,
    temperature: float | None = None,
    max_tokens: int = 1024,
    rpm: float = 0.0,
    tpm: float = 0.0,
    timeout: float = 180.0,
    max_retries: int = 6,
    max_retry_wait: float = 300.0,
) -> int:
    if curses is None:
        raise ConfigError(
            "The TUI needs the standard 'curses' module, which is unavailable here."
        )
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        raise ConfigError("The TUI needs an interactive terminal.")

    def _run(screen) -> None:
        ChatTui(
            screen,
            provider=provider,
            run_file=run_file,
            system=system,
            temperature=temperature,
            max_tokens=max_tokens,
            rpm=rpm,
            tpm=tpm,
            timeout=timeout,
            max_retries=max_retries,
            max_retry_wait=max_retry_wait,
        ).run()

    try:
        curses.wrapper(_run)
    except KeyboardInterrupt:
        pass
    except curses.error as error:
        raise ConfigError(f"The TUI could not start: {error}") from error
    return 0
