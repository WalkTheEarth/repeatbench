# repeatbench

Send the same prompt to an LLM API over and over, streaming every response into a
live CSV. Useful for measuring variance in latency, token usage, refusals, reasoning
output, and cache behavior across repeated identical requests.

`repeatbench` stops on `Ctrl+C`, exhausted credits, or a persistent API failure, and
it never writes your API key to disk.

- Works with any OpenAI-compatible endpoint, plus Anthropic's Messages API.
- Streams and records response text and reasoning as they arrive.
- Includes a terminal chat UI: reopen any finished run with `repeatbench tui` and
  keep talking to the same provider and model.
- Client-side rate limiting (requests and tokens per minute), with backoff that
  respects `Retry-After` and provider rate-limit headers.
- Retries transient failures automatically and gives up cleanly on credit/auth errors.
- Writes each row to disk immediately (`fsync`), so an interrupted run keeps everything
  collected so far.

## Install

Requires Python 3.10+.

```bash
pip install -e .
```

Or run it without installing:

```bash
python -m repeatbench "Explain memory safety in one sentence."
```

## Quick start

Set a key for your provider, then run a prompt:

```bash
export DEEPSEEK_API_KEY=sk-...
repeatbench "Explain memory safety in one sentence."
```

Stop after 50 requests, with a system prompt:

```bash
repeatbench --prompt-file prompt.txt --max-runs 50 \
  --system "Answer in one sentence." \
  -o run.csv
```

Keep one growing conversation instead of starting fresh each time:

```bash
repeatbench "What else should I know?" --mode multi --max-runs 10
```

Anthropic:
```bash
export ANTHROPIC_API_KEY=sk-ant-...
repeatbench "What is 2+2?" --provider anthropic --model claude-3-5-haiku-latest
```

When the run is done, keep talking to the same model in a terminal UI:

```bash
repeatbench tui --file repeatbench-deepseek-deepseek-chat-20261130T170703Z.csv
# or, equivalently
repeatbench --file repeatbench-deepseek-deepseek-chat-20261130T170703Z.csv tui
```

A local OpenAI-compatible server (no key):

```bash
repeatbench "hi" --provider ollama --model llama3.2
repeatbench "hi" --provider custom --base-url http://localhost:8080/v1 \
  --model local --no-auth
```

List all provider presets and their defaults:

```bash
repeatbench --list-providers
```

## Prompt input

The prompt can be given as a positional argument, with `-p/--prompt`, from a file with
`-f/--prompt-file` (`-` for stdin), or piped on stdin. If none is supplied on a
terminal, you will be prompted. Provide it exactly one way.

## Chat with the run (TUI)

Every run leaves a CSV that names the provider and model it used. Point `--file` at
that CSV and repeatbench opens an interactive full-screen chat, so you can ask the
same model something different without retyping your connection settings:

```bash
repeatbench tui --file run.csv
```

Type a question, press Enter, and the answer streams in below it. Messages are kept
in one growing conversation for the session; nothing is written back to the CSV. The
TUI starts from scratch each time — the CSV stores prompt hashes, not the original
text, so the old conversation cannot be replayed.

| Key | Action |
| --- | ------ |
| `Enter` | Send the current question |
| `↑` / `↓` | Recall a previously typed question |
| `←` / `→`, `Home` / `End` | Move within the input line |
| `Ctrl+A` / `Ctrl+E` | Jump to the start / end of the input line |
| `Ctrl+U` | Clear the input line |
| `Ctrl+C` | Stop the reply that is streaming; press again (or while idle) to quit |
| `Ctrl+D` / `Esc` | Quit (with text typed, `Esc` clears it first) |
| `PgUp` / `PgDn` | Scroll the transcript |

`exit` or `quit` on its own line also leaves. The header row shows the provider,
model, and run file; the status row shows whether a reply is streaming.

Options default to the values in the CSV, so only the provider name and model are
recovered. Anything else can be overridden on the command line:

```bash
repeatbench tui --file run.csv --model other-model --system "Be concise." --temperature 0.2
```

Because the CSV does not record the API root, a `custom` or otherwise overridden
endpoint needs `--base-url` again, and keys still come from the environment:

```bash
repeatbench tui --file run.csv --base-url http://localhost:8080/v1 --no-auth
```

A run that stopped with an error, or was interrupted, still works as a source for
`--file` — only the first row's `provider` and `model` are read. An empty CSV has
neither, so pass `--provider` and `--model` explicitly in that case. The TUI needs an
interactive terminal; it exits with code 2 if stdin or stdout is redirected.

## Providers and keys

API keys are read from environment variables, or from the variable named by
`--api-key-env`. `--no-auth` sends no key at all.

| Provider       | Kind      | Default model                       | Key variable                 |
| -------------- | --------- | ----------------------------------- | ---------------------------- |
| `deepseek`     | openai    | `deepseek-chat`                     | `DEEPSEEK_API_KEY`           |
| `openai`       | openai    | `gpt-4o-mini`                       | `OPENAI_API_KEY`             |
| `anthropic`    | anthropic | `claude-3-5-haiku-latest`           | `ANTHROPIC_API_KEY`          |
| `google`       | openai    | `gemini-2.5-flash`                  | `GEMINI_API_KEY` / `GOOGLE_API_KEY` |
| `openrouter`   | openai    | *(required via `--model`)*          | `OPENROUTER_API_KEY`         |
| `groq`         | openai    | `llama-3.3-70b-versatile`           | `GROQ_API_KEY`               |
| `mistral`      | openai    | `mistral-small-latest`              | `MISTRAL_API_KEY`            |
| `xai`          | openai    | `grok-3-mini`                       | `XAI_API_KEY`                |
| `together`     | openai    | `meta-llama/Llama-3.3-70B-Instruct-Turbo` | `TOGETHER_API_KEY`     |
| `fireworks`    | openai    | `accounts/fireworks/models/llama-v3p3-70b-instruct` | `FIREWORKS_API_KEY` |
| `perplexity`   | openai    | `sonar`                             | `PERPLEXITY_API_KEY`         |
| `cerebras`     | openai    | `llama-3.3-70b`                     | `CEREBRAS_API_KEY`           |
| `deepinfra`    | openai    | `meta-llama/Meta-Llama-3.1-70B-Instruct` | `DEEPINFRA_API_KEY`     |
| `ollama`       | openai    | *(required via `--model`)*          | none (local)                 |
| `custom`       | openai    | *(required via `--model`)*          | none                         |

Aliases: `gemini` → `google`, `openai-compatible` / `openai_compatible` → `custom`.

`--base-url` overrides the preset's API root (including proxies). Defaults are shown
by `repeatbench --list-providers`.

## Options

| Flag                    | Default                            | Meaning                                              |
| ----------------------- | ---------------------------------- | ---------------------------------------------------- |
| `--provider NAME`       | `deepseek`                         | Provider preset.                                     |
| `--model ID`            | preset default                     | Model ID.                                            |
| `--base-url URL`        | preset default                     | API root override.                                   |
| `--api-key-env NAME`    | preset variable                    | Read the key from a different env var.               |
| `--no-auth`             | off                                | Send no API key.                                     |
| `--system TEXT`         | none                               | System prompt.                                       |
| `--mode single\|multi`  | `single`                           | Fresh conversation per request, or one shared one.   |
| `--temperature F`       | provider default                   | Sampling temperature.                                |
| `--max-tokens N`        | `1024`                             | Max output tokens per request.                       |
| `--rpm F`               | preset default                     | Client-side requests per minute.                     |
| `--tpm F`               | `0` (disabled)                     | Best-effort tokens per minute budget.                |
| `--max-runs N`          | `0` (unlimited)                    | Stop after N requests.                               |
| `--max-retries N`       | `6`                                | Retries after a retryable failure.                   |
| `--max-retry-wait SEC`  | `300`                              | Fail instead of waiting longer than this to retry.   |
| `--timeout SEC`         | `180`                              | Connect/read timeout per request.                    |
| `-o, --output PATH`     | `repeatbench-<provider>-<model>-<timestamp>.csv` | CSV path.                              |
| `--append`              | off                                | Append to a compatible CSV, continuing numbering.    |
| `--quiet`               | off                                | Suppress progress messages on stderr.                |
| `--list-providers`      | —                                  | Print presets and exit.                              |
| `--version`             | —                                  | Print version and exit.                              |

`--append` requires an explicit `--output`; the existing file must have the same
header, and its `run_index` numbering is continued.

### TUI options

`repeatbench tui` accepts `--file` plus the connection and request flags below; the
rest of the run options do not apply.

| Flag                    | Default                            | Meaning                                              |
| ----------------------- | ---------------------------------- | ---------------------------------------------------- |
| `--file CSV`            | *(required)*                       | Finished run to read the provider and model from.    |
| `--provider NAME`       | value in the CSV                   | Override the provider preset.                        |
| `--model ID`            | value in the CSV                   | Override the model.                                  |
| `--base-url URL`        | preset default                     | API root override (needed for `custom`).             |
| `--api-key-env NAME`    | preset variable                    | Read the key from a different env var.               |
| `--no-auth`             | off                                | Send no API key.                                     |
| `--system TEXT`         | none                               | System prompt for the chat.                          |
| `--temperature F`       | provider default                   | Sampling temperature.                                |
| `--max-tokens N`        | `1024`                             | Max output tokens per reply.                         |
| `--rpm F`               | preset default                     | Client-side requests per minute.                     |
| `--tpm F`               | `0` (disabled)                      | Best-effort tokens per minute budget.                |
| `--max-retries N`       | `6`                                | Retries after a retryable failure.                   |
| `--max-retry-wait SEC`  | `300`                              | Stop instead of waiting longer than this to retry.   |
| `--timeout SEC`         | `180`                              | Connect/read timeout per request.                    |

## Output CSV

One row per request, written and synced as soon as the request finishes. Columns:

`run_id`, `run_index`, `status`, `provider`, `model`, `started_at`, `finished_at`,
`latency_ms`, `ttft_ms`, `attempts`, `http_status`, `prompt_sha256`, `system_sha256`,
`response_id`, `finish_reason`, `response`, `reasoning`, `prompt_tokens`,
`completion_tokens`, `reasoning_tokens`, `cached_tokens`, `cache_hit_tokens`,
`cache_miss_tokens`, `total_tokens`, `error_type`, `error_message`.

- `run_id` is shared by every row in one invocation; `attempts` and `latency_ms`
  cover all retries for that request.
- Prompt and system text are stored as SHA-256 hashes, not verbatim.
- `status` is one of `ok`, `interrupted`, `credit_exhausted`, `auth_error`,
  `request_error`, `provider_error`, or `api_unavailable`.

## Behavior

- `--mode single` sends the prompt as a standalone conversation on every request, so
  runs are independent samples. `--mode multi` starts one conversation and appends
  each successful response to it, so every later request sees the earlier turns (the
  prompt is re-asked as a follow-up). A failed turn is not added to the history.
- Requests are paced client-side by `--rpm`, and `--tpm` adds a sliding one-minute
  token budget. Server rate-limit headers (`x-ratelimit-*`) are used to slow down and
  pause when a limit is near or exhausted.
- Retryable failures (rate limits, 5xx, network, timeouts) are retried with exponential
  backoff plus jitter, honoring `Retry-After`. If the provider rejects
  `stream_options.include_usage`, streaming is retried once without usage chunks and
  token counts are estimated.
- Credit and authentication failures stop the run immediately. A non-interrupting
  error is recorded in the CSV and ends the run.
- Usage is normalized across OpenAI- and Anthropic-shaped responses, including cached
  and reasoning token fields when the provider reports them.

## Exit codes

| Code | Meaning                                                                 |
| ---- | ----------------------------------------------------------------------- |
| `0`  | Reached `--max-runs`, or interrupted with `Ctrl+C`.                     |
| `1`  | Stopped due to an API/credit/auth error (details recorded in the CSV).  |
| `2`  | Configuration or file error (bad arguments, missing key, unreadable file). |

`repeatbench tui` exits with `0` after a normal quit and `2` on a configuration,
file, or terminal error.

## Development

```bash
pip install -e .
pytest
```

The TUI uses only the standard-library `curses` module and `httpx`; there are no
additional runtime dependencies. Its non-interactive pieces (CSV reading and CLI
routing) are covered by the test suite, and `ApiClient.run(..., on_update=...)` calls
back with a live `StreamState` after every streamed event, which is what the chat UI
draws. The callback may raise to abort a stream, as `Ctrl+C` does in the TUI.
