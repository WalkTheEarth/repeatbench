from __future__ import annotations

import argparse
import sys
from pathlib import Path

from repeatbench import __version__
from repeatbench.client import ApiClient
from repeatbench.csvlog import default_output_path
from repeatbench.errors import ConfigError
from repeatbench.providers import PRESETS, create_adapter, resolve_provider
from repeatbench.ratelimit import RateLimiter
from repeatbench.runner import RunConfig, run_experiment
from repeatbench.tui import read_run_file, run_tui


def _add_provider_options(
    parser: argparse.ArgumentParser,
    *,
    default: str | None,
    provider_help: str = "Provider preset. Default: deepseek. Use --list-providers to see all.",
) -> None:
    parser.add_argument("--provider", default=default, help=provider_help)
    parser.add_argument("--model", help="Model ID (overrides the provider default).")
    parser.add_argument(
        "--base-url", help="Override the provider API root, including proxies."
    )
    parser.add_argument(
        "--api-key-env",
        metavar="NAME",
        help="Read the API key from this environment variable instead of the preset default.",
    )
    parser.add_argument(
        "--no-auth",
        action="store_true",
        help="Send no API key (for local or unauthenticated endpoints).",
    )


def _add_request_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--temperature",
        type=float,
        help="Sampling temperature; omitted means the provider default.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=1024,
        metavar="N",
        help="Maximum output tokens per request. Default: 1024.",
    )
    parser.add_argument(
        "--rpm",
        type=float,
        help="Client-side requests per minute. Default: the provider's conservative preset.",
    )
    parser.add_argument(
        "--tpm",
        type=float,
        default=0,
        help="Best-effort tokens per minute budget. Default: 0 (disabled).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=6,
        metavar="N",
        help="Retries after a retryable failure. Default: 6.",
    )
    parser.add_argument(
        "--max-retry-wait",
        type=float,
        default=300.0,
        metavar="SECONDS",
        help="Stop instead of waiting longer than this for a retry. Default: 300.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=180.0,
        metavar="SECONDS",
        help="Read/connect timeout per request. Default: 180.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="repeatbench",
        description=(
            "Send the same prompt to an AI API over and over, writing every response "
            "to a live CSV. Stops on Ctrl+C, exhausted credits, or a persistent API failure."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  repeatbench 'Explain memory safety in one sentence.'\n"
            "  repeatbench -p 'What is 2+2?' --provider deepseek --model deepseek-chat\n"
            "  repeatbench --prompt-file prompt.txt --provider anthropic --max-runs 50\n"
            "  repeatbench 'hi' --provider custom --base-url http://localhost:8080/v1 "
            "--model local --no-auth\n"
            "\nKeys are read from environment variables; they are never written to the CSV."
        ),
    )
    parser.add_argument(
        "prompt", nargs="?", help="Prompt text. Omit to read stdin or be prompted."
    )
    parser.add_argument(
        "-p", "--prompt", dest="prompt_option", help="Prompt text (alternative)."
    )
    parser.add_argument(
        "-f", "--prompt-file", help="Read the prompt from a file; '-' for stdin."
    )
    parser.add_argument("--system", help="Optional system prompt.")
    parser.add_argument(
        "--mode",
        choices=("single", "multi"),
        default="single",
        help=(
            "Conversation mode. 'single' sends the prompt as a fresh conversation on "
            "every request; 'multi' keeps each response in one growing conversation "
            "so the prompt is asked again as a follow-up. Default: single."
        ),
    )
    _add_provider_options(parser, default="deepseek")
    _add_request_options(parser)
    parser.add_argument(
        "--max-runs",
        type=int,
        default=0,
        metavar="N",
        help="Stop after N requests. Default: 0 (unlimited).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="CSV path. Default: repeatbench-<provider>-<model>-<timestamp>.csv",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append to an existing compatible CSV and continue its run numbering.",
    )
    parser.add_argument(
        "--quiet", action="store_true", help="Suppress progress messages."
    )
    parser.add_argument(
        "--list-providers",
        action="store_true",
        help="Print provider presets and exit.",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    return parser


def _read_prompt(args: argparse.Namespace) -> str:
    supplied = [
        bool(args.prompt),
        bool(args.prompt_option),
        bool(args.prompt_file),
    ]
    if sum(supplied) > 1:
        raise ConfigError(
            "Provide the prompt only once (positional, --prompt, or --prompt-file)."
        )

    if args.prompt_file:
        if args.prompt_file == "-":
            prompt = sys.stdin.read()
        else:
            path = Path(args.prompt_file)
            try:
                prompt = path.read_text(encoding="utf-8")
            except OSError as error:
                raise ConfigError(
                    f"Could not read prompt file {path}: {error}"
                ) from error
    elif args.prompt_option:
        prompt = args.prompt_option
    elif args.prompt:
        prompt = args.prompt
    elif not sys.stdin.isatty():
        prompt = sys.stdin.read()
    else:
        try:
            prompt = input("Prompt: ")
        except EOFError as error:
            raise ConfigError("No prompt supplied.") from error

    prompt = prompt.strip()
    if not prompt:
        raise ConfigError("The prompt is empty.")
    return prompt


def _validate_request_args(args: argparse.Namespace) -> None:
    if args.max_tokens <= 0:
        raise ConfigError("--max-tokens must be greater than 0.")
    if args.rpm is not None and args.rpm < 0:
        raise ConfigError("--rpm cannot be negative.")
    if args.tpm < 0:
        raise ConfigError("--tpm cannot be negative.")
    if args.max_retries < 0:
        raise ConfigError("--max-retries cannot be negative.")
    if args.max_retry_wait < 0:
        raise ConfigError("--max-retry-wait cannot be negative.")
    if args.timeout <= 0:
        raise ConfigError("--timeout must be greater than 0.")


def _validate_args(args: argparse.Namespace) -> None:
    _validate_request_args(args)
    if args.max_runs < 0:
        raise ConfigError("--max-runs cannot be negative.")
    if args.append and args.output is None:
        raise ConfigError("--append requires an explicit --output file.")


def build_tui_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="repeatbench tui",
        description=(
            "Chat with the model from a finished run in an interactive terminal UI. "
            "The provider and model are read from the run's CSV."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  repeatbench tui --file results.csv\n"
            "  repeatbench --file results.csv tui\n"
            "  repeatbench tui --file results.csv --model other-model --system 'be brief'\n"
        ),
    )
    parser.add_argument(
        "--file",
        type=Path,
        metavar="CSV",
        help="CSV written by a repeatbench run; supplies the provider and model.",
    )
    _add_provider_options(
        parser,
        default=None,
        provider_help="Provider preset. Default: the value from --file.",
    )
    _add_request_options(parser)
    parser.add_argument("--system", help="Optional system prompt.")
    return parser


def _main_tui(argv: list[str]) -> int:
    parser = build_tui_parser()
    args = parser.parse_args(argv)

    try:
        _validate_request_args(args)
        if args.file is None:
            raise ConfigError("The TUI needs --file pointing at a repeatbench CSV.")
        run_file = read_run_file(args.file)
        provider = resolve_provider(
            args.provider or run_file.provider or "deepseek",
            base_url=args.base_url,
            model=args.model or run_file.model or None,
            api_key_env=args.api_key_env,
            no_auth=args.no_auth,
        )
        rpm = args.rpm if args.rpm is not None else provider.preset.default_rpm
        return run_tui(
            run_file,
            provider,
            system=args.system,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            rpm=rpm,
            tpm=args.tpm,
            timeout=args.timeout,
            max_retries=args.max_retries,
            max_retry_wait=args.max_retry_wait,
        )
    except ConfigError as error:
        print(f"repeatbench: error: {error}", file=sys.stderr)
        return 2
    except OSError as error:
        print(f"repeatbench: file error: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("repeatbench: interrupted", file=sys.stderr)
        return 0


def _print_providers() -> None:
    print(f"{'name':<14} {'kind':<10} {'default model':<44} {'key env':<28} rpm")
    for name in sorted(PRESETS):
        preset = PRESETS[name]
        envs = ", ".join(preset.api_key_envs) or "(none)"
        model = preset.default_model or "(required)"
        print(
            f"{name:<14} {preset.kind:<10} {model:<44} {envs:<28} {preset.default_rpm:g}"
        )
        if preset.note:
            print(f"{'':<14} {preset.note}")
    print("\nAliases: gemini=google, openai-compatible=custom")


def _notifier(quiet: bool):
    if quiet:
        return lambda _message: None

    def notify(message: str) -> None:
        print(message, file=sys.stderr, flush=True)

    return notify


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    # "tui" first, or trailing as in `repeatbench --file run.csv tui`. The
    # trailing form requires --file so that `-p tui` stays a normal prompt.
    if arguments and (
        arguments[0] == "tui" or (arguments[-1] == "tui" and "--file" in arguments)
    ):
        arguments.remove("tui")
        return _main_tui(arguments)

    parser = build_parser()
    args = parser.parse_args(arguments)

    if args.list_providers:
        _print_providers()
        return 0

    try:
        _validate_args(args)
        prompt = _read_prompt(args)
        provider = resolve_provider(
            args.provider,
            base_url=args.base_url,
            model=args.model,
            api_key_env=args.api_key_env,
            no_auth=args.no_auth,
        )
        rpm = args.rpm if args.rpm is not None else provider.preset.default_rpm
        output_path = args.output or default_output_path(provider.name, provider.model)
        adapter = create_adapter(provider)
        limiter = RateLimiter(rpm, args.tpm)
        notify = _notifier(args.quiet)
        client = ApiClient(
            adapter,
            limiter,
            timeout=args.timeout,
            max_retries=args.max_retries,
            max_retry_wait=args.max_retry_wait,
            notify=notify,
        )
        config = RunConfig(
            prompt=prompt,
            system=args.system,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            max_runs=args.max_runs,
            mode=args.mode,
            output_path=output_path,
            append=args.append,
            rpm=rpm,
            tpm=args.tpm,
            quiet=args.quiet,
        )
        with client:
            summary = run_experiment(provider, client, config)
    except ConfigError as error:
        print(f"repeatbench: error: {error}", file=sys.stderr)
        return 2
    except OSError as error:
        print(f"repeatbench: file error: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("repeatbench: interrupted", file=sys.stderr)
        return 0

    if summary.stop_reason in ("max_runs", "user_interrupt"):
        return 0
    return 1
