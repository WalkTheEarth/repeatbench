from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

from repeatbench import __version__
from repeatbench.errors import (
    ConfigError,
    ProviderStreamError,
    extract_error_info,
)


@dataclass(frozen=True)
class ProviderPreset:
    name: str
    kind: str
    base_url: str | None
    default_model: str | None
    api_key_envs: tuple[str, ...]
    default_rpm: float
    requires_key: bool = True
    note: str = ""


PRESETS: dict[str, ProviderPreset] = {
    "deepseek": ProviderPreset(
        "deepseek",
        "openai",
        "https://api.deepseek.com",
        "deepseek-chat",
        ("DEEPSEEK_API_KEY",),
        30,
    ),
    "openai": ProviderPreset(
        "openai",
        "openai",
        "https://api.openai.com/v1",
        "gpt-4o-mini",
        ("OPENAI_API_KEY",),
        30,
    ),
    "anthropic": ProviderPreset(
        "anthropic",
        "anthropic",
        "https://api.anthropic.com/v1",
        "claude-3-5-haiku-latest",
        ("ANTHROPIC_API_KEY",),
        30,
    ),
    "google": ProviderPreset(
        "google",
        "openai",
        "https://generativelanguage.googleapis.com/v1beta/openai",
        "gemini-2.5-flash",
        ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        10,
        note="Gemini's OpenAI-compatible endpoint",
    ),
    "openrouter": ProviderPreset(
        "openrouter",
        "openai",
        "https://openrouter.ai/api/v1",
        None,
        ("OPENROUTER_API_KEY",),
        20,
        note="A --model value is required",
    ),
    "groq": ProviderPreset(
        "groq",
        "openai",
        "https://api.groq.com/openai/v1",
        "llama-3.3-70b-versatile",
        ("GROQ_API_KEY",),
        20,
    ),
    "mistral": ProviderPreset(
        "mistral",
        "openai",
        "https://api.mistral.ai/v1",
        "mistral-small-latest",
        ("MISTRAL_API_KEY",),
        20,
    ),
    "xai": ProviderPreset(
        "xai",
        "openai",
        "https://api.x.ai/v1",
        "grok-3-mini",
        ("XAI_API_KEY",),
        20,
    ),
    "together": ProviderPreset(
        "together",
        "openai",
        "https://api.together.xyz/v1",
        "meta-llama/Llama-3.3-70B-Instruct-Turbo",
        ("TOGETHER_API_KEY",),
        15,
    ),
    "fireworks": ProviderPreset(
        "fireworks",
        "openai",
        "https://api.fireworks.ai/inference/v1",
        "accounts/fireworks/models/llama-v3p3-70b-instruct",
        ("FIREWORKS_API_KEY",),
        15,
    ),
    "perplexity": ProviderPreset(
        "perplexity",
        "openai",
        "https://api.perplexity.ai",
        "sonar",
        ("PERPLEXITY_API_KEY",),
        10,
    ),
    "cerebras": ProviderPreset(
        "cerebras",
        "openai",
        "https://api.cerebras.ai/v1",
        "llama-3.3-70b",
        ("CEREBRAS_API_KEY",),
        20,
    ),
    "deepinfra": ProviderPreset(
        "deepinfra",
        "openai",
        "https://api.deepinfra.com/v1/openai",
        "meta-llama/Meta-Llama-3.1-70B-Instruct",
        ("DEEPINFRA_API_KEY",),
        15,
    ),
    "ollama": ProviderPreset(
        "ollama",
        "openai",
        "http://localhost:11434/v1",
        None,
        (),
        60,
        requires_key=False,
        note="Local server; pass --model",
    ),
    "custom": ProviderPreset(
        "custom",
        "openai",
        None,
        None,
        (),
        20,
        requires_key=False,
        note="Requires --base-url and --model",
    ),
}

PROVIDER_ALIASES = {
    "gemini": "google",
    "openai-compatible": "custom",
    "openai_compatible": "custom",
}


@dataclass(frozen=True)
class ResolvedProvider:
    preset: ProviderPreset
    base_url: str
    model: str
    api_key: str | None

    @property
    def name(self) -> str:
        return self.preset.name

    @property
    def kind(self) -> str:
        return self.preset.kind


@dataclass
class Usage:
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    reasoning_tokens: int | None = None
    cached_tokens: int | None = None
    cache_hit_tokens: int | None = None
    cache_miss_tokens: int | None = None
    total_tokens: int | None = None

    @property
    def effective_total(self) -> int | None:
        if self.total_tokens is not None:
            return self.total_tokens
        if self.prompt_tokens is not None or self.completion_tokens is not None:
            return (self.prompt_tokens or 0) + (self.completion_tokens or 0)
        return None


@dataclass
class StreamState:
    text_parts: list[str] = field(default_factory=list)
    reasoning_parts: list[str] = field(default_factory=list)
    finish_reason: str | None = None
    response_id: str | None = None
    usage: Usage = field(default_factory=Usage)

    @property
    def text(self) -> str:
        return "".join(self.text_parts)

    @property
    def reasoning(self) -> str:
        return "".join(self.reasoning_parts)


@dataclass
class RequestSpec:
    url: str
    headers: dict[str, str]
    payload: dict[str, Any]


def _endpoint(base_url: str, suffix: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith(suffix):
        return base
    return base + suffix


def _text_value(value: Any) -> str | None:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts) if parts else None
    return None


def _int_or_none(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return None
    return None


def _usage_int(usage: dict[str, Any], *paths: tuple[str, ...]) -> int | None:
    for path in paths:
        value: Any = usage
        found = True
        for key in path:
            if not isinstance(value, dict) or key not in value:
                found = False
                break
            value = value[key]
        if found:
            parsed = _int_or_none(value)
            if parsed is not None:
                return parsed
    return None


class OpenAIAdapter:
    kind = "openai"

    def __init__(self, provider: ResolvedProvider):
        self.provider = provider
        self._headers = {
            "Accept": "text/event-stream",
            "Content-Type": "application/json",
            "User-Agent": f"repeatbench/{__version__}",
        }
        if provider.api_key:
            self._headers["Authorization"] = f"Bearer {provider.api_key}"

    def prepare(
        self,
        prompt: str,
        system: str | None,
        temperature: float | None,
        max_tokens: int,
        *,
        include_usage: bool = True,
        history: list[dict[str, str]] | None = None,
    ) -> RequestSpec:
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": self.provider.model,
            "messages": messages,
            "stream": True,
        }
        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens > 0:
            payload["max_tokens"] = max_tokens
        if include_usage:
            payload["stream_options"] = {"include_usage": True}

        return RequestSpec(
            url=_endpoint(self.provider.base_url, "/chat/completions"),
            headers=dict(self._headers),
            payload=payload,
        )

    def handle_event(self, payload: dict[str, Any], state: StreamState) -> None:
        if payload.get("error") is not None:
            message, error_type, code = extract_error_info(json.dumps(payload))
            raise ProviderStreamError(message, error_type or code)

        if isinstance(payload.get("id"), str) and not state.response_id:
            state.response_id = payload["id"]

        usage = payload.get("usage")
        if isinstance(usage, dict):
            self._read_usage(usage, state.usage)

        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            return

        choice = choices[0]
        if not isinstance(choice, dict):
            return

        finish_reason = choice.get("finish_reason")
        if isinstance(finish_reason, str):
            state.finish_reason = finish_reason

        delta = choice.get("delta")
        if isinstance(delta, dict):
            content = _text_value(delta.get("content"))
            if content:
                state.text_parts.append(content)
            reasoning = _text_value(delta.get("reasoning_content"))
            if reasoning is None:
                reasoning = _text_value(delta.get("reasoning"))
            if reasoning:
                state.reasoning_parts.append(reasoning)

        response_message = choice.get("message")
        if isinstance(response_message, dict):
            content = _text_value(response_message.get("content"))
            if content:
                state.text_parts.append(content)
            reasoning = _text_value(response_message.get("reasoning_content"))
            if reasoning is None:
                reasoning = _text_value(response_message.get("reasoning"))
            if reasoning:
                state.reasoning_parts.append(reasoning)

    def _read_usage(self, usage: dict[str, Any], target: Usage) -> None:
        prompt_tokens = _usage_int(usage, ("prompt_tokens",), ("input_tokens",))
        completion_tokens = _usage_int(
            usage, ("completion_tokens",), ("output_tokens",)
        )
        total_tokens = _usage_int(usage, ("total_tokens",))
        reasoning_tokens = _usage_int(
            usage,
            ("completion_tokens_details", "reasoning_tokens"),
            ("output_tokens_details", "reasoning_tokens"),
            ("reasoning_tokens",),
        )
        cached_tokens = _usage_int(
            usage,
            ("prompt_tokens_details", "cached_tokens"),
            ("input_tokens_details", "cached_tokens"),
            ("cached_tokens",),
        )
        cache_hit_tokens = _usage_int(usage, ("prompt_cache_hit_tokens",))
        cache_miss_tokens = _usage_int(usage, ("prompt_cache_miss_tokens",))

        if prompt_tokens is not None:
            target.prompt_tokens = prompt_tokens
        if completion_tokens is not None:
            target.completion_tokens = completion_tokens
        if total_tokens is not None:
            target.total_tokens = total_tokens
        if reasoning_tokens is not None:
            target.reasoning_tokens = reasoning_tokens
        if cached_tokens is not None:
            target.cached_tokens = cached_tokens
        if cache_hit_tokens is not None:
            target.cache_hit_tokens = cache_hit_tokens
        if cache_miss_tokens is not None:
            target.cache_miss_tokens = cache_miss_tokens


class AnthropicAdapter:
    kind = "anthropic"

    def __init__(self, provider: ResolvedProvider):
        self.provider = provider
        self._headers = {
            "Accept": "text/event-stream",
            "Content-Type": "application/json",
            "User-Agent": f"repeatbench/{__version__}",
            "anthropic-version": "2023-06-01",
        }
        if provider.api_key:
            self._headers["x-api-key"] = provider.api_key

    def prepare(
        self,
        prompt: str,
        system: str | None,
        temperature: float | None,
        max_tokens: int,
        *,
        include_usage: bool = True,
        history: list[dict[str, str]] | None = None,
    ) -> RequestSpec:
        messages = list(history) if history else []
        messages.append({"role": "user", "content": prompt})
        payload: dict[str, Any] = {
            "model": self.provider.model,
            "max_tokens": max_tokens,
            "messages": messages,
            "stream": True,
        }
        if system:
            payload["system"] = system
        if temperature is not None:
            payload["temperature"] = temperature

        return RequestSpec(
            url=_endpoint(self.provider.base_url, "/messages"),
            headers=dict(self._headers),
            payload=payload,
        )

    def handle_event(self, payload: dict[str, Any], state: StreamState) -> None:
        event_type = payload.get("type")
        if event_type == "error":
            error = payload.get("error")
            if isinstance(error, dict):
                error_type = error.get("type")
                message = error.get("message") or "Anthropic stream error"
            else:
                error_type = None
                message = _text_value(error) or "Anthropic stream error"
            raise ProviderStreamError(str(message), _text_value(error_type))

        if event_type == "message_start":
            message = payload.get("message")
            if isinstance(message, dict):
                if isinstance(message.get("id"), str):
                    state.response_id = message["id"]
                if isinstance(message.get("stop_reason"), str):
                    state.finish_reason = message["stop_reason"]
                usage = message.get("usage")
                if isinstance(usage, dict):
                    self._read_usage(usage, state.usage)
            return

        if event_type == "content_block_start":
            block = payload.get("content_block")
            if isinstance(block, dict):
                block_type = block.get("type")
                if block_type == "text":
                    text = _text_value(block.get("text"))
                    if text:
                        state.text_parts.append(text)
                elif block_type == "thinking":
                    thinking = _text_value(block.get("thinking"))
                    if thinking:
                        state.reasoning_parts.append(thinking)
            return

        if event_type == "content_block_delta":
            delta = payload.get("delta")
            if isinstance(delta, dict):
                delta_type = delta.get("type")
                if delta_type == "text_delta":
                    text = _text_value(delta.get("text"))
                    if text:
                        state.text_parts.append(text)
                elif delta_type == "thinking_delta":
                    thinking = _text_value(delta.get("thinking"))
                    if thinking:
                        state.reasoning_parts.append(thinking)
            return

        if event_type == "message_delta":
            delta = payload.get("delta")
            if isinstance(delta, dict) and isinstance(delta.get("stop_reason"), str):
                state.finish_reason = delta["stop_reason"]
            usage = payload.get("usage")
            if isinstance(usage, dict):
                self._read_usage(usage, state.usage)
            return

        if event_type == "message" or (
            "content" in payload and isinstance(payload.get("content"), list)
        ):
            self._read_full_message(payload, state)

    def _read_full_message(self, payload: dict[str, Any], state: StreamState) -> None:
        if isinstance(payload.get("id"), str):
            state.response_id = payload["id"]
        if isinstance(payload.get("stop_reason"), str):
            state.finish_reason = payload["stop_reason"]
        content = payload.get("content")
        if isinstance(content, list):
            for block in content:
                if not isinstance(block, dict):
                    continue
                block_type = block.get("type")
                if block_type == "text":
                    text = _text_value(block.get("text"))
                    if text:
                        state.text_parts.append(text)
                elif block_type == "thinking":
                    thinking = _text_value(block.get("thinking"))
                    if thinking:
                        state.reasoning_parts.append(thinking)
        usage = payload.get("usage")
        if isinstance(usage, dict):
            self._read_usage(usage, state.usage)

    def _read_usage(self, usage: dict[str, Any], target: Usage) -> None:
        prompt_tokens = _usage_int(usage, ("input_tokens",), ("prompt_tokens",))
        completion_tokens = _usage_int(
            usage, ("output_tokens",), ("completion_tokens",)
        )
        total_tokens = _usage_int(usage, ("total_tokens",))
        cached_tokens = _usage_int(
            usage,
            ("cache_read_input_tokens",),
            ("prompt_tokens_details", "cached_tokens"),
        )
        cache_hit_tokens = _usage_int(usage, ("prompt_cache_hit_tokens",))
        cache_miss_tokens = _usage_int(usage, ("prompt_cache_miss_tokens",))

        if prompt_tokens is not None:
            target.prompt_tokens = prompt_tokens
        if completion_tokens is not None:
            target.completion_tokens = completion_tokens
        if total_tokens is not None:
            target.total_tokens = total_tokens
        if cached_tokens is not None:
            target.cached_tokens = cached_tokens
        if cache_hit_tokens is not None:
            target.cache_hit_tokens = cache_hit_tokens
        if cache_miss_tokens is not None:
            target.cache_miss_tokens = cache_miss_tokens


def resolve_provider(
    name: str,
    *,
    base_url: str | None,
    model: str | None,
    api_key_env: str | None,
    no_auth: bool,
    environ: dict[str, str] | None = None,
) -> ResolvedProvider:
    canonical = PROVIDER_ALIASES.get(name.casefold(), name.casefold())
    preset = PRESETS.get(canonical)
    if preset is None:
        choices = ", ".join(sorted(PRESETS))
        raise ConfigError(f"Unknown provider '{name}'. Choose one of: {choices}")

    if api_key_env and no_auth:
        raise ConfigError("--api-key-env cannot be combined with --no-auth")

    resolved_base = (base_url or preset.base_url or "").strip()
    if not resolved_base:
        raise ConfigError(
            f"Provider '{preset.name}' needs --base-url (the OpenAI-compatible API root)."
        )
    parsed = urlparse(resolved_base)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ConfigError(f"Invalid base URL: {resolved_base!r}")

    resolved_model = (model or preset.default_model or "").strip()
    if not resolved_model:
        raise ConfigError(f"Provider '{preset.name}' needs --model.")

    env = os.environ if environ is None else environ
    api_key: str | None = None
    if not no_auth:
        if api_key_env:
            api_key = env.get(api_key_env, "").strip()
            if not api_key:
                raise ConfigError(
                    f"Environment variable {api_key_env} is not set or empty."
                )
        else:
            for env_name in preset.api_key_envs:
                candidate = env.get(env_name, "").strip()
                if candidate:
                    api_key = candidate
                    break
            if api_key is None and preset.requires_key:
                env_list = " or ".join(preset.api_key_envs)
                raise ConfigError(
                    f"No API key found for {preset.name}. Set {env_list}, "
                    "or pass --api-key-env NAME."
                )

    return ResolvedProvider(
        preset=preset,
        base_url=resolved_base,
        model=resolved_model,
        api_key=api_key,
    )


def create_adapter(provider: ResolvedProvider) -> OpenAIAdapter | AnthropicAdapter:
    if provider.kind == "anthropic":
        return AnthropicAdapter(provider)
    return OpenAIAdapter(provider)
