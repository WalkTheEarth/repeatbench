import pytest

from repeatbench.errors import ConfigError
from repeatbench.providers import resolve_provider


def test_deepseek_key_and_defaults():
    provider = resolve_provider(
        "deepseek",
        base_url=None,
        model=None,
        api_key_env=None,
        no_auth=False,
        environ={"DEEPSEEK_API_KEY": "sk-test"},
    )
    assert provider.base_url == "https://api.deepseek.com"
    assert provider.model == "deepseek-chat"
    assert provider.api_key == "sk-test"
    assert provider.preset.default_rpm == 30


def test_missing_required_key_is_clear():
    with pytest.raises(ConfigError, match="DEEPSEEK_API_KEY"):
        resolve_provider(
            "deepseek",
            base_url=None,
            model=None,
            api_key_env=None,
            no_auth=False,
            environ={},
        )


def test_custom_local_endpoint_needs_no_key():
    provider = resolve_provider(
        "custom",
        base_url="http://localhost:8080/v1",
        model="local-model",
        api_key_env=None,
        no_auth=False,
        environ={},
    )
    assert provider.api_key is None


def test_gemini_alias_uses_google_preset():
    provider = resolve_provider(
        "gemini",
        base_url=None,
        model=None,
        api_key_env=None,
        no_auth=False,
        environ={"GEMINI_API_KEY": "gemini-key"},
    )
    assert provider.preset.name == "google"
    assert provider.api_key == "gemini-key"


def test_explicit_key_env_override():
    provider = resolve_provider(
        "openai",
        base_url=None,
        model="gpt-test",
        api_key_env="ALT_KEY",
        no_auth=False,
        environ={"OPENAI_API_KEY": "wrong", "ALT_KEY": "right"},
    )
    assert provider.api_key == "right"


def test_custom_requires_base_url_and_model():
    with pytest.raises(ConfigError, match="base-url"):
        resolve_provider(
            "custom",
            base_url=None,
            model="x",
            api_key_env=None,
            no_auth=False,
            environ={},
        )
    with pytest.raises(ConfigError, match="model"):
        resolve_provider(
            "custom",
            base_url="http://localhost:8000/v1",
            model=None,
            api_key_env=None,
            no_auth=False,
            environ={},
        )
