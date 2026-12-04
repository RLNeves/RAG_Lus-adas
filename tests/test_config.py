"""Configuration: which model writes the answers, read from the environment."""

import pytest

from lusiadas import config as config_module
from lusiadas.config import Config, load_config

VARIABLES = ("LLM_PROVIDER", "ANTHROPIC_API_KEY", "CLAUDE_MODEL")


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch, tmp_path):
    """Ignore the developer's own .env and environment variables."""
    monkeypatch.setattr(config_module, "REPO_ROOT", tmp_path)
    for name in VARIABLES:
        monkeypatch.delenv(name, raising=False)


def test_defaults_are_claude_sonnet_5_5_without_key():
    config = load_config()

    assert config.llm_provider == "claude"
    assert config.claude_model == "claude-sonnet-5-5"
    assert config.anthropic_api_key is None


def test_values_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.setenv("CLAUDE_MODEL", "claude-opus-5-5")

    config = load_config()

    assert config.llm_provider == "ollama"
    assert config.anthropic_api_key == "sk-ant-test"
    assert config.claude_model == "claude-opus-5-5"


def test_provider_ignores_case_and_spaces(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", " Ollama ")

    assert load_config().llm_provider == "ollama"


def test_unknown_provider_falls_back_to_claude(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gpt")

    assert load_config().llm_provider == "claude"


def test_key_is_never_shown_in_the_config_text():
    config = Config(anthropic_api_key="sk-ant-secret")

    assert "sk-ant-secret" not in repr(config)
    assert "sk-ant-secret" not in str(config)
