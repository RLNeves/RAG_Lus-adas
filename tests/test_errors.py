"""Failures reach the reader as clear Portuguese messages that say how to fix them."""

import anthropic
import httpx
import ollama

from lusiadas.config import Config
from lusiadas.errors import (
    IndexNotFoundError,
    MissingApiKeyError,
    ModelRefusalError,
    user_message,
)

CONFIG = Config()


def test_ollama_not_running():
    error = ConnectionError("Failed to connect to Ollama. Please check that Ollama is ...")

    message = user_message(error, CONFIG)

    assert "Ollama não está a correr" in message
    assert "http://localhost:11434" in message


def test_index_missing_gives_the_index_command():
    message = user_message(IndexNotFoundError(), CONFIG)

    assert "não foi indexado" in message
    assert "uv run python -m lusiadas.index" in message


def test_model_not_pulled_gives_the_pull_command():
    error = ollama.ResponseError("model 'qwen3:8b' not found", status_code=404)

    message = user_message(error, CONFIG)

    assert "ollama pull qwen3:8b" in message


def test_embedding_model_not_pulled_names_that_model():
    error = ollama.ResponseError("model \"bge-m3\" not found, try pulling it first", 404)

    assert "ollama pull bge-m3" in user_message(error, CONFIG)


def test_timeout():
    message = user_message(httpx.ReadTimeout("timed out"), CONFIG)

    assert "demorou demasiado" in message


def test_unexpected_error_still_gives_a_message():
    message = user_message(RuntimeError("boom"), CONFIG)

    assert "erro inesperado" in message
    assert "boom" in message


def test_missing_anthropic_key_says_how_to_set_it():
    message = user_message(MissingApiKeyError(), CONFIG)

    assert "ANTHROPIC_API_KEY" in message
    assert ".env.example" in message
    assert "Ollama" in message  # the alternative that needs no key


def test_invalid_anthropic_key():
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx.Response(401, request=request)
    error = anthropic.AuthenticationError("invalid x-api-key", response=response, body=None)

    message = user_message(error, CONFIG)

    assert "chave da Anthropic" in message
    assert "inválida" in message
    assert "ANTHROPIC_API_KEY" in message


def test_model_refusal():
    message = user_message(ModelRefusalError(), CONFIG)

    assert "recusou" in message
