"""Who can write the answers: Claude (Anthropic API) or the local model (Ollama).

PROVIDERS is the one list of them, used by the configuration, the chat and the page.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from llama_index.core.llms import LLM
from llama_index.llms.anthropic import Anthropic
from llama_index.llms.ollama import Ollama

from lusiadas.errors import MissingApiKeyError, ModelRefusalError, UnknownProviderError

if TYPE_CHECKING:  # type hints only: lusiadas.config imports this module
    from lusiadas.config import Config


def ollama_llm(config: "Config") -> Ollama:
    return Ollama(
        model=config.ollama_model,
        base_url=config.ollama_base_url,
        request_timeout=300.0,  # CPU-only machines need minutes, not the 30 s default
        context_window=8192,  # avoids an extra request and a huge KV cache
        thinking=False,  # qwen3's reasoning makes answers take minutes
    )


CLAUDE_MAX_TOKENS = 2048  # the integration's default (512) cuts answers with quotes short


class ClaudeLLM(Anthropic):
    """Anthropic LLM that never sends sampling parameters and raises on refusals.

    Recent Claude models reject non-default temperature/top_p/top_k, and a refusal
    comes back as an empty answer with stop_reason "refusal".
    """

    @property
    def _model_kwargs(self) -> dict[str, Any]:
        kwargs = super()._model_kwargs
        for name in ("temperature", "top_p", "top_k"):
            kwargs.pop(name, None)
        return kwargs

    def chat(self, messages, **kwargs):
        response = super().chat(messages, **kwargs)
        if (response.raw or {}).get("stop_reason") == "refusal":
            raise ModelRefusalError()
        return response


def claude_llm(config: "Config") -> ClaudeLLM:
    """Raises MissingApiKeyError if ANTHROPIC_API_KEY is not set."""
    # Checked here because the SDK would only fail at request time, with an obscure TypeError.
    if not config.anthropic_api_key:
        raise MissingApiKeyError()
    return ClaudeLLM(
        model=config.claude_model,
        api_key=config.anthropic_api_key,
        max_tokens=CLAUDE_MAX_TOKENS,
        max_retries=2,  # the default (10) can leave the page waiting for minutes
        timeout=120.0,
    )


@dataclass(frozen=True)
class Provider:
    id: str
    label: str
    """Shown in the page's selector (Portuguese)."""
    model_name: Callable[["Config"], str]
    """Name of the model it uses, from the configuration."""
    make_llm: Callable[["Config"], LLM]


PROVIDERS: dict[str, Provider] = {
    p.id: p
    for p in (
        Provider("claude", "Claude (API da Anthropic)", lambda c: c.claude_model, claude_llm),
        Provider("ollama", "Ollama (modelo local)", lambda c: c.ollama_model, ollama_llm),
    )
}
"""In the page's display order."""

DEFAULT_PROVIDER = "claude"


def get_provider(provider_id: str) -> Provider:
    """Raises UnknownProviderError for an id that is not in PROVIDERS."""
    try:
        return PROVIDERS[provider_id]
    except KeyError:
        raise UnknownProviderError(provider_id, tuple(PROVIDERS)) from None
