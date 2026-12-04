"""Answer questions about the poem. This is the only module the Streamlit page talks to.

This version answers one question at a time (no conversation memory): search the
5 most relevant stanzas, then ask the model to answer using only those stanzas.
The answer is written by Claude (Anthropic API) or by the local model (Ollama),
chosen per question; the default comes from the configuration.
"""

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Protocol

from llama_index.core.llms import LLM, ChatMessage, MessageRole
from llama_index.core.schema import MetadataMode
from llama_index.llms.anthropic import Anthropic
from llama_index.llms.ollama import Ollama

from lusiadas.config import PROVIDERS, Config, load_config
from lusiadas.corpus import Stanza
from lusiadas.errors import MissingApiKeyError, ModelRefusalError, user_message
from lusiadas.index import ollama_embedding, read_poem, stanza_to_node
from lusiadas.retrieval import open_retriever

NOT_FOUND_ANSWER = "Não encontro a resposta a essa pergunta em Os Lusíadas."

RULES = f"""És um especialista em Os Lusíadas, de Luís de Camões, e respondes a perguntas sobre o poema.

Regras:
1. Escreve sempre em português de Portugal moderno (português europeu), nunca em português do Brasil.
2. Usa apenas a informação das estâncias fornecidas abaixo. Não uses conhecimento de fora destas estâncias.
3. Indica sempre o canto e a estância de onde vem cada informação, por exemplo "(Canto V, estância 39)".
4. Quando ajudar a explicar, cita versos curtos do original entre aspas.
5. Se as estâncias não contiverem a resposta, responde apenas: "{NOT_FOUND_ANSWER}" Não inventes.
"""


class Retriever(Protocol):
    def retrieve(self, question: str) -> list[Stanza]: ...


@dataclass(frozen=True)
class Answer:
    text: str
    stanzas: tuple[Stanza, ...]
    """Stanzas given to the model, most relevant first."""
    model: str
    """Name of the model that wrote the answer."""
    error: str | None = None
    """Message for the reader (in Portuguese) when the answer could not be produced."""


def build_messages(question: str, stanzas: list[Stanza]) -> list[ChatMessage]:
    context = "\n\n".join(
        stanza_to_node(s).get_content(metadata_mode=MetadataMode.LLM) for s in stanzas
    )
    system = f"{RULES}\nEstâncias:\n\n{context}\n"
    return [
        ChatMessage(role=MessageRole.SYSTEM, content=system),
        ChatMessage(role=MessageRole.USER, content=question),
    ]


class Conversation:
    def __init__(self, retriever: Retriever, llm: LLM, model_name: str, config: Config):
        self._retriever = retriever
        self._llm = llm
        self._model_name = model_name
        self._config = config

    def ask(self, question: str) -> Answer:
        stanzas: list[Stanza] = []
        try:
            stanzas = self._retriever.retrieve(question)
            response = self._llm.chat(build_messages(question, stanzas))
        except Exception as error:
            return Answer("", tuple(stanzas), self._model_name, user_message(error, self._config))
        return Answer((response.message.content or "").strip(), tuple(stanzas), self._model_name)


def ollama_llm(config: Config) -> Ollama:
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


def claude_llm(config: Config) -> ClaudeLLM:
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


PROVIDER_LABELS = {"claude": "Claude (API da Anthropic)", "ollama": "Ollama (modelo local)"}
"""Selector options for the page, in display order."""


def default_provider() -> str:
    """The provider set in the configuration (LLM_PROVIDER)."""
    return load_config().llm_provider


def model_name(provider: str, config: Config) -> str:
    return config.claude_model if provider == "claude" else config.ollama_model


def _llm(provider: str, config: Config) -> LLM:
    return claude_llm(config) if provider == "claude" else ollama_llm(config)


@lru_cache(maxsize=2)
def _retriever(config: Config) -> Retriever:
    # Not cached when it raises, so indexing and then retrying works without a restart.
    return open_retriever(read_poem(), ollama_embedding(config), config.chroma_dir)


def answer(question: str, config: Config | None = None, provider: str | None = None) -> Answer:
    """Answer one question with "claude" or "ollama" (default: config.llm_provider).

    Never raises: failures come back in Answer.error.
    """
    config = config or load_config()
    provider = provider or config.llm_provider
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown provider: {provider!r}")
    name = model_name(provider, config)
    try:
        llm = _llm(provider, config)  # first, so a missing key is reported without the index
        conversation = Conversation(_retriever(config), llm, name, config)
    except Exception as error:
        return Answer("", (), name, user_message(error, config))
    return conversation.ask(question)
