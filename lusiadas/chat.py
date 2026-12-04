"""Answer questions about the poem. This is the only module the Streamlit page talks to.

A conversation with memory: a follow-up question ("e depois?") is first rewritten
by the model, using the conversation so far, into a question that stands on its
own; that question is used to search the stanzas, and the model answers with the
stanzas and the conversation (LlamaIndex's condense-plus-context chat engine).

The conversation is kept by the caller (the page keeps it in the browser session)
and passed in with each question; nothing is saved to disk.

The answer is written by Claude (Anthropic API) or by the local model (Ollama),
chosen per question; the default comes from the configuration.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Protocol

from llama_index.core.chat_engine import CondensePlusContextChatEngine
from llama_index.core.llms import LLM, ChatMessage, MessageRole
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import NodeWithScore, QueryBundle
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

# All rules go in the context prompt: the engine puts it first in the system message.
CONTEXT_PROMPT = RULES + "\nEstâncias:\n\n{context_str}\n"

CONDENSE_PROMPT = """Abaixo está uma conversa sobre Os Lusíadas e uma pergunta de seguimento.
Reescreve a pergunta de seguimento como uma pergunta independente, em português de Portugal,
que se perceba sem ler a conversa (por exemplo, substitui "ele" ou "a seguir" pelo nome da
personagem ou do episódio). Responde apenas com a pergunta reescrita.

Conversa:
{chat_history}

Pergunta de seguimento: {question}
Pergunta independente:"""

MEMORY_TOKEN_LIMIT = 3000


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


@dataclass(frozen=True)
class Turn:
    """One question of the conversation and the answer it got."""

    question: str
    answer: Answer


def history_messages(history: Sequence[Turn]) -> list[ChatMessage]:
    """The conversation as chat messages. Failed answers are left out."""
    messages = []
    for turn in history:
        if turn.answer.error:
            continue
        messages.append(ChatMessage(role=MessageRole.USER, content=turn.question))
        messages.append(ChatMessage(role=MessageRole.ASSISTANT, content=turn.answer.text))
    return messages


class _NodeRetriever(BaseRetriever):
    """Adapts our stanza retriever to LlamaIndex and remembers the stanzas it found."""

    def __init__(self, retriever: Retriever):
        super().__init__()
        self._retriever = retriever
        self.stanzas: list[Stanza] = []

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        self.stanzas = self._retriever.retrieve(query_bundle.query_str)
        return [NodeWithScore(node=stanza_to_node(s), score=1.0) for s in self.stanzas]


class Conversation:
    """Answers questions with a given retriever and model. Holds no conversation state."""

    def __init__(self, retriever: Retriever, llm: LLM, model_name: str, config: Config):
        self._retriever = retriever
        self._llm = llm
        self._model_name = model_name
        self._config = config

    def ask(self, question: str, history: Sequence[Turn] = ()) -> Answer:
        retriever = _NodeRetriever(self._retriever)
        engine = CondensePlusContextChatEngine.from_defaults(
            retriever=retriever,
            llm=self._llm,
            memory=ChatMemoryBuffer.from_defaults(token_limit=MEMORY_TOKEN_LIMIT),
            context_prompt=CONTEXT_PROMPT,
            condense_prompt=CONDENSE_PROMPT,
        )
        try:
            response = engine.chat(question, chat_history=history_messages(history))
        except Exception as error:
            return Answer(
                "", tuple(retriever.stanzas), self._model_name, user_message(error, self._config)
            )
        return Answer((response.response or "").strip(), tuple(retriever.stanzas), self._model_name)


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


def answer(
    question: str,
    history: Sequence[Turn] = (),
    config: Config | None = None,
    provider: str | None = None,
) -> Answer:
    """Answer a question, understanding it in the light of the conversation so far.

    The answer is written by provider "claude" or "ollama" (default: config.llm_provider).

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
    return conversation.ask(question, history)


@dataclass
class ChatSession:
    """The conversation of one reader. Lives in memory only (the page keeps it in the
    browser session); "Nova conversa" calls reset()."""

    turns: list[Turn] = field(default_factory=list)
    answer_fn: Callable[..., Answer] = answer
    """Called as answer_fn(question, history, **options); replaceable in tests."""

    def ask(self, question: str, **options) -> Answer:
        result = self.answer_fn(question, tuple(self.turns), **options)
        self.turns.append(Turn(question, result))
        return result

    def reset(self) -> None:
        self.turns.clear()
