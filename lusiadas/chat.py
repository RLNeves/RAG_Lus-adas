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
from typing import Protocol

from llama_index.core.chat_engine import CondensePlusContextChatEngine
from llama_index.core.llms import LLM, ChatMessage, MessageRole
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import NodeWithScore, QueryBundle

from lusiadas.config import Config, load_config
from lusiadas.corpus import Stanza
from lusiadas.errors import UnknownProviderError, user_message
from lusiadas.index import stanza_to_node
from lusiadas.providers import PROVIDERS, get_provider  # PROVIDERS: for the page's selector
from lusiadas.retrieval import open_configured_retriever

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
    """Stanzas given to the model (the hits and their neighbours), in poem order (canto, number)."""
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


def default_provider() -> str:
    """The provider set in the configuration (LLM_PROVIDER)."""
    return load_config().llm_provider


@lru_cache(maxsize=2)
def _retriever(config: Config) -> Retriever:
    # Not cached when it raises, so indexing and then retrying works without a restart.
    return open_configured_retriever(config)


def answer(
    question: str,
    history: Sequence[Turn] = (),
    config: Config | None = None,
    provider: str | None = None,
) -> Answer:
    """Answer a question, understanding it in the light of the conversation so far.

    The answer is written by one of PROVIDERS, by id (default: config.llm_provider).

    Never raises: failures, an unknown provider included, come back in Answer.error.
    """
    config = config or load_config()
    provider_id = provider or config.llm_provider
    try:
        chosen = get_provider(provider_id)
    except UnknownProviderError as error:
        return Answer("", (), provider_id, user_message(error, config))
    name = chosen.model_name(config)
    try:
        llm = chosen.make_llm(config)  # first, so a missing key is reported without the index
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
