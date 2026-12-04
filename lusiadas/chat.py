"""Answer questions about the poem. This is the only module the Streamlit page talks to.

This version answers one question at a time (no conversation memory), with the
local model through Ollama: search the 5 most relevant stanzas, then ask the model
to answer using only those stanzas.
"""

from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol

from llama_index.core.llms import LLM, ChatMessage, MessageRole
from llama_index.core.schema import MetadataMode
from llama_index.llms.ollama import Ollama

from lusiadas.config import Config, load_config
from lusiadas.corpus import Stanza
from lusiadas.errors import user_message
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


@lru_cache(maxsize=2)
def _conversation(config: Config) -> Conversation:
    # Not cached when it raises, so indexing and then retrying works without a restart.
    retriever = open_retriever(read_poem(), ollama_embedding(config), config.chroma_dir)
    return Conversation(retriever, ollama_llm(config), config.ollama_model, config)


def answer(question: str, config: Config | None = None) -> Answer:
    """Answer one question. Never raises: failures come back in Answer.error."""
    config = config or load_config()
    try:
        conversation = _conversation(config)
    except Exception as error:
        return Answer("", (), config.ollama_model, user_message(error, config))
    return conversation.ask(question)
