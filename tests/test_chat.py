"""Conversation module: prompt rules, answer shape and error handling (no real model)."""

from typing import Any

from llama_index.core.llms import (
    CompletionResponse,
    CustomLLM,
    LLMMetadata,
    MessageRole,
)

from lusiadas.chat import NOT_FOUND_ANSWER, Conversation, answer, build_messages
from lusiadas.config import Config
from lusiadas.corpus import Stanza

ADAMASTOR = Stanza(5, 39, tuple(f"verso {i} do gigante" for i in range(1, 9)))
INES = Stanza(3, 130, tuple(f"verso {i} de Inês" for i in range(1, 9)), "Morte de Inês de Castro")


class FakeRetriever:
    def __init__(self, stanzas=(), error: Exception | None = None):
        self.stanzas, self.error = list(stanzas), error

    def retrieve(self, question: str) -> list[Stanza]:
        if self.error:
            raise self.error
        return self.stanzas


class FakeLLM(CustomLLM):
    reply: str = "O gigante é o Adamastor (Canto V, estância 39)."
    error: Any = None

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(model_name="fake")

    def complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponse:
        if self.error:
            raise self.error
        return CompletionResponse(text=self.reply)

    def stream_complete(self, prompt: str, formatted: bool = False, **kwargs: Any):
        raise NotImplementedError


def system_text(question="Quem é o Adamastor?", stanzas=(ADAMASTOR,)) -> str:
    messages = build_messages(question, list(stanzas))
    assert messages[0].role == MessageRole.SYSTEM
    return messages[0].content


def test_prompt_demands_european_portuguese():
    assert "português de Portugal" in system_text()


def test_prompt_limits_the_answer_to_the_given_stanzas():
    assert "apenas" in system_text()


def test_prompt_demands_canto_and_stanza_citations_and_short_quotes():
    text = system_text()
    assert "canto e a estância" in text
    assert "versos curtos" in text
    assert "aspas" in text


def test_prompt_says_how_to_refuse():
    assert NOT_FOUND_ANSWER in system_text()


def test_prompt_contains_each_stanza_with_its_reference():
    text = system_text(stanzas=(ADAMASTOR, INES))
    assert "Canto V, estância 39" in text
    assert "verso 8 do gigante" in text
    assert "Canto III, estância 130" in text
    assert "Morte de Inês de Castro" in text


def test_question_is_the_user_message():
    messages = build_messages("Quem é o Adamastor?", [ADAMASTOR])
    assert messages[-1].role == MessageRole.USER
    assert messages[-1].content == "Quem é o Adamastor?"


def test_answer_has_text_stanzas_used_and_model():
    conversation = Conversation(FakeRetriever([ADAMASTOR, INES]), FakeLLM(), "qwen3:8b", Config())

    result = conversation.ask("Quem é o Adamastor?")

    assert result.error is None
    assert result.text == "O gigante é o Adamastor (Canto V, estância 39)."
    assert result.stanzas == (ADAMASTOR, INES)
    assert result.model == "qwen3:8b"


def test_model_failure_becomes_a_message():
    llm = FakeLLM(error=ConnectionError("Failed to connect to Ollama"))
    conversation = Conversation(FakeRetriever([ADAMASTOR]), llm, "qwen3:8b", Config())

    result = conversation.ask("Quem é o Adamastor?")

    assert "Ollama não está a correr" in result.error
    assert result.text == ""


def test_search_failure_becomes_a_message():
    retriever = FakeRetriever(error=ConnectionError("Failed to connect to Ollama"))
    conversation = Conversation(retriever, FakeLLM(), "qwen3:8b", Config())

    assert "Ollama não está a correr" in conversation.ask("?").error


def test_poem_not_indexed_becomes_a_message_with_the_command(tmp_path):
    result = answer("Quem é o Adamastor?", Config(chroma_dir=tmp_path))

    assert "uv run python -m lusiadas.index" in result.error
    assert result.stanzas == ()
