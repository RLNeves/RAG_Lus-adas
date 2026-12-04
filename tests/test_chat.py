"""Conversation module: prompt rules, memory, answer shape and error handling (no real model)."""

from types import SimpleNamespace
from typing import Any

from anthropic.types import Message, TextBlock, Usage
from llama_index.core.llms import CompletionResponse, CustomLLM, LLMMetadata

from lusiadas.chat import NOT_FOUND_ANSWER, Answer, ChatSession, Conversation, Turn, answer
from lusiadas.config import Config
from lusiadas.corpus import Stanza
from lusiadas.providers import claude_llm

ADAMASTOR = Stanza(5, 39, tuple(f"verso {i} do gigante" for i in range(1, 9)))
INES = Stanza(3, 130, tuple(f"verso {i} de Inês" for i in range(1, 9)), "Morte de Inês de Castro")

FIRST_REPLY = "O gigante é o Adamastor (Canto V, estância 39)."
CONDENSED = "O que acontece ao Adamastor depois de falar com o Gama?"
CONDENSE_MARK = "Pergunta independente:"


class FakeRetriever:
    """Returns the given stanzas (or the next list, one per question) and records the queries."""

    def __init__(self, *answers: list[Stanza], error: Exception | None = None):
        self.answers, self.error, self.queries = list(answers), error, []

    def retrieve(self, question: str) -> list[Stanza]:
        self.queries.append(question)
        if self.error:
            raise self.error
        return self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]


class FakeLLM(CustomLLM):
    """Answers the condense step with CONDENSED, anything else with `reply`; records prompts."""

    reply: str = FIRST_REPLY
    error: Any = None
    prompts: list = []

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(model_name="fake")

    def complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponse:
        self.prompts.append(prompt)
        if self.error:
            raise self.error
        if CONDENSE_MARK in prompt:
            return CompletionResponse(text=CONDENSED)
        return CompletionResponse(text=self.reply)

    def stream_complete(self, prompt: str, formatted: bool = False, **kwargs: Any):
        raise NotImplementedError


def conversation(retriever=None, llm=None) -> Conversation:
    return Conversation(
        retriever or FakeRetriever([ADAMASTOR]), llm or FakeLLM(prompts=[]), "qwen3:8b", Config()
    )


def answer_prompt(question="Quem é o Adamastor?", stanzas=(ADAMASTOR,)) -> str:
    """The prompt the model sees when it writes the answer."""
    llm = FakeLLM(prompts=[])
    conversation(FakeRetriever(list(stanzas)), llm).ask(question)
    return llm.prompts[-1]


# --- Prompt rules ---


def test_prompt_demands_european_portuguese():
    assert "português de Portugal" in answer_prompt()


def test_prompt_limits_the_answer_to_the_given_stanzas():
    assert "apenas" in answer_prompt()


def test_prompt_demands_canto_and_stanza_citations_and_short_quotes():
    text = answer_prompt()
    assert "canto e a estância" in text
    assert "versos curtos" in text
    assert "aspas" in text


def test_prompt_says_how_to_refuse():
    assert NOT_FOUND_ANSWER in answer_prompt()


def test_prompt_contains_each_stanza_with_its_reference():
    text = answer_prompt(stanzas=(ADAMASTOR, INES))
    assert "Canto V, estância 39" in text
    assert "verso 8 do gigante" in text
    assert "Canto III, estância 130" in text
    assert "Morte de Inês de Castro" in text


def test_question_comes_after_the_stanzas():
    text = answer_prompt("Quem é o Adamastor?")
    assert text.rfind("Quem é o Adamastor?") > text.find("verso 8 do gigante")


# --- Answer shape and errors ---


def test_answer_has_text_stanzas_used_and_model():
    result = conversation(FakeRetriever([ADAMASTOR, INES])).ask("Quem é o Adamastor?")

    assert result.error is None
    assert result.text == FIRST_REPLY
    assert result.stanzas == (ADAMASTOR, INES)
    assert result.model == "qwen3:8b"


def test_model_failure_becomes_a_message():
    llm = FakeLLM(prompts=[], error=ConnectionError("Failed to connect to Ollama"))

    result = conversation(llm=llm).ask("Quem é o Adamastor?")

    assert "Ollama não está a correr" in result.error
    assert result.text == ""


def test_search_failure_becomes_a_message():
    retriever = FakeRetriever(error=ConnectionError("Failed to connect to Ollama"))

    assert "Ollama não está a correr" in conversation(retriever).ask("?").error


def test_poem_not_indexed_becomes_a_message_with_the_command(tmp_path):
    result = answer(
        "Quem é o Adamastor?", config=Config(chroma_dir=tmp_path), provider="ollama"
    )

    assert "uv run python -m lusiadas.index" in result.error
    assert result.stanzas == ()


# --- Conversation memory (follow-up questions) ---


def test_first_question_is_searched_as_is_without_condensing():
    retriever, llm = FakeRetriever([ADAMASTOR]), FakeLLM(prompts=[])

    conversation(retriever, llm).ask("Quem é o Adamastor?")

    assert retriever.queries == ["Quem é o Adamastor?"]
    assert not any(CONDENSE_MARK in p for p in llm.prompts)


def test_follow_up_is_condensed_with_the_history_before_searching():
    retriever, llm = FakeRetriever([ADAMASTOR], [INES]), FakeLLM(prompts=[])
    chat = conversation(retriever, llm)

    first = chat.ask("Quem é o Adamastor?")
    chat.ask("E o que acontece a seguir?", [Turn("Quem é o Adamastor?", first)])

    assert retriever.queries == ["Quem é o Adamastor?", CONDENSED]
    condense_prompt = next(p for p in llm.prompts if CONDENSE_MARK in p)
    assert "Quem é o Adamastor?" in condense_prompt
    assert FIRST_REPLY in condense_prompt
    assert "E o que acontece a seguir?" in condense_prompt


def test_answer_to_a_follow_up_sees_the_conversation():
    llm = FakeLLM(prompts=[])
    chat = conversation(llm=llm)

    first = chat.ask("Quem é o Adamastor?")
    chat.ask("E o que acontece a seguir?", [Turn("Quem é o Adamastor?", first)])

    final_prompt = llm.prompts[-1]
    question, reply = final_prompt.find("Quem é o Adamastor?"), final_prompt.find(FIRST_REPLY)
    assert 0 <= question < reply < final_prompt.find("E o que acontece a seguir?")


def test_each_answer_keeps_its_own_stanzas():
    chat = conversation(FakeRetriever([ADAMASTOR], [INES]))

    first = chat.ask("Quem é o Adamastor?")
    second = chat.ask("E depois?", [Turn("Quem é o Adamastor?", first)])

    assert first.stanzas == (ADAMASTOR,)
    assert second.stanzas == (INES,)


def test_failed_turns_are_left_out_of_the_history():
    llm = FakeLLM(prompts=[])
    failed = Answer("", (), "qwen3:8b", error="O Ollama não está a correr")

    conversation(llm=llm).ask("Quem é o Adamastor?", [Turn("Pergunta falhada", failed)])

    assert not any("Pergunta falhada" in p for p in llm.prompts)


# --- Chat session (what the page keeps in the browser session) ---


class ScriptedAnswers:
    """Stands in for lusiadas.chat.answer; records the history it is given."""

    def __init__(self):
        self.histories = []

    def __call__(self, question, history, **options) -> Answer:
        self.histories.append(history)
        return Answer(f"resposta a {question}", (ADAMASTOR,), "qwen3:8b")


def test_session_keeps_the_history_and_passes_it_with_each_question():
    answers = ScriptedAnswers()
    session = ChatSession(answer_fn=answers)

    first = session.ask("Quem é o Adamastor?")
    session.ask("E depois?")

    assert answers.histories[0] == ()
    assert answers.histories[1] == (Turn("Quem é o Adamastor?", first),)
    assert [t.question for t in session.turns] == ["Quem é o Adamastor?", "E depois?"]
    assert session.turns[1].answer.text == "resposta a E depois?"


def test_new_conversation_clears_the_history():
    answers = ScriptedAnswers()
    session = ChatSession(answer_fn=answers)
    session.ask("Quem é o Adamastor?")

    session.reset()
    session.ask("Quem é Inês de Castro?")

    assert answers.histories[-1] == ()
    assert [t.question for t in session.turns] == ["Quem é Inês de Castro?"]


# --- Claude (Anthropic API, mocked client: no network, no key needed) ---

CLAUDE_CONFIG = Config(anthropic_api_key="sk-ant-test-not-real")


class FakeMessages:
    def __init__(self, reply: str, stop_reason: str):
        self.reply, self.stop_reason = reply, stop_reason
        self.requests: list[dict] = []

    def create(self, **request):
        self.requests.append(request)
        content = [TextBlock(type="text", text=self.reply)] if self.reply else []
        return Message(
            id="msg_test",
            type="message",
            role="assistant",
            model=request["model"],
            content=content,
            stop_reason=self.stop_reason,
            stop_sequence=None,
            usage=Usage(input_tokens=10, output_tokens=5),
        )


def mocked_claude(reply="O gigante é o Adamastor (Canto V, estância 39).", stop_reason="end_turn"):
    llm = claude_llm(CLAUDE_CONFIG)
    messages = FakeMessages(reply, stop_reason)
    llm._client = SimpleNamespace(messages=messages)
    return llm, messages


def test_claude_answer_names_the_configured_model():
    llm, _ = mocked_claude()
    conversation = Conversation(FakeRetriever([ADAMASTOR]), llm, "claude-sonnet-5-5", CLAUDE_CONFIG)

    result = conversation.ask("Quem é o Adamastor?")

    assert result.error is None
    assert result.text == "O gigante é o Adamastor (Canto V, estância 39)."
    assert result.model == "claude-sonnet-5-5"


def test_claude_request_sets_max_tokens_and_no_sampling_or_thinking():
    llm, messages = mocked_claude()

    Conversation(FakeRetriever([ADAMASTOR]), llm, "claude-sonnet-5-5", CLAUDE_CONFIG).ask("?")

    request = messages.requests[0]
    assert request["model"] == "claude-sonnet-5-5"
    assert request["max_tokens"] >= 1024
    for forbidden in ("temperature", "top_p", "top_k", "thinking"):
        assert forbidden not in request


def test_claude_refusal_becomes_a_message():
    llm, _ = mocked_claude(reply="", stop_reason="refusal")
    conversation = Conversation(FakeRetriever([ADAMASTOR]), llm, "claude-sonnet-5-5", CLAUDE_CONFIG)

    result = conversation.ask("Quem é o Adamastor?")

    assert "recusou" in result.error
    assert result.text == ""


# --- Choosing who writes the answer ---


def test_claude_without_key_says_how_to_set_it(tmp_path):
    config = Config(chroma_dir=tmp_path)  # no key

    result = answer("Quem é o Adamastor?", config=config, provider="claude")

    assert "ANTHROPIC_API_KEY" in result.error
    assert result.model == "claude-sonnet-5-5"


def test_default_provider_comes_from_the_config(tmp_path):
    claude = answer("?", config=Config(chroma_dir=tmp_path, llm_provider="claude"))
    ollama = answer("?", config=Config(chroma_dir=tmp_path, llm_provider="ollama"))

    assert claude.model == "claude-sonnet-5-5"
    assert "ANTHROPIC_API_KEY" in claude.error
    assert ollama.model == "qwen3:8b"
    assert "ANTHROPIC_API_KEY" not in ollama.error


def test_page_choice_overrides_the_config_default(tmp_path):
    config = Config(chroma_dir=tmp_path, llm_provider="claude")

    result = answer("?", config=config, provider="ollama")

    assert result.model == "qwen3:8b"


def test_unknown_provider_becomes_a_message(tmp_path):
    result = answer("?", config=Config(chroma_dir=tmp_path), provider="gpt")

    assert "gpt" in result.error
    assert "claude" in result.error and "ollama" in result.error
    assert result.text == ""


def test_answer_names_the_configured_claude_model(tmp_path):
    config = Config(chroma_dir=tmp_path, claude_model="claude-opus-5-5")

    assert answer("?", config=config, provider="claude").model == "claude-opus-5-5"


def test_session_passes_the_chosen_provider_with_each_question():
    calls = []

    def answer_fn(question, history, **options):
        calls.append(options)
        return Answer("ok", (), "qwen3:8b")

    ChatSession(answer_fn=answer_fn).ask("Quem é o Adamastor?", provider="ollama")

    assert calls == [{"provider": "ollama"}]
