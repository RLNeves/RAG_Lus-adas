"""Retrieval evaluation: metrics over the golden set, with a fake retriever (no Ollama)."""

import pytest

from lusiadas.evaluate import EPISODE, UNANSWERABLE, GoldenQuestion, evaluate, format_report


def question(qid: str, expected: tuple[str, ...], category: str = EPISODE) -> GoldenQuestion:
    return GoldenQuestion(id=qid, category=category, question=f"pergunta {qid}", expected=expected)


def fake_retriever(answers: dict[str, list[str]]):
    return lambda text: answers[text]


def test_hit_when_any_expected_stanza_is_retrieved():
    golden = [question("q1", ("5-39", "5-40"))]

    report = evaluate(golden, fake_retriever({"pergunta q1": ["1-1", "5-40", "2-2"]}))

    assert report.results[0].hit is True
    assert report.results[0].recall == 0.5
    assert report.hit_rate == 1.0
    assert report.mean_recall == 0.5


def test_hit_rate_and_mean_recall_average_over_answerable_questions():
    golden = [
        question("q1", ("1-1", "1-2")),  # both found: recall 1
        question("q2", ("2-1", "2-2", "2-3", "2-4")),  # one of four: recall 0.25
        question("q3", ("3-1",)),  # missed: recall 0
        question("q4", ("4-1", "4-2")),  # missed
    ]
    answers = {
        "pergunta q1": ["1-2", "1-1"],
        "pergunta q2": ["9-9", "2-3"],
        "pergunta q3": ["3-2"],
        "pergunta q4": [],
    }

    report = evaluate(golden, fake_retriever(answers))

    assert [r.hit for r in report.results] == [True, True, False, False]
    assert report.hit_rate == 0.5
    assert report.mean_recall == pytest.approx((1 + 0.25 + 0 + 0) / 4)


def test_unanswerable_questions_are_listed_but_left_out_of_the_metrics():
    golden = [
        question("q1", ("1-1",)),
        question("q2", ("2-1",)),
        question("nada", (), category=UNANSWERABLE),
    ]
    answers = {"pergunta q1": ["1-1"], "pergunta q2": ["7-7"], "pergunta nada": ["1-1", "2-1"]}

    report = evaluate(golden, fake_retriever(answers))

    assert [r.question.id for r in report.results] == ["q1", "q2", "nada"]
    unanswerable = report.results[2]
    assert unanswerable.retrieved == ("1-1", "2-1")
    assert unanswerable.hit is None and unanswerable.recall is None
    assert report.answerable == 2
    assert report.hit_rate == 0.5
    assert report.mean_recall == 0.5


def test_without_answerable_questions_there_are_no_metrics():
    golden = [question("nada", (), category=UNANSWERABLE)]

    report = evaluate(golden, fake_retriever({"pergunta nada": ["1-1"]}))

    assert report.hit_rate is None
    assert report.mean_recall is None
    assert "sem perguntas com resposta" in format_report(report)


def test_results_keep_the_retrieved_stanzas_in_order():
    golden = [question("q1", ("5-39",))]

    report = evaluate(golden, fake_retriever({"pergunta q1": ["5-40", "5-39"]}))

    assert report.results[0].retrieved == ("5-40", "5-39")
