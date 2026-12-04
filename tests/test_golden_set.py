"""The versioned golden set is well formed and points at stanzas that exist in the poem."""

from collections import Counter

import pytest

from lusiadas.evaluate import CHARACTER_OR_PLACE, EPISODE, UNANSWERABLE, load_golden_set
from lusiadas.index import read_poem


@pytest.fixture(scope="module")
def golden():
    return load_golden_set()


def test_has_twenty_questions_split_ten_five_five(golden):
    assert len(golden) == 20
    assert Counter(q.category for q in golden) == {
        EPISODE: 10,
        CHARACTER_OR_PLACE: 5,
        UNANSWERABLE: 5,
    }


def test_question_ids_are_unique(golden):
    assert len({q.id for q in golden}) == len(golden)


def test_every_answerable_question_lists_stanzas_that_exist_in_the_poem(golden):
    stanza_ids = {s.id for s in read_poem()}
    for q in golden:
        if q.answerable:
            assert q.expected, q.id
            assert len(set(q.expected)) == len(q.expected), q.id
            assert set(q.expected) <= stanza_ids, q.id


def test_unanswerable_questions_list_no_stanzas(golden):
    assert all(q.expected == () for q in golden if not q.answerable)


def test_every_question_has_text_and_a_note(golden):
    assert all(q.question.strip() and q.note.strip() for q in golden)
