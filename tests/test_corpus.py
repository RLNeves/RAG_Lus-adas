"""Boundary 1: reading the poem into stanzas (fast, no models, no network)."""

from pathlib import Path

import pytest

from lusiadas.corpus import parse_stanzas

POEM_PATH = Path(__file__).resolve().parent.parent / "data" / "os-lusiadas.txt"


@pytest.fixture(scope="module")
def stanzas():
    return parse_stanzas(POEM_PATH.read_text(encoding="utf-8"))


def test_poem_has_1102_stanzas(stanzas):
    assert len(stanzas) == 1102


def test_poem_starts_and_ends_with_the_known_verses(stanzas):
    assert stanzas[0].verses[0] == "As armas e os barões assinalados,"
    assert stanzas[-1].verses[-1] == "Sem à dita de Aquiles ter enveja."


def test_no_project_gutenberg_text_leaks_into_stanzas(stanzas):
    all_text = "\n".join(verse for stanza in stanzas for verse in stanza.verses)
    for marker in ("Gutenberg", "oOo", "Final de Os Lusíadas", "***", "License"):
        assert marker not in all_text


EXPECTED_STANZAS_PER_CANTO = {1: 106, 2: 113, 3: 143, 4: 104, 5: 100, 6: 99, 7: 87, 8: 99, 9: 95, 10: 156}


def by_ref(stanzas, canto, number):
    return next(s for s in stanzas if s.canto == canto and s.number == number)


def test_each_canto_has_its_known_stanza_count(stanzas):
    counts = {canto: sum(1 for s in stanzas if s.canto == canto) for canto in range(1, 11)}
    assert counts == EXPECTED_STANZAS_PER_CANTO


def test_stanzas_are_numbered_consecutively_within_each_canto(stanzas):
    for canto, count in EXPECTED_STANZAS_PER_CANTO.items():
        numbers = [s.number for s in stanzas if s.canto == canto]
        assert numbers == list(range(1, count + 1))


def test_repeated_22_in_canto_iii_is_numbered_by_position(stanzas):
    assert by_ref(stanzas, 3, 21).verses[0] == '"Esta é a ditosa pátria minha amada,'


def test_stanzas_have_a_stable_id_and_a_readable_reference(stanzas):
    stanza = by_ref(stanzas, 5, 39)
    assert stanza.id == "5-39"
    assert stanza.reference == "Canto V, estância 39"


def test_works_on_text_without_gutenberg_markers():
    text = (
        "Canto Primeiro\n\n1\n" + "\n".join(f"verso {i}" for i in range(1, 9)) + "\n\n"
        "Canto Segundo\n\n1\n" + "\n".join(f"outro {i}" for i in range(1, 9)) + "\n"
    )
    stanzas = parse_stanzas(text)
    assert [(s.canto, s.number) for s in stanzas] == [(1, 1), (2, 1)]
    assert stanzas[1].verses[-1] == "outro 8"


EXPECTED_TITLES = {
    (1, 54): "Informações. A Ilha de Moçambique.",
    (3, 130): "Morte de Inês de Castro",
    (8, 61): "Fala do Samorim ao Gama",
}


def test_editor_titles_belong_to_the_stanza_they_introduce(stanzas):
    titles = {(s.canto, s.number): s.title for s in stanzas if s.title}
    assert titles == EXPECTED_TITLES


def test_editor_titles_do_not_appear_in_the_verses(stanzas):
    all_text = "\n".join(verse for stanza in stanzas for verse in stanza.verses)
    for title in EXPECTED_TITLES.values():
        assert title not in all_text


def test_every_stanza_has_8_verses_except_vii_15(stanzas):
    odd = {(s.canto, s.number): len(s.verses) for s in stanzas if len(s.verses) != 8}
    assert odd == {(7, 15): 7}
