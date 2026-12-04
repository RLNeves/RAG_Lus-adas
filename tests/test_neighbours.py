"""Fixed rules of the retrieval result: the hits plus their neighbours in the same canto,
no repetitions, sorted by canto and number. The ranked hits are stubbed (no models)."""

from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import NodeWithScore, QueryBundle

from lusiadas.corpus import Stanza
from lusiadas.index import read_poem, stanza_to_node
from lusiadas.retrieval import StanzaRetriever, bm25_retriever


def stanza(canto: int, number: int) -> Stanza:
    return Stanza(canto, number, tuple(f"verso {i}" for i in range(1, 9)))


# Canto 1 has stanzas 1-5, canto 2 has stanzas 1-3.
POEM = [stanza(1, n) for n in range(1, 6)] + [stanza(2, n) for n in range(1, 4)]
BY_ID = {s.id: s for s in POEM}


class RankedHits(BaseRetriever):
    """Returns the given stanza ids, in that order, whatever the question."""

    def __init__(self, ids: list[str]):
        super().__init__()
        self._ids = ids

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        return [NodeWithScore(node=stanza_to_node(BY_ID[i]), score=1.0) for i in self._ids]


def ids(stanzas: list[Stanza]) -> list[str]:
    return [s.id for s in stanzas]


def test_each_hit_comes_with_the_previous_and_next_stanza():
    retriever = StanzaRetriever(RankedHits(["1-3"]), POEM)

    assert ids(retriever.retrieve("?")) == ["1-2", "1-3", "1-4"]


def test_neighbours_do_not_cross_into_another_canto():
    retriever = StanzaRetriever(RankedHits(["1-5", "2-1"]), POEM)

    assert ids(retriever.retrieve("?")) == ["1-4", "1-5", "2-1", "2-2"]


def test_first_and_last_stanza_of_the_poem_have_one_neighbour():
    retriever = StanzaRetriever(RankedHits(["1-1", "2-3"]), POEM)

    assert ids(retriever.retrieve("?")) == ["1-1", "1-2", "2-2", "2-3"]


def test_overlapping_neighbourhoods_are_not_repeated():
    retriever = StanzaRetriever(RankedHits(["1-2", "1-3", "1-4"]), POEM)

    assert ids(retriever.retrieve("?")) == ["1-1", "1-2", "1-3", "1-4", "1-5"]


def test_result_is_sorted_by_canto_and_number_not_by_relevance():
    retriever = StanzaRetriever(RankedHits(["2-2", "1-4"]), POEM)

    assert ids(retriever.retrieve("?")) == ["1-3", "1-4", "1-5", "2-1", "2-2", "2-3"]


def test_hits_are_marked_apart_from_the_neighbours():
    retriever = StanzaRetriever(RankedHits(["1-3"]), POEM)

    marked = retriever.retrieve_marked("?")

    assert [(s.id, is_hit) for s, is_hit in marked] == [
        ("1-2", False),
        ("1-3", True),
        ("1-4", False),
    ]


def test_without_neighbours_returns_the_hits_in_relevance_order():
    retriever = StanzaRetriever(RankedHits(["2-2", "1-4"]), POEM, neighbours=False)

    assert ids(retriever.retrieve("?")) == ["2-2", "1-4"]


def test_bm25_finds_a_rare_word_in_the_poem():
    retriever = bm25_retriever(read_poem(), top_k=5)

    results = retriever.retrieve("Taprobana")

    assert results[0].node.node_id == "1-1"
    assert all(r.score > 0 for r in results)  # no zero-score padding


def test_bm25_matches_inflected_forms_through_portuguese_stemming():
    poem = [
        Stanza(1, 1, ("Os navegadores partiram",) + ("mar",) * 7),
        Stanza(1, 2, ("O rei ficou em terra",) + ("terra",) * 7),
    ]

    results = bm25_retriever(poem, top_k=5).retrieve("navegação")

    assert [r.node.node_id for r in results] == ["1-1"]
