"""Hybrid retrieval over a real (temporary) Chroma index, with a deterministic fake embedding."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
from llama_index.core.base.embeddings.base import BaseEmbedding

from lusiadas.corpus import Stanza
from lusiadas.errors import IndexNotFoundError
from lusiadas.index import build_index
from lusiadas.retrieval import StanzaRetriever, open_retriever

WORDS = ["gigante", "mar", "inês", "rei", "vento", "terra", "amor"]


class KeywordEmbedding(BaseEmbedding):
    """Counts known words: texts sharing words get similar vectors."""

    def _vector(self, text: str) -> list[float]:
        lowered = text.lower()
        return [lowered.count(word) + 0.01 for word in WORDS]

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._vector(text)

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._vector(query)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._vector(query)


def stanza(canto: int, number: int, word: str, title: str | None = None) -> Stanza:
    return Stanza(canto, number, tuple(f"{word} verso {i}" for i in range(1, 9)), title)


STANZAS = [
    stanza(1, 1, "rei"),
    stanza(1, 2, "terra"),
    stanza(3, 130, "amor", "Morte de Inês de Castro"),
    stanza(5, 39, "gigante"),
    stanza(5, 40, "mar"),
    stanza(5, 41, "vento"),
    stanza(6, 1, "mar"),
]


@pytest.fixture
def index_dir(tmp_path):
    build_index(STANZAS, KeywordEmbedding(), tmp_path)
    return tmp_path


def test_finds_the_stanza_that_matches_the_question(index_dir):
    retriever = open_retriever(STANZAS, KeywordEmbedding(), index_dir, neighbours=False)

    found = retriever.retrieve("Quem é o gigante?")

    assert found[0] == STANZAS[3]


def test_returns_top_five_full_stanzas_with_metadata(index_dir):
    retriever = open_retriever(STANZAS, KeywordEmbedding(), index_dir, neighbours=False)

    found = retriever.retrieve("o mar")

    assert len(found) == 5
    assert all(isinstance(s, Stanza) for s in found)
    assert {s.id for s in found[:2]} == {"5-40", "6-1"}


def test_editor_title_helps_find_the_stanza(index_dir):
    retriever = open_retriever(STANZAS, KeywordEmbedding(), index_dir, neighbours=False)

    found = retriever.retrieve("Inês")

    assert found[0].reference == "Canto III, estância 130"
    assert found[0].title == "Morte de Inês de Castro"


def test_rebuilding_replaces_the_existing_index(index_dir):
    build_index(STANZAS[:3], KeywordEmbedding(), index_dir)

    retriever = open_retriever(STANZAS[:3], KeywordEmbedding(), index_dir)

    assert len(retriever.retrieve("mar")) == 3


def test_missing_index_is_reported(tmp_path):
    with pytest.raises(IndexNotFoundError):
        open_retriever(STANZAS, KeywordEmbedding(), tmp_path)


def test_incomplete_index_is_reported(index_dir):
    with pytest.raises(IndexNotFoundError):
        open_retriever(STANZAS + [stanza(10, 1, "rei")], KeywordEmbedding(), index_dir)


MANY_STANZAS = [stanza(1 + i // 200, 1 + i % 200, WORDS[i % len(WORDS)]) for i in range(1100)]

REOPEN_SCRIPT = """
import sys
from pathlib import Path
from tests.test_retrieval import MANY_STANZAS, KeywordEmbedding
from lusiadas.retrieval import open_retriever
found = open_retriever(MANY_STANZAS, KeywordEmbedding(), Path(sys.argv[1])).retrieve("gigante")
print(found[0].verses[0])
"""


def test_large_index_in_a_folder_with_accents_can_be_reopened(tmp_path):
    # Chroma only writes its vector files to disk after ~1000 entries, and on Windows
    # it silently fails to do so when the path has non-ASCII characters (the repo
    # folder is "RAG_Lusíadas"). Reopening must happen in a fresh process.
    persist_dir = tmp_path / "Lusíadas"
    build_index(MANY_STANZAS, KeywordEmbedding(), persist_dir)

    result = subprocess.run(
        [sys.executable, "-c", REOPEN_SCRIPT, str(persist_dir)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env={**os.environ, "PYTHONUTF8": "1"},
        cwd=Path(__file__).resolve().parent.parent,
    )

    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.strip() == "gigante verso 1"


def test_retriever_accepts_explicit_top_k(index_dir):
    retriever = open_retriever(STANZAS, KeywordEmbedding(), index_dir, top_k=2, neighbours=False)

    assert isinstance(retriever, StanzaRetriever)
    assert len(retriever.retrieve("mar")) == 2


def test_same_stanza_found_by_vectors_and_bm25_is_not_repeated(index_dir):
    retriever = open_retriever(STANZAS, KeywordEmbedding(), index_dir, neighbours=False)

    found = [s.id for s in retriever.retrieve("o mar e o vento")]

    assert len(found) == 5
    assert len(set(found)) == 5


def test_by_default_hits_come_with_their_neighbours_in_poem_order(index_dir):
    retriever = open_retriever(STANZAS, KeywordEmbedding(), index_dir, top_k=1)

    marked = [(s.id, is_hit) for s, is_hit in retriever.retrieve_marked("o gigante")]

    assert marked == [("5-39", True), ("5-40", False)]