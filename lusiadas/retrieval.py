"""Find the stanzas most relevant to a question.

Hybrid search: vectors (ChromaDB) plus exact words (BM25 with Portuguese stemming),
fused by reciprocal rank. The top 5 stanzas ("hits") come with the previous and the
next stanza of each, within the same canto, without repetitions, sorted by canto
and number, so episodes that run across stanzas keep their context.
"""

from pathlib import Path

import Stemmer
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.llms import MockLLM
from llama_index.core.retrievers import BaseRetriever, QueryFusionRetriever
from llama_index.core.schema import NodeWithScore, QueryBundle
from llama_index.retrievers.bm25 import BM25Retriever

from lusiadas.config import Config
from lusiadas.corpus import Stanza
from lusiadas.index import load_index, ollama_embedding, read_poem, stanza_to_node

TOP_K = 5
CANDIDATES_PER_SEARCH = 10
"""How many stanzas each search (vectors, BM25) proposes before fusion keeps TOP_K."""


class StanzaRetriever:
    def __init__(self, ranked: BaseRetriever, stanzas: list[Stanza], neighbours: bool = True):
        """ranked returns the hits, most relevant first; neighbours adds the stanzas around them."""
        self._ranked = ranked
        self._neighbours = neighbours
        self._by_id = {s.id: s for s in stanzas}

    def retrieve(self, question: str) -> list[Stanza]:
        """The stanzas to answer the question: the hits and their neighbours, in poem order
        (or, with neighbours=False, only the hits, most relevant first)."""
        return [s for s, _ in self.retrieve_marked(question)]

    def retrieve_marked(self, question: str) -> list[tuple[Stanza, bool]]:
        """Like retrieve, with each stanza paired with True if it is a hit, False if a neighbour."""
        hits = [self._by_id[r.node.metadata["id"]] for r in self._ranked.retrieve(question)]
        if not self._neighbours:
            return [(s, True) for s in hits]
        hit_ids = {s.id for s in hits}
        selected = {}
        for hit in hits:
            for number in (hit.number - 1, hit.number, hit.number + 1):
                if (found := self._by_id.get(f"{hit.canto}-{number}")) is not None:
                    selected[found.id] = found
        ordered = sorted(selected.values(), key=lambda s: (s.canto, s.number))
        return [(s, s.id in hit_ids) for s in ordered]


class _PositiveScoreRetriever(BaseRetriever):
    """BM25 pads its results with score-0 stanzas that share no word with the question;
    drop them so they earn no rank in the fusion."""

    def __init__(self, inner: BaseRetriever):
        super().__init__()
        self._inner = inner

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        return [r for r in self._inner.retrieve(query_bundle) if (r.score or 0) > 0]


def bm25_retriever(stanzas: list[Stanza], top_k: int = CANDIDATES_PER_SEARCH) -> BaseRetriever:
    """Exact-word search with Portuguese stemming and stopwords, built in memory (well
    under a second for the whole poem). Uses the same nodes as the vector index, so the
    fusion recognises the same stanza coming from both searches."""
    bm25 = BM25Retriever.from_defaults(
        nodes=[stanza_to_node(s) for s in stanzas],
        stemmer=Stemmer.Stemmer("portuguese"),
        language="portuguese",
        similarity_top_k=min(top_k, len(stanzas)),
    )
    return _PositiveScoreRetriever(bm25)


def open_retriever(
    stanzas: list[Stanza],
    embed_model: BaseEmbedding,
    persist_dir: Path,
    top_k: int = TOP_K,
    neighbours: bool = True,
) -> StanzaRetriever:
    """Open the existing index. Raises IndexNotFoundError if the poem is not indexed."""
    index = load_index(embed_model, persist_dir, expected_count=len(stanzas))
    candidates = max(top_k, CANDIDATES_PER_SEARCH)
    fusion = QueryFusionRetriever(
        [index.as_retriever(similarity_top_k=candidates), bm25_retriever(stanzas, candidates)],
        llm=MockLLM(),  # never called with num_queries=1, but avoids the OpenAI default
        mode="reciprocal_rerank",
        num_queries=1,  # only the question itself, no generated variants
        similarity_top_k=top_k,
        use_async=False,  # no nested event loop inside Streamlit
    )
    return StanzaRetriever(fusion, stanzas, neighbours=neighbours)


def open_configured_retriever(config: Config, neighbours: bool = True) -> StanzaRetriever:
    """open_retriever for the whole poem, with the configured embeddings and index folder."""
    return open_retriever(
        read_poem(), ollama_embedding(config), config.chroma_dir, neighbours=neighbours
    )
