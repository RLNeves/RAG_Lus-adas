"""Find the stanzas most relevant to a question.

This version searches by vectors only (ChromaDB) and returns the top 5 stanzas,
most relevant first.
"""

from pathlib import Path

from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.retrievers import BaseRetriever

from lusiadas.corpus import Stanza
from lusiadas.index import load_index

TOP_K = 5


class StanzaRetriever:
    def __init__(self, vector_retriever: BaseRetriever, stanzas: list[Stanza]):
        self._vector_retriever = vector_retriever
        self._by_id = {s.id: s for s in stanzas}

    def retrieve(self, question: str) -> list[Stanza]:
        """Return the stanzas most relevant to the question, most relevant first."""
        results = self._vector_retriever.retrieve(question)
        return [self._by_id[result.node.metadata["id"]] for result in results]


def open_retriever(
    stanzas: list[Stanza],
    embed_model: BaseEmbedding,
    persist_dir: Path,
    top_k: int = TOP_K,
) -> StanzaRetriever:
    """Open the existing index. Raises IndexNotFoundError if the poem is not indexed."""
    index = load_index(embed_model, persist_dir, expected_count=len(stanzas))
    return StanzaRetriever(index.as_retriever(similarity_top_k=top_k), stanzas)
