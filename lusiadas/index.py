"""Build and open the vector index of the poem (one ChromaDB entry per stanza).

Run once after cloning, and again whenever the corpus code changes:

    uv run python -m lusiadas.index

It rebuilds the index from scratch, replacing any existing one.
"""

import ctypes
import sys
import time
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings
from chromadb.errors import NotFoundError
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.schema import TextNode
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

from lusiadas.config import POEM_PATH, Config, load_config
from lusiadas.corpus import Stanza, parse_stanzas
from lusiadas.errors import IndexNotFoundError, user_message

COLLECTION_NAME = "estancias"

# The embedding sees only the poem's words; the answering model also sees the
# reference, so it can cite canto and stanza.
_ALL_KEYS = ["canto", "number", "id", "reference", "title"]
_HIDDEN_FROM_LLM = ["canto", "number", "id", "title"]


def read_poem(path: Path = POEM_PATH) -> list[Stanza]:
    return parse_stanzas(path.read_text(encoding="utf-8"))


def stanza_to_node(stanza: Stanza) -> TextNode:
    """One node per stanza: verses (preceded by the editor's title, if any) plus metadata."""
    lines = ([stanza.title] if stanza.title else []) + list(stanza.verses)
    return TextNode(
        id_=stanza.id,
        text="\n".join(lines),
        metadata={
            "canto": stanza.canto,
            "number": stanza.number,
            "id": stanza.id,
            "reference": stanza.reference,
            "title": stanza.title or "",  # Chroma rejects None values
        },
        excluded_embed_metadata_keys=_ALL_KEYS,
        excluded_llm_metadata_keys=_HIDDEN_FROM_LLM,
        metadata_template="{value}",
        text_template="{metadata_str}\n{content}",
    )


def ollama_embedding(config: Config) -> OllamaEmbedding:
    return OllamaEmbedding(
        model_name=config.embedding_model,
        base_url=config.ollama_base_url,
        embed_batch_size=32,
    )


def _chroma_client(persist_dir: Path) -> chromadb.ClientAPI:
    # Always the same settings: Chroma refuses to reopen a path with different ones.
    return chromadb.PersistentClient(
        path=_ascii_path(persist_dir), settings=ChromaSettings(anonymized_telemetry=False)
    )


def _ascii_path(folder: Path) -> str:
    """On Windows, Chroma silently fails to save its vector files under a path with
    non-ASCII characters (like this repo's "RAG_Lusíadas" folder), so use the
    folder's short 8.3 name (e.g. "RAG_LU~1"), which is plain ASCII."""
    path = str(folder.resolve())
    if sys.platform != "win32" or path.isascii():
        return path
    folder.mkdir(parents=True, exist_ok=True)
    buffer = ctypes.create_unicode_buffer(1024)
    if ctypes.windll.kernel32.GetShortPathNameW(path, buffer, len(buffer)):
        return buffer.value
    return path


def build_index(
    stanzas: list[Stanza],
    embed_model: BaseEmbedding,
    persist_dir: Path,
    show_progress: bool = False,
) -> VectorStoreIndex:
    """Embed every stanza and store it in Chroma, replacing any existing index."""
    client = _chroma_client(persist_dir)
    try:
        client.delete_collection(COLLECTION_NAME)
    except NotFoundError:
        pass
    collection = client.create_collection(COLLECTION_NAME, metadata={"hnsw:space": "cosine"})
    storage_context = StorageContext.from_defaults(
        vector_store=ChromaVectorStore(chroma_collection=collection)
    )
    return VectorStoreIndex(
        [stanza_to_node(s) for s in stanzas],
        storage_context=storage_context,
        embed_model=embed_model,
        show_progress=show_progress,
    )


def load_index(
    embed_model: BaseEmbedding, persist_dir: Path, expected_count: int
) -> VectorStoreIndex:
    """Open the existing index; raise IndexNotFoundError if it is missing or incomplete."""
    try:
        collection = _chroma_client(persist_dir).get_collection(COLLECTION_NAME)
    except NotFoundError as error:
        raise IndexNotFoundError from error
    if collection.count() != expected_count:
        raise IndexNotFoundError(
            f"index has {collection.count()} stanzas, expected {expected_count}"
        )
    return VectorStoreIndex.from_vector_store(
        ChromaVectorStore(chroma_collection=collection), embed_model=embed_model
    )


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    config = load_config()
    stanzas = read_poem()
    print(f"A indexar {len(stanzas)} estâncias com o modelo {config.embedding_model} ...")
    print("(demora alguns minutos num computador sem placa gráfica)")
    started = time.monotonic()
    try:
        build_index(stanzas, ollama_embedding(config), config.chroma_dir, show_progress=True)
    except Exception as error:
        print(f"Erro: {user_message(error, config)}", file=sys.stderr)
        sys.exit(1)
    print(f"Feito em {time.monotonic() - started:.0f} s. Índice guardado em {config.chroma_dir}")
    print("Se a aplicação já estava aberta, reinicie-a para usar o novo índice.")


if __name__ == "__main__":
    main()
