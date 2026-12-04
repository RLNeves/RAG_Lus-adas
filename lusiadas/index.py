"""Build and open the vector index of the poem (one ChromaDB entry per stanza).

Run once after cloning, and again whenever the corpus code changes:

    uv run python -m lusiadas.index

It rebuilds the index from scratch, replacing any existing one.
"""

import ctypes
import sys
import time
from collections.abc import Callable
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings
from chromadb.errors import NotFoundError
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.schema import TextNode
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

from lusiadas.cli import run_cli
from lusiadas.config import POEM_PATH, Config
from lusiadas.corpus import Stanza, parse_stanzas
from lusiadas.errors import IndexNotFoundError, NonAsciiPathError

COLLECTION_NAME = "stanzas"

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
    """Open Chroma in an existing folder."""
    # Always the same settings: Chroma refuses to reopen a path with different ones.
    return chromadb.PersistentClient(
        path=ascii_path(persist_dir), settings=ChromaSettings(anonymized_telemetry=False)
    )


def short_path_name(path: str, buffer_size: int = 260) -> str:
    """The Windows short (8.3) form of an existing path, e.g. "C:\\RAG_LU~1".
    Returns the path unchanged if the disk has short names turned off."""
    # A private handle, so declaring the signature does not touch ctypes.windll's shared one.
    get_short_path_name = ctypes.WinDLL("kernel32", use_last_error=True).GetShortPathNameW
    get_short_path_name.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint32]
    get_short_path_name.restype = ctypes.c_uint32
    while True:
        buffer = ctypes.create_unicode_buffer(buffer_size)
        needed = get_short_path_name(path, buffer, buffer_size)
        if needed == 0:
            raise ctypes.WinError(ctypes.get_last_error())
        if needed < buffer_size:  # success: the length without the final null
            return buffer.value
        buffer_size = needed  # too small: this is the size needed, null included


def ascii_path(folder: Path, short_name: Callable[[str], str] = short_path_name) -> str:
    """The path to give Chroma for an existing folder.

    On Windows, Chroma silently fails to save its vector files under a path with
    non-ASCII characters (like this repo's "RAG_Lusíadas" folder), so use the folder's
    short 8.3 name, which is plain ASCII. Raises NonAsciiPathError if there is none.
    """
    path = str(folder.resolve())
    if sys.platform != "win32" or path.isascii():
        return path
    short = short_name(path)
    if not short.isascii():
        raise NonAsciiPathError(path)
    return short


def build_index(
    stanzas: list[Stanza],
    embed_model: BaseEmbedding,
    persist_dir: Path,
    show_progress: bool = False,
) -> VectorStoreIndex:
    """Embed every stanza and store it in Chroma, replacing any existing index."""
    persist_dir.mkdir(parents=True, exist_ok=True)
    client = _chroma_client(persist_dir)
    # The folder only holds this project's index: also drop collections left by older versions.
    for old in client.list_collections():
        client.delete_collection(old.name)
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
    if not persist_dir.is_dir():
        raise IndexNotFoundError(f"no index folder at {persist_dir}")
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


def index_poem(config: Config) -> None:
    stanzas = read_poem()
    print(f"A indexar {len(stanzas)} estâncias com o modelo {config.embedding_model} ...")
    print("(demora alguns minutos num computador sem placa gráfica)")
    started = time.monotonic()
    build_index(stanzas, ollama_embedding(config), config.chroma_dir, show_progress=True)
    print(f"Feito em {time.monotonic() - started:.0f} s. Índice guardado em {config.chroma_dir}")
    print("Se a aplicação já estava aberta, reinicie-a para usar o novo índice.")


def main() -> None:
    run_cli(index_poem)


if __name__ == "__main__":
    main()
