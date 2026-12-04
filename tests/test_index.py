"""Indexing: each stanza becomes one LlamaIndex node with the spec's metadata."""

import sys
from pathlib import Path

import chromadb
import pytest
from llama_index.core import MockEmbedding
from llama_index.core.schema import MetadataMode

from lusiadas.config import Config
from lusiadas.corpus import Stanza
from lusiadas.errors import IndexNotFoundError, NonAsciiPathError, user_message
from lusiadas.index import (
    COLLECTION_NAME,
    ascii_path,
    build_index,
    load_index,
    short_path_name,
    stanza_to_node,
)

VERSES = tuple(f"verso {i}" for i in range(1, 9))


def test_node_carries_canto_number_id_and_reference():
    node = stanza_to_node(Stanza(5, 39, VERSES))

    assert node.node_id == "5-39"
    assert node.metadata["canto"] == 5
    assert node.metadata["number"] == 39
    assert node.metadata["id"] == "5-39"
    assert node.metadata["reference"] == "Canto V, estância 39"


def test_embedded_text_is_only_the_verses():
    node = stanza_to_node(Stanza(5, 39, VERSES))

    assert node.get_content(MetadataMode.EMBED) == "\n".join(VERSES)


def test_editor_title_is_searchable_and_kept_as_metadata():
    node = stanza_to_node(Stanza(3, 130, VERSES, "Morte de Inês de Castro"))

    assert node.get_content(MetadataMode.EMBED).startswith("Morte de Inês de Castro\n")
    assert node.metadata["title"] == "Morte de Inês de Castro"


def test_stanza_without_title_has_no_none_metadata():
    # Chroma rejects None metadata values.
    node = stanza_to_node(Stanza(1, 1, VERSES))

    assert None not in node.metadata.values()


def test_model_sees_the_reference_so_it_can_cite_it():
    node = stanza_to_node(Stanza(5, 39, VERSES))

    llm_text = node.get_content(MetadataMode.LLM)
    assert "Canto V, estância 39" in llm_text
    assert "verso 8" in llm_text


# --- Where Chroma keeps the index (on Windows it cannot use paths with accents) ---

windows_only = pytest.mark.skipif(sys.platform != "win32", reason="Windows short (8.3) names")


def test_ascii_folder_is_used_as_is(tmp_path):
    assert ascii_path(tmp_path) == str(tmp_path.resolve())


@windows_only
def test_folder_with_accents_is_opened_by_its_ascii_short_name(tmp_path):
    folder = tmp_path / "Lusíadas"
    folder.mkdir()

    path = ascii_path(folder)

    assert path.isascii()
    assert Path(path).samefile(folder)


@windows_only
def test_short_name_longer_than_the_first_buffer_is_still_read(tmp_path):
    folder = tmp_path / "Lusíadas"
    folder.mkdir()

    assert short_path_name(str(folder), buffer_size=4) == short_path_name(str(folder))


@windows_only
def test_without_short_names_a_folder_with_accents_is_refused(tmp_path):
    folder = tmp_path / "Lusíadas"
    folder.mkdir()

    with pytest.raises(NonAsciiPathError):
        ascii_path(folder, short_name=lambda path: path)  # 8.3 names disabled on the disk


def test_path_with_accents_message_says_to_move_or_rename_the_folder():
    message = user_message(NonAsciiPathError("C:/RAG_Lusíadas/.chroma"), Config())

    assert "acentos" in message
    assert "C:/RAG_Lusíadas/.chroma" in message
    assert "mude o nome" in message


# --- Opening and rebuilding the index ---


def chroma(path: Path) -> chromadb.ClientAPI:
    # Same settings as the project: Chroma refuses to reopen a path with different ones.
    return chromadb.PersistentClient(
        path=str(path), settings=chromadb.Settings(anonymized_telemetry=False)
    )


def test_opening_a_missing_index_creates_no_folder(tmp_path):
    persist_dir = tmp_path / "nada"

    with pytest.raises(IndexNotFoundError):
        load_index(MockEmbedding(embed_dim=3), persist_dir, expected_count=1)

    assert not persist_dir.exists()


def test_index_from_an_older_version_counts_as_not_indexed(tmp_path):
    chroma(tmp_path).create_collection("estancias")

    with pytest.raises(IndexNotFoundError):
        load_index(MockEmbedding(embed_dim=3), tmp_path, expected_count=0)


def test_rebuilding_drops_collections_from_older_versions(tmp_path):
    chroma(tmp_path).create_collection("estancias")

    build_index([Stanza(1, 1, VERSES)], MockEmbedding(embed_dim=3), tmp_path)

    assert [c.name for c in chroma(tmp_path).list_collections()] == [COLLECTION_NAME]
