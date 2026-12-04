"""Indexing: each stanza becomes one LlamaIndex node with the spec's metadata."""

from llama_index.core.schema import MetadataMode

from lusiadas.corpus import Stanza
from lusiadas.index import stanza_to_node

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
