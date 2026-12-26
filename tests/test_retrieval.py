import pytest
import torch

import fakes
from studio import retrieval


@pytest.fixture
def fake_embeddings(monkeypatch):
    monkeypatch.setattr(retrieval, "embed", fakes.hash_embed)


@pytest.fixture(scope="module")
def tiny_embedder_path(tiny_base_model, tmp_path_factory):
    """A tiny BERT with random weights and its own tokenizer, built offline: it loads like a Hub model."""
    from transformers import AutoTokenizer, BertConfig, BertModel

    path = tmp_path_factory.mktemp("tiny-embedder")
    tokenizer = AutoTokenizer.from_pretrained(tiny_base_model)
    tokenizer.save_pretrained(path)
    torch.manual_seed(0)
    config = BertConfig(
        vocab_size=len(tokenizer), hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
        intermediate_size=64, max_position_embeddings=512, pad_token_id=tokenizer.pad_token_id,
    )
    BertModel(config).save_pretrained(path)
    return str(path)


@pytest.fixture
def tiny_embedder(monkeypatch, tiny_embedder_path):
    monkeypatch.setitem(retrieval.EMBEDDING_MODELS, "tiny", {"id": tiny_embedder_path, "query_prefix": "query: ", "passage_prefix": "passage: "})
    monkeypatch.setitem(retrieval.EMBEDDING_MODELS, "tiny-plain", {"id": tiny_embedder_path, "query_prefix": "", "passage_prefix": ""})
    retrieval.load_embedder.cache_clear()
    yield
    retrieval.load_embedder.cache_clear()


# ------------------------------------------------------------------------------- chunking

def test_chunk_text_keeps_a_heading_in_front_of_its_paragraphs():
    assert retrieval.chunk_text(fakes.DOCS) == [
        "Plans: The Starter plan costs 12 dollars per month. The Team plan costs 49 dollars per month for up to 10 seats.",
        "Support: Support is available Monday to Friday, 9am to 5pm UTC.",
        "Security: Daily backups are kept for 30 days.",
    ]


def test_chunk_text_packs_whole_sentences_up_to_the_word_limit():
    assert retrieval.chunk_text("One two three. Four five six. Seven eight nine.", max_words=6) == [
        "One two three. Four five six.",
        "Seven eight nine.",
    ]


def test_a_sentence_longer_than_the_limit_is_cut_by_words():
    assert retrieval.chunk_text("a b c d e f g", max_words=3) == ["a b c", "d e f", "g"]


def test_chunk_text_of_nothing_or_of_a_lonely_heading_is_empty():
    assert retrieval.chunk_text("") == []
    assert retrieval.chunk_text("# Just a title\n") == []


def test_the_arabic_question_mark_ends_a_sentence():
    text = "aa bb\u061f cc dd\u061f ee ff\u061f"
    assert retrieval.chunk_text(text, max_words=3) == ["aa bb\u061f", "cc dd\u061f", "ee ff\u061f"]


def test_build_chunks_remember_their_file():
    chunks = retrieval.build_chunks({"a.md": fakes.DOCS, "b.md": "Hello there."})
    assert [c["source"] for c in chunks] == ["a.md", "a.md", "a.md", "b.md"]
    assert chunks[-1]["text"] == "Hello there."


# ------------------------------------------------------------------------------- searching

def test_search_finds_the_chunk_that_answers_the_question(fake_embeddings):
    index = retrieval.build_index({"handbook.md": fakes.DOCS}, "minilm")
    hits = retrieval.search(index, "What time is support open, Monday to Friday?", top_k=2)
    assert len(hits) == 2
    assert "Support is available" in hits[0]["text"]
    assert hits[0]["source"] == "handbook.md"
    assert hits[0]["score"] >= hits[1]["score"]


def test_search_returns_every_chunk_when_top_k_is_larger(fake_embeddings):
    index = retrieval.build_index({"handbook.md": fakes.DOCS}, "minilm")
    assert len(retrieval.search(index, "anything", top_k=10)) == 3


def test_a_score_is_the_cosine_similarity(fake_embeddings):
    index = retrieval.build_index({"handbook.md": fakes.DOCS}, "minilm")
    exact = retrieval.search(index, index.chunks[1]["text"], top_k=1)[0]
    assert exact["text"] == index.chunks[1]["text"]
    assert exact["score"] == pytest.approx(1.0)                  # the same text points in exactly the same direction
    unrelated = retrieval.search(index, "zebra giraffe", top_k=1)[0]
    assert unrelated["score"] == pytest.approx(0.0)


def test_build_index_rejects_empty_and_huge_collections(fake_embeddings, monkeypatch):
    with pytest.raises(ValueError, match="no text"):
        retrieval.build_index({"empty.md": "# only a title"}, "minilm")
    monkeypatch.setattr(retrieval, "MAX_CHUNKS", 1)
    with pytest.raises(ValueError, match="up to 1"):
        retrieval.build_index({"handbook.md": fakes.DOCS}, "minilm")


def test_an_index_survives_saving_and_loading(fake_embeddings, tmp_path):
    index = retrieval.build_index({"handbook.md": fakes.DOCS}, "multilingual-e5-small")
    retrieval.save_index(tmp_path / "kb", index)
    loaded = retrieval.load_index(tmp_path / "kb")
    assert loaded.embedding_model == "multilingual-e5-small"
    assert loaded.chunks == index.chunks
    assert torch.equal(loaded.vectors, index.vectors)


# ------------------------------------------------------------------------------ embedding

def test_embeddings_have_length_one(tiny_embedder):
    vectors = retrieval.embed(["the team plan", "support is open", "backups"], "tiny-plain", "passage")
    assert vectors.shape == (3, 32)
    assert torch.allclose(vectors.norm(dim=1), torch.ones(3), atol=1e-5)


def test_padding_does_not_change_an_embedding(tiny_embedder):
    alone = retrieval.embed(["short text"], "tiny-plain", "passage")[0]
    batched = retrieval.embed(["short text", "a much longer text with a lot more words in it than the first one"], "tiny-plain", "passage")[0]
    assert torch.allclose(alone, batched, atol=1e-5)               # only the real tokens are averaged


def test_questions_and_passages_get_different_prefixes(tiny_embedder):
    assert not torch.allclose(retrieval.embed(["hello"], "tiny", "query"), retrieval.embed(["hello"], "tiny", "passage"))
    assert torch.allclose(retrieval.embed(["hello"], "tiny-plain", "query"), retrieval.embed(["hello"], "tiny-plain", "passage"))


def test_embedding_more_texts_than_one_batch(tiny_embedder, monkeypatch):
    texts = [f"text number {i} about plans" for i in range(5)]
    whole = retrieval.embed(texts, "tiny-plain", "passage")
    monkeypatch.setattr(retrieval, "BATCH_SIZE", 2)
    assert torch.allclose(retrieval.embed(texts, "tiny-plain", "passage"), whole, atol=1e-5)


def test_a_line_that_starts_with_a_hashtag_is_text_not_a_heading():
    text = "# Rules\n\n#1 rule: never share a password.\n\nCall us."
    assert retrieval.chunk_text(text) == ["Rules: #1 rule: never share a password.", "Rules: Call us."]
