"""LocalEmbedder checks with a fake model, so no download is needed."""

import pytest

from backend.app.core.embeddings.embedder import LocalEmbedder


class FakeVectors(list):
    """Mimic the numpy array returned by SentenceTransformer.encode."""

    def tolist(self):
        return list(self)


class FakeModel:
    def __init__(self, dimension=3):
        self.dimension = dimension
        self.calls = []

    def encode(self, texts, **kwargs):
        self.calls.append((list(texts), kwargs))
        return FakeVectors(FakeVectors([float(index + 1)] * self.dimension) for index in range(len(texts)))

    def get_embedding_dimension(self):
        return self.dimension


def build_embedder(model):
    embedder = LocalEmbedder()
    embedder._model = model
    return embedder


def test_embed_documents_returns_one_vector_per_text():
    model = FakeModel(dimension=4)
    embedder = build_embedder(model)

    vectors = embedder.embed_documents(["first", "second"])

    assert vectors == [[1.0] * 4, [2.0] * 4]
    texts, kwargs = model.calls[0]
    assert texts == ["first", "second"]
    assert kwargs["normalize_embeddings"] is True
    assert kwargs["show_progress_bar"] is False


def test_embed_documents_skips_empty_input():
    model = FakeModel()
    embedder = build_embedder(model)

    assert embedder.embed_documents([]) == []
    assert model.calls == []


def test_embed_query_returns_first_vector():
    model = FakeModel(dimension=2)
    embedder = build_embedder(model)

    assert embedder.embed_query("waiting period") == [1.0, 1.0]


@pytest.mark.parametrize("query", ["", "   ", "\n\t"])
def test_embed_query_rejects_blank_text(query):
    embedder = build_embedder(FakeModel())

    with pytest.raises(ValueError, match="Query cannot be empty"):
        embedder.embed_query(query)


def test_dimension_uses_embedding_dimension_method():
    assert build_embedder(FakeModel(dimension=7)).dimension == 7


def test_dimension_falls_back_to_sentence_embedding_method():
    class OldModel(FakeModel):
        get_embedding_dimension = None

        def get_sentence_embedding_dimension(self):
            return 9

    assert build_embedder(OldModel()).dimension == 9


def test_model_is_loaded_lazily_and_cached(monkeypatch):
    import sys
    import types

    created = []

    class SentenceTransformer:
        def __init__(self, model_name, **kwargs):
            created.append((model_name, kwargs))

    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = SentenceTransformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)

    embedder = LocalEmbedder()
    assert embedder._model is None

    first = embedder.model
    second = embedder.model

    assert first is second
    assert created == [("BAAI/bge-small-en-v1.5", {})]
