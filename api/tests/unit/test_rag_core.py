"""Index descriptions, the embedder and the vector store, without HTTP."""

import unittest
from unittest.mock import patch

from app.core.settings import ChunkingConfig, RagConfig
from app.services.llm.errors import ProviderError, TransientProviderError
from app.services.llm.providers.fake import embed_text
from app.services.rag.embeddings import BATCH_SIZE, build_embedder
from app.services.rag.errors import RagError
from app.services.rag.index import resolve_spec
from app.services.rag.vector_store.pgvector import cosine_similarity
from tests.helpers import fake_provider, make_registry

RAG = RagConfig.model_validate(
    {
        "embedding_models": {
            "a": {"provider": "fake", "model": "model-a", "dimensions": 256},
            "b": {"provider": "fake", "model": "model-b", "dimensions": 384},
        },
        "default_embedding": "a",
        "chunking_strategies": {
            "small": {"method": "recursive", "size": 100, "overlap": 10},
            "big": {"method": "paragraph", "size": 500, "overlap": 0},
        },
        "default_chunking": "small",
        "retrieval": {"top_k": 3, "min_score": 0.0},
        "vector_store": {"type": "pgvector"},
        "supported_formats": ["txt"],
    }
)


class TestIndexSpec(unittest.TestCase):
    def test_defaults_fill_in_omitted_names(self):
        spec = resolve_spec(RAG, None, None)

        self.assertEqual(
            spec.chunk_fields(),
            {
                "embedding_name": "a",
                "embedding_provider": "fake",
                "embedding_model": "model-a",
                "embedding_dimensions": 256,
                "embedding_document_prefix": "",
                "chunking_name": "small",
                "chunking_method": "recursive",
                "chunk_size": 100,
                "chunk_overlap": 10,
            },
        )

    def test_names_are_labels_and_do_not_affect_comparability(self):
        renamed = RAG.model_copy(deep=True)
        renamed.embedding_models["renamed"] = renamed.embedding_models["a"]
        renamed.chunking_strategies["other"] = renamed.chunking_strategies["small"]

        self.assertEqual(
            resolve_spec(RAG, "a", "small").match_fields(),
            resolve_spec(renamed, "renamed", "other").match_fields(),
        )
        self.assertNotEqual(
            resolve_spec(RAG, "a", "small").match_fields(),
            resolve_spec(RAG, "b", "small").match_fields(),
        )
        self.assertNotEqual(
            resolve_spec(RAG, "a", "small").match_fields(),
            resolve_spec(RAG, "a", "big").match_fields(),
        )

    def test_chunking_config_round_trips(self):
        self.assertEqual(
            resolve_spec(RAG, "a", "big").chunking,
            ChunkingConfig(method="paragraph", size=500, overlap=0),
        )

    def test_unknown_names_are_rejected(self):
        with self.assertRaisesRegex(RagError, "embedding model 'x'") as caught:
            resolve_spec(RAG, "x", None)
        self.assertEqual(caught.exception.status_code, 422)
        with self.assertRaisesRegex(RagError, "chunking strategy 'x'"):
            resolve_spec(RAG, None, "x")


class TestEmbedder(unittest.TestCase):
    def setUp(self):
        self.provider = fake_provider()
        self.registry = make_registry(self.provider)
        self.spec = resolve_spec(RAG, "a", "small")

    def test_batches_requests_and_keeps_order(self):
        texts = [f"text {i}" for i in range(BATCH_SIZE + 1)]

        vectors = build_embedder(self.registry, self.spec).embed(texts)

        self.assertEqual([len(texts) for _, texts in self.provider.embed_calls], [BATCH_SIZE, 1])
        self.assertEqual(self.provider.embed_calls[0][0], "model-a")
        self.assertEqual(vectors[-1], embed_text("text 64", 256))

    def test_documents_and_questions_get_their_own_prefix(self):
        spec = type(self.spec)(
            **{
                **self.spec.chunk_fields(),
                "embedding_document_prefix": "passage: ",
                "embedding_query_prefix": "query: ",
            }
        )
        embedder = build_embedder(self.registry, spec)

        documents = embedder.embed_documents(["penguins"])
        queries = embedder.embed_queries(["penguins"])
        plain = embedder.embed(["penguins"])

        self.assertEqual(
            [texts for _, texts in self.provider.embed_calls],
            [["passage: penguins"], ["query: penguins"], ["penguins"]],
        )
        self.assertEqual(documents[0], embed_text("passage: penguins", 256))
        self.assertEqual(queries[0], embed_text("query: penguins", 256))
        self.assertEqual(plain[0], embed_text("penguins", 256))

    def test_the_document_prefix_is_part_of_the_index_identity_but_the_query_prefix_is_not(self):
        with_query = RAG.model_copy(deep=True)
        with_query.embedding_models["a"].query_prefix = "query: "
        with_document = RAG.model_copy(deep=True)
        with_document.embedding_models["a"].document_prefix = "passage: "

        plain = resolve_spec(RAG, "a", "small")
        queried = resolve_spec(with_query, "a", "small")
        documented = resolve_spec(with_document, "a", "small")

        self.assertEqual(plain.match_fields(), queried.match_fields())
        self.assertNotEqual(plain.match_fields(), documented.match_fields())
        self.assertNotIn("embedding_query_prefix", queried.chunk_fields())
        self.assertEqual(documented.chunk_fields()["embedding_document_prefix"], "passage: ")

    def test_provider_that_is_not_running_is_a_503(self):
        spec = resolve_spec(RAG, "a", "small")
        spec = type(spec)(**{**spec.chunk_fields(), "embedding_provider": "missing"})

        with self.assertRaises(RagError) as caught:
            build_embedder(self.registry, spec)
        self.assertEqual(caught.exception.status_code, 503)

    def test_transient_failures_are_retried_then_reported_as_unavailable(self):
        def fail(*args, **kwargs):
            raise TransientProviderError("down")

        with patch.object(self.provider, "embed", fail), patch("time.sleep"):
            with self.assertRaises(RagError) as caught:
                build_embedder(self.registry, self.spec).embed(["a"])
        self.assertEqual(caught.exception.status_code, 503)

    def test_other_failures_do_not_leak_details(self):
        def fail(*args, **kwargs):
            raise ProviderError("secret detail")

        with patch.object(self.provider, "embed", fail):
            with self.assertRaises(RagError) as caught:
                build_embedder(self.registry, self.spec).embed(["a"])
        self.assertEqual(caught.exception.status_code, 502)
        self.assertNotIn("secret", caught.exception.detail)

    def test_vectors_of_the_wrong_length_are_refused(self):
        spec = type(self.spec)(**{**self.spec.chunk_fields(), "embedding_dimensions": 99})
        self.provider.embed = lambda model, texts, dimensions=None: [[0.0] * 3 for _ in texts]

        with self.assertRaises(RagError) as caught:
            build_embedder(self.registry, spec).embed(["a"])
        self.assertEqual(caught.exception.status_code, 502)


class TestFakeEmbeddings(unittest.TestCase):
    def test_deterministic_normalised_and_word_based(self):
        a, b, c = (embed_text(t, 256) for t in ("penguins eat fish", "fish eat penguins", "lava"))

        self.assertEqual(a, embed_text("penguins eat fish", 256))
        self.assertAlmostEqual(cosine_similarity(a, a), 1.0)
        self.assertAlmostEqual(cosine_similarity(a, b), 1.0)  # same words, any order
        self.assertLess(cosine_similarity(a, c), 0.5)
        self.assertEqual(embed_text("", 4), [0.0] * 4)
        self.assertEqual(cosine_similarity([0.0, 0.0], [1.0, 0.0]), 0.0)


if __name__ == "__main__":
    unittest.main()
