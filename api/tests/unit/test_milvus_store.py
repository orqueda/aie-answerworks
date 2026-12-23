"""What is specific to MilvusStore: names, filters, lazy connection, failures, batching."""

import unittest
import uuid
from unittest.mock import patch

from pymilvus.exceptions import MilvusException

from app.core.settings import Settings, VectorStoreConfig, load_settings
from app.db.models import Chunk
from app.services.rag.errors import RagError
from app.services.rag.retriever import search_scope
from app.services.rag.vector_store import milvus
from app.services.rag.vector_store.factory import _milvus, build_store
from app.services.rag.vector_store.milvus import MAX_TEXT_CHARS, MilvusStore, access_filter
from app.services.rag.vector_store.pgvector import PgVectorStore
from tests.milvus_fake import FakeMilvusClient
from tests.store_contract import StoreHelpers
from tests.unit.test_rag_core import RAG, resolve_spec


class MilvusCase(StoreHelpers, unittest.TestCase):
    """Shared helpers and the in-memory client; the contract runs in its own module."""

    def make_store(self):
        self.client = FakeMilvusClient()
        return MilvusStore(lambda: self.client, "aw", "english")


class TestNamesAndFilters(unittest.TestCase):
    def test_a_collection_belongs_to_one_index_identity_and_names_do_not_count(self):
        a = resolve_spec(RAG, "a", "small")
        b = resolve_spec(RAG, "b", "small")
        renamed = RAG.model_copy(deep=True)
        renamed.embedding_models["other"] = renamed.embedding_models["a"]

        self.assertEqual(
            milvus.collection_name("aw", a),
            milvus.collection_name("aw", resolve_spec(renamed, "other", "small")),
        )
        self.assertNotEqual(milvus.collection_name("aw", a), milvus.collection_name("aw", b))
        self.assertTrue(milvus.collection_name("aw", a).startswith("aw_"))

    def test_the_access_filter_lists_the_owner_and_the_readable_corpora(self):
        owner, one, two = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()

        self.assertEqual(access_filter(owner, []), f'owner_id == "{owner}"')
        self.assertEqual(
            access_filter(owner, [one, two]),
            f'owner_id == "{owner}" or corpus_id in ["{one}", "{two}"]',
        )


class TestStoreBehaviour(MilvusCase):
    def test_the_connection_is_made_on_first_use_and_only_once(self):
        connects = []
        store = MilvusStore(lambda: connects.append(1) or FakeMilvusClient(), "aw", "english")

        self.assertEqual(connects, [])
        self.assertTrue(store.health_check())
        store.health_check()
        self.assertEqual(connects, [1])

    def test_health_check_is_false_when_the_server_does_not_answer(self):
        self.client.fail_with = MilvusException(message="down")

        self.assertFalse(self.store.health_check())

    def test_server_errors_become_a_generic_503(self):
        alice = self.user("alice")
        document = self.document(alice)
        self.client.fail_with = MilvusException(message="secret internal detail")
        spec = self.spec

        with self.assertRaises(RagError) as caught:
            self.store.add(self.db, document.id, spec, ["a"], [[0.0] * 256])
        self.assertEqual(caught.exception.status_code, 503)
        self.assertNotIn("secret", caught.exception.detail)
        with self.assertRaises(RagError):
            self.dense(alice, "penguins")

    def test_search_before_anything_was_indexed_finds_nothing_and_creates_nothing(self):
        alice = self.user("alice")

        self.assertEqual(self.dense(alice, "penguins"), [])
        self.assertEqual(self.client.collections, {})

    def test_the_collection_is_created_and_loaded_once_per_index(self):
        alice = self.user("alice")
        document = self.document(alice)
        self.index(document, ["one"])
        self.index(document, ["two"])
        self.dense(alice, "one")

        self.assertEqual(len(self.client.collections), 1)
        self.assertEqual(len(self.client.loaded), 1)
        (rows,) = self.client.collections.values()
        self.assertEqual(
            {k for k in rows[0]}, {"id", "dense", "text", "owner_id", "corpus_id", "document_id"}
        )
        self.assertEqual(rows[0]["corpus_id"], "")

    def test_an_existing_collection_is_found_after_a_restart(self):
        alice = self.user("alice")
        self.index(self.document(alice), ["penguins eat fish"])
        restarted = MilvusStore(lambda: self.client, "aw", "english")

        hits = restarted.search(
            self.db,
            [1.0] + [0.0] * 255,
            self.spec,
            search_scope(alice),
            5,
        )

        self.assertEqual(len(hits), 1)

    def test_long_texts_are_cut_for_keyword_search_only_and_big_inserts_are_batched(self):
        alice = self.user("alice")
        document = self.document(alice)
        texts = ["x" * (MAX_TEXT_CHARS + 50)] + [f"t{i}" for i in range(milvus.INSERT_BATCH + 1)]
        inserts = []
        original = self.client.insert
        self.client.insert = lambda name, rows: (inserts.append(len(rows)), original(name, rows))[1]

        self.index(document, texts)

        self.assertEqual(inserts, [milvus.INSERT_BATCH, 2])
        (rows,) = self.client.collections.values()
        self.assertEqual(len(rows[0]["text"]), MAX_TEXT_CHARS)
        stored = {c.text for c in self.db.query(Chunk)}
        self.assertIn(texts[0], stored)  # PostgreSQL keeps the whole text

    def test_adding_to_a_missing_document_is_a_404(self):
        with self.assertRaises(RagError) as caught:
            self.store.add(self.db, uuid.uuid4(), self.spec, ["a"], [[0.0] * 256])

        self.assertEqual(caught.exception.status_code, 404)

    def test_chunks_missing_from_postgresql_are_dropped_from_results(self):
        alice = self.user("alice")
        self.index(self.document(alice), ["penguins eat fish"])
        (rows,) = self.client.collections.values()
        rows.append({**rows[0], "id": str(uuid.uuid4())})  # an orphan: no row in PostgreSQL

        self.assertEqual(len(self.dense(alice, "penguins")), 1)

    def test_deleting_without_an_index_clears_every_collection_of_the_store(self):
        alice = self.user("alice")
        document = self.document(alice)
        self.index(document, ["one"])
        self.index(document, ["two"], spec=self.spec_b)
        self.client.collections["other_prefix_abc"] = []

        self.store.delete(self.db, document.id)
        self.db.commit()

        self.assertEqual(
            [len(r) for n, r in self.client.collections.items() if n.startswith("aw_")], [0, 0]
        )
        self.assertIn("other_prefix_abc", self.client.collections)

    def test_vectors_of_deleted_chunks_go_after_the_commit_not_before(self):
        alice = self.user("alice")
        document = self.document(alice)
        self.index(document, ["old penguins"])
        (rows,) = self.client.collections.values()

        self.store.delete(self.db, document.id, self.spec)
        before_commit = len(rows)
        self.db.commit()

        self.assertEqual((before_commit, len(rows)), (1, 0))

    def test_a_rollback_keeps_the_vectors_of_chunks_that_were_not_deleted(self):
        alice = self.user("alice")
        document = self.document(alice)
        self.index(document, ["old penguins"])
        (rows,) = self.client.collections.values()

        self.store.delete(self.db, document.id, self.spec)
        self.db.rollback()
        self.db.commit()

        self.assertEqual(len(rows), 1)
        self.assertEqual(len(self.dense(alice, "penguins")), 1)

    def test_replacing_an_index_keeps_only_the_new_vectors(self):
        alice = self.user("alice")
        document = self.document(alice)
        self.index(document, ["old penguins"])

        self.store.delete(self.db, document.id, self.spec)
        self.index(document, ["new penguins", "newer penguins"])

        (rows,) = self.client.collections.values()
        self.assertEqual(sorted(r["text"] for r in rows), ["new penguins", "newer penguins"])
        self.assertEqual(len(self.dense(alice, "penguins")), 2)

    def test_a_failed_cleanup_after_the_commit_does_not_fail_the_request(self):
        alice = self.user("alice")
        document = self.document(alice)
        self.index(document, ["penguins"])
        self.store.delete(self.db, document.id, self.spec)
        self.client.fail_with = MilvusException(message="down")

        self.db.commit()  # must not raise

        self.client.fail_with = None
        self.assertEqual(len(self.dense(alice, "penguins")), 0)  # PostgreSQL no longer has it

    def test_big_deletes_are_split_into_batches(self):
        alice = self.user("alice")
        document = self.document(alice)
        self.index(document, [f"t{i}" for i in range(milvus.DELETE_BATCH + 1)])
        calls = []
        original = self.client.delete
        self.client.delete = lambda name, filter: (
            calls.append(filter.count('"') // 2),
            original(name, filter),
        )[1]

        self.store.delete(self.db, document.id)
        self.db.commit()

        self.assertEqual(calls, [milvus.DELETE_BATCH, 1])

    def test_purging_a_document_removes_its_vectors_and_survives_an_outage(self):
        alice = self.user("alice")
        document = self.document(alice)
        self.index(document, ["penguins"])
        (rows,) = self.client.collections.values()

        self.client.fail_with = MilvusException(message="down")
        self.store.purge_document(document.id)  # must not raise
        self.client.fail_with = None
        self.store.purge_document(document.id)

        self.assertEqual(rows, [])

    def test_deleting_an_index_that_was_never_created_is_harmless(self):
        alice = self.user("alice")

        self.store.delete(self.db, self.document(alice).id, self.spec)

        self.assertEqual(self.client.collections, {})


class TestFactory(unittest.TestCase):
    def settings(self, **vector_store) -> Settings:
        settings = load_settings()
        settings.rag.vector_store = VectorStoreConfig(**{"type": "pgvector", **vector_store})
        return settings

    def test_pgvector_is_the_default(self):
        self.assertIsInstance(build_store(self.settings()), PgVectorStore)

    def test_milvus_stores_are_shared_per_server_and_connect_lazily(self):
        _milvus.cache_clear()
        settings = self.settings(type="milvus", collection_prefix="demo", analyzer="standard")
        settings.env.milvus_uri = "http://milvus.invalid:19530"
        settings.env.milvus_token = ""

        first, second = build_store(settings), build_store(settings)

        self.assertIs(first, second)
        self.assertEqual((first.prefix, first.analyzer), ("demo", "standard"))
        with (
            patch.object(milvus, "MilvusClient", create=True),
            patch("app.services.rag.vector_store.factory.MilvusClient") as client,
        ):
            first.client  # noqa: B018
            client.assert_called_once_with(uri="http://milvus.invalid:19530", token="")
        _milvus.cache_clear()

    def test_the_prefix_must_be_a_plain_name(self):
        for prefix in ("", "1abc", "a-b", "a b"):
            with self.subTest(prefix=prefix), self.assertRaises(ValueError):
                VectorStoreConfig(type="milvus", collection_prefix=prefix)


if __name__ == "__main__":
    unittest.main()
