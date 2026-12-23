"""The API with a Milvus store behind it (an in-memory client), end to end."""

import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from pymilvus.exceptions import MilvusException

from app.core.settings import VectorStoreConfig
from app.main import app
from app.services import status_service
from app.services.rag.errors import RagError
from app.services.rag.vector_store.milvus import MilvusStore
from tests.milvus_fake import FakeMilvusClient
from tests.rag_helpers import PENGUINS, VOLCANOES, RagTestCase


class MilvusApiCase(RagTestCase):
    def setUp(self):
        super().setUp()
        self.settings.rag.vector_store = VectorStoreConfig(type="milvus")
        self.milvus = FakeMilvusClient()
        self.store = MilvusStore(lambda: self.milvus, "aw", "english")
        patcher = patch("app.services.rag.context.build_store", return_value=self.store)
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher = patch("app.services.status_service.build_store", return_value=self.store)
        patcher.start()
        self.addCleanup(patcher.stop)


class TestSearchAndChat(MilvusApiCase):
    def setUp(self):
        super().setUp()
        self.upload(self.alice, "penguins.txt", PENGUINS)
        self.upload(self.alice, "volcanoes.txt", VOLCANOES)

    def test_every_mode_returns_the_documents_the_user_may_read(self):
        for mode in ("dense", "lexical", "hybrid"):
            with self.subTest(mode=mode):
                files = self.hit_files(self.search(self.alice, "penguins Antarctica", mode=mode))
                self.assertEqual(files[0], "penguins.txt")
                self.assertEqual(self.hit_files(self.search(self.bob, "penguins", mode=mode)), [])

    def test_the_vectors_are_in_milvus_and_the_rows_in_postgresql(self):
        documents = self.client.get("/documents", headers=self.as_user(self.alice)).json()
        stored = sum(len(rows) for rows in self.milvus.collections.values())
        chunks = sum(
            len(
                self.client.get(
                    f"/documents/{d['id']}/chunks", headers=self.as_user(self.alice)
                ).json()
            )
            for d in documents
        )

        self.assertGreater(stored, 0)
        self.assertEqual(stored, chunks)

    def test_deleting_a_document_removes_its_vectors(self):
        document = self.client.get("/documents", headers=self.as_user(self.alice)).json()[0]

        response = self.client.delete(
            f"/documents/{document['id']}", headers=self.as_user(self.alice)
        )

        self.assertEqual(response.status_code, 204)
        left = {r["document_id"] for rows in self.milvus.collections.values() for r in rows}
        self.assertNotIn(document["id"], left)

    def test_deleting_a_corpus_removes_the_vectors_of_its_documents(self):
        corpus = self.create_corpus("handbook")
        shared = self.upload(self.admin, "shared.txt", PENGUINS, corpus_id=corpus["id"]).json()

        response = self.client.delete(f"/corpora/{corpus['id']}", headers=self.as_user(self.admin))

        self.assertEqual(response.status_code, 204)
        left = {r["document_id"] for rows in self.milvus.collections.values() for r in rows}
        self.assertNotIn(shared["id"], left)
        self.assertEqual(len(left), 2)  # alice's two documents are untouched

    def test_a_first_upload_that_fails_after_indexing_leaves_no_vectors_behind(self):
        before = sum(len(rows) for rows in self.milvus.collections.values())

        def insert_then_fail(*args, **kwargs):
            MilvusStore.add(self.store, *args, **kwargs)
            raise RagError(503, "unavailable")

        with patch.object(self.store, "add", insert_then_fail):
            response = self.upload(self.alice, "new.txt", "new penguins")
        after = sum(len(rows) for rows in self.milvus.collections.values())

        self.assertEqual(response.status_code, 503)
        self.assertEqual(before, after)

    def test_chat_retrieves_through_milvus(self):
        response = self.chat(
            self.alice, "where do penguins live", use_rag=True, retrieval_mode="hybrid"
        )

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["citations"][0]["filename"], "penguins.txt")

    def test_a_milvus_outage_is_a_generic_503_not_a_leak(self):
        self.milvus.fail_with = MilvusException(message="host 10.0.0.7 refused")

        response = self.search(self.alice, "penguins", mode="dense")

        self.assertEqual(response.status_code, 503)
        self.assertNotIn("10.0.0.7", response.text)


class TestReadiness(MilvusApiCase):
    def test_readiness_includes_the_vector_store(self):
        client = TestClient(app)
        with patch.object(status_service, "database") as database:
            database.return_value = status_service.DatabaseStatus(
                status="ok",
                latency_ms=1.0,
                migrated=True,
                revision="0008",
                head="0008",
                pgvector=None,
            )
            ok = status_service.readiness(None, self.settings, self.registry)
            self.milvus.fail_with = MilvusException(message="down")
            down = status_service.readiness(None, self.settings, self.registry)

        self.assertEqual(ok.checks["vector_store"], "ok")
        self.assertEqual(down.checks["vector_store"], "unavailable")
        self.assertEqual(down.status, "degraded")
        self.assertIsNotNone(client)


if __name__ == "__main__":
    unittest.main()
