"""The vector store contract, run against PgVectorStore and MilvusStore (in memory and real)."""

import os
import unittest

from app.services.rag.vector_store.milvus import MilvusStore
from app.services.rag.vector_store.pgvector import PgVectorStore
from tests.milvus_fake import FakeMilvusClient
from tests.store_contract import StoreContract

MILVUS_URI = os.environ.get("TEST_MILVUS_URI")


class TestPgVectorContract(StoreContract, unittest.TestCase):
    def make_store(self):
        return PgVectorStore()

    def test_the_database_is_the_store_so_it_is_always_healthy_here(self):
        self.assertTrue(self.store.health_check())


class TestMilvusContractWithFakeClient(StoreContract, unittest.TestCase):
    def make_store(self):
        self.client = FakeMilvusClient()
        return MilvusStore(lambda: self.client, "aw", "english")


@unittest.skipUnless(MILVUS_URI, "set TEST_MILVUS_URI to run against a Milvus server")
class TestMilvusContractWithServer(StoreContract, unittest.TestCase):
    """Real server (Milvus 2.6). Creates and drops collections whose names start with `awtest`."""

    def make_store(self):
        from pymilvus import MilvusClient

        client = MilvusClient(uri=MILVUS_URI)
        for name in client.list_collections():
            if name.startswith("awtest_"):
                client.drop_collection(name)
        self.addCleanup(self.drop_collections, client)
        return MilvusStore(lambda: client, "awtest", "english")

    def drop_collections(self, client):
        for name in client.list_collections():
            if name.startswith("awtest_"):
                client.drop_collection(name)


if __name__ == "__main__":
    unittest.main()
