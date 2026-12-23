"""scripts.milvus_sync: copy chunks from PostgreSQL into Milvus and clear orphans."""

import unittest
import uuid
from unittest.mock import patch

from pymilvus.exceptions import MilvusException

from app.db.models import Chunk
from app.services.rag.errors import RagError
from app.services.rag.vector_store.milvus import MilvusStore
from app.services.rag.vector_store.pgvector import PgVectorStore
from scripts import milvus_sync
from tests.milvus_fake import FakeMilvusClient
from tests.store_contract import StoreHelpers


class SyncCase(StoreHelpers, unittest.TestCase):
    """Chunks are written the old way (PostgreSQL only); Milvus starts empty."""

    def make_store(self):
        self.client = FakeMilvusClient()
        self.milvus = MilvusStore(lambda: self.client, "aw", "english")
        return PgVectorStore()

    def setUp(self):
        super().setUp()
        self.alice = self.user("alice")
        self.corpus_row = self.corpus("shared", public=True)
        document = self.document(self.alice)
        self.index(document, ["penguins eat fish", "lava and magma"])
        self.index(document, ["penguins again"], spec=self.spec_b)
        self.index(self.document(None, self.corpus_row), ["shared penguins"])


class TestSync(SyncCase):
    def test_every_chunk_is_copied_into_the_collection_of_its_index(self):
        counts = self.milvus.sync(self.db)

        self.assertEqual(sorted(counts.values()), [1, 1 + 2])
        self.assertEqual(len(self.client.collections), 2)
        rows = [r for rows in self.client.collections.values() for r in rows]
        by_text = {r["text"]: r for r in rows}
        self.assertEqual(by_text["shared penguins"]["corpus_id"], str(self.corpus_row.id))
        self.assertEqual(by_text["shared penguins"]["owner_id"], "")
        self.assertEqual(by_text["lava and magma"]["owner_id"], str(self.alice.id))
        self.assertEqual(len(by_text["penguins eat fish"]["dense"]), 256)

    def test_searching_after_a_sync_works_like_a_normal_index(self):
        self.milvus.sync(self.db)
        self.store = self.milvus

        self.assertEqual(
            {h.chunk.text for h in self.dense(self.alice, "penguins")},
            {"penguins eat fish", "lava and magma", "shared penguins"},
        )
        self.assertEqual([h.chunk.text for h in self.text(self.alice, "lava")], ["lava and magma"])

    def test_running_it_again_replaces_instead_of_duplicating(self):
        self.milvus.sync(self.db)
        self.milvus.sync(self.db)

        self.assertEqual(sum(len(r) for r in self.client.collections.values()), 4)

    def test_large_tables_are_copied_in_pages(self):
        with patch("app.services.rag.vector_store.milvus.SYNC_BATCH", 2):
            self.milvus.sync(self.db)

        self.assertEqual(sum(len(r) for r in self.client.collections.values()), 4)

    def test_nothing_to_copy_is_reported_as_such(self):
        self.client.collections.clear()
        for chunk in list(self.db.query(Chunk)):
            self.db.delete(chunk)
        self.db.commit()

        self.assertEqual(self.milvus.sync(self.db), {})

    def test_a_server_failure_is_reported_as_unavailable(self):
        self.client.fail_with = MilvusException(message="down")

        with self.assertRaises(RagError) as caught:
            self.milvus.sync(self.db)
        self.assertEqual(caught.exception.status_code, 503)


class TestPrune(SyncCase):
    def test_vectors_without_a_chunk_are_deleted_and_the_rest_kept(self):
        self.milvus.sync(self.db)
        name = next(iter(self.client.collections))
        rows = self.client.collections[name]
        rows.append({**rows[0], "id": str(uuid.uuid4())})
        rows.append({**rows[0], "id": str(uuid.uuid4())})

        removed = self.milvus.prune(self.db)

        self.assertEqual(removed, 2)
        self.assertEqual(sum(len(r) for r in self.client.collections.values()), 4)

    def test_nothing_is_removed_when_everything_matches(self):
        self.milvus.sync(self.db)

        self.assertEqual(self.milvus.prune(self.db), 0)

    def test_big_clean_ups_are_split_into_batches(self):
        self.milvus.sync(self.db)
        name = next(iter(self.client.collections))
        rows = self.client.collections[name]
        rows.extend({**rows[0], "id": str(uuid.uuid4())} for _ in range(5))

        with patch("app.services.rag.vector_store.milvus.DELETE_BATCH", 2):
            removed = self.milvus.prune(self.db)

        self.assertEqual(removed, 5)

    def test_a_server_failure_is_reported_as_unavailable(self):
        self.milvus.sync(self.db)
        self.client.fail_with = MilvusException(message="down")

        with self.assertRaises(RagError):
            self.milvus.prune(self.db)


class TestScript(SyncCase):
    def test_it_syncs_and_can_prune(self):
        orphan = {"id": str(uuid.uuid4())}
        self.milvus.sync(self.db)
        next(iter(self.client.collections.values())).append(
            {**next(iter(self.client.collections.values()))[0], **orphan}
        )

        with patch("builtins.print") as out:
            code = milvus_sync.run(self.db, self.milvus, prune=True)

        printed = " ".join(str(c.args[0]) for c in out.call_args_list)
        self.assertEqual(code, 0)
        self.assertIn("chunk(s) copied", printed)
        self.assertIn("Removed 1 vector(s)", printed)

    def test_an_empty_database_says_so(self):
        for chunk in list(self.db.query(Chunk)):
            self.db.delete(chunk)
        self.db.commit()

        with patch("builtins.print") as out:
            milvus_sync.run(self.db, self.milvus, prune=False)

        self.assertIn("nothing copied", out.call_args.args[0])

    def test_main_needs_milvus_to_be_configured(self):
        with patch.object(milvus_sync, "build_store", return_value=PgVectorStore()):
            with patch("sys.stderr"):
                self.assertEqual(milvus_sync.main([]), 2)

    def test_main_runs_against_the_configured_store(self):
        with (
            patch.object(milvus_sync, "build_store", return_value=self.milvus),
            patch.object(milvus_sync, "get_engine", return_value=self.db.get_bind()),
            patch("builtins.print"),
        ):
            self.assertEqual(milvus_sync.main(["--prune"]), 0)

        self.assertGreater(sum(len(r) for r in self.client.collections.values()), 0)


if __name__ == "__main__":
    unittest.main()
