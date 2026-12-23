"""The pgvector ranking path. Runs only against a real PostgreSQL with the extension."""

import unittest
import uuid

from alembic import command
from sqlalchemy import text, true
from sqlalchemy.orm import Session

from app.db.models import Document, DocumentStatus, User
from app.db.session import create_db_engine
from app.services.llm.providers.fake import embed_text
from app.services.rag.vector_store.base import SearchScope
from app.services.rag.vector_store.pgvector import PgVectorStore
from tests.integration.test_migrations import POSTGRES_URL, TestPostgresMigrations, alembic_config
from tests.unit.test_rag_core import RAG, resolve_spec


def everything() -> SearchScope:
    return SearchScope(owner_id=uuid.uuid4(), documents=true(), corpora=true())


@unittest.skipUnless(POSTGRES_URL, "set TEST_POSTGRES_URL to run against PostgreSQL")
class TestPgVectorRanking(unittest.TestCase):
    def setUp(self):
        self.url = POSTGRES_URL
        TestPostgresMigrations._reset(self)
        command.upgrade(alembic_config(self.url), "head")
        self.engine = create_db_engine(self.url)
        self.addCleanup(TestPostgresMigrations._reset, self)
        self.addCleanup(self.engine.dispose)

    def test_cosine_ranking_runs_in_the_database_and_separates_embedding_models(self):
        store = PgVectorStore()
        a, b = resolve_spec(RAG, "a", "small"), resolve_spec(RAG, "b", "small")
        with Session(self.engine) as db:
            user = User(email="u@example.com", password_hash="x")
            db.add(user)
            db.flush()
            document = Document(
                owner_id=user.id,
                filename="f.txt",
                size_bytes=1,
                status=DocumentStatus.READY,
                text="t",
            )
            db.add(document)
            db.flush()
            for spec in (a, b):
                texts = ["penguins eat fish", "lava and magma"]
                dims = spec.embedding_dimensions
                store.add(db, document.id, spec, texts, [embed_text(t, dims) for t in texts])
            db.commit()

            hits = store.search(db, embed_text("penguins fish", 256), a, everything(), 5)
            other = store.search(db, embed_text("penguins fish", 384), b, everything(), 5)

            self.assertEqual(hits[0].chunk.text, "penguins eat fish")
            self.assertGreater(hits[0].score, hits[1].score)
            self.assertEqual(len(other), 2)

    def test_lexical_ranking_uses_the_text_search_index_and_matches_any_query_word(self):
        store = PgVectorStore()
        spec = resolve_spec(RAG, "a", "small")
        texts = [
            "Penguins live in Antarctica and eat fish.",
            "Volcanoes erupt molten lava from magma chambers.",
            "Invoice code QX7731 must be filed before the audit.",
        ]
        with Session(self.engine) as db:
            user = User(email="u@example.com", password_hash="x")
            db.add(user)
            db.flush()
            document = Document(
                owner_id=user.id,
                filename="f.txt",
                size_bytes=1,
                status=DocumentStatus.READY,
                text="t",
            )
            db.add(document)
            db.flush()
            store.add(db, document.id, spec, texts, [embed_text(t, 256) for t in texts])
            db.commit()

            question = store.search_text(
                db, "What is the code QX7731 for the audit?", spec, everything(), 5, "english"
            )
            none = store.search_text(db, "zzzz", spec, everything(), 5, "english")
            stop_words_only = store.search_text(db, "what is the", spec, everything(), 5, "english")
            index = db.execute(
                text("SELECT indexdef FROM pg_indexes WHERE indexname = 'ix_chunks_text_search'")
            ).scalar_one()

        self.assertEqual(question[0].chunk.text, texts[2])
        self.assertGreater(question[0].score, 0)
        self.assertEqual(none, [])
        self.assertEqual(stop_words_only, [])
        self.assertIn("to_tsvector('english'::regconfig, text)", index)

    def test_the_status_checks_see_the_schema_version_and_the_extension(self):
        from app.services import status_service

        database = status_service.database(self.engine)

        self.assertEqual(database.status, "ok")
        self.assertTrue(database.migrated)
        self.assertEqual(database.revision, database.head)
        self.assertIs(database.pgvector, True)


if __name__ == "__main__":
    unittest.main()
