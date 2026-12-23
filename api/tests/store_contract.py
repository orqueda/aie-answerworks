"""Behaviour every vector store must have, run against each implementation.

`StoreContract` needs `make_store()` and an engine with the schema; see
`tests/unit/test_vector_store_contract.py`. Users, corpora and grants are real rows, and access is
decided by `retriever.search_scope`, the same code the API uses.
"""

import random
import uuid
from collections.abc import Callable

from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.db.base import Base
from app.db.models import Corpus, CorpusAccess, Document, DocumentStatus, User
from app.services.llm.providers.fake import embed_text
from app.services.rag.retriever import search_scope
from app.services.rag.vector_store.base import VectorStore
from tests.unit.test_rag_core import RAG, resolve_spec


def new_session() -> Session:
    engine = create_engine("sqlite://", poolclass=StaticPool)
    Base.metadata.create_all(engine)
    return Session(engine)


class StoreHelpers:
    """Mixin for TestCase subclasses: a database, a store, and ways to fill and query them."""

    make_store: Callable[[], VectorStore]

    def setUp(self):
        super().setUp()
        self.db = new_session()
        self.addCleanup(self.db.close)
        self.store = self.make_store()
        self.spec = resolve_spec(RAG, "a", "small")
        self.spec_b = resolve_spec(RAG, "b", "small")

    # --- helpers ----------------------------------------------------------------------------

    def user(self, name: str) -> User:
        user = User(email=f"{name}@example.com", password_hash="x")
        self.db.add(user)
        self.db.flush()
        return user

    def corpus(self, name: str, public: bool = False, readers: tuple[User, ...] = ()) -> Corpus:
        corpus = Corpus(name=name, description="", source_config={}, is_public=public)
        self.db.add(corpus)
        self.db.flush()
        for reader in readers:
            self.db.add(CorpusAccess(corpus_id=corpus.id, user_id=reader.id))
        return corpus

    def document(self, owner: User | None = None, corpus: Corpus | None = None) -> Document:
        document = Document(
            owner_id=owner.id if owner else None,
            corpus_id=corpus.id if corpus else None,
            filename="f.txt",
            size_bytes=1,
            status=DocumentStatus.READY,
            text="t",
        )
        self.db.add(document)
        self.db.flush()
        return document

    def index(self, document: Document, texts: list[str], spec=None) -> None:
        spec = spec or self.spec
        vectors = [embed_text(t, spec.embedding_dimensions) for t in texts]
        self.store.add(self.db, document.id, spec, texts, vectors)
        self.db.commit()

    def dense(self, user: User, question: str, spec=None, top_k: int = 10, corpus_ids=None):
        spec = spec or self.spec
        vector = embed_text(question, spec.embedding_dimensions)
        scope = search_scope(user, corpus_ids)
        return self.store.search(self.db, vector, spec, scope, top_k)

    def text(self, user: User, question: str, spec=None, top_k: int = 10, corpus_ids=None):
        scope = search_scope(user, corpus_ids)
        return self.store.search_text(self.db, question, spec or self.spec, scope, top_k, "english")


class StoreContract(StoreHelpers):
    """Mixin: the behaviour every vector store must have."""

    def test_dense_search_ranks_by_similarity_and_chunks_record_their_index(self):
        alice = self.user("alice")
        self.index(self.document(alice), ["penguins eat fish", "lava and magma", "fish and chips"])

        hits = self.dense(alice, "penguins fish", top_k=2)

        self.assertEqual([h.chunk.text for h in hits], ["penguins eat fish", "fish and chips"])
        self.assertGreater(hits[0].score, hits[1].score)
        chunk = hits[0].chunk
        self.assertEqual(
            (chunk.embedding_name, chunk.embedding_model, chunk.embedding_dimensions),
            ("a", "model-a", 256),
        )
        self.assertEqual(
            (chunk.chunking_name, chunk.chunking_method, chunk.chunk_size, chunk.chunk_overlap),
            ("small", "recursive", 100, 10),
        )

    def test_text_search_finds_the_words_and_ranks_rarer_matches_first(self):
        alice = self.user("alice")
        self.index(
            self.document(alice),
            ["invoice code QX7731 filed", "the plan covers many things", "lava and magma"],
        )

        hits = self.text(alice, "what is the invoice code QX7731")

        self.assertEqual(hits[0].chunk.text, "invoice code QX7731 filed")
        self.assertNotIn("lava and magma", [h.chunk.text for h in hits])
        self.assertGreater(hits[0].score, 0)
        self.assertEqual(self.text(alice, "zzzz"), [])
        self.assertEqual(self.text(alice, "?!"), [])

    def test_search_only_compares_chunks_of_the_same_index(self):
        alice = self.user("alice")
        document = self.document(alice)
        self.index(document, ["penguins eat fish"])
        self.index(document, ["penguins eat fish", "lava"], spec=self.spec_b)

        in_a = self.dense(alice, "penguins")
        in_b = self.dense(alice, "penguins", spec=self.spec_b)
        in_other = self.dense(alice, "penguins", spec=resolve_spec(RAG, "a", "big"))
        text_b = self.text(alice, "penguins", spec=self.spec_b)

        self.assertEqual((len(in_a), len(in_b), len(in_other), len(text_b)), (1, 2, 0, 1))
        self.assertTrue(self.store.has_index(self.db, document.id, self.spec))
        self.assertFalse(self.store.has_index(self.db, document.id, resolve_spec(RAG, "a", "big")))

    def test_delete_removes_one_index_or_all(self):
        alice = self.user("alice")
        document = self.document(alice)
        self.index(document, ["one penguins"])
        self.index(document, ["two penguins"], spec=self.spec_b)

        self.store.delete(self.db, document.id, self.spec)
        self.db.commit()
        remaining = self.dense(alice, "two", spec=self.spec_b)
        gone = self.dense(alice, "one", spec=self.spec)
        gone_text = self.text(alice, "one penguins", spec=self.spec)
        self.store.delete(self.db, document.id)
        self.db.commit()
        nothing = self.dense(alice, "two", spec=self.spec_b)
        nothing_text = self.text(alice, "two penguins", spec=self.spec_b)

        self.assertEqual((len(remaining), len(gone), len(gone_text)), (1, 0, 0))
        self.assertEqual((len(nothing), len(nothing_text)), (0, 0))

    def test_users_only_get_their_own_and_readable_shared_chunks(self):
        alice, bob, carol = self.user("alice"), self.user("bob"), self.user("carol")
        public = self.corpus("public", public=True)
        granted = self.corpus("granted", readers=(bob,))
        private = self.corpus("private")
        for name, owner, corpus in (
            ("alice", alice, None),
            ("bob", bob, None),
            ("public", None, public),
            ("granted", None, granted),
            ("private", None, private),
        ):
            self.index(self.document(owner, corpus), [f"shared penguins {name}"])

        def seen(user, search):
            return {h.chunk.text.rsplit(" ", 1)[1] for h in search(user, "shared penguins")}

        for search in (self.dense, self.text):
            with self.subTest(search=search.__name__):
                self.assertEqual(seen(alice, search), {"alice", "public"})
                self.assertEqual(seen(bob, search), {"bob", "public", "granted"})
                self.assertEqual(seen(carol, search), {"public"})

    def test_a_revoked_grant_applies_to_the_next_search(self):
        bob = self.user("bob")
        corpus = self.corpus("granted", readers=(bob,))
        self.index(self.document(None, corpus), ["shared penguins"])
        before = (len(self.dense(bob, "penguins")), len(self.text(bob, "penguins")))

        self.db.query(CorpusAccess).delete()
        self.db.commit()
        after = (len(self.dense(bob, "penguins")), len(self.text(bob, "penguins")))

        self.assertEqual((before, after), ((1, 1), (0, 0)))

    def test_the_corpus_filter_narrows_the_shared_part_but_keeps_own_documents(self):
        alice = self.user("alice")
        one, two = self.corpus("one", public=True), self.corpus("two", public=True)
        self.index(self.document(None, one), ["penguins one"])
        self.index(self.document(None, two), ["penguins two"])
        self.index(self.document(alice), ["penguins mine"])

        def texts(corpus_ids):
            return {h.chunk.text for h in self.dense(alice, "penguins", corpus_ids=corpus_ids)}

        self.assertEqual(texts(None), {"penguins one", "penguins two", "penguins mine"})
        self.assertEqual(texts([two.id]), {"penguins two", "penguins mine"})
        self.assertEqual(texts([]), {"penguins mine"})

    def test_documents_that_are_not_ready_are_not_returned(self):
        alice = self.user("alice")
        document = self.document(alice)
        self.index(document, ["penguins eat fish"])
        document.status = DocumentStatus.FAILED
        self.db.commit()

        self.assertEqual(self.dense(alice, "penguins"), [])
        self.assertEqual(self.text(alice, "penguins"), [])

    def test_random_grants_never_leak_or_hide_a_chunk(self):
        """Compare every search with an independent statement of the access rule."""
        rng = random.Random(7)
        users = [self.user(f"u{i}") for i in range(5)]
        corpora = [
            self.corpus(f"c{i}", public=rng.random() < 0.3, readers=tuple(rng.sample(users, 2)))
            for i in range(4)
        ]
        owners: dict[str, uuid.UUID | None] = {}
        for n in range(24):
            personal = rng.random() < 0.5  # a document has an owner or a corpus, never both
            owner = rng.choice(users) if personal else None
            corpus = None if personal else rng.choice(corpora)
            document = self.document(owner, corpus)
            self.index(document, [f"penguins note {n}"])
            owners[f"penguins note {n}"] = document.id
        by_id = {d.id: d for d in self.db.query(Document)}
        grants = {(g.corpus_id, g.user_id) for g in self.db.query(CorpusAccess)}
        public = {c.id for c in corpora if c.is_public}

        def allowed(user: User, document: Document, narrowed) -> bool:
            readable = document.corpus_id is not None and (
                document.corpus_id in public or (document.corpus_id, user.id) in grants
            )
            if narrowed is not None:
                readable = readable and document.corpus_id in narrowed
            return document.owner_id == user.id or readable

        for user in users:
            for narrowed in (None, [corpora[0].id, corpora[1].id], []):
                expected = {
                    text
                    for text, document_id in owners.items()
                    if allowed(user, by_id[document_id], narrowed)
                }
                for search in (self.dense, self.text):
                    got = {
                        h.chunk.text
                        for h in search(user, "penguins note", top_k=100, corpus_ids=narrowed)
                    }
                    self.assertEqual(got, expected, (user.email, narrowed, search.__name__))
