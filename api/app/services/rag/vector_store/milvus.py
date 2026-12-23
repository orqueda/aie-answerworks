"""Chunk vectors in a Milvus server, with PostgreSQL as the system of record.

Every chunk is still written to the `chunks` table (text, metadata and vector), so the Milvus
collections are an index that can be rebuilt (`python -m scripts.milvus_sync`). Searches ask Milvus
for chunk ids and scores, then load the chunk rows from PostgreSQL and keep only the ones the
access rule still allows, so a chunk that is gone or no longer readable never comes back.

One collection holds the chunks of one index (embedding model and splitter, see `IndexSpec`):
a dense vector, a sparse vector that Milvus computes from the text with BM25 for keyword search,
and the owner, corpus and document ids used to filter by who may read what.
"""

import hashlib
import json
import logging
import uuid
from collections.abc import Callable, Sequence
from functools import partial
from typing import Any

from pymilvus import DataType, Function, FunctionType, MilvusClient
from pymilvus.exceptions import MilvusException
from sqlalchemy import event, select
from sqlalchemy.orm import Session

from app.db.models import Chunk, Corpus, Document
from app.services.rag.errors import RagError
from app.services.rag.index import IndexSpec
from app.services.rag.text_search import query_terms
from app.services.rag.vector_store.base import ScoredChunk, SearchScope
from app.services.rag.vector_store.pgvector import PgVectorStore, chunk_rows, index_conditions

logger = logging.getLogger(__name__)

UNAVAILABLE = "The vector store is not available right now."
MAX_TEXT_CHARS = 16000  # the text field is for keyword search; longer chunks are cut there only
INSERT_BATCH = 500
DELETE_BATCH = 1000
SYNC_BATCH = 500
PENDING = "milvus_deletes"  # key in Session.info: (store, chunk ids) to remove after the commit


def collection_name(prefix: str, spec: IndexSpec) -> str:
    """One collection per index identity (names are labels and do not count)."""
    identity = json.dumps(spec.match_fields(), sort_keys=True)
    return f"{prefix}_{hashlib.sha256(identity.encode()).hexdigest()[:16]}"


def access_filter(owner_id: uuid.UUID, corpus_ids: Sequence[uuid.UUID]) -> str:
    """The Milvus filter for: owned by the user, or in one of the readable corpora.

    Only UUIDs are put into the expression, so nothing a user typed reaches it.
    """
    parts = [f'owner_id == "{owner_id}"']
    if corpus_ids:
        parts.append("corpus_id in [" + ", ".join(f'"{i}"' for i in corpus_ids) + "]")
    return " or ".join(parts)


class MilvusStore(PgVectorStore):
    """`has_index` and the chunk rows come from PostgreSQL (see `PgVectorStore`).

    Milvus is not part of the PostgreSQL transaction, so the two are kept consistent this way:
    new vectors are inserted before the commit (a failure then leaves unused vectors in Milvus,
    which searches ignore), and vectors of deleted chunks are removed after the commit (a
    rollback then loses nothing). `python -m scripts.milvus_sync --prune` clears leftovers.
    """

    def __init__(self, connect: Callable[[], MilvusClient], prefix: str, analyzer: str) -> None:
        self._connect = connect
        self._client: MilvusClient | None = None
        self.prefix = prefix
        self.analyzer = analyzer
        self._ready: set[str] = set()

    @property
    def client(self) -> MilvusClient:
        """Connected on first use, so the API starts and answers other requests without Milvus."""
        if self._client is None:
            self._client = self._connect()
        return self._client

    # --- plumbing ---------------------------------------------------------------------------

    def _call[T](self, operation: Callable[[], T]) -> T:
        try:
            return operation()
        except MilvusException as exc:  # never leak server details to the client
            logger.error("Milvus request failed: %s", exc)
            raise RagError(503, UNAVAILABLE) from exc

    def health_check(self) -> bool:
        """Whether the server answers."""
        try:
            self.client.list_collections()
        except Exception:
            return False
        return True

    def _create(self, name: str, dimensions: int) -> None:
        schema = self.client.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=36)
        schema.add_field("dense", DataType.FLOAT_VECTOR, dim=dimensions)
        schema.add_field(
            "text",
            DataType.VARCHAR,
            max_length=MAX_TEXT_CHARS * 4,
            enable_analyzer=True,
            analyzer_params={"type": self.analyzer},
        )
        schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)
        for field in ("owner_id", "corpus_id", "document_id"):  # empty string when there is none
            schema.add_field(field, DataType.VARCHAR, max_length=36)
        schema.add_function(
            Function(
                name="bm25",
                input_field_names=["text"],
                output_field_names=["sparse"],
                function_type=FunctionType.BM25,
            )
        )
        index = self.client.prepare_index_params()
        index.add_index("dense", index_type="AUTOINDEX", metric_type="COSINE")
        index.add_index("sparse", index_type="SPARSE_INVERTED_INDEX", metric_type="BM25")
        # Strong: a search right after an upload sees the new chunks.
        self.client.create_collection(
            name, schema=schema, index_params=index, consistency_level="Strong"
        )

    def _ensure(self, spec: IndexSpec) -> str:
        """The collection for `spec`, created and loaded the first time it is needed."""
        name = collection_name(self.prefix, spec)
        if name not in self._ready:
            if not self.client.has_collection(name):
                self._create(name, spec.embedding_dimensions)
            self.client.load_collection(name)
            self._ready.add(name)
        return name

    def _existing(self, spec: IndexSpec) -> str | None:
        """The collection for `spec` if documents were ever indexed with it."""
        name = collection_name(self.prefix, spec)
        if name in self._ready or self.client.has_collection(name):
            return self._ensure(spec)
        return None

    # --- VectorStore ------------------------------------------------------------------------

    def add(
        self,
        db: Session,
        document_id: uuid.UUID,
        spec: IndexSpec,
        texts: list[str],
        vectors: list[list[float]],
    ) -> None:
        document = db.get(Document, document_id)
        if document is None:
            raise RagError(404, "Document not found.")
        chunks = chunk_rows(document_id, spec, texts, vectors)
        db.add_all(chunks)
        owner, corpus = str(document.owner_id or ""), str(document.corpus_id or "")
        rows: list[dict[str, Any]] = [
            {
                "id": str(chunk.id),
                "dense": vector,
                "text": text[:MAX_TEXT_CHARS],
                "owner_id": owner,
                "corpus_id": corpus,
                "document_id": str(document_id),
            }
            for chunk, text, vector in zip(chunks, texts, vectors, strict=True)
        ]

        def insert() -> None:
            name = self._ensure(spec)
            for start in range(0, len(rows), INSERT_BATCH):
                self.client.insert(name, rows[start : start + INSERT_BATCH])

        self._call(insert)

    def delete(self, db: Session, document_id: uuid.UUID, spec: IndexSpec | None = None) -> None:
        conditions = [Chunk.document_id == document_id, *(index_conditions(spec) if spec else [])]
        ids = [str(chunk_id) for chunk_id in db.scalars(select(Chunk.id).where(*conditions))]
        super().delete(db, document_id, spec)

        if ids:
            db.info.setdefault(PENDING, []).append((self, ids))

    def purge_document(self, document_id: uuid.UUID) -> None:
        def remove() -> None:
            for name in self._collections():
                self.client.delete(name, filter=f'document_id == "{document_id}"')

        self._best_effort(remove)

    def _collections(self) -> list[str]:
        return [n for n in self.client.list_collections() if n.startswith(self.prefix + "_")]

    def _best_effort(self, operation: Callable[[], None]) -> None:
        try:
            operation()
        except (
            Exception
        ) as exc:  # the data is already gone from PostgreSQL; do not fail the request
            logger.error("Could not clean up Milvus: %s", exc)

    def remove_chunks(self, ids: list[str]) -> None:
        """Delete vectors by chunk id from every collection of this store (after a commit)."""

        def remove() -> None:
            for name in self._collections():
                for start in range(0, len(ids), DELETE_BATCH):
                    quoted = ", ".join(f'"{i}"' for i in ids[start : start + DELETE_BATCH])
                    self.client.delete(name, filter=f"id in [{quoted}]")

        self._best_effort(remove)

    def sync(self, db: Session) -> dict[str, int]:
        """Copy every chunk from PostgreSQL into Milvus (insert or replace); rows per collection."""
        counts: dict[str, int] = {}
        last: uuid.UUID | None = None
        while True:
            query = (
                select(Chunk, Document.owner_id, Document.corpus_id)
                .join(Document, Document.id == Chunk.document_id)
                .order_by(Chunk.id)
                .limit(SYNC_BATCH)
            )
            if last is not None:
                query = query.where(Chunk.id > last)
            batch = db.execute(query).all()
            if not batch:
                return counts
            last = batch[-1][0].id
            by_collection: dict[str, list[dict[str, Any]]] = {}
            for chunk, owner, corpus in batch:
                name = self._call(partial(self._ensure, IndexSpec.from_chunk(chunk)))
                by_collection.setdefault(name, []).append(
                    {
                        "id": str(chunk.id),
                        "dense": list(chunk.embedding),
                        "text": chunk.text[:MAX_TEXT_CHARS],
                        "owner_id": str(owner or ""),
                        "corpus_id": str(corpus or ""),
                        "document_id": str(chunk.document_id),
                    }
                )
            for name, rows in by_collection.items():
                self._call(partial(self.client.upsert, name, rows))
                counts[name] = counts.get(name, 0) + len(rows)

    def prune(self, db: Session) -> int:
        """Delete vectors whose chunk no longer exists in PostgreSQL; returns how many."""

        def orphans() -> list[tuple[str, list[str]]]:
            found = []
            for name in self._collections():
                lost: list[str] = []
                iterator = self.client.query_iterator(name, batch_size=1000, output_fields=["id"])
                try:
                    while page := iterator.next():
                        ids = [row["id"] for row in page]
                        known = db.scalars(
                            select(Chunk.id).where(Chunk.id.in_([uuid.UUID(i) for i in ids]))
                        )
                        present = {str(i) for i in known}
                        lost.extend(i for i in ids if i not in present)
                finally:
                    iterator.close()
                found.append((name, lost))
            return found

        removed = 0
        for name, ids in self._call(orphans):
            for start in range(0, len(ids), DELETE_BATCH):
                quoted = ", ".join(f'"{i}"' for i in ids[start : start + DELETE_BATCH])
                self._call(partial(self.client.delete, name, filter=f"id in [{quoted}]"))
            removed += len(ids)
        return removed

    def _corpus_ids(self, db: Session, scope: SearchScope) -> list[uuid.UUID]:
        return list(db.scalars(select(Corpus.id).where(scope.corpora)))

    def _load(
        self, db: Session, found: list[tuple[uuid.UUID, float]], scope: SearchScope
    ) -> list[ScoredChunk]:
        """The chunk rows for the ids Milvus returned, best first, minus any the rule rejects."""
        if not found:
            return []
        query = (
            select(Chunk)
            .join(Document, Document.id == Chunk.document_id)
            .where(Chunk.id.in_([chunk_id for chunk_id, _ in found]), scope.documents)
        )
        chunks = {chunk.id: chunk for chunk in db.scalars(query)}
        return [ScoredChunk(chunks[i], score) for i, score in found if i in chunks]

    def _search(
        self,
        db: Session,
        spec: IndexSpec,
        scope: SearchScope,
        top_k: int,
        data: list[Any],
        field: str,
        metric: str,
    ) -> list[ScoredChunk]:
        filter_ = access_filter(scope.owner_id, self._corpus_ids(db, scope))

        def run() -> list[tuple[uuid.UUID, float]]:
            name = self._existing(spec)
            if name is None:
                return []
            result = self.client.search(
                name,
                data=data,
                anns_field=field,
                limit=top_k,
                filter=filter_,
                output_fields=["id"],
                search_params={"metric_type": metric},
            )
            return [(uuid.UUID(hit["id"]), float(hit["distance"])) for hit in result[0]]

        return self._load(db, self._call(run), scope)

    def search(
        self, db: Session, vector: list[float], spec: IndexSpec, scope: SearchScope, top_k: int
    ) -> list[ScoredChunk]:
        return self._search(db, spec, scope, top_k, [vector], "dense", "COSINE")

    def search_text(
        self,
        db: Session,
        query: str,
        spec: IndexSpec,
        scope: SearchScope,
        top_k: int,
        text_search_config: str,
    ) -> list[ScoredChunk]:
        if not query_terms(query):
            return []
        return self._search(db, spec, scope, top_k, [query], "sparse", "BM25")


def _remove_after_commit(session: Session) -> None:
    for store, ids in session.info.pop(PENDING, []):
        store.remove_chunks(ids)


def _forget_after_rollback(session: Session) -> None:
    session.info.pop(PENDING, None)


event.listen(Session, "after_commit", _remove_after_commit)
event.listen(Session, "after_rollback", _forget_after_rollback)
