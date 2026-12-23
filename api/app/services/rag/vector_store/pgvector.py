"""Chunks and vectors in the `chunks` table (pgvector on PostgreSQL).

On PostgreSQL the ranking runs in the database with the cosine distance operator. Other databases
(the SQLite used by unit tests) store the vector as JSON and rank in Python; results are the same.
Distances are only taken between vectors of the same length because each query filters on the
index description first.
"""

import math
import uuid
from typing import Any

from sqlalchemy import ColumnElement, delete, func, literal_column, select
from sqlalchemy.orm import Session

from app.db.models import Chunk, Document
from app.services.rag.index import IndexSpec
from app.services.rag.text_search import STOP_WORDS, keyword_scores, query_terms
from app.services.rag.vector_store.base import ScoredChunk, SearchScope, VectorStore


def index_conditions(spec: IndexSpec) -> list[ColumnElement[bool]]:
    """Conditions on `Chunk` that select the chunks of one index."""
    return [getattr(Chunk, name) == value for name, value in spec.match_fields().items()]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b, strict=True)) / norm if norm else 0.0


def chunk_rows(
    document_id: uuid.UUID, spec: IndexSpec, texts: list[str], vectors: list[list[float]]
) -> list[Chunk]:
    """The `chunks` rows for one document and index, with their ids already chosen."""
    return [
        Chunk(
            id=uuid.uuid4(),
            document_id=document_id,
            chunk_index=index,
            text=text,
            embedding=vector,
            **spec.chunk_fields(),
        )
        for index, (text, vector) in enumerate(zip(texts, vectors, strict=True))
    ]


class PgVectorStore(VectorStore):
    def add(
        self,
        db: Session,
        document_id: uuid.UUID,
        spec: IndexSpec,
        texts: list[str],
        vectors: list[list[float]],
    ) -> None:
        db.add_all(chunk_rows(document_id, spec, texts, vectors))

    def delete(self, db: Session, document_id: uuid.UUID, spec: IndexSpec | None = None) -> None:
        conditions = [Chunk.document_id == document_id, *(index_conditions(spec) if spec else [])]
        db.execute(delete(Chunk).where(*conditions))

    def has_index(self, db: Session, document_id: uuid.UUID, spec: IndexSpec) -> bool:
        query = (
            select(Chunk.id)
            .where(Chunk.document_id == document_id, *index_conditions(spec))
            .limit(1)
        )
        return db.scalar(query) is not None

    def search(
        self,
        db: Session,
        vector: list[float],
        spec: IndexSpec,
        scope: SearchScope,
        top_k: int,
    ) -> list[ScoredChunk]:
        query = select(Chunk).join(Document, Document.id == Chunk.document_id)
        query = query.where(*index_conditions(spec), scope.documents)
        if db.get_bind().dialect.name == "postgresql":  # pragma: no cover (see test_pgvector_store)
            distance = Chunk.embedding.cosine_distance(vector)
            rows = db.execute(
                query.add_columns(distance.label("distance")).order_by(distance).limit(top_k)
            )
            return [ScoredChunk(chunk, 1.0 - float(distance)) for chunk, distance in rows]
        scored = [ScoredChunk(c, cosine_similarity(vector, c.embedding)) for c in db.scalars(query)]
        scored.sort(key=lambda hit: (-hit.score, str(hit.chunk.id)))
        return scored[:top_k]

    def search_text(
        self,
        db: Session,
        query: str,
        spec: IndexSpec,
        scope: SearchScope,
        top_k: int,
        text_search_config: str,
    ) -> list[ScoredChunk]:
        terms = [t for t in query_terms(query) if t not in STOP_WORDS] or query_terms(query)
        if not terms:
            return []
        base = select(Chunk).join(Document, Document.id == Chunk.document_id)
        base = base.where(*index_conditions(spec), scope.documents)
        if db.get_bind().dialect.name == "postgresql":  # pragma: no cover (see test_pgvector_store)
            # The configuration name is checked by the settings model (letters and underscores).
            config: ColumnElement[Any] = literal_column(f"'{text_search_config}'::regconfig")
            vector = func.to_tsvector(config, Chunk.text)
            # Any query word may match, so a natural-language question still finds passages;
            # passages with more matching words rank higher. Words are made of letters, digits and
            # underscores, and quoted for to_tsquery.
            tsquery = func.to_tsquery(config, " | ".join(f"'{t}'" for t in terms))
            rank = func.ts_rank_cd(vector, tsquery, 1)
            rows = db.execute(
                base.add_columns(rank.label("rank"))
                .where(vector.op("@@")(tsquery))
                .order_by(rank.desc(), Chunk.id)
                .limit(top_k)
            )
            return [ScoredChunk(chunk, float(rank)) for chunk, rank in rows]
        chunks = list(db.scalars(base))
        scores = keyword_scores(query, [c.text for c in chunks])
        ranked = [ScoredChunk(c, s) for c, s in zip(chunks, scores, strict=True) if s > 0]
        ranked.sort(key=lambda hit: (-hit.score, str(hit.chunk.id)))
        return ranked[:top_k]
