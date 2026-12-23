"""Retrieval and the one rule for which documents a user may see.

A document is eligible for a user when it is ready and either
  - the user owns it, or
  - it belongs to a corpus that is public or that the user has been granted.
Every query that returns document content goes through `eligible_documents`, so revoking a grant
takes effect on the next request.
"""

import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from sqlalchemy import ColumnElement, Select, and_, or_, select
from sqlalchemy.orm import Session

from app.core import tracing
from app.core.settings import RagConfig
from app.db.models import Chunk, Corpus, CorpusAccess, Document, DocumentStatus, User
from app.services.rag.embeddings import Embedder
from app.services.rag.fusion import reciprocal_rank_fusion
from app.services.rag.index import IndexSpec
from app.services.rag.vector_store.base import SearchScope, VectorStore

SNIPPET_LENGTH = 400


def accessible_corpus_ids(user: User) -> ColumnElement[bool]:
    """Condition on `Corpus.id`: public corpora and the ones granted to `user`."""
    granted = select(CorpusAccess.corpus_id).where(CorpusAccess.user_id == user.id)
    return Corpus.id.in_(select(Corpus.id).where(or_(Corpus.is_public, Corpus.id.in_(granted))))


def _shared_corpora(user: User, corpus_ids: Sequence[uuid.UUID] | None) -> Select[Any]:
    shared = select(Corpus.id).where(accessible_corpus_ids(user))
    if corpus_ids is not None:
        shared = shared.where(Corpus.id.in_(list(corpus_ids)))
    return shared


def eligible_documents(
    user: User, corpus_ids: Sequence[uuid.UUID] | None = None
) -> ColumnElement[bool]:
    """Condition on `Document`; `corpus_ids` narrows the shared part (own documents stay)."""
    return and_(
        Document.status == DocumentStatus.READY,
        or_(
            Document.owner_id == user.id, Document.corpus_id.in_(_shared_corpora(user, corpus_ids))
        ),
    )


def search_scope(user: User, corpus_ids: Sequence[uuid.UUID] | None = None) -> SearchScope:
    """The access rule for one search, in the form the vector stores take."""
    return SearchScope(
        owner_id=user.id,
        documents=eligible_documents(user, corpus_ids),
        corpora=Corpus.id.in_(_shared_corpora(user, corpus_ids)),
    )


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    filename: str
    score: float | None  # None when the chunk is shown from history, not from a search
    matched_by: tuple[str, ...] = ()  # the rankings that returned it: "dense", "lexical"


def embed_query(query: str, spec: IndexSpec, embedder: Embedder) -> list[float]:
    """Vectorize `query` with the index's embedding model."""
    with tracing.span(
        "embed.query",
        **{
            "answerworks.provider": embedder.provider.name,
            "answerworks.model": spec.embedding_model,
        },
    ):
        [vector] = embedder.embed_queries([query])
    return vector


def search_vector(
    db: Session,
    user: User,
    vector: list[float],
    spec: IndexSpec,
    store: VectorStore,
    rag: RagConfig,
    corpus_ids: Sequence[uuid.UUID] | None = None,
    top_k: int | None = None,
) -> list[Hit]:
    """The best eligible chunks for an already computed query vector (dense ranking)."""
    limit = top_k or rag.retrieval.top_k
    with tracing.span(
        "vector.search",
        **{"db.system": db.get_bind().dialect.name, "answerworks.top_k": limit},
    ) as current:
        scored = store.search(db, vector, spec, search_scope(user, corpus_ids), limit)
        current.set_attribute("answerworks.rows", len(scored))
    return [
        Hit(s.chunk, s.chunk.document.filename, s.score, ("dense",))
        for s in scored
        if s.score >= rag.retrieval.min_score
    ]


def search_text(
    db: Session,
    user: User,
    query: str,
    spec: IndexSpec,
    store: VectorStore,
    rag: RagConfig,
    corpus_ids: Sequence[uuid.UUID] | None = None,
    top_k: int | None = None,
) -> list[Hit]:
    """The eligible chunks that best match the words of `query` (lexical ranking)."""
    limit = top_k or rag.retrieval.top_k
    with tracing.span(
        "text.search",
        **{"db.system": db.get_bind().dialect.name, "answerworks.top_k": limit},
    ) as current:
        scored = store.search_text(
            db,
            query,
            spec,
            search_scope(user, corpus_ids),
            limit,
            rag.retrieval.text_search_config,
        )
        current.set_attribute("answerworks.rows", len(scored))
    return [Hit(s.chunk, s.chunk.document.filename, s.score, ("lexical",)) for s in scored]


def search_hybrid(
    db: Session,
    user: User,
    query: str,
    vector: list[float],
    spec: IndexSpec,
    store: VectorStore,
    rag: RagConfig,
    corpus_ids: Sequence[uuid.UUID] | None = None,
    top_k: int | None = None,
) -> list[Hit]:
    """Run the dense and lexical rankings and merge them (reciprocal rank fusion).

    Each ranking contributes its `candidates` best chunks. The score of a merged hit is its fusion
    score, which only orders the results. `min_score` (a cosine threshold) filters the dense
    candidates before they are merged.
    """
    retrieval = rag.retrieval
    limit = top_k or retrieval.top_k
    depth = max(retrieval.candidates, limit)
    dense = search_vector(db, user, vector, spec, store, rag, corpus_ids, depth)
    lexical = search_text(db, user, query, spec, store, rag, corpus_ids, depth)
    by_id = {hit.chunk.id: hit for hit in [*dense, *lexical]}
    fusion = retrieval.fusion
    with tracing.span(
        "rag.fuse",
        **{"answerworks.dense": len(dense), "answerworks.lexical": len(lexical)},
    ) as current:
        merged = reciprocal_rank_fusion(
            [[h.chunk.id for h in dense], [h.chunk.id for h in lexical]],
            [fusion.dense_weight, fusion.lexical_weight],
            fusion.rrf_k,
        )[:limit]
        current.set_attribute("answerworks.rows", len(merged))
    dense_ids = {h.chunk.id for h in dense}
    lexical_ids = {h.chunk.id for h in lexical}
    return [
        Hit(
            by_id[chunk_id].chunk,
            by_id[chunk_id].filename,
            score,
            tuple(
                name
                for name, found in (("dense", dense_ids), ("lexical", lexical_ids))
                if chunk_id in found
            ),
        )
        for chunk_id, score in merged
    ]


def cited(db: Session, user: User, chunk_ids: Sequence[str]) -> list[Hit]:
    """The chunks behind an earlier answer that the user can still see, in the original order."""
    ids = []
    for value in chunk_ids:
        try:
            ids.append(uuid.UUID(value))
        except ValueError:
            continue
    if not ids:
        return []
    query = (
        select(Chunk)
        .join(Document, Document.id == Chunk.document_id)
        .where(Chunk.id.in_(ids), eligible_documents(user))
    )
    found = {chunk.id: chunk for chunk in db.scalars(query)}
    return [Hit(found[i], found[i].document.filename, None) for i in ids if i in found]


def build_context(hits: list[Hit]) -> str:
    """The numbered excerpts that are placed in front of the question."""
    return "\n\n".join(f"[{n}] ({hit.filename})\n{hit.chunk.text}" for n, hit in enumerate(hits, 1))


def grounded_question(question: str, hits: list[Hit]) -> str:
    return (
        "Answer the question using the numbered excerpts below. Cite the excerpts you rely on "
        "as [1], [2], ... If they do not contain the answer, say so.\n\n"
        f"Excerpts:\n{build_context(hits)}\n\nQuestion: {question}"
    )
