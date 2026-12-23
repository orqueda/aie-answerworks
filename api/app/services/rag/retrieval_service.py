"""Retrieval for the API: pick the index, run the search, describe the hits."""

import uuid
from collections.abc import Sequence

from sqlalchemy.orm import Session

from app.core import tracing
from app.core.settings import RetrievalMode
from app.db.models import User
from app.schemas.rag import Citation, SearchRequest, SearchResponse
from app.services.rag import retriever
from app.services.rag.context import RagContext
from app.services.rag.retriever import SNIPPET_LENGTH, Hit


def citation(hit: Hit) -> Citation:
    chunk = hit.chunk
    return Citation(
        chunk_id=chunk.id,
        document_id=chunk.document_id,
        filename=hit.filename,
        chunk_index=chunk.chunk_index,
        text=chunk.text[:SNIPPET_LENGTH],
        score=None if hit.score is None else round(hit.score, 4),
        embedding_name=chunk.embedding_name,
        chunking_name=chunk.chunking_name,
        matched_by=list(hit.matched_by),
    )


def resolve_mode(ctx: RagContext, mode: RetrievalMode | None) -> RetrievalMode:
    """The requested retrieval mode, or the configured one."""
    return mode or ctx.settings.rag.retrieval.mode


def needs_vector(mode: RetrievalMode) -> bool:
    """Whether the question must be embedded (a purely lexical search does not)."""
    return mode != "lexical"


def embed_query(
    ctx: RagContext, query: str, embedding: str | None, chunking: str | None
) -> list[float]:
    """Vectorize a question. Needs no database, so it can run beside other work."""
    spec = ctx.spec(embedding, chunking)
    return retriever.embed_query(query, spec, ctx.embedder(spec))


def retrieve(
    db: Session,
    user: User,
    ctx: RagContext,
    query: str,
    embedding: str | None,
    chunking: str | None,
    corpus_ids: Sequence[uuid.UUID] | None = None,
    top_k: int | None = None,
    vector: list[float] | None = None,
    mode: RetrievalMode | None = None,
) -> list[Hit]:
    """Search the index; pass `vector` when the query was already embedded."""
    spec = ctx.spec(embedding, chunking)
    mode = resolve_mode(ctx, mode)
    rag = ctx.settings.rag
    with tracing.span(
        "rag.retrieve",
        **{
            "answerworks.embedding": spec.embedding_name,
            "answerworks.chunking": spec.chunking_name,
            "answerworks.mode": mode,
            "answerworks.top_k": top_k or rag.retrieval.top_k,
            "answerworks.corpora": len(corpus_ids) if corpus_ids else None,
        },
    ) as current:
        if mode == "lexical":
            hits = retriever.search_text(db, user, query, spec, ctx.store, rag, corpus_ids, top_k)
        else:
            if vector is None:
                vector = retriever.embed_query(query, spec, ctx.embedder(spec))
            if mode == "dense":
                hits = retriever.search_vector(
                    db, user, vector, spec, ctx.store, rag, corpus_ids, top_k
                )
            else:
                hits = retriever.search_hybrid(
                    db, user, query, vector, spec, ctx.store, rag, corpus_ids, top_k
                )
        current.set_attribute("answerworks.hits", len(hits))
        return hits


def search(db: Session, user: User, ctx: RagContext, body: SearchRequest) -> SearchResponse:
    spec = ctx.spec(body.embedding, body.chunking)
    mode = resolve_mode(ctx, body.mode)
    hits = retrieve(
        db,
        user,
        ctx,
        body.query,
        body.embedding,
        body.chunking,
        body.corpus_ids,
        body.top_k,
        mode=mode,
    )
    return SearchResponse(
        embedding_name=spec.embedding_name,
        chunking_name=spec.chunking_name,
        mode=mode,
        hits=[citation(hit) for hit in hits],
    )
