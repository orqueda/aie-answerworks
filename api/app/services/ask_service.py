"""One standalone question, optionally grounded in the user's documents. Nothing is stored."""

from collections.abc import Iterator

from sqlalchemy.orm import Session

from app.db.models import User
from app.schemas.ask import AskRequest, GroundedAskResponse
from app.schemas.rag import Citation
from app.services.llm import service
from app.services.llm.base import ChatMessage
from app.services.llm.registry import ResolvedModel
from app.services.rag import retrieval_service, retriever
from app.services.rag.context import RagContext


def ground(
    db: Session, user: User, request: AskRequest, rag: RagContext
) -> tuple[str, list[Citation]]:
    """The text to send the model and the passages it was built from."""
    if not request.use_rag:
        return request.question, []
    hits = retrieval_service.retrieve(
        db,
        user,
        rag,
        request.question,
        request.embedding,
        request.chunking,
        request.corpus_ids,
        mode=request.retrieval_mode,
    )
    citations = [retrieval_service.citation(hit) for hit in hits]
    question = retriever.grounded_question(request.question, hits) if hits else request.question
    return question, citations


def _forced(request: AskRequest) -> bool:
    return request.force_bad_first_response or request.force_bad


def answer(
    request: AskRequest, question: str, citations: list[Citation], resolved: ResolvedModel
) -> GroundedAskResponse:
    reply = service.complete_answer(
        [ChatMessage("user", question)], resolved, force_bad_first_response=_forced(request)
    )
    return GroundedAskResponse(**reply.model_dump(), citations=citations)


def stream(
    request: AskRequest, question: str, citations: list[Citation], resolved: ResolvedModel
) -> Iterator[str]:
    """Server-sent events as for a plain question; `done` also carries the citations."""
    events = service.stream_events(
        [ChatMessage("user", question)], resolved, force_bad_first_response=_forced(request)
    )
    for event_type, data in events:
        if event_type == "done":
            data = {**data, "citations": [c.model_dump(mode="json") for c in citations]}
        yield service.sse_event(event_type, data)
