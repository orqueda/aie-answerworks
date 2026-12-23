from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.core.permissions import active_user
from app.db.models import User
from app.db.session import get_session
from app.schemas.ask import AskRequest, GroundedAskResponse, ModelsResponse
from app.services import ask_service
from app.services.llm.errors import LLMServiceError
from app.services.llm.registry import ProviderRegistry, get_registry
from app.services.rag.context import RagContext, get_rag_context
from app.services.rag.errors import RagError

router = APIRouter()
SignedIn = [Depends(active_user)]
Registry = Annotated[ProviderRegistry, Depends(get_registry)]


@router.get("/models", response_model=ModelsResponse, dependencies=SignedIn)
def models(registry: Registry) -> ModelsResponse:
    default = registry.default_model()
    return ModelsResponse(
        default_provider=default.provider if default else None,
        default_model=default.id if default else None,
        models=registry.models(),
    )


@router.get("/ask", include_in_schema=False)
def ask_requires_post() -> None:
    raise HTTPException(
        status_code=405,
        detail=(
            "/ask accepts POST requests with a JSON body. "
            "Use the chat app or open /docs to submit a question."
        ),
        headers={"Allow": "POST"},
    )


@router.post("/ask", response_model=GroundedAskResponse)
def ask(
    request: AskRequest,
    registry: Registry,
    db: Annotated[Session, Depends(get_session)],
    user: Annotated[User, Depends(active_user)],
    rag: Annotated[RagContext, Depends(get_rag_context)],
) -> GroundedAskResponse | StreamingResponse:
    """Ask one question; nothing is stored. With `use_rag` the answer is grounded in passages
    from your documents and the corpora you can read, and the passages come back as `citations`.
    """
    try:
        resolved = registry.resolve(request.provider, request.model)
        question, citations = ask_service.ground(db, user, request, rag)
        if request.stream:
            return StreamingResponse(
                ask_service.stream(request, question, citations, resolved),
                media_type="text/event-stream",
            )
        return ask_service.answer(request, question, citations, resolved)
    except (LLMServiceError, RagError) as exc:
        raise HTTPException(exc.status_code, exc.detail) from exc
