import uuid

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictStr, field_validator

from app.core.settings import RetrievalMode
from app.schemas.rag import Citation


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: StrictStr = Field(min_length=1)
    # Both optional: omitted -> the default provider's default model.
    provider: StrictStr | None = None
    model: StrictStr | None = None
    stream: StrictBool = False
    force_bad_first_response: StrictBool = False
    force_bad: StrictBool = False
    # Retrieval-augmented answer: passages from your documents and the corpora you can read.
    # Nothing is stored; the options mean the same as on POST /chat.
    use_rag: StrictBool = False
    corpus_ids: list[uuid.UUID] | None = None
    embedding: StrictStr | None = None
    chunking: StrictStr | None = None
    retrieval_mode: RetrievalMode | None = None

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, question: str) -> str:
        question = question.strip()
        if not question:
            raise ValueError("question must not be blank")
        return question


class ModelOutput(BaseModel):
    answer: StrictStr = Field(min_length=1)

    @field_validator("answer")
    @classmethod
    def answer_must_not_be_blank(cls, answer: str) -> str:
        answer = answer.strip()
        if not answer:
            raise ValueError("answer must not be blank")
        return answer


class AskResponse(BaseModel):
    answer: str
    provider: str
    model: str
    tokens_used: int
    latency_ms: int
    cost_usd: float | None  # null when the model has no pricing configured


class GroundedAskResponse(AskResponse):
    citations: list[Citation] = []  # the passages the answer was grounded in (use_rag only)


class ModelInfo(BaseModel):
    provider: str
    id: str
    label: str


class ModelsResponse(BaseModel):
    default_provider: str | None
    default_model: str | None
    models: list[ModelInfo]
