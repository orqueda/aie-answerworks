"""Dataset format: a folder with a card, the questions and the source documents.

    <dataset>/dataset.json     card: id, title, source, license, labeling notes
    <dataset>/questions.jsonl  one question per line, with its supporting evidence
    <dataset>/documents/       the files that get uploaded and indexed

Evidence is stored as text from the source, not as chunk ids, so the same labels work for every
chunking strategy and embedding model (see `overlap`).
"""

import hashlib
import json
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Evidence(_Strict):
    """A passage of one source document that supports the answer."""

    document: str = Field(min_length=1)  # file name inside documents/
    text: str = Field(min_length=1)  # the quote or page text


class Question(_Strict):
    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    slice: str = "general"
    answerable: bool = True
    reference_answer: str = ""
    evidence: list[Evidence] = []

    @model_validator(mode="after")
    def evidence_matches_answerable(self) -> Self:
        if self.answerable and not self.evidence:
            raise ValueError(f"{self.id}: an answerable question needs evidence")
        if not self.answerable and self.evidence:
            raise ValueError(f"{self.id}: an unanswerable question has no evidence")
        return self


class Card(_Strict):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    title: str
    source: str = ""
    license: str = ""
    labeling: str = ""
    notes: str = ""


class Dataset(_Strict):
    card: Card
    questions: list[Question]
    documents: dict[str, bytes]
    version: str  # hash of the questions and documents

    @property
    def retrieval_questions(self) -> list[Question]:
        """Questions that have evidence, the ones retrieval metrics apply to."""
        return [q for q in self.questions if q.answerable]


def fingerprint(questions_text: str, documents: dict[str, bytes]) -> str:
    digest = hashlib.sha256(questions_text.encode())
    for name in sorted(documents):
        digest.update(name.encode())
        digest.update(hashlib.sha256(documents[name]).digest())
    return digest.hexdigest()[:16]


def load(path: Path) -> Dataset:
    """Read and check a dataset folder."""
    card = Card.model_validate_json((path / "dataset.json").read_text())
    questions_text = (path / "questions.jsonl").read_text()
    questions = [Question.model_validate_json(line) for line in questions_text.splitlines() if line]
    documents = {
        f.name: f.read_bytes() for f in sorted((path / "documents").iterdir()) if f.is_file()
    }
    ids = [q.id for q in questions]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate question ids")
    for question in questions:
        for item in question.evidence:
            if item.document not in documents:
                raise ValueError(f"{question.id}: unknown document {item.document!r}")
    return Dataset(
        card=card,
        questions=questions,
        documents=documents,
        version=fingerprint(questions_text, documents),
    )


def write(path: Path, card: Card, questions: list[Question], documents: dict[str, bytes]) -> None:
    """Write a dataset folder (used by the source converters and the tests)."""
    (path / "documents").mkdir(parents=True, exist_ok=True)
    for name, data in documents.items():
        (path / "documents" / name).write_bytes(data)
    (path / "dataset.json").write_text(card.model_dump_json(indent=2) + "\n")
    lines = [json.dumps(q.model_dump(), ensure_ascii=False) for q in questions]
    (path / "questions.jsonl").write_text("\n".join(lines) + "\n")
