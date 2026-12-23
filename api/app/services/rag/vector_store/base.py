"""Where chunk vectors live. The rest of the code depends only on this interface."""

import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass

from sqlalchemy import ColumnElement
from sqlalchemy.orm import Session

from app.db.models import Chunk
from app.services.rag.index import IndexSpec


@dataclass(frozen=True)
class SearchScope:
    """Which chunks one user may read, in the forms the stores need.

    Built in one place (`retriever.search_scope`) from the access rule. A store that keeps the
    chunks in PostgreSQL filters with `documents`; a store that keeps them elsewhere turns
    `owner_id` and the corpus ids selected by `corpora` into its own filter. Whatever a store
    returns is checked against `documents` again when the chunk rows are loaded.
    """

    owner_id: uuid.UUID
    documents: ColumnElement[bool]  # condition on Document
    corpora: ColumnElement[bool]  # condition on Corpus.id: the shared corpora the user may search


@dataclass(frozen=True)
class ScoredChunk:
    chunk: Chunk
    score: float  # `search`: cosine similarity, 1.0 = same direction; `search_text`: a text rank


class VectorStore(ABC):
    @abstractmethod
    def add(
        self,
        db: Session,
        document_id: uuid.UUID,
        spec: IndexSpec,
        texts: list[str],
        vectors: list[list[float]],
    ) -> None:
        """Store the chunks with `spec` recorded on each. Does not commit."""

    @abstractmethod
    def delete(self, db: Session, document_id: uuid.UUID, spec: IndexSpec | None = None) -> None:
        """Remove a document's chunks for one index, or all of them. Does not commit."""

    def purge_document(self, document_id: uuid.UUID) -> None:  # noqa: B027 (optional hook)
        """Remove what a store keeps outside PostgreSQL for a document that is being discarded
        (a failed first upload). Chunk rows need nothing: they go with the document."""

    @abstractmethod
    def has_index(self, db: Session, document_id: uuid.UUID, spec: IndexSpec) -> bool:
        """Whether the document already has chunks made with `spec`."""

    def health_check(self) -> bool:
        """Whether the store can answer. PostgreSQL has its own readiness checks."""
        return True

    @abstractmethod
    def search(
        self,
        db: Session,
        vector: list[float],
        spec: IndexSpec,
        scope: SearchScope,
        top_k: int,
    ) -> list[ScoredChunk]:
        """The best matches among chunks made with `spec` that `scope` allows."""

    @abstractmethod
    def search_text(
        self,
        db: Session,
        query: str,
        spec: IndexSpec,
        scope: SearchScope,
        top_k: int,
        text_search_config: str,
    ) -> list[ScoredChunk]:
        """The best keyword matches among the same chunks `search` considers.

        Scores only order the results of one call; they are not comparable with cosine scores.
        """
