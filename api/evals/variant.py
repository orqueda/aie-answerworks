"""A variant is one setting of the retrieval pipeline to evaluate, written as YAML."""

from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

# Embedding providers that run on this machine. Anything else is a hosted service that costs money.
FREE_PROVIDERS = frozenset({"fake", "local"})


class Variant(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
    embedding: str | None = None  # a name from rag.yaml; the configured default when omitted
    chunking: str | None = None
    mode: Literal["dense", "lexical", "hybrid"] | None = None
    top_k: int = Field(default=10, ge=1, le=50)
    ks: list[int] = [1, 3, 5, 10]

    @model_validator(mode="after")
    def ks_fit_top_k(self) -> Self:
        if not self.ks or any(k < 1 or k > self.top_k for k in self.ks):
            raise ValueError("every k must be between 1 and top_k")
        return self

    def cache_fields(self) -> dict[str, object]:
        """What decides a retrieval result (the name is only a label)."""
        return {
            "embedding": self.embedding,
            "chunking": self.chunking,
            "mode": self.mode,
            "top_k": self.top_k,
        }


def load(path: Path) -> Variant:
    return Variant.model_validate(yaml.safe_load(path.read_text()))
