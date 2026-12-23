"""Validated application settings: config/*.yaml (non-secret) plus environment/.env (secrets)."""

import os
from functools import lru_cache
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.core.config import REPO_ROOT, clear_config_cache, config_dir, load_env, load_yaml


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --- providers.yaml ---------------------------------------------------------------------------


class Pricing(_Strict):
    """USD per 1M tokens."""

    input: float = Field(ge=0)
    output: float = Field(ge=0)
    cached_input: float | None = Field(default=None, ge=0)

    @property
    def cached_input_price(self) -> float:
        return self.input if self.cached_input is None else self.cached_input


class ModelConfig(_Strict):
    id: str
    label: str
    pricing: Pricing | None = None


class RequestConfig(_Strict):
    """Timeout, retry and output limits applied to every provider call."""

    timeout_seconds: float = Field(gt=0)
    max_attempts: int = Field(ge=1)
    retry_base_delay_seconds: float = Field(ge=0)
    max_output_tokens: int = Field(gt=0)


class ProviderConfig(_Strict):
    type: Literal["anthropic", "openai", "openai_compatible", "fake"]
    enabled: bool = False
    api_key_env: str | None = None
    # Anthropic only: env var holding a workspace id, for keys not scoped to a workspace.
    workspace_id_env: str | None = None
    base_url: str | None = None
    default_model: str
    models: list[ModelConfig] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_provider(self) -> "ProviderConfig":
        ids = [m.id for m in self.models]
        if len(ids) != len(set(ids)):
            raise ValueError("model ids must be unique within a provider")
        if self.default_model not in ids:
            raise ValueError(f"default_model {self.default_model!r} is not in models")
        if self.type in ("anthropic", "openai") and not self.api_key_env:
            raise ValueError(f"{self.type} providers require api_key_env")
        if self.workspace_id_env and self.type != "anthropic":
            raise ValueError("workspace_id_env is only supported for anthropic providers")
        if self.type == "openai_compatible" and not self.base_url:
            raise ValueError("openai_compatible providers require base_url")
        return self


class ProvidersConfig(_Strict):
    default_provider: str
    request: RequestConfig
    providers: dict[str, ProviderConfig]

    @model_validator(mode="after")
    def default_provider_must_be_enabled(self) -> "ProvidersConfig":
        provider = self.providers.get(self.default_provider)
        if provider is None:
            raise ValueError(f"default_provider {self.default_provider!r} is not defined")
        if not provider.enabled:
            raise ValueError(f"default_provider {self.default_provider!r} is not enabled")
        return self

    @property
    def enabled(self) -> dict[str, ProviderConfig]:
        return {name: p for name, p in self.providers.items() if p.enabled}


# --- rag.yaml ---------------------------------------------------------------------------------


class EmbeddingModelConfig(_Strict):
    provider: str
    model: str
    dimensions: int = Field(gt=0)
    # Some models are trained to see a short instruction in front of the text: one for questions
    # and one for passages (for example "search_query: " and "search_document: "). The document
    # prefix changes the stored vectors, so it is part of the index identity; changing either
    # prefix means indexing the documents again.
    query_prefix: str = ""
    document_prefix: str = ""


ChunkingMethod = Literal["fixed", "recursive", "paragraph", "sentence"]


class ChunkingConfig(_Strict):
    method: ChunkingMethod
    size: int = Field(gt=0)
    overlap: int = Field(ge=0)

    @model_validator(mode="after")
    def overlap_must_be_smaller_than_size(self) -> "ChunkingConfig":
        if self.overlap >= self.size:
            raise ValueError("chunking overlap must be smaller than size")
        return self


RetrievalMode = Literal["dense", "lexical", "hybrid"]


class FusionConfig(_Strict):
    """How the dense and lexical rankings are merged in hybrid search (reciprocal rank fusion)."""

    method: Literal["rrf"] = "rrf"
    rrf_k: int = Field(default=60, gt=0)
    dense_weight: float = Field(default=1.0, ge=0.0)
    lexical_weight: float = Field(default=1.0, ge=0.0)

    @model_validator(mode="after")
    def some_weight_must_be_positive(self) -> "FusionConfig":
        if self.dense_weight == 0 and self.lexical_weight == 0:
            raise ValueError("at least one fusion weight must be above zero")
        return self


class RetrievalConfig(_Strict):
    top_k: int = Field(gt=0)
    min_score: float = Field(ge=0.0, le=1.0)  # applies to dense (cosine) scores only
    mode: RetrievalMode = "dense"
    candidates: int = Field(default=20, gt=0)  # taken from each ranking before they are merged
    fusion: FusionConfig = FusionConfig()
    # PostgreSQL text search configuration for the lexical ranking. The index created by the
    # migration uses "english"; another value works but is not indexed.
    text_search_config: str = Field(default="english", pattern=r"^[a-z_]+$")


class VectorStoreConfig(_Strict):
    # pgvector keeps the vectors in PostgreSQL. milvus keeps them in a Milvus server (address in
    # MILVUS_URI) as a search index; PostgreSQL still holds every chunk and can rebuild it.
    type: Literal["pgvector", "milvus"]
    collection_prefix: str = Field(default="answerworks", pattern=r"^[A-Za-z][A-Za-z0-9_]{0,40}$")
    analyzer: Literal["english", "standard"] = "english"  # how Milvus splits text into words


class RagConfig(_Strict):
    embedding_models: dict[str, EmbeddingModelConfig] = Field(min_length=1)
    default_embedding: str
    chunking_strategies: dict[str, ChunkingConfig] = Field(min_length=1)
    default_chunking: str
    retrieval: RetrievalConfig
    vector_store: VectorStoreConfig
    supported_formats: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def defaults_must_exist(self) -> "RagConfig":
        if self.default_embedding not in self.embedding_models:
            raise ValueError(f"default_embedding {self.default_embedding!r} is not defined")
        if self.default_chunking not in self.chunking_strategies:
            raise ValueError(f"default_chunking {self.default_chunking!r} is not defined")
        return self


# --- app.yaml ---------------------------------------------------------------------------------


class AppInfo(_Strict):
    name: str
    environment: Literal["development", "test", "production"]


class CorsConfig(_Strict):
    # Browser origins allowed to call the API, as scheme://host[:port]. Empty means no CORS headers.
    allow_origins: list[str] = []

    @field_validator("allow_origins")
    @classmethod
    def origins_must_be_plain(cls, origins: list[str]) -> list[str]:
        for origin in origins:
            parts = urlsplit(origin)
            if (
                parts.scheme not in ("http", "https")
                or not parts.netloc
                or origin != (f"{parts.scheme}://{parts.netloc}")
            ):
                raise ValueError(
                    f"cors origin {origin!r} must look like http://host or https://host:port "
                    "(no path, no trailing slash, no wildcard)"
                )
        return origins


class AuthConfig(_Strict):
    access_token_ttl_minutes: int = Field(gt=0)
    refresh_token_ttl_days: int = Field(gt=0)


class LimitsConfig(_Strict):
    max_upload_mb: int = Field(gt=0)


class ChatConfig(_Strict):
    # How many of the most recent stored messages are sent to the model with each new message.
    history_messages: int = Field(gt=0)


class AppConfig(_Strict):
    app: AppInfo
    cors: CorsConfig
    auth: AuthConfig
    chat: ChatConfig
    limits: LimitsConfig


# --- corpora.yaml -----------------------------------------------------------------------------


class FilesystemSourceConfig(_Strict):
    type: Literal["filesystem"]
    path: str


class UrlSourceConfig(_Strict):
    type: Literal["url"]
    # Fetched with GET. Only http and https, and only the addresses listed here: the config is
    # written by the operator, never by users.
    urls: list[str] = Field(min_length=1)

    @field_validator("urls")
    @classmethod
    def urls_must_be_http(cls, urls: list[str]) -> list[str]:
        for url in urls:
            if urlsplit(url).scheme not in ("http", "https") or not urlsplit(url).netloc:
                raise ValueError(f"source url {url!r} must be an http or https address")
        return urls


CorpusSource = Annotated[FilesystemSourceConfig | UrlSourceConfig, Field(discriminator="type")]


class CorpusConfig(_Strict):
    name: str
    description: str = ""
    source: CorpusSource
    public: bool = False
    # Re-ingest with the default embedding model and splitter this often (minutes) when the
    # scheduler runs (`python -m scripts.scheduler`). Omit for manual ingestion only.
    refresh_minutes: int | None = Field(default=None, gt=0)


class CorporaConfig(_Strict):
    corpora: list[CorpusConfig] = []

    @model_validator(mode="after")
    def names_must_be_unique(self) -> "CorporaConfig":
        names = [c.name for c in self.corpora]
        if len(names) != len(set(names)):
            raise ValueError("corpus names must be unique")
        return self


# --- environment / .env -----------------------------------------------------------------------


class EnvSettings(BaseSettings):
    """Secrets and deployment-specific values. Never read from YAML."""

    model_config = SettingsConfigDict(
        env_file=REPO_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    database_url: str = "postgresql+psycopg://answerworks:answerworks@localhost:5432/answerworks"
    jwt_secret: str = ""
    # Enables GET /metrics (Prometheus). Empty keeps the endpoint off.
    metrics_token: str = ""
    api_base_url: str = "http://localhost:8000"
    # The dashboards (Grafana) are served through the API. The secret signs the links and the
    # identity the API passes to Grafana; empty keeps the dashboard login off. `grafana_url` is
    # where the API reaches Grafana, `api_public_url` where browsers reach the API.
    monitoring_jwt_secret: str = ""
    grafana_url: str = "http://localhost:3000"
    api_public_url: str = "http://localhost:8000"
    # Used when `vector_store.type` is milvus.
    milvus_uri: str = "http://localhost:19530"
    milvus_token: str = ""


class TracingConfig(_Strict):
    """Whether and where spans are exported. Off by default; ids still reach logs and headers."""

    enabled: bool = False
    # OTLP over HTTP; "/v1/traces" is appended. Credentials, if any, go in the environment
    # variable OTEL_EXPORTER_OTLP_HEADERS, never in this file.
    otlp_endpoint: str = "http://localhost:4318"
    sample_ratio: float = Field(default=1.0, ge=0.0, le=1.0)
    export_timeout_seconds: float = Field(default=5.0, gt=0)

    @field_validator("otlp_endpoint")
    @classmethod
    def endpoint_is_http(cls, value: str) -> str:
        if not value.startswith(("http://", "https://")):
            raise ValueError("must start with http:// or https://")
        return value.rstrip("/")


class ServiceNames(_Strict):
    api: str = "answerworks-api"
    scheduler: str = "answerworks-scheduler"


class MonitoringConfig(_Strict):
    tracing: TracingConfig = TracingConfig()
    service_names: ServiceNames = ServiceNames()


class Settings(BaseModel):
    app: AppConfig
    providers: ProvidersConfig
    rag: RagConfig
    corpora: CorporaConfig
    env: EnvSettings
    monitoring: MonitoringConfig = MonitoringConfig()

    @model_validator(mode="after")
    def cross_references_must_resolve(self) -> "Settings":
        for name, embedding in self.rag.embedding_models.items():
            provider = self.providers.providers.get(embedding.provider)
            if provider is None:
                raise ValueError(
                    f"rag.embedding_models.{name}: provider {embedding.provider!r} "
                    "is not defined in providers.yaml"
                )
            if provider.type == "anthropic":
                raise ValueError(
                    f"rag.embedding_models.{name}: anthropic providers cannot create embeddings"
                )
        return self

    def missing_provider_keys(self) -> dict[str, str]:
        """Enabled providers whose api_key_env is set in config but absent from the environment."""
        return {
            name: p.api_key_env
            for name, p in self.providers.enabled.items()
            if p.type in ("anthropic", "openai") and p.api_key_env and not os.getenv(p.api_key_env)
        }


def load_monitoring() -> MonitoringConfig:
    """config/monitoring.yaml (a missing file means everything off).

    The environment variables TRACING_ENABLED and OTLP_ENDPOINT, when set and not empty, win over
    the file, so a container can point at its collector without a separate config.
    """
    data: dict[str, Any] = {}
    if (config_dir() / "monitoring.yaml").exists():
        data = load_yaml("monitoring.yaml") or {}
    tracing = dict(data.get("tracing") or {})
    enabled = os.getenv("TRACING_ENABLED", "").strip().lower()
    if enabled:
        tracing["enabled"] = enabled in ("1", "true", "yes")
    endpoint = os.getenv("OTLP_ENDPOINT", "").strip()
    if endpoint:
        tracing["otlp_endpoint"] = endpoint
    return MonitoringConfig.model_validate({**data, "tracing": tracing})


def load_app_config() -> AppConfig:
    """config/app.yaml alone, for code that runs before the full settings are needed."""
    load_env()
    return AppConfig.model_validate(load_yaml("app.yaml"))


def load_settings() -> Settings:
    load_env()
    return Settings(
        app=load_app_config(),
        providers=ProvidersConfig.model_validate(load_yaml("providers.yaml")),
        rag=RagConfig.model_validate(load_yaml("rag.yaml")),
        corpora=CorporaConfig.model_validate(load_yaml("corpora.yaml")),
        env=EnvSettings(),
        monitoring=load_monitoring(),
    )


@lru_cache
def get_settings() -> Settings:
    return load_settings()


def reset_settings() -> None:
    get_settings.cache_clear()
    clear_config_cache()
