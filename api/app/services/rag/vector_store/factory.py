"""Pick the vector store named in `rag.yaml`."""

from functools import lru_cache

from pymilvus import MilvusClient

from app.core.settings import Settings
from app.services.rag.vector_store.base import VectorStore
from app.services.rag.vector_store.milvus import MilvusStore
from app.services.rag.vector_store.pgvector import PgVectorStore


@lru_cache
def _milvus(uri: str, token: str, prefix: str, analyzer: str) -> MilvusStore:
    """One store (and so one connection and one record of known collections) per server."""
    return MilvusStore(lambda: MilvusClient(uri=uri, token=token), prefix, analyzer)


def build_store(settings: Settings) -> VectorStore:
    config = settings.rag.vector_store
    if config.type == "milvus":
        env = settings.env
        return _milvus(env.milvus_uri, env.milvus_token, config.collection_prefix, config.analyzer)
    return PgVectorStore()
