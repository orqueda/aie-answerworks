"""An in-memory stand-in for `pymilvus.MilvusClient`: just what `MilvusStore` calls.

Dense search is cosine similarity, sparse search is the plain-Python keyword scorer, and filters
are the two shapes `access_filter` and the delete call produce. The real server is exercised by
the tests that run when `TEST_MILVUS_URI` is set.
"""

import re
from typing import Any

from pymilvus.exceptions import MilvusException

from app.services.rag.text_search import keyword_scores
from app.services.rag.vector_store.pgvector import cosine_similarity

QUOTED = re.compile(r'"([^"]*)"')


class Recorder:
    """Accepts any schema or index call and remembers it."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    def __getattr__(self, name: str) -> Any:
        def record(*args: Any, **kwargs: Any) -> None:
            self.calls.append((name, args, kwargs))

        return record


class Pages:
    """What `query_iterator` returns: pages of rows until an empty one."""

    def __init__(self, rows: list[dict[str, Any]], size: int) -> None:
        self.rows, self.size, self.closed = rows, size, False

    def next(self) -> list[dict[str, Any]]:
        page, self.rows = self.rows[: self.size], self.rows[self.size :]
        return page

    def close(self) -> None:
        self.closed = True


def matches(filter_: str, row: dict[str, Any]) -> bool:
    """Evaluate `a == "x"`, `a in ["x", "y"]` and `or` between them."""
    if not filter_:
        return True
    for clause in filter_.split(" or "):
        field, _, rest = clause.partition(" ")
        values = QUOTED.findall(rest)
        if rest.startswith("=="):
            if row[field] == values[0]:
                return True
        elif row[field] in values:
            return True
    return False


class FakeMilvusClient:
    def __init__(self) -> None:
        self.collections: dict[str, list[dict[str, Any]]] = {}
        self.schemas: dict[str, Recorder] = {}
        self.loaded: list[str] = []
        self.fail_with: MilvusException | None = None

    def _check(self) -> None:
        if self.fail_with is not None:
            raise self.fail_with

    def create_schema(self, **kwargs: Any) -> Recorder:
        return Recorder()

    def prepare_index_params(self) -> Recorder:
        return Recorder()

    def create_collection(self, name: str, schema: Recorder, **kwargs: Any) -> None:
        self._check()
        self.collections[name] = []
        self.schemas[name] = schema

    def has_collection(self, name: str) -> bool:
        self._check()
        return name in self.collections

    def list_collections(self) -> list[str]:
        self._check()
        return list(self.collections)

    def load_collection(self, name: str) -> None:
        self._check()
        self.loaded.append(name)

    def insert(self, name: str, rows: list[dict[str, Any]]) -> None:
        self._check()
        self.collections[name].extend(dict(row) for row in rows)

    def upsert(self, name: str, rows: list[dict[str, Any]]) -> None:
        self._check()
        ids = {row["id"] for row in rows}
        self.collections[name][:] = [r for r in self.collections[name] if r["id"] not in ids]
        self.collections[name].extend(dict(row) for row in rows)

    def query_iterator(self, name: str, batch_size: int, output_fields: list[str]) -> "Pages":
        self._check()
        return Pages([{"id": r["id"]} for r in self.collections[name]], batch_size)

    def delete(self, name: str, filter: str) -> None:
        self._check()
        self.collections[name][:] = [r for r in self.collections[name] if not matches(filter, r)]

    def search(
        self,
        name: str,
        data: list[Any],
        anns_field: str,
        limit: int,
        filter: str,
        output_fields: list[str],
        search_params: dict[str, str],
    ) -> list[list[dict[str, Any]]]:
        self._check()
        rows = [r for r in self.collections[name] if matches(filter, r)]
        if anns_field == "dense":
            scores = [cosine_similarity(data[0], r["dense"]) for r in rows]
        else:
            scores = keyword_scores(data[0], [r["text"] for r in rows])
        ranked = sorted(zip(rows, scores, strict=True), key=lambda pair: -pair[1])
        return [
            [
                {"id": r["id"], "distance": s, "entity": {"id": r["id"]}}
                for r, s in ranked[:limit]
                if anns_field == "dense" or s > 0
            ]
        ]
