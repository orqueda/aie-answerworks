"""The few API calls the harness needs, over any httpx client (a real server or a test client)."""

from typing import Any

import httpx


class ApiError(RuntimeError):
    pass


class EvalClient:
    def __init__(self, http: httpx.Client) -> None:
        self.http = http
        self.headers: dict[str, str] = {}

    def _call(self, method: str, path: str, **kwargs: Any) -> Any:
        response = self.http.request(method, path, headers=self.headers, **kwargs)
        if response.status_code >= 400:
            raise ApiError(f"{method} {path}: {response.status_code} {response.text[:300]}")
        return response.json() if response.content else None

    def login(self, email: str, password: str) -> None:
        body = self._call("POST", "/auth/login", json={"email": email, "password": password})
        self.headers = {"Authorization": f"Bearer {body['access_token']}"}

    def me(self) -> dict[str, Any]:
        result: dict[str, Any] = self._call("GET", "/auth/me")
        return result

    def granted(self, corpus_id: str) -> list[str]:
        users: list[dict[str, Any]] = self._call("GET", f"/corpora/{corpus_id}/access")
        return [str(u["id"]) for u in users]

    def grant(self, corpus_id: str, user_id: str) -> None:
        self._call("POST", f"/corpora/{corpus_id}/access", json={"user_id": user_id})

    def options(self) -> dict[str, Any]:
        result: dict[str, Any] = self._call("GET", "/rag/options")
        return result

    def corpora(self) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = self._call("GET", "/corpora")
        return result

    def create_corpus(self, name: str, description: str) -> dict[str, Any]:
        result: dict[str, Any] = self._call(
            "POST", "/corpora", json={"name": name, "description": description}
        )
        return result

    def documents(self, corpus_id: str) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = self._call(
            "GET", "/documents", params={"corpus_id": corpus_id}
        )
        return result

    def upload(
        self, corpus_id: str, name: str, data: bytes, embedding: str | None, chunking: str | None
    ) -> dict[str, Any]:
        form = {"corpus_id": corpus_id}
        if embedding:
            form["embedding"] = embedding
        if chunking:
            form["chunking"] = chunking
        result: dict[str, Any] = self._call(
            "POST",
            "/documents",
            data=form,
            files={"file": (name, data, "application/octet-stream")},
        )
        return result

    def index(
        self, document_id: str, embedding: str | None, chunking: str | None
    ) -> dict[str, Any]:
        result: dict[str, Any] = self._call(
            "POST",
            f"/documents/{document_id}/index",
            json={"embedding": embedding, "chunking": chunking},
        )
        return result

    def chunks(self, document_id: str) -> list[dict[str, Any]]:
        """Every stored chunk of a document, all indexes, with its full text."""
        out: list[dict[str, Any]] = []
        while True:
            page: list[dict[str, Any]] = self._call(
                "GET",
                f"/documents/{document_id}/chunks",
                params={"limit": 200, "offset": len(out)},
            )
            out += page
            if len(page) < 200:
                return out

    def search(self, body: dict[str, Any]) -> dict[str, Any]:
        result: dict[str, Any] = self._call("POST", "/rag/search", json=body)
        return result
