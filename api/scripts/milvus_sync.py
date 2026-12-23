"""Rebuild the Milvus index from PostgreSQL, or clear what no longer belongs in it.

    cd api && uv run python -m scripts.milvus_sync            # copy every chunk into Milvus
    cd api && uv run python -m scripts.milvus_sync --prune    # also delete vectors with no chunk

Needed once after switching `vector_store.type` to `milvus` for documents that were indexed
before, and after restoring either database from a backup. It can run again at any time: chunks
already in Milvus are replaced, not duplicated. PostgreSQL is never changed.
"""

import argparse
import sys

from sqlalchemy.orm import Session

from app.core.config import load_env
from app.core.settings import get_settings
from app.db.session import get_engine
from app.services.rag.vector_store.factory import build_store
from app.services.rag.vector_store.milvus import MilvusStore


def run(db: Session, store: MilvusStore, prune: bool) -> int:
    """Sync (and optionally prune); returns the process exit code."""
    counts = store.sync(db)
    for name, count in sorted(counts.items()):
        print(f"{name}: {count} chunk(s) copied")
    if not counts:
        print("No chunks in PostgreSQL; nothing copied.")
    if prune:
        print(f"Removed {store.prune(db)} vector(s) that have no chunk in PostgreSQL.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Rebuild the Milvus index from PostgreSQL.")
    parser.add_argument("--prune", action="store_true", help="also delete vectors without a chunk")
    args = parser.parse_args(argv)

    load_env()
    store = build_store(get_settings())
    if not isinstance(store, MilvusStore):
        print("Error: set vector_store.type to milvus in rag.yaml first.", file=sys.stderr)
        return 2
    with Session(get_engine()) as db:
        return run(db, store, args.prune)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
