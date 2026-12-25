"""Offline evaluation of the retrieval pipeline.

Runs questions with known supporting passages through the public API and scores the ranked
results. Nothing here calls a model directly: retrieval goes through `/rag/search`, so a result
describes the product, and it only costs what the chosen embedding model costs.
"""
