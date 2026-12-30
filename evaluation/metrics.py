"""Retrieval metrics. Relevance is judged by source document ID (KG-xxx)."""

import re
from collections.abc import Iterable

DOCUMENT_ID = re.compile(r"KG-\d+")


def document_ids(text: str) -> set[str]:
    return set(DOCUMENT_ID.findall(text))


def recall_at_k(retrieved: list[str], expected: set[str], k: int) -> float | None:
    """Share of expected documents found among the top k chunks."""
    if k < 1:
        raise ValueError("k must be positive")
    if not expected:
        return None
    return len(expected & set(retrieved[:k])) / len(expected)


def precision_at_k(retrieved: list[str], expected: set[str], k: int) -> float | None:
    """Share of the top k chunks that come from an expected document."""
    if k < 1:
        raise ValueError("k must be positive")
    if not expected:
        return None
    return sum(document in expected for document in retrieved[:k]) / k


def mean(values: Iterable[float | None]) -> float | None:
    scores = [value for value in values if value is not None]
    return sum(scores) / len(scores) if scores else None
