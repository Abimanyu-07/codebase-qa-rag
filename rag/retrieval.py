from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rag.db import connect
from rag.embeddings import embed_query


@dataclass(frozen=True)
class Hit:
    id: int
    path: str
    start_line: int
    end_line: int
    language: str
    content: str
    score: float  # cosine similarity: closer to 1.0 means more similar


def vector_search(question: str, repo: str, k: int = 5) -> list[Hit]:
    """Return the k chunks whose meaning is closest to the question."""
    query_vec = np.asarray(embed_query(question), dtype=np.float32)
    with connect() as conn:
        rows = conn.execute(
            """
            SELECT id, path, start_line, end_line, language, content,
                   1 - (embedding <=> %s) AS score
            FROM chunks
            WHERE repo = %s
            ORDER BY embedding <=> %s
            LIMIT %s
            """,
            (query_vec, repo, query_vec, k),
        ).fetchall()
    return [Hit(*row) for row in rows]