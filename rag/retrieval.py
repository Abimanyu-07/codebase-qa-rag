from __future__ import annotations

from dataclasses import dataclass
import re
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

def _or_query(question: str) -> str | None:
    """Turn 'connect database' into 'connect | database' so any matching word counts."""
    words = re.findall(r"\w+", question.lower())
    return " | ".join(words) if words else None


def keyword_search(question: str, repo: str, k: int = 5) -> list[Hit]:
    """Return chunks containing the question's words, ranked by how well they match."""
    query = _or_query(question)
    if query is None:
        return []
    with connect() as conn:
        rows = conn.execute(
            """
            SELECT id, path, start_line, end_line, language, content,
                   ts_rank(tsv, to_tsquery('english', %s)) AS score
            FROM chunks
            WHERE repo = %s AND tsv @@ to_tsquery('english', %s)
            ORDER BY score DESC
            LIMIT %s
            """,
            (query, repo, query, k),
        ).fetchall()
    return [Hit(*row) for row in rows]

RRF_K = 60


def rrf_fuse(result_lists: list[list[Hit]], rrf_k: int = RRF_K, top_n: int = 5) -> list[Hit]:
    """Combine ranked lists by rank position, not by raw score."""
    fused: dict[int, float] = {}
    first_seen: dict[int, Hit] = {}
    for results in result_lists:
        for rank, hit in enumerate(results, start=1):
            fused[hit.id] = fused.get(hit.id, 0.0) + 1.0 / (rrf_k + rank)
            first_seen.setdefault(hit.id, hit)
    best_ids = sorted(fused, key=fused.get, reverse=True)[:top_n]
    return [first_seen[i] for i in best_ids]


def hybrid_search(question: str, repo: str, k: int = 5, candidates: int = 20) -> list[Hit]:
    """Run both searches, then fuse the two ranked lists."""
    vector_hits = vector_search(question, repo, k=candidates)
    keyword_hits = keyword_search(question, repo, k=candidates)
    return rrf_fuse([vector_hits, keyword_hits], top_n=k)