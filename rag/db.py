from __future__ import annotations

import psycopg
from pgvector.psycopg import register_vector

from rag.config import load_settings
from rag.embeddings import EMBEDDING_DIM

# Run one statement at a time to avoid driver-specific multi-statement issues.
SCHEMA_STATEMENTS = [
    "CREATE EXTENSION IF NOT EXISTS vector",
    f"""
    CREATE TABLE IF NOT EXISTS chunks (
        id BIGSERIAL PRIMARY KEY,
        repo TEXT NOT NULL,
        path TEXT NOT NULL,
        start_line INT NOT NULL,
        end_line INT NOT NULL,
        language TEXT NOT NULL,
        content TEXT NOT NULL,
        embedding vector({EMBEDDING_DIM}) NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    # Approximate nearest-neighbor index for cosine distance
    """
    CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
        ON chunks USING hnsw (embedding vector_cosine_ops)
    """,
    "CREATE INDEX IF NOT EXISTS chunks_repo_path ON chunks (repo, path)",
    # Full-text search column, generated automatically from content
    "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED",
    "CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING GIN (tsv)",
]


def connect(register: bool = True) -> psycopg.Connection:
    """Open a connection to Neon. register=False is used before the extension exists."""
    settings = load_settings()
    conn = psycopg.connect(settings.database_url)
    if register:
        register_vector(conn)  # lets us pass Python lists as vectors
    return conn


def init_schema() -> None:
    """Create the extension, table, and indexes. Safe to run more than once."""
    with connect(register=False) as conn:
        for statement in SCHEMA_STATEMENTS:
            conn.execute(statement)
        conn.commit()


def check_connection() -> str:
    """Return the installed pgvector version, or raise if it is missing."""
    with connect(register=False) as conn:
        row = conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()
        if row is None:
            raise RuntimeError("pgvector extension is not installed")
        return row[0]