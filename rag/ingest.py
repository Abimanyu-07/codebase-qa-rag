from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator

import numpy as np

from rag.chunking import Chunk, chunk_file
from rag.db import connect
from rag.embeddings import embed_texts

# Folders we never descend into
SKIP_DIRS = {
    ".git", "node_modules", ".venv", "venv", "__pycache__",
    "dist", "build", ".next", ".mypy_cache", ".pytest_cache",
}

# Only index text-based source and docs
TEXT_EXTENSIONS = {
    ".py", ".js", ".ts", ".tsx", ".jsx", ".java", ".go", ".rs",
    ".c", ".h", ".cpp", ".cs", ".rb", ".php", ".sh", ".sql",
    ".md", ".txt", ".rst",
    ".json", ".yaml", ".yml", ".toml",
    ".html", ".css",
}

MAX_FILE_BYTES = 500 * 1024
EMBED_BATCH_SIZE = 64


def iter_source_files(root: str | Path) -> Iterator[Path]:
    """Yield text files under root that are worth indexing."""
    root = Path(root).resolve()
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for name in filenames:
            path = Path(dirpath) / name
            if path.suffix.lower() not in TEXT_EXTENSIONS:
                continue
            if path.stat().st_size > MAX_FILE_BYTES:
                continue
            yield path


def ingest_repo(root: str | Path, repo_name: str) -> dict:
    """Chunk, embed, and store every indexable file under root.

    Re-running for the same repo_name replaces its previous chunks.
    """
    root = Path(root).resolve()

    chunks: list[Chunk] = []
    file_count = 0
    for path in iter_source_files(root):
        rel_path = path.relative_to(root).as_posix()
        file_chunks = chunk_file(path, rel_path)
        if file_chunks:
            file_count += 1
        chunks.extend(file_chunks)

    vectors = embed_texts([c.content for c in chunks], batch_size=EMBED_BATCH_SIZE)

    rows = [
        (repo_name, c.path, c.start_line, c.end_line, c.language, c.content,
         np.asarray(v, dtype=np.float32))
        for c, v in zip(chunks, vectors)
    ]

    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM chunks WHERE repo = %s", (repo_name,))
            cur.executemany(
                """
                INSERT INTO chunks
                    (repo, path, start_line, end_line, language, content, embedding)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                """,
                rows,
            )

    return {"repo": repo_name, "files": file_count, "chunks": len(chunks)}