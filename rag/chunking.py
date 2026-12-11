from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path

WINDOW_LINES = 60
OVERLAP_LINES = 10
HEADING = re.compile(r"^#{1,6}\s")


@dataclass(frozen=True)
class Chunk:
    path: str        # path relative to the repo root
    start_line: int  # 1-indexed, inclusive
    end_line: int    # 1-indexed, inclusive
    language: str
    content: str


def language_for(path: Path) -> str:
    return {".py": "python", ".md": "markdown", ".rst": "markdown"}.get(path.suffix.lower(), "text")


def chunk_file(path: Path, rel_path: str) -> list[Chunk]:
    text = path.read_text(encoding="utf-8", errors="replace")
    if not text.strip():
        return []
    lang = language_for(path)
    if lang == "python":
        try:
            return _chunk_python(text, rel_path)
        except SyntaxError:
            pass  # broken Python falls back to line windows
    if lang == "markdown":
        return _chunk_markdown(text, rel_path)
    return _chunk_windows(text, rel_path, lang)


def _make(lines: list[str], rel_path: str, start: int, end: int, lang: str) -> Chunk | None:
    body = "\n".join(lines[start - 1:end]).strip("\n")
    if not body.strip():
        return None
    return Chunk(rel_path, start, end, lang, body)


def _chunk_python(text: str, rel_path: str) -> list[Chunk]:
    lines = text.splitlines()
    tree = ast.parse(text)
    chunks: list[Chunk] = []
    pending_start: int | None = None  # start of a run of module-level code

    for node in tree.body:
        start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
        is_def = isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        if is_def:
            if pending_start is not None:
                c = _make(lines, rel_path, pending_start, start - 1, "python")
                if c:
                    chunks.append(c)
                pending_start = None
            c = _make(lines, rel_path, start, node.end_lineno, "python")
            if c:
                chunks.append(c)
        elif pending_start is None:
            pending_start = start

    if pending_start is not None:
        c = _make(lines, rel_path, pending_start, len(lines), "python")
        if c:
            chunks.append(c)
    return chunks


def _chunk_markdown(text: str, rel_path: str) -> list[Chunk]:
    lines = text.splitlines()
    starts = [i + 1 for i, line in enumerate(lines) if HEADING.match(line)]
    if not starts or starts[0] != 1:
        starts.insert(0, 1)  # text before the first heading
    ends = [s - 1 for s in starts[1:]] + [len(lines)]
    chunks = []
    for s, e in zip(starts, ends):
        c = _make(lines, rel_path, s, e, "markdown")
        if c:
            chunks.append(c)
    return chunks


def _chunk_windows(text: str, rel_path: str, lang: str) -> list[Chunk]:
    lines = text.splitlines()
    step = WINDOW_LINES - OVERLAP_LINES
    chunks = []
    for start0 in range(0, len(lines), step):
        end0 = min(start0 + WINDOW_LINES, len(lines))
        c = _make(lines, rel_path, start0 + 1, end0, lang)
        if c:
            chunks.append(c)
        if end0 == len(lines):
            break
    return chunks