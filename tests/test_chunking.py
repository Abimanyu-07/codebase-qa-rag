import textwrap
from pathlib import Path

from rag.chunking import chunk_file


def write(tmp_path: Path, name: str, text: str) -> Path:
    p = tmp_path / name
    p.write_text(textwrap.dedent(text), encoding="utf-8")
    return p


def test_python_splits_top_level_definitions(tmp_path):
    p = write(tmp_path, "a.py", """\
    import os

    def add(a, b):
        return a + b

    class Greeter:
        def hi(self):
            return "hi"
    """)
    chunks = chunk_file(p, "a.py")
    add = next(c for c in chunks if c.content.startswith("def add"))
    assert (add.start_line, add.end_line) == (3, 4)
    assert any(c.content.startswith("class Greeter") for c in chunks)


def test_markdown_splits_on_headings(tmp_path):
    p = write(tmp_path, "r.md", """\
    # Setup
    Install things.

    ## Usage
    Run the app.
    """)
    chunks = chunk_file(p, "r.md")
    assert [c.content.splitlines()[0] for c in chunks] == ["# Setup", "## Usage"]


def test_long_text_uses_overlapping_windows(tmp_path):
    body = "\n".join(f"line {i}" for i in range(1, 151)) + "\n"
    p = tmp_path / "notes.txt"
    p.write_text(body, encoding="utf-8")
    chunks = chunk_file(p, "notes.txt")
    assert [c.start_line for c in chunks] == [1, 51, 101]
    assert chunks[-1].end_line == 150