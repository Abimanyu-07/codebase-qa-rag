import os
from pathlib import Path
from typing import Iterator

# Folders we never descend into
SKIP_DIRS = {
    ".git", "node_modules", ".venv", "venv", "__pycache__",
    "dist", "build", ".next", ".mypy_cache", ".pytest_cache",
}

# Only index text-based source and docs. This allowlist keeps images, PDFs,
# and compiled binaries out without needing to inspect each file.
TEXT_EXTENSIONS = {
    ".py", ".js", ".ts", ".tsx", ".jsx", ".java", ".go", ".rs",
    ".c", ".h", ".cpp", ".cs", ".rb", ".php", ".sh", ".sql",
    ".md", ".txt", ".rst",
    ".json", ".yaml", ".yml", ".toml",
    ".html", ".css",
}

MAX_FILE_BYTES = 500 * 1024  # skip very large generated files


def iter_source_files(root: str | Path) -> Iterator[Path]:
    """Yield text files under root that are worth indexing."""
    root = Path(root).resolve()
    for dirpath, dirnames, filenames in os.walk(root):
        # Pruning dirnames in place stops os.walk from entering skipped folders
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for name in filenames:
            path = Path(dirpath) / name
            if path.suffix.lower() not in TEXT_EXTENSIONS:
                continue
            if path.stat().st_size > MAX_FILE_BYTES:
                continue
            yield path