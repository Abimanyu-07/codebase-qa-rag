import argparse
import sys
from pathlib import Path

# Let this script import the rag package when run from anywhere in the repo
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.db import init_schema  # noqa: E402
from rag.ingest import ingest_repo  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Index a local folder into pgvector.")
    parser.add_argument("path", help="folder to index")
    parser.add_argument("--name", required=True, help="repo name stored with each chunk")
    args = parser.parse_args()

    init_schema()
    stats = ingest_repo(args.path, args.name)
    print(stats)


if __name__ == "__main__":
    main()