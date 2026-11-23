"""Check the course files and local search dependency without displaying review text."""

import json
from importlib.metadata import version
from pathlib import Path

from rank_bm25 import BM25Okapi


def main():
    data_dir = Path(__file__).resolve().parent / "data"
    print(f"rank-bm25 {version('rank-bm25')}")
    index = BM25Okapi([["alpha"], ["beta"], ["gamma"]])
    if index.get_scores(["alpha"]).argmax() != 0:
        raise SystemExit("BM25 setup check failed.")

    expected_counts = {
        "catalog.json": 50_000,
        "train_gold.json": 20_000,
        "test_queries.json": 19_858,
        "category_taxonomy.txt": 500,
    }
    for name, expected in expected_counts.items():
        path = data_dir / name
        if not path.is_file():
            raise SystemExit(f"Missing {path}. Extract the course release into {data_dir}.")
        with path.open(encoding="utf-8") as source:
            if path.suffix == ".json":
                count = len(json.load(source))
            else:
                count = sum(1 for line in source if line.strip())
        if count != expected:
            raise SystemExit(f"{name} has {count:,} entries, expected {expected:,}.")
        print(f"{name}  {count:,}")


if __name__ == "__main__":
    main()
