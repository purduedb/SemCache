import csv
import random
from dataclasses import dataclass
from pathlib import Path

LLM_COLUMN = "reviewText"
PAIR_COLUMNS = [f"r1.{LLM_COLUMN}", f"r2.{LLM_COLUMN}"]


@dataclass
class Review:
    movie: str
    review_id: str
    text: str
    count: int = 1


class Reviews:
    def __init__(self, rows: list[dict]):
        self.by_id: dict[str, Review] = {}
        for row in rows:
            rid = row["reviewId"]
            if rid in self.by_id:
                self.by_id[rid].count += 1
            else:
                self.by_id[rid] = Review(row["id"], rid, row["reviewText"])

    def of(self, movie: str | None = None) -> list[Review]:
        return [r for r in self.by_id.values() if movie is None or r.movie == movie]


def load(dataset_dir: Path, sample: int = 0, seed: int = 0) -> tuple[Reviews, dict[str, str]]:
    with open(dataset_dir / "Reviews.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if 0 < sample < len(rows):
        keep = sorted(random.Random(seed).sample(range(len(rows)), sample))
        rows = [rows[i] for i in keep]
    truth = {row["reviewId"]: row["scoreSentiment"] for row in rows}
    return Reviews(rows), truth


def describe(db: Reviews, sample: int = 0, seed: int = 0) -> dict:
    rows = sum(r.count for r in db.by_id.values())
    movies: dict[str, int] = {}
    for r in db.by_id.values():
        movies[r.movie] = movies.get(r.movie, 0) + r.count
    sampled = 0 < sample == rows
    return {
        "sample": sample if sampled else None,
        "seed": seed if sampled else None,
        "rows": rows,
        "distinct_reviews": len(db.by_id),
        "movies": len(movies),
        "taken_3_rows": movies.get("taken_3", 0),
        "ant_man_rows": movies.get("ant_man_and_the_wasp_quantumania", 0),
    }


def describe_line(info: dict, dataset_dir: Path) -> str:
    sample = f"sample of {info['rows']:,} rows, seed {info['seed']}" if info["sample"] else f"all {info['rows']:,} rows"
    return (
        f"{dataset_dir}  ({sample}; {info['distinct_reviews']:,} distinct reviews, "
        f"taken_3 {info['taken_3_rows']}, ant_man {info['ant_man_rows']})"
    )


def review_table(reviews: list[Review]) -> dict:
    return {
        "attributes": [LLM_COLUMN],
        "ids": [r.review_id for r in reviews],
        "data": [[r.text] for r in reviews],
    }


def pair_table(reviews: list[Review]) -> dict:
    pairs = [(a, b) for a in reviews for b in reviews if a.review_id != b.review_id]
    return {
        "attributes": PAIR_COLUMNS,
        "ids": [f"{a.review_id}:{b.review_id}" for a, b in pairs],
        "data": [[a.text, b.text] for a, b in pairs],
    }
