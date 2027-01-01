import csv
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path

TEXT_COLUMN = "text"
DATASETS = ["goemotions"]
WORKLOADS = ["WR", "WB"]

BATCH_GROUPS: dict[str, list[list[str]]] = {
    "goemotions": [
        ["fear", "rw_fear", "nervousness", "rw_nervousness"],
        ["anger", "rw_anger", "ekman_anger", "rw_ekman_anger"],
        ["curiosity", "rw_curiosity", "ekman_surprise", "rw_ekman_surprise"],
        ["disappointment", "rw_disappointment", "sadness", "ekman_sadness"],
        ["joy", "rw_joy", "ekman_joy", "excitement"],
        ["amusement", "rw_amusement", "relief", "rw_relief"],
        ["caring", "rw_caring", "admiration", "rw_admiration"],
        ["sarcastic", "rw_sarcastic", "mentions_person", "rw_mentions_person"],
        ["realization", "rw_realization", "surprise", "confusion"],
        ["sent_positive", "sent_negative", "sent_ambiguous", "neutral"],
    ],
}

csv.field_size_limit(sys.maxsize)


@dataclass(frozen=True)
class Predicate:
    id: str
    inst: str
    rephrase_of: str | None = None


@dataclass
class Table:
    ids: list[str]
    texts: list[str]

    def request(self) -> dict:
        return {"attributes": [TEXT_COLUMN], "ids": self.ids, "data": [[t] for t in self.texts]}


def dataset_dir(root: Path, dataset: str) -> Path:
    path = root / dataset
    if not (path / "table.csv").exists():
        raise SystemExit(f"{path} is missing; build it with:  uv run --group data python data/semviews/fetch.py")
    return path


def load_table(root: Path, dataset: str, sample: int = 0, seed: int = 0) -> Table:
    with open(dataset_dir(root, dataset) / "table.csv", newline="", encoding="utf-8") as f:
        rows = [(r["row_id"], r[TEXT_COLUMN]) for r in csv.DictReader(f)]
    if 0 < sample < len(rows):
        rows = [rows[i] for i in sorted(random.Random(seed).sample(range(len(rows)), sample))]
    return Table([r[0] for r in rows], [r[1] for r in rows])


def load_predicates(root: Path, dataset: str) -> dict[str, Predicate]:
    raw = json.loads((dataset_dir(root, dataset) / "predicates.json").read_text())
    return {p["id"]: Predicate(p["id"], p["inst"], p.get("rephrase_of")) for p in raw}


def workloads(root: Path, dataset: str) -> list[str]:
    raw = json.loads((dataset_dir(root, dataset) / "workloads.json").read_text())
    return [w for w in WORKLOADS if w in raw or (w == "WB" and dataset in BATCH_GROUPS)]


def batch_order(root: Path, dataset: str, seed: int) -> list[str]:
    groups = [list(g) for g in BATCH_GROUPS[dataset]]
    known = set(load_predicates(root, dataset))
    if missing := [pid for g in groups for pid in g if pid not in known]:
        raise SystemExit(f"{dataset}/WB: predicates {missing} are not in predicates.json")
    if seed:
        rng = random.Random(seed)
        rng.shuffle(groups)
        for g in groups:
            rng.shuffle(g)
    return [pid for g in groups for pid in g]


def workload_order(root: Path, dataset: str, workload: str, seed: int) -> list[str]:
    if workload == "WB":
        if dataset not in BATCH_GROUPS:
            raise SystemExit(f"{dataset} has no WB workload (defined for {', '.join(BATCH_GROUPS)})")
        return batch_order(root, dataset, seed)
    raw = json.loads((dataset_dir(root, dataset) / "workloads.json").read_text())
    if workload not in raw:
        raise SystemExit(f"{dataset} has no {workload} workload (available: {', '.join(workloads(root, dataset))})")
    orders = raw[workload]["orders"]
    if str(seed) not in orders:
        raise SystemExit(
            f"{dataset}/{workload} has no order for seed {seed} ({len(orders)} built); "
            f"rebuild with  uv run --group data python data/semviews/fetch.py --orders {seed + 1}"
        )
    return orders[str(seed)]


def load_labels(root: Path, dataset: str, table: Table) -> dict[str, set[str]]:
    keep = set(table.ids)
    positives: dict[str, set[str]] = {}
    with open(dataset_dir(root, dataset) / "labels.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rid = row.pop("row_id")
            if rid in keep:
                for pid, label in row.items():
                    positives.setdefault(pid, set())
                    if label == "1":
                        positives[pid].add(rid)
    return positives


def score(returned: list[str], positives: set[str], n_rows: int, target: float = 0.9) -> dict:
    kept = set(returned)
    tp = len(kept & positives)
    fp, fn = len(kept) - tp, len(positives) - tp
    precision = tp / len(kept) if kept else 1.0
    recall = tp / len(positives) if positives else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "accuracy": round((n_rows - fp - fn) / n_rows, 4) if n_rows else 1.0,
        "met": precision >= target and recall >= target,
        "positives": len(positives),
        "returned": len(kept),
    }
