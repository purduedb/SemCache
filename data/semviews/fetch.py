import argparse
import io
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

COMMIT = "b102ced758428a47191a2a83f1890e44bb715e41"
REPO = f"https://raw.githubusercontent.com/semviews/lotus-semviews/{COMMIT}"
DATASET = "goemotions"

OUT = Path(__file__).resolve().parent
RAW = OUT / "raw"


def _download(path: str) -> bytes:
    local = RAW / path
    if not local.exists():
        local.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"{REPO}/{path}", timeout=120) as r:
            local.write_bytes(r.read())
        print(f"downloaded {path} ({local.stat().st_size:,} B)")
    return local.read_bytes()


def _parquet(path: str) -> pd.DataFrame:
    return pd.read_parquet(io.BytesIO(_download(path)))


def _pool(name: str) -> list[dict]:
    return yaml.safe_load(_download(f"configs/predicates/{name}.yaml"))["predicates"]


def to_inst(langex: str) -> str:
    if langex.startswith("{text}"):
        return "The text" + langex.removeprefix("{text}").replace("{text}", "the text")
    return langex.replace("The {text}", "The text").replace("the {text}", "the text").replace("{text}", "the text")


def order_for(preds: list[str], seed: int) -> list[str]:
    order = list(preds)
    np.random.default_rng(10_000 + seed).shuffle(order)
    return order


def _labels(tape: str, row_ids: pd.Series) -> pd.DataFrame:
    t = _parquet(f"data/tapes/{DATASET}__{tape}.parquet")
    t["pid"] = t["predicate_id"].str.removeprefix(f"{DATASET}/")
    wide = t.pivot(index="row_id", columns="pid", values="label")
    if wide.isna().any().any() or set(wide.index) != set(row_ids):
        raise SystemExit(f"{tape}: labels do not cover every (predicate, row) pair")
    return wide.loc[row_ids].astype("int8")


def build(n_orders: int) -> None:
    out = OUT / DATASET
    out.mkdir(parents=True, exist_ok=True)

    table = _parquet(f"data/datasets/{DATASET}.parquet")[["row_id", "text"]]
    table.to_csv(out / "table.csv", index=False)

    pool = _pool(DATASET) + _pool(f"{DATASET}_rephrased")
    ids = [p["id"] for p in pool]
    labels = _labels("oracle-llama", table["row_id"]).join(_labels("oracle-llama__rw", table["row_id"]))[ids]
    labels.reset_index().to_csv(out / "labels.csv", index=False)

    predicates = [
        {"id": p["id"], "inst": to_inst(p["langex"]), "langex": p["langex"], "rephrase_of": p.get("rephrase_of")}
        for p in pool
    ]
    (out / "predicates.json").write_text(json.dumps(predicates, indent=2, ensure_ascii=False))

    orders = {str(s): order_for(ids, s) for s in range(n_orders)}
    (out / "workloads.json").write_text(json.dumps({"WR": {"orders": orders}}, indent=1))
    print(f"{DATASET}: {len(table):,} rows, {len(ids)} predicates, {n_orders} orders in {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Download the GoEmotions workload of SemViews and convert it.")
    ap.add_argument("--orders", type=int, default=20, help="Random predicate orders to generate (default 20)")
    build(ap.parse_args().orders)


if __name__ == "__main__":
    main()
