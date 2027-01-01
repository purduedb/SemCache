import argparse
import json
import time
import traceback
from collections import Counter
from datetime import datetime
from pathlib import Path

import httpx

from eval.config import API_BASE, MODEL, RESULTS_DIR, SEMVIEWS_DIR
from eval.movies.queries import MODES, Ctx, match_summary
from eval.plan import PLAN_TITLE, print_footer
from eval.semviews.data import (
    DATASETS,
    TEXT_COLUMN,
    WORKLOADS,
    Predicate,
    Table,
    load_labels,
    load_predicates,
    load_table,
    score,
    workload_order,
    workloads,
)
from eval.server import require_server, reset, save_catalog


def run_workload(
    client: httpx.Client,
    mode: str,
    order: list[Predicate],
    table: Table,
    positives: dict[str, set[str]],
    out_dir: Path,
    args: argparse.Namespace,
    info: dict,
) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    reset(client)
    request = table.request()

    def record(idx: int, ctx: Ctx, returned: list[str] | None, error: str | None, latency: float, **extra) -> dict:
        p = order[idx]
        metrics = score(returned, positives[p.id], len(table.ids)) if returned is not None else {}
        rec = {
            "mode": mode,
            **info,
            "query_idx": idx,
            "query": p.id,
            "inst": p.inst,
            "rephrase_of": p.rephrase_of,
            "latency_s": round(latency, 2),
            "prompt_tokens": ctx.prompt_tokens,
            "completion_tokens": ctx.completion_tokens,
            "total_tokens": ctx.tokens,
            "calls": ctx.calls,
            "by_model": ctx.by_model,
            "requests": ctx.requests,
            "cached_requests": ctx.cached_requests,
            "provenance": dict(ctx.provenance),
            "match": match_summary(ctx.tasks),
            "evolution": [t["evolution"]["action"] for t in ctx.tasks if t.get("evolution")],
            "created_concepts": [t["created_concept"] for t in ctx.tasks if t.get("created_concept")],
            "metrics": metrics,
            "error": error,
            **extra,
        }
        (out_dir / f"{idx:02d}_{p.id}.json").write_text(
            json.dumps({**rec, "tasks": ctx.tasks, "jev": ctx.jev, "returned": returned}, indent=1, default=str)
        )
        if error:
            print(f"  ERROR: {error}")
        else:
            print(
                f"  tokens={ctx.tokens:,}  calls={ctx.calls:,}  latency={latency:.1f}s  "
                f"returned={metrics['returned']:,}/{metrics['positives']:,} positive  "
                f"P={metrics['precision']:.3f} R={metrics['recall']:.3f} F1={metrics['f1']:.3f}"
                + (f"  match={rec['match']}" if mode == "stateful" else "")
            )
        return rec

    if args.batch:
        records = run_batch(client, mode, order, request, args, info, record)
    else:
        records = []
        elapsed = 0.0
        for idx, p in enumerate(order):
            print(
                f"[{info['dataset']}/{info['workload']} · {mode}] {idx + 1}/{len(order)} {p.id}: {p.inst}", flush=True
            )
            ctx = Ctx(client, mode=mode, chunk=args.chunk, verbose=args.verbose, allowed_columns=[[TEXT_COLUMN]])
            t0 = time.perf_counter()
            try:
                returned, error = ctx.filter(p.inst, request), None
            except Exception as exc:
                returned, error = None, f"{type(exc).__name__}: {exc}"
                traceback.print_exc()
            latency = time.perf_counter() - t0
            elapsed += latency
            records.append(record(idx, ctx, returned, error, latency, response_s=round(elapsed, 2)))

    stats = save_catalog(client, out_dir) if mode == "stateful" else None
    created = [{"query": r["query"], **c} for r in records for c in r["created_concepts"]]
    (out_dir / "summary.json").write_text(
        json.dumps(
            {
                **info,
                "mode": mode,
                "order": [p.id for p in order],
                "totals": totals(records),
                "queries": records,
                "created_concepts": created,
                "stateful_stats": stats,
            },
            indent=1,
            default=str,
        )
    )
    return records


def run_batch(
    client: httpx.Client,
    mode: str,
    order: list[Predicate],
    request: dict,
    args: argparse.Namespace,
    info: dict,
    record,
) -> list[dict]:
    planning = planning_of(args)
    schedule = args.schedule if args.batch == "batched" else "arrival"
    body = {
        "model": MODEL,
        "mode": args.batch,
        "window": args.window,
        "stream": True,
        "planning": planning or "sequential",
        "schedule": schedule,
        "ops": [{"op": "filter", "inst": p.inst, "rows": request, "forced": mode == "none"} for p in order],
    }
    print(
        f"[{info['dataset']}/{info['workload']} · {mode}] batch of {len(order)} predicates, "
        f"{args.batch}"
        + (f", window {args.window}" if args.batch == "batched" else "")
        + (f", {planning} planning" if planning not in (None, "sequential") else "")
        + (f", {schedule} schedule" if schedule != "arrival" else ""),
        flush=True,
    )
    by_idx: dict[int, dict] = {}
    t0 = time.perf_counter()
    with client.stream("POST", f"{API_BASE}/batch", json=body, timeout=None) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line:
                continue
            event = json.loads(line)
            if event["event"] == "error":
                raise RuntimeError(f"batch failed: {event['error']}")
            if event["event"] != "result":
                continue
            response_s = time.perf_counter() - t0
            idx = event["index"]
            p = order[idx]
            print(
                f"  #{event['position'] + 1} {idx + 1}/{len(order)} [{event['phase']}] {p.id} "
                f"after {response_s:.1f}s: {p.inst}",
                flush=True,
            )
            ctx = Ctx(client, mode=mode, allowed_columns=[[TEXT_COLUMN]])
            returned = None
            if event["result"] is not None:
                ctx.absorb(event["result"])
                returned = list(event["result"]["data"].get("ids") or [])
            by_idx[idx] = record(
                idx,
                ctx,
                returned,
                event["error"],
                event["finished_s"] - event["started_s"],
                response_s=round(response_s, 2),
                batch={
                    "mode": args.batch,
                    "window_size": args.window if args.batch == "batched" else None,
                    "planning": planning,
                    "schedule": schedule,
                    "window": event["window"],
                    "phase": event["phase"],
                    "position": event["position"],
                    "remaining": event["remaining"],
                    "window_planning_s": event.get("window_planning_s"),
                },
            )
    missing = [i for i in range(len(order)) if i not in by_idx]
    if missing:
        raise RuntimeError(f"batch ended without results for predicates {missing}")
    return [by_idx[i] for i in range(len(order))]


def planning_of(args: argparse.Namespace) -> str | None:
    return (args.planning or "sequential") if args.batch == "batched" else None


def totals(records: list[dict]) -> dict:
    ok = [r for r in records if not r["error"]]
    n = len(ok)
    by_model: dict[str, Counter] = {}
    for r in ok:
        for model, used in r["by_model"].items():
            by_model.setdefault(model, Counter()).update(used)
    return {
        "queries": len(records),
        "errors": len(records) - n,
        "total_tokens": sum(r["total_tokens"] for r in ok),
        "calls": sum(r["calls"] for r in ok),
        "by_model": by_model,
        "latency_s": round(sum(r["latency_s"] for r in ok), 2),
        "makespan_s": max((r.get("response_s") or 0 for r in ok), default=0),
        "mean_response_s": round(sum(r.get("response_s") or 0 for r in ok) / n, 2) if n else None,
        "mean_precision": round(sum(r["metrics"]["precision"] for r in ok) / n, 4) if n else None,
        "mean_recall": round(sum(r["metrics"]["recall"] for r in ok) / n, 4) if n else None,
        "mean_f1": round(sum(r["metrics"]["f1"] for r in ok) / n, 4) if n else None,
        "met_rate": round(sum(r["metrics"]["met"] for r in ok) / n, 4) if n else None,
    }


def _saved(base: float, other: float) -> str:
    return f"{100 * (1 - other / base):+.0f}%" if base else "—"


def print_workload(key: str, by_mode: dict[str, list[dict]]) -> None:
    modes = list(by_mode)
    print(f"\n{'━' * 96}\n  {key}")
    head = "".join(f"{m + ' tok':>14}{'F1':>7}" for m in modes)
    print(f"  {'#':>3} {'Predicate':<26}{head}  {'Match' if 'stateful' in modes else ''}")
    print(f"  {'─' * 92}")
    for i, first in enumerate(by_mode[modes[0]]):
        cells = ""
        for m in modes:
            r = by_mode[m][i]
            cells += f"{'ERROR':>14}{'':>7}" if r["error"] else f"{r['total_tokens']:>14,}{r['metrics']['f1']:>7.3f}"
        match = by_mode["stateful"][i]["match"] if "stateful" in by_mode else None
        print(f"  {i + 1:>3} {first['query'][:25]:<26}{cells}  {match or ''}")
    print(f"  {'─' * 92}")
    for m in modes:
        t = totals(by_mode[m])
        print(
            f"  {m:<9} tokens={t['total_tokens']:,}  calls={t['calls']:,}  latency={t['latency_s']:.1f}s  "
            f"response mean={t['mean_response_s']}s last={t['makespan_s']}s  "
            f"P={t['mean_precision']}  R={t['mean_recall']}  F1={t['mean_f1']}  met={t['met_rate']}"
            + (f"  errors={t['errors']}" if t["errors"] else "")
        )
    if "none" in by_mode and "stateful" in by_mode:
        b, s = totals(by_mode["none"]), totals(by_mode["stateful"])
        print(
            f"  stateful vs none: tokens {_saved(b['total_tokens'], s['total_tokens'])}, "
            f"calls {_saved(b['calls'], s['calls'])}, latency {_saved(b['latency_s'], s['latency_s'])}"
        )


def print_plan(jobs: list[tuple[str, str, list[str]]], modes: list[str], args: argparse.Namespace) -> None:
    print(f"\n{PLAN_TITLE}")
    print(f"Order   : seed {args.seed}" + (f", first {args.max_queries} predicates" if args.max_queries else ""))
    print("Rows    : " + (f"sample of {args.sample:,}, seed {args.sample_seed}" if args.sample else "all"))
    print(f"\n  {'Dataset/workload':<24}{'Predicates':>11}{'Rows':>9}{'Requests':>10}{'Calls':>14}")
    print(f"  {'─' * 68}")
    total = 0
    for d, w, ids in jobs:
        n_pred = len(ids[: args.max_queries] if args.max_queries else ids)
        rows = len(load_table(SEMVIEWS_DIR, d, args.sample, args.sample_seed).ids)
        per_pred = -(-rows // args.chunk) if args.chunk > 0 else 1
        calls = n_pred * rows
        total += calls
        print(f"  {d + '/' + w:<24}{n_pred:>11,}{rows:>9,}{n_pred * per_pred:>10,}{calls:>14,}")
    print(f"  {'─' * 68}")
    print(f"  {'Total':<54}{total:>14,}")
    print_footer(total, modes)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run SemViews filter workloads with caching disabled and with the stateful cache."
    )
    parser.add_argument(
        "--datasets", nargs="+", choices=DATASETS, default=["goemotions"], help="Datasets to run (default: goemotions)"
    )
    parser.add_argument(
        "--workloads", nargs="+", choices=WORKLOADS, default=["WR"], help="Workloads to run per dataset (default: WR)"
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=MODES,
        default=MODES,
        help="Modes to run, in this order (default: none stateful; none = cache disabled)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        metavar="S",
        help="Upstream workload order to issue (default 0; orders 0..19 are built)",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=0,
        metavar="K",
        help="Filter only K rows of each table, sampled at random (default: all 5,000)",
    )
    parser.add_argument("--sample-seed", type=int, default=0, metavar="S", help="Seed for --sample (default 0)")
    parser.add_argument(
        "--max-queries",
        type=int,
        default=0,
        metavar="N",
        help="Issue only the first N predicates of each workload order",
    )
    parser.add_argument(
        "--chunk",
        type=int,
        default=0,
        metavar="N",
        help="Split each filter into requests of at most N rows (default: one request)",
    )
    parser.add_argument(
        "--batch",
        choices=["serial", "batched"],
        default=None,
        help="Send each workload as one POST /batch: serial (arrival order) or batched (windows of "
        "--window predicates planned together, cache hits answered first). Default: one "
        "request per predicate",
    )
    parser.add_argument(
        "--window", type=int, default=4, metavar="K", help="Predicates per window with --batch batched (default 4)"
    )
    parser.add_argument(
        "--planning",
        choices=["sequential", "parallel", "rule", "joint", "hybrid"],
        default=None,
        help="With --batch batched: how each window is planned. sequential (default): intent then judge "
        "per predicate, in order; parallel: every intent and judge call at once; rule: intents at "
        "once, then the non-LLM containment rule instead of the judge; joint: intents at once, then "
        "one judge call for the whole window that also groups predicates sharing a new concept; hybrid: "
        "joint, with each predicate's candidate concepts first cut down by a non-LLM, high-recall "
        "prefilter",
    )
    parser.add_argument(
        "--schedule",
        choices=["arrival", "smith", "llm"],
        default="arrival",
        help="With --batch batched: order of each window's misses after its hits. arrival (default), or "
        "smith: Smith's rule, run first the miss with the least work per operator it completes, and answer "
        "the ops it unlocks right after it (same calls, sooner answers); llm (needs --planning "
        "joint or hybrid): the joint judge call also returns the window's execution order",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        metavar="DIR",
        help="Directory for results (default: results/<timestamp>-semviews)",
    )
    parser.add_argument("--verbose", action="store_true", help="Print each request as it is sent")
    parser.add_argument(
        "--plan",
        action="store_true",
        help="Only count the LLM calls each workload would make without caching; send nothing",
    )
    args = parser.parse_args()

    if args.batch and args.chunk:
        parser.error("--chunk cannot be combined with --batch (a batch sends each predicate as one operator)")
    if args.window < 1:
        parser.error("--window must be at least 1")
    if args.planning and args.batch != "batched":
        parser.error("--planning needs --batch batched")
    if args.schedule != "arrival" and args.batch != "batched":
        parser.error("--schedule needs --batch batched")
    if args.schedule == "llm" and args.planning not in ("joint", "hybrid"):
        parser.error("--schedule llm needs --planning joint or hybrid")
    datasets = list(dict.fromkeys(args.datasets))
    modes = list(dict.fromkeys(args.modes))
    jobs = []
    for d in datasets:
        have = workloads(SEMVIEWS_DIR, d)
        for w in dict.fromkeys(args.workloads):
            if w in have:
                jobs.append((d, w, workload_order(SEMVIEWS_DIR, d, w, args.seed)))
            else:
                print(f"Skipping {d}/{w}: {d} has no {w} workload")
    if not jobs:
        parser.error("no workloads selected")
    if args.plan:
        print_plan(jobs, modes, args)
        return
    require_server()

    out_dir = args.out or RESULTS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}-semviews"
    print("\nSemCache — SemViews filter workloads")
    print(f"Data    : {SEMVIEWS_DIR}")
    print(f"Server  : {API_BASE}")
    print(f"Modes   : {', '.join(modes)}")
    print(f"Runs    : {', '.join(f'{d}/{w} ({len(o)} predicates)' for d, w, o in jobs)}")
    print(f"Order   : seed {args.seed}" + (f", first {args.max_queries} predicates" if args.max_queries else ""))
    print("Rows    : " + (f"sample of {args.sample:,}, seed {args.sample_seed}" if args.sample else "all"))
    if args.batch:
        print(
            f"Batch   : {args.batch}"
            + (f", window {args.window}" if args.batch == "batched" else "")
            + (f", {planning_of(args)} planning" if args.batch == "batched" else "")
            + (f", {args.schedule} schedule" if args.batch == "batched" else "")
        )
    print(f"Output  : {out_dir}")

    results: dict[str, dict[str, list[dict]]] = {}
    run_info = {
        "seed": args.seed,
        "sample": args.sample or None,
        "sample_seed": args.sample_seed if args.sample else None,
        "max_queries": args.max_queries or None,
        "modes": modes,
        "batch": args.batch,
        "window": args.window if args.batch == "batched" else None,
        "planning": planning_of(args),
        "schedule": args.schedule if args.batch == "batched" else None,
        "runs": [],
    }
    with httpx.Client() as client:
        for d in datasets:
            d_jobs = [(w, o) for jd, w, o in jobs if jd == d]
            if not d_jobs:
                continue
            table = load_table(SEMVIEWS_DIR, d, args.sample, args.sample_seed)
            preds = load_predicates(SEMVIEWS_DIR, d)
            positives = load_labels(SEMVIEWS_DIR, d, table)
            for w, ids in d_jobs:
                order = [preds[i] for i in (ids[: args.max_queries] if args.max_queries else ids)]
                info = {
                    "dataset": d,
                    "workload": w,
                    "seed": args.seed,
                    "rows": len(table.ids),
                    "sample": args.sample or None,
                    "sample_seed": args.sample_seed if args.sample else None,
                }
                run_info["runs"].append({**info, "order": [p.id for p in order]})
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / "run.json").write_text(json.dumps(run_info, indent=1))
                results[f"{d}/{w}"] = {
                    m: run_workload(client, m, order, table, positives, out_dir / d / w / m, args, info) for m in modes
                }

    for key, by_mode in results.items():
        print_workload(key, by_mode)
    print(f"\n  Results written to {out_dir}\n")


if __name__ == "__main__":
    main()
