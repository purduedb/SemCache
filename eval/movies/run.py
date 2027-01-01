import argparse
import json
import time
import traceback
from datetime import datetime
from pathlib import Path

import httpx

from eval.config import API_BASE, MOVIE_DIR, RESULTS_DIR
from eval.movies.data import Reviews, describe, describe_line, load
from eval.movies.queries import MODES, QUERIES, Ctx, Query, Truth, match_summary
from eval.plan import PLAN_TITLE, print_footer
from eval.server import require_server, reset, save_catalog


def _fmt_metrics(metrics: dict) -> str:
    return "  ".join(f"{k}={v}" for k, v in metrics.items())


def _numeric(metrics: dict) -> dict:
    return {k: v for k, v in metrics.items() if isinstance(v, (int, float))}


def _task_summary(tasks: list[dict]) -> str:
    return ", ".join(
        f"{t.get('match_class')}/{t.get('plan')}" + (f" via {t['via']}" if t.get("via") else "") for t in tasks
    )


def run_mode(
    client: httpx.Client,
    mode: str,
    queries: list[Query],
    db: Reviews,
    truth: Truth,
    out_dir: Path,
    args: argparse.Namespace,
    dataset: dict | None = None,
) -> tuple[list[dict], dict | None]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_reset:
        reset(client)

    records = []
    for q in queries:
        print(f"\n[{mode} / {q.id}] {q.description} ({q.operator}) ...", flush=True)
        ctx = Ctx(client, mode=mode, chunk=args.chunk, verbose=args.verbose)
        t0 = time.perf_counter()
        try:
            result, error = q.run(ctx, db), None
        except Exception as exc:
            result, error = None, f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
        latency = time.perf_counter() - t0
        metrics = q.score(result, db, truth) if result else {}

        record = {
            "mode": mode,
            "query": q.id,
            "description": q.description,
            "operator": q.operator,
            "latency_s": round(latency, 2),
            "prompt_tokens": ctx.prompt_tokens,
            "completion_tokens": ctx.completion_tokens,
            "total_tokens": ctx.tokens,
            "calls": ctx.calls,
            "requests": ctx.requests,
            "cached_requests": ctx.cached_requests,
            "provenance": dict(ctx.provenance),
            "match": match_summary(ctx.tasks),
            "evolution": [t["evolution"]["action"] for t in ctx.tasks if t.get("evolution")],
            "created_concepts": [t["created_concept"] for t in ctx.tasks if t.get("created_concept")],
            "result_rows": len(result.rows) if result else None,
            "metrics": metrics,
            "error": error,
        }
        records.append(record)
        (out_dir / f"{q.id}.json").write_text(
            json.dumps(
                {
                    **record,
                    "tasks": ctx.tasks,
                    "jev": ctx.jev,
                    "columns": result.columns if result else None,
                    "rows": result.rows if result else None,
                },
                indent=1,
                default=str,
            )
        )

        if error:
            print(f"  ERROR: {error}")
            continue
        print(f"  tokens={ctx.tokens:,}  calls={ctx.calls:,}  latency={latency:.1f}s  rows={len(result.rows):,}")
        if mode == "stateful":
            print(f"  plan: {_task_summary(ctx.tasks) or '—'}")
            print(f"  provenance: {dict(ctx.provenance) or '—'}")
        if len(result.rows) <= 10:
            print(f"  result: {result.columns} {result.rows}")
        print(f"  quality: {_fmt_metrics(metrics)}")

    stats = save_catalog(client, out_dir) if mode == "stateful" else None
    created = [{"query": r["query"], **c} for r in records for c in r.get("created_concepts") or []]
    (out_dir / "summary.json").write_text(
        json.dumps(
            {"queries": records, "created_concepts": created, "stateful_stats": stats, "dataset": dataset},
            indent=1,
            default=str,
        )
    )
    return records, stats


def plan_calls(queries: list[Query], db: Reviews, chunk: int = 0) -> list[dict]:
    out = []
    for q in queries:
        ctx = Ctx(None, mode="none", chunk=chunk, plan=True)
        try:
            q.run(ctx, db)
        except Exception:
            pass
        out.append({"query": q.id, "operator": q.operator, "requests": ctx.requests, "calls": ctx.calls})
    return out


def print_plan_table(plan: list[dict]) -> int:
    print(f"\n  {'Query':<7}{'Op':<9}{'Requests':>9}{'Calls':>12}")
    print(f"  {'─' * 37}")
    for p in plan:
        print(f"  {p['query']:<7}{p['operator']:<9}{p['requests']:>9,}{p['calls']:>12,}")
    total = sum(p["calls"] for p in plan)
    print(f"  {'─' * 37}")
    print(f"  {'Total':<16}{sum(p['requests'] for p in plan):>9,}{total:>12,}")
    return total


def print_mode_table(mode: str, records: list[dict]) -> None:
    print(f"\n{'━' * 78}")
    print(f"  {mode}")
    print(f"  {'Query':<6}{'Op':<9}{'Tokens':>12}{'Calls':>9}{'Latency':>10}{'Rows':>9}  Quality")
    print(f"  {'─' * 74}")
    for r in records:
        if r["error"]:
            print(f"  {r['query']:<6}{r['operator']:<9}  ERROR: {r['error']}")
            continue
        print(
            f"  {r['query']:<6}{r['operator']:<9}{r['total_tokens']:>12,}{r['calls']:>9,}"
            f"{r['latency_s']:>9.1f}s{r['result_rows']:>9,}  {_fmt_metrics(_numeric(r['metrics']))}"
        )
    print(f"  {'─' * 74}")
    print(
        f"  {'Total':<15}{sum(r['total_tokens'] for r in records):>12,}{sum(r['calls'] for r in records):>9,}"
        f"{sum(r['latency_s'] for r in records):>9.1f}s"
    )


def print_comparison(by_mode: dict[str, list[dict]]) -> None:
    base = {r["query"]: r for r in by_mode["none"]}
    cmp = [(base[r["query"]], r) for r in by_mode["stateful"] if r["query"] in base]

    def saved(b: float, s: float) -> str:
        return f"{100 * (1 - s / b):+.0f}%" if b else "—"

    print(f"\n{'━' * 78}")
    print("  stateful vs none (cache disabled)")
    print(
        f"  {'Query':<6}{'Tokens none':>13}{'stateful':>11}{'Saved':>7}{'Calls none':>12}{'stateful':>10}"
        f"{'Lat none':>10}{'stateful':>10}"
    )
    print(f"  {'─' * 79}")
    for b, s in cmp:
        if b["error"] or s["error"]:
            print(f"  {b['query']:<6}  ERROR: {b['error'] or s['error']}")
            continue
        print(
            f"  {b['query']:<6}{b['total_tokens']:>13,}{s['total_tokens']:>11,}{saved(b['total_tokens'], s['total_tokens']):>7}"
            f"{b['calls']:>12,}{s['calls']:>10,}{b['latency_s']:>9.1f}s{s['latency_s']:>9.1f}s"
        )
        bq, sq = _numeric(b["metrics"]), _numeric(s["metrics"])
        print(f"  {'':<6}quality  none: {_fmt_metrics(bq)}")
        print(f"  {'':<6}     stateful: {_fmt_metrics(sq)}")
    ok = [(b, s) for b, s in cmp if not (b["error"] or s["error"])]
    bt, st = sum(b["total_tokens"] for b, _ in ok), sum(s["total_tokens"] for _, s in ok)
    bc, sc = sum(b["calls"] for b, _ in ok), sum(s["calls"] for _, s in ok)
    bl, sl = sum(b["latency_s"] for b, _ in ok), sum(s["latency_s"] for _, s in ok)
    print(f"  {'─' * 79}")
    print(f"  {'Total':<6}{bt:>13,}{st:>11,}{saved(bt, st):>7}{bc:>12,}{sc:>10,}{bl:>9.1f}s{sl:>9.1f}s")


def main() -> None:
    ids = [q.id for q in QUERIES]
    parser = argparse.ArgumentParser(
        description="Run SemBench movie queries with caching disabled and with the stateful cache."
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=MODES,
        default=MODES,
        help="Modes to run, in this order (default: none stateful; none = cache disabled)",
    )
    parser.add_argument(
        "--queries", nargs="*", metavar="ID", choices=ids, help="Run only these queries (still in q1..q10 order)"
    )
    parser.add_argument(
        "--skip",
        nargs="*",
        metavar="ID",
        choices=ids,
        default=[],
        help="Skip these queries (e.g. --skip q5 q6 q7 for the 16k-pair joins)",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=0,
        metavar="K",
        help="Use only K Reviews.csv rows, sampled at random (default: all 2,000)",
    )
    parser.add_argument("--sample-seed", type=int, default=0, metavar="S", help="Seed for --sample (default 0)")
    parser.add_argument(
        "--chunk",
        type=int,
        default=0,
        metavar="N",
        help="Split operator inputs into requests of at most N rows (default: one request)",
    )
    parser.add_argument(
        "--no-reset",
        action="store_true",
        help="Keep the existing cache state instead of calling /eval/reset before each mode",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        metavar="DIR",
        help="Directory for results, one subdirectory per mode (default: results/<timestamp>-movies)",
    )
    parser.add_argument("--verbose", action="store_true", help="Print each request as it is sent")
    parser.add_argument(
        "--plan",
        action="store_true",
        help="Only count the LLM calls each query would make without caching; send nothing",
    )
    args = parser.parse_args()

    modes = list(dict.fromkeys(args.modes))
    selected = [q for q in QUERIES if (not args.queries or q.id in args.queries) and q.id not in args.skip]
    if not selected:
        parser.error("no queries selected")
    if args.plan:
        db, _ = load(MOVIE_DIR, args.sample, args.sample_seed)
        print(f"\n{PLAN_TITLE}")
        print(f"Dataset : {describe_line(describe(db, args.sample, args.sample_seed), MOVIE_DIR)}")
        total = print_plan_table(plan_calls(selected, db, args.chunk))
        print_footer(total, modes)
        return
    require_server()

    out_dir = args.out or RESULTS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}-movies"
    db, truth = load(MOVIE_DIR, args.sample, args.sample_seed)
    dataset = describe(db, args.sample, args.sample_seed)

    print("\nSemCache — SemBench movie queries")
    print(f"Dataset : {describe_line(dataset, MOVIE_DIR)}")
    print(f"Server  : {API_BASE}")
    print(f"Modes   : {', '.join(modes)}")
    print(
        f"Queries : {', '.join(q.id for q in selected)}" + (f"  (skipped: {', '.join(args.skip)})" if args.skip else "")
    )
    print(f"Output  : {out_dir}")

    by_mode: dict[str, list[dict]] = {}
    stats = None
    with httpx.Client() as client:
        for mode in modes:
            records, mode_stats = run_mode(client, mode, selected, db, truth, out_dir / mode, args, dataset)
            by_mode[mode] = records
            stats = mode_stats or stats

    for mode, records in by_mode.items():
        print_mode_table(mode, records)
    if "none" in by_mode and "stateful" in by_mode:
        print_comparison(by_mode)
    if stats:
        print(f"\n  Stateful catalog: {stats}")
    print(f"  Results written to {out_dir}\n")


if __name__ == "__main__":
    main()
