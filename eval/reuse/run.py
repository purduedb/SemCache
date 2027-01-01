import argparse
import json
import sys
import time
import traceback
from collections import Counter
from datetime import datetime
from pathlib import Path

import httpx

from eval.config import API_BASE, MODEL, MOVIE_DIR, RESULTS_DIR, SEMVIEWS_DIR
from eval.movies.data import LLM_COLUMN, PAIR_COLUMNS, describe, describe_line, review_table
from eval.movies.data import load as load_movies
from eval.movies.queries import QUERIES, Ctx, match_summary, primary_quality
from eval.reuse import compat
from eval.reuse.common import ENVIRONMENTS, SYSTEMS, Backend, BackendCtx
from eval.semviews.data import (
    DATASETS,
    TEXT_COLUMN,
    WORKLOADS,
    dataset_dir,
    load_labels,
    load_predicates,
    load_table,
    score,
    workload_order,
    workloads,
)
from eval.server import reset, server_ok

BENCHES = ["movies", "semviews"]
RECORD_NOUN = {"movies": "movie review", "goemotions": "social media comment"}


def make_backend(system: str, args: argparse.Namespace, client: httpx.Client | None) -> Backend | None:
    if system in ("none", "stateful"):
        return None
    compat.install()
    if system in ("semviews", "semweave"):
        from eval.reuse.backends.semviews import SemViewsBackend, SemWeaveBackend, make_lm

        lm = make_lm(args.batch, args.rpm)
        if system == "semviews":
            return SemViewsBackend(lm, args.precision, args.recall, args.delta, args.op_seed)
        return SemWeaveBackend(lm, k=args.semweave_k)
    if system == "octopus":
        from eval.reuse.backends.octopus import OctopusBackend

        return OctopusBackend(client, chunk=args.chunk)
    raise ValueError(system)


def start_workload(
    system: str,
    backend: Backend | None,
    client: httpx.Client | None,
    universe: dict,
    langex: dict[str, str],
    record: str,
) -> None:
    if client is not None and server_ok():
        reset(client)
    if backend is not None:
        backend.reset()
        backend.set_universe(universe)
        backend.set_langex(langex)
        backend.record = record


def trace_tags(client: httpx.Client | None, **tags) -> None:
    tags = {k: v for k, v in tags.items() if v is not None}
    compat.set_tags(tags)
    if client is not None:
        client.headers["X-SemCache-Trace-Tags"] = json.dumps(tags)


def make_ctx(
    system: str,
    backend: Backend | None,
    client: httpx.Client | None,
    args: argparse.Namespace,
    allowed: list[list[str]],
) -> Ctx:
    if backend is None:
        return Ctx(client, mode=system, chunk=args.chunk, verbose=args.verbose, allowed_columns=allowed)
    return BackendCtx(backend, client, chunk=args.chunk, verbose=args.verbose, allowed_columns=allowed)


def usage_fields(ctx: Ctx, latency: float) -> dict:
    by_purpose = dict(getattr(ctx, "by_purpose", {}) or {})
    if not by_purpose and ctx.calls:
        by_purpose = {"semcache": ctx.calls}
    return {
        "latency_s": round(latency, 2),
        "prompt_tokens": ctx.prompt_tokens,
        "completion_tokens": ctx.completion_tokens,
        "total_tokens": ctx.tokens,
        "calls": ctx.calls,
        "by_purpose": by_purpose,
        "by_model": ctx.by_model,
        "requests": ctx.requests,
        "match": match_summary(ctx.tasks),
        "no_reuse_ops": list(getattr(ctx, "fallback", [])),
    }


def ctx_extra(ctx: Ctx) -> dict:
    return {"tasks": ctx.tasks, "details": getattr(ctx, "details", [])}


def totals(records: list[dict]) -> dict:
    ok = [r for r in records if not r["error"]]
    quality = [q[0] for q in (primary_quality(r["metrics"]) for r in ok) if q]
    purposes: Counter = Counter()
    for r in ok:
        purposes.update(r["by_purpose"])
    out = {
        "queries": len(records),
        "errors": len(records) - len(ok),
        "calls": sum(r["calls"] for r in ok),
        "total_tokens": sum(r["total_tokens"] for r in ok),
        "prompt_tokens": sum(r["prompt_tokens"] for r in ok),
        "completion_tokens": sum(r["completion_tokens"] for r in ok),
        "latency_s": round(sum(r["latency_s"] for r in ok), 2),
        "by_purpose": dict(purposes),
        "mean_quality": round(sum(quality) / len(quality), 4) if quality else None,
    }
    f1 = [r["metrics"]["f1"] for r in ok if isinstance(r["metrics"].get("f1"), (int, float))]
    out["mean_f1"] = round(sum(f1) / len(f1), 4) if f1 else None
    met = [r["metrics"]["met"] for r in ok if "met" in r["metrics"]]
    out["met_rate"] = round(sum(met) / len(met), 4) if met else None
    return out


SYSTEM_SETTINGS = {"semviews": ["precision", "recall", "delta", "op_seed"], "semweave": ["semweave_k"]}


class SettingsMismatch(Exception):
    pass


def run_settings(args: dict, model: str) -> dict:
    keys = ["sample", "sample_seed", "chunk", *SYSTEM_SETTINGS.get(args["system"], [])]
    return {"model": model, **{k: args[k] for k in keys}}


def selected_queries(args: argparse.Namespace) -> list:
    return [q for q in QUERIES if (not args.queries or q.id in args.queries) and q.id not in args.skip]


def workload_orders(args: argparse.Namespace) -> dict[str, list[str]]:
    if args.bench == "movies":
        return {"movies": [q.id for q in selected_queries(args)]}
    return {f"{d}/{w}": ids for d, w, ids in semviews_jobs(args)}


def workload_dir(out: Path, bench: str, key: str, system: str) -> Path:
    return out / "movies" / system if bench == "movies" else out / "semviews" / key / system


def is_done(out: Path, args: argparse.Namespace, key: str, order: list[str]) -> bool:
    f = workload_dir(out, args.bench, key, args.system) / "summary.json"
    if not f.exists():
        return False
    s = json.loads(f.read_text())
    if s["queries"] and s["queries"][0].get("run_tag") != args.tag:
        return False
    had = s["settings"]
    want = run_settings(vars(args), MODEL["model"])
    diff = [f"{k}: {had.get(k)} there, {v} now" for k, v in want.items() if had.get(k) != v]
    if s["order"] != order:
        diff.append(f"queries: {' '.join(s['order'])} there, {' '.join(order)} now")
    if diff:
        raise SettingsMismatch(
            f"{f.parent} was run with other settings ({'; '.join(diff)}); use the same ones or another output directory"
        )
    return s["totals"]["errors"] == 0


def _print_line(rec: dict) -> None:
    if rec["error"]:
        print(f"  ERROR: {rec['error']}")
        return
    q = primary_quality(rec["metrics"])
    purposes = ", ".join(f"{k}={v:,}" for k, v in rec["by_purpose"].items())
    print(
        f"  calls={rec['calls']:,} ({purposes or '—'})  tokens={rec['total_tokens']:,}  latency={rec['latency_s']:.1f}s"
        + (f"  {q[1]}={q[0]:.3f}" if q else "")
        + (f"  match={rec['match']}" if rec.get("match") else "")
    )


def run_movies(
    system: str, backend: Backend | None, client: httpx.Client | None, args: argparse.Namespace, out: Path
) -> dict:
    db, truth = load_movies(MOVIE_DIR, args.sample, args.sample_seed)
    dataset = describe(db, args.sample, args.sample_seed)
    selected = selected_queries(args)
    out_dir = workload_dir(out, "movies", "movies", system)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n[movies · {system}] {describe_line(dataset, MOVIE_DIR)}")
    print(f"  queries: {', '.join(q.id for q in selected)}")
    start_workload(system, backend, client, review_table(db.of()), {}, RECORD_NOUN["movies"])

    records = []
    for q in selected:
        print(f"\n[movies · {system} / {q.id}] {q.description} ({q.operator}) ...", flush=True)
        trace_tags(client, run=args.tag, system=system, bench="movies", workload="movies", query=q.id)
        ctx = make_ctx(system, backend, client, args, [[LLM_COLUMN], PAIR_COLUMNS])
        t0 = time.perf_counter()
        try:
            result, error = q.run(ctx, db), None
        except Exception as exc:
            result, error = None, f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
        latency = time.perf_counter() - t0
        metrics = {}
        if result:
            try:
                metrics = q.score(result, db, truth)
            except Exception as exc:
                error = f"scoring failed: {type(exc).__name__}: {exc}"
                traceback.print_exc()
        rec = {
            "system": system,
            "run_tag": args.tag,
            "bench": "movies",
            "query": q.id,
            "description": q.description,
            "operator": q.operator,
            **usage_fields(ctx, latency),
            "result_rows": len(result.rows) if result else None,
            "metrics": metrics,
            "error": error,
        }
        records.append(rec)
        (out_dir / f"{q.id}.json").write_text(
            json.dumps(
                {
                    **rec,
                    **ctx_extra(ctx),
                    "columns": result.columns if result else None,
                    "rows": result.rows if result else None,
                },
                indent=1,
                default=str,
            )
        )
        _print_line(rec)
    summary = {
        "system": system,
        "bench": "movies",
        "key": "movies",
        "dataset": dataset,
        "settings": run_settings(vars(args), MODEL["model"]),
        "order": [q.id for q in selected],
        "totals": totals(records),
        "queries": records,
        "backend": backend.info() if backend else {"mode": system},
        "adaptations": compat.adaptations(),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    return summary


def semviews_jobs(args: argparse.Namespace) -> list[tuple[str, str, list[str]]]:
    jobs = []
    for d in dict.fromkeys(args.datasets):
        have = workloads(SEMVIEWS_DIR, d)
        for w in dict.fromkeys(args.workloads):
            if w not in have:
                print(f"Skipping {d}/{w}: {d} has no {w} workload")
                continue
            ids = workload_order(SEMVIEWS_DIR, d, w, args.seed)
            jobs.append((d, w, ids[: args.max_queries] if args.max_queries else ids))
    return jobs


def run_semviews(
    system: str,
    backend: Backend | None,
    client: httpx.Client | None,
    args: argparse.Namespace,
    out: Path,
    keys: list[str],
) -> list[dict]:
    summaries = []
    for d, w, ids in semviews_jobs(args):
        if f"{d}/{w}" not in keys:
            continue
        table = load_table(SEMVIEWS_DIR, d, args.sample, args.sample_seed)
        preds = load_predicates(SEMVIEWS_DIR, d)
        raw = json.loads((dataset_dir(SEMVIEWS_DIR, d) / "predicates.json").read_text())
        langex = {p["inst"]: p["langex"] for p in raw}
        positives = load_labels(SEMVIEWS_DIR, d, table)
        order = [preds[i] for i in ids]
        info = {
            "dataset": d,
            "workload": w,
            "seed": args.seed,
            "rows": len(table.ids),
            "sample": args.sample or None,
            "sample_seed": args.sample_seed if args.sample else None,
        }
        out_dir = workload_dir(out, "semviews", f"{d}/{w}", system)
        out_dir.mkdir(parents=True, exist_ok=True)
        request = table.request()
        start_workload(system, backend, client, request, langex, RECORD_NOUN[d])

        records = []
        for idx, p in enumerate(order):
            print(f"[{d}/{w} · {system}] {idx + 1}/{len(order)} {p.id}: {p.inst}", flush=True)
            trace_tags(client, run=args.tag, system=system, bench="semviews", workload=f"{d}/{w}", query=p.id)
            ctx = make_ctx(system, backend, client, args, [[TEXT_COLUMN]])
            t0 = time.perf_counter()
            try:
                returned, error = ctx.filter(p.inst, request), None
            except Exception as exc:
                returned, error = None, f"{type(exc).__name__}: {exc}"
                traceback.print_exc()
            latency = time.perf_counter() - t0
            metrics = score(returned, positives[p.id], len(table.ids)) if returned is not None else {}
            rec = {
                "system": system,
                "run_tag": args.tag,
                "bench": "semviews",
                **info,
                "query_idx": idx,
                "query": p.id,
                "inst": p.inst,
                "rephrase_of": p.rephrase_of,
                **usage_fields(ctx, latency),
                "metrics": metrics,
                "error": error,
            }
            records.append(rec)
            (out_dir / f"{idx:02d}_{p.id}.json").write_text(
                json.dumps({**rec, **ctx_extra(ctx), "returned": returned}, indent=1, default=str)
            )
            _print_line(rec)
        summary = {
            "system": system,
            "bench": "semviews",
            "key": f"{d}/{w}",
            **info,
            "order": [p.id for p in order],
            "settings": run_settings(vars(args), MODEL["model"]),
            "totals": totals(records),
            "queries": records,
            "backend": backend.info() if backend else {"mode": system},
            "adaptations": compat.adaptations(),
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
        summaries.append(summary)
    return summaries


def print_plan(args: argparse.Namespace) -> None:
    from eval.movies.run import plan_calls, print_plan_table
    from eval.plan import PLAN_TITLE

    print(f"\n{PLAN_TITLE}")
    if args.bench == "movies":
        db, _ = load_movies(MOVIE_DIR, args.sample, args.sample_seed)
        selected = selected_queries(args)
        print(f"Dataset : {describe_line(describe(db, args.sample, args.sample_seed), MOVIE_DIR)}")
        print_plan_table(plan_calls(selected, db, args.chunk))
    else:
        from eval.semviews.run import print_plan as sv_plan

        sv_plan(semviews_jobs(args), [args.system], args)


def build_parser() -> argparse.ArgumentParser:
    ids = [q.id for q in QUERIES]
    ap = argparse.ArgumentParser(
        description="Reuse comparison: run one system on SemBench movies or SemViews workloads."
    )
    ap.add_argument("--system", choices=list(SYSTEMS), required=True)
    ap.add_argument("--bench", choices=BENCHES, required=True)
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        metavar="DIR",
        help="Results directory shared by the systems of one comparison (default: results/<ts>-reuse)",
    )
    ap.add_argument("--sample", type=int, default=0, metavar="K", help="Use K sampled rows (default: all)")
    ap.add_argument("--sample-seed", type=int, default=0, metavar="S", help="Seed for --sample (default 0)")
    ap.add_argument("--chunk", type=int, default=0, metavar="N", help="Rows per SemCache request (default: one)")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument(
        "--tag",
        default=None,
        metavar="T",
        help="Label of this run (e.g. run2): recorded with every query and added to every SEMCACHE_TRACE "
        "record, with the system, bench, workload and query",
    )
    ap.add_argument(
        "--resume",
        action="store_true",
        help="Skip workloads --out already holds for this system and --tag (finished, no failed query, same "
        "settings); one that stopped midway runs again from its first query",
    )
    ap.add_argument("--plan", action="store_true", help="Only count the LLM calls without reuse; send nothing")
    g = ap.add_argument_group("movies")
    g.add_argument("--queries", nargs="*", metavar="ID", choices=ids, help="Only these queries (in q1..q10 order)")
    g.add_argument(
        "--skip",
        nargs="*",
        metavar="ID",
        choices=ids,
        default=[],
        help="Skip these queries (e.g. --skip q5 q6 q7 for the pair joins)",
    )
    g = ap.add_argument_group("semviews")
    g.add_argument("--datasets", nargs="+", choices=DATASETS, default=["goemotions"])
    g.add_argument("--workloads", nargs="+", choices=WORKLOADS, default=["WR"])
    g.add_argument("--seed", type=int, default=0, help="Upstream workload order (default 0)")
    g.add_argument("--max-queries", type=int, default=0, metavar="N", help="Only the first N predicates per workload")
    g = ap.add_argument_group("semviews / semweave (LOTUS)")
    g.add_argument("--precision", type=float, default=0.9, help="SemViews precision target (default 0.9)")
    g.add_argument("--recall", type=float, default=0.9, help="SemViews recall target (default 0.9)")
    g.add_argument("--delta", type=float, default=0.05, help="SemViews failure probability (default 0.05)")
    g.add_argument("--op-seed", type=int, default=0, help="Seed of SemViews' sampling (default 0)")
    g.add_argument("--semweave-k", type=int, default=5, help="SemWeave: most similar earlier predicates (default 5)")
    g.add_argument("--batch", type=int, default=64, help="LOTUS LM max batch size (default 64)")
    g.add_argument("--rpm", type=int, default=None, help="LOTUS LM requests per minute (default: no limit)")
    return ap


def main() -> None:
    args = build_parser().parse_args()

    if args.plan:
        print_plan(args)
        return
    orders = workload_orders(args)
    if args.resume:
        if args.out is None:
            sys.exit("--resume needs --out")
        try:
            finished = [key for key, order in orders.items() if is_done(args.out, args, key, order)]
        except SettingsMismatch as exc:
            sys.exit(f"ERROR: {exc}")
        for key in finished:
            print(f"Already in {args.out}, skipped: {args.system} on {key}")
            del orders[key]
        if not orders:
            return
    env = SYSTEMS[args.system][1]
    needs_server = args.system in ("none", "stateful", "octopus") or args.bench == "movies"
    client = httpx.Client() if needs_server or server_ok() else None
    if needs_server and not server_ok():
        sys.exit(
            f"ERROR: SemCache server not reachable at {API_BASE} (needed by {args.system} on {args.bench}: "
            f"{'its own operators' if args.system in ('none', 'stateful') else 'rows / operators run without reuse'})."
            f"\nStart it with:  uv run --env-file .env uvicorn semcache.app:app"
        )

    out = args.out or RESULTS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}-reuse"
    out.mkdir(parents=True, exist_ok=True)
    print(f"\nReuse comparison — {args.system}: {SYSTEMS[args.system][0]}")
    print(f"Bench   : {args.bench}   Model: {MODEL['model']}   Environment: {ENVIRONMENTS[env].split(' -m ')[0]}")
    print(f"Output  : {out}")
    backend = make_backend(args.system, args, client)
    started = datetime.now().isoformat(timespec="seconds")
    try:
        if args.bench == "movies":
            summaries = [run_movies(args.system, backend, client, args, out)]
        else:
            summaries = run_semviews(args.system, backend, client, args, out, list(orders))
    finally:
        if backend is not None:
            backend.reset()
    trace_tags(client)
    entry = {
        "system": args.system,
        "tag": args.tag,
        "bench": args.bench,
        "started": started,
        "finished": datetime.now().isoformat(timespec="seconds"),
        "model": MODEL["model"],
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "backend": backend.info() if backend else {"mode": args.system},
        "adaptations": compat.adaptations(),
        "totals": {s["key"]: s["totals"] for s in summaries},
    }
    with open(out / "runs.jsonl", "a") as f:
        f.write(json.dumps(entry, default=str) + "\n")
    print(f"\n  {'Workload':<24}{'Calls':>10}{'Tokens':>13}{'Latency':>10}{'Quality':>9}")
    for s in summaries:
        t = s["totals"]
        print(
            f"  {s['key']:<24}{t['calls']:>10,}{t['total_tokens']:>13,}{t['latency_s']:>9.1f}s"
            f"{t['mean_quality'] if t['mean_quality'] is not None else '—':>9}"
        )
    if compat.adaptations():
        print(f"  Endpoint adaptations: {'; '.join(compat.adaptations())}")
    print(f"\n  Results written to {out}  (compare: uv run python -m eval.reuse.compare {out})\n")


if __name__ == "__main__":
    main()
