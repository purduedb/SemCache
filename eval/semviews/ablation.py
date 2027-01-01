import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from eval.config import MODEL, RESULTS_DIR
from eval.semviews.data import DATASETS, WORKLOADS
from eval.server import server

BASELINE = "none"

DEFAULTS = {
    "SEMCACHE_STATE_DB": ":memory:",
    "SEMCACHE_JUDGE": "llm",
    "SEMCACHE_JEV_PRIMITIVE": "noul",
    "SEMCACHE_INTENT": "1",
    "SEMCACHE_LIFT": "eager",
    "SEMCACHE_EVOLVE": "0",
    "SEMCACHE_VERIFY": "0",
    "SEMCACHE_PREFILTER": "0",
    "SEMCACHE_CREATE_CONCEPTS": "base,task",
    "SEMCACHE_MATCH_CONCEPTS": "base,task",
    "LLM_PLAN_MODEL": "",
}

SUITES: dict[str, dict[str, dict[str, str]]] = {
    "design": {
        "default": {},
        "plan_model": {},
        "jev": {"SEMCACHE_JUDGE": "jev"},
        "jev_choice": {"SEMCACHE_JUDGE": "jev", "SEMCACHE_JEV_PRIMITIVE": "choice"},
        "evolution": {"SEMCACHE_EVOLVE": "1"},
        "reactive": {"SEMCACHE_LIFT": "reactive"},
    },
    "intent": {
        "intent_before": {"SEMCACHE_PREFILTER": "1"},
        "intent_after": {"SEMCACHE_INTENT": "0"},
    },
    "concepts": {
        "base_and_task": {"SEMCACHE_PREFILTER": "1"},
        "base_only": {
            "SEMCACHE_PREFILTER": "1",
            "SEMCACHE_CREATE_CONCEPTS": "base",
            "SEMCACHE_MATCH_CONCEPTS": "base",
        },
        "task_only": {
            "SEMCACHE_PREFILTER": "1",
            "SEMCACHE_CREATE_CONCEPTS": "task",
            "SEMCACHE_MATCH_CONCEPTS": "task",
        },
    },
}


def variant_settings(suite: str, label: str, plan_model: str | None) -> dict[str, str]:
    settings = {**DEFAULTS, **SUITES[suite].get(label, {})}
    if label == "plan_model":
        settings["LLM_PLAN_MODEL"] = plan_model or ""
    return settings


def workload_args(args: argparse.Namespace) -> list[str]:
    return [
        "--datasets",
        args.dataset,
        "--workloads",
        args.workload,
        "--seed",
        str(args.seed),
        "--sample",
        str(args.sample),
        "--sample-seed",
        str(args.sample_seed),
        "--max-queries",
        str(args.max_queries),
    ]


def run_variant(label: str, settings: dict[str, str], out_dir: Path, args: argparse.Namespace) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    trace = out_dir / "trace.jsonl"
    trace.unlink(missing_ok=True)
    env = {**os.environ, **settings, "SEMCACHE_TRACE": str(trace.resolve())}
    mode = "none" if label == BASELINE else "stateful"
    with server(args.port, env, out_dir / "server.log") as url:
        subprocess.run(
            [sys.executable, "-m", "eval.semviews.run", *workload_args(args), "--modes", mode, "--out", str(out_dir)],
            env={**env, "SEMCACHE_URL": url},
            check=True,
        )


def summarize(out_dir: Path) -> dict:
    summary = json.loads(next(out_dir.glob("*/*/*/summary.json")).read_text())
    queries = summary["queries"]
    return {
        **summary["totals"],
        "reused": sum(q["match"] in ("EXACT", "DERIVABLE", "PARTIAL") for q in queries),
        "base_concepts": sum(c["kind"] == "base" for c in summary["created_concepts"]),
    }


def print_results(results: dict[str, dict]) -> None:
    base = results.get(BASELINE)
    print(
        f"\n  {'Variant':<16}{'Calls':>9}{'Saved':>8}{'Tokens':>12}{'Latency':>10}{'Reused':>8}{'Base':>6}"
        f"{'P':>8}{'R':>8}{'F1':>8}"
    )
    print(f"  {'─' * 91}")
    for label, t in results.items():
        saved = f"{100 * (1 - t['calls'] / base['calls']):.0f}%" if base and base["calls"] else "—"
        print(
            f"  {label:<16}{t['calls']:>9,}{saved:>8}{t['total_tokens']:>12,}{t['latency_s']:>9.1f}s{t['reused']:>8}"
            f"{t['base_concepts']:>6}{t['mean_precision']!s:>8}{t['mean_recall']!s:>8}{t['mean_f1']!s:>8}"
            + (f"  errors={t['errors']}" if t["errors"] else "")
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SemCache design variants, each on its own server.")
    parser.add_argument("--suite", choices=list(SUITES), required=True)
    parser.add_argument(
        "--variants",
        nargs="+",
        metavar="NAME",
        default=None,
        help="Variants of the suite to run (default: all that the given options allow)",
    )
    parser.add_argument("--plan-model", default=None, metavar="MODEL", help="Plan model of the plan_model variant")
    parser.add_argument("--no-baseline", action="store_true", help="Skip the run without caching")
    parser.add_argument("--dataset", choices=DATASETS, default="goemotions")
    parser.add_argument("--workload", choices=WORKLOADS, default="WR")
    parser.add_argument("--seed", type=int, default=0, help="Workload order (default 0)")
    parser.add_argument("--sample", type=int, default=500, help="Rows to sample, 0 = all (default 500)")
    parser.add_argument("--sample-seed", type=int, default=0, help="Seed for --sample (default 0)")
    parser.add_argument("--max-queries", type=int, default=15, help="First N predicates, 0 = all (default 15)")
    parser.add_argument("--port", type=int, default=8100, help="Port of the variants' servers (default 8100)")
    parser.add_argument("--out", type=Path, default=None, help="Output directory (default: results/<time>-<suite>)")
    args = parser.parse_args()

    has_jev = bool(os.environ.get("TYPESAFE_API_KEY", "").strip())
    suite = SUITES[args.suite]
    unavailable = {
        label
        for label, settings in suite.items()
        if (settings.get("SEMCACHE_JUDGE") == "jev" and not has_jev) or (label == "plan_model" and not args.plan_model)
    }
    labels = args.variants or [label for label in suite if label not in unavailable]
    if unknown := set(labels) - set(suite):
        parser.error(f"unknown variants {sorted(unknown)}; suite {args.suite} has {list(suite)}")
    if missing := set(labels) & unavailable:
        parser.error(f"{sorted(missing)} need TYPESAFE_API_KEY (jev) or --plan-model (plan_model)")
    if skipped := sorted(unavailable - set(labels)):
        print(f"Skipping {', '.join(skipped)}: TYPESAFE_API_KEY or --plan-model not set")
    if not args.no_baseline:
        labels = [BASELINE, *labels]

    out_dir = (args.out or RESULTS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}-{args.suite}").resolve()
    results: dict[str, dict] = {}
    for label in labels:
        settings = variant_settings(args.suite, label, args.plan_model)
        print(f"\n=== {label}", flush=True)
        run_variant(label, settings, out_dir / label, args)
        results[label] = {**summarize(out_dir / label), "settings": settings}
        (out_dir / "ablation.json").write_text(
            json.dumps({"model": MODEL["model"], "workload": workload_args(args), "results": results}, indent=1)
        )
    print_results(results)
    print(f"\n  Results written to {out_dir}\n")


if __name__ == "__main__":
    main()
