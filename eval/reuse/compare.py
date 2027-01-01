import argparse
import json
import sys
from pathlib import Path

from eval.config import RESULTS_DIR
from eval.movies.queries import primary_quality

ORDER = ["none", "stateful", "semweave", "semviews", "octopus"]


def resolve(run: str) -> Path:
    path = Path(run)
    if not path.exists():
        path = RESULTS_DIR / run
    if not path.is_dir():
        sys.exit(f"run not found: {run} (looked in . and {RESULTS_DIR})")
    return path


def load(dirs: list[Path]) -> dict[tuple[str, str], dict[str, dict]]:
    out: dict[tuple[str, str], dict[str, dict]] = {}
    for d in dirs:
        for f in sorted(d.rglob("summary.json")):
            s = json.loads(f.read_text())
            if "system" in s and "bench" in s:
                out.setdefault((s["bench"], s["key"]), {})[s["system"]] = s
    return out


def _fingerprint(s: dict) -> tuple:
    rows = s.get("dataset") or {"rows": s.get("rows"), "sample": s.get("sample"), "sample_seed": s.get("sample_seed")}
    return json.dumps(rows, sort_keys=True), tuple(s["order"])


def _quality(rec: dict) -> float | None:
    q = primary_quality(rec.get("metrics") or {}) if not rec.get("error") else None
    return q[0] if q else None


def compare(by_system: dict[str, dict]) -> dict:
    systems = sorted(by_system, key=lambda s: ORDER.index(s) if s in ORDER else len(ORDER))
    base = by_system.get("none")
    report = {"systems": systems, "queries": [], "totals": {}}
    order = by_system[systems[0]]["order"]
    for i, qid in enumerate(order):
        row = {"query": qid, "per_system": {}}
        for s in systems:
            rec = by_system[s]["queries"][i]
            row["per_system"][s] = {
                "calls": rec["calls"],
                "quality": _quality(rec),
                "error": rec["error"],
                "no_reuse_ops": rec.get("no_reuse_ops") or [],
                "match": rec.get("match"),
            }
        report["queries"].append(row)
    for s in systems:
        t = dict(by_system[s]["totals"])
        if base is not None and base["totals"]["calls"]:
            t["calls_saved_vs_none"] = round(1 - t["calls"] / base["totals"]["calls"], 4)
        t["adaptations"] = by_system[s].get("adaptations") or []
        report["totals"][s] = t
    return report


def _f(v, fmt: str = ".3f") -> str:
    return "—" if v is None else format(v, fmt)


def print_report(key: str, report: dict) -> None:
    systems = report["systems"]
    w = max(9, *(len(s) + 1 for s in systems))
    print(f"\n{'━' * (10 + 2 * w * len(systems))}\n  {key}")
    print(
        f"  {'':<8}"
        + "".join(f"{'calls':>{w}}" for _ in systems)
        + "  │"
        + "".join(f"{'quality':>{w}}" for _ in systems)
    )
    print(f"  {'Query':<8}" + "".join(f"{s:>{w}}" for s in systems) + "  │" + "".join(f"{s:>{w}}" for s in systems))
    for row in report["queries"]:
        ps = row["per_system"]
        calls = "".join(f"{('ERR' if ps[s]['error'] else format(ps[s]['calls'], ',')):>{w}}" for s in systems)
        qual = "".join(f"{_f(ps[s]['quality']):>{w}}" for s in systems)
        flag = " *" if any(ps[s]["no_reuse_ops"] for s in systems if s not in ("none", "stateful")) else ""
        print(f"  {row['query'][:8]:<8}{calls}  │{qual}{flag}")
    print(
        f"\n  {'System':<10}{'Calls':>10}{'Saved':>8}{'Tokens':>13}{'Latency':>10}{'Quality':>9}{'F1':>8}{'Met':>7}  Calls by purpose"
    )
    for s in systems:
        t = report["totals"][s]
        purposes = ", ".join(f"{k} {v:,}" for k, v in (t.get("by_purpose") or {}).items())
        saved = t.get("calls_saved_vs_none")
        print(
            f"  {s:<10}{t['calls']:>10,}{(_f(100 * saved, '+.0f') + '%') if saved is not None else '—':>8}"
            f"{t['total_tokens']:>13,}{t['latency_s']:>9.1f}s{_f(t.get('mean_quality')):>9}{_f(t.get('mean_f1')):>8}"
            f"{_f(t.get('met_rate'), '.2f'):>7}  {purposes}" + (f"  [errors {t['errors']}]" if t.get("errors") else "")
        )
    if any(r["per_system"][s]["no_reuse_ops"] for r in report["queries"] for s in systems):
        print("  * a baseline ran an operator of this query without reuse (projection or pair filter), like none")
    for s in systems:
        if report["totals"][s]["adaptations"]:
            print(f"  {s}: endpoint adaptations: {'; '.join(report['totals'][s]['adaptations'])}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare the systems of one or more eval.reuse.run output directories.")
    ap.add_argument("runs", nargs="+", help="eval.reuse.run --out directories (path, or name under results/)")
    ap.add_argument(
        "--json", type=Path, default=None, help="Also write the report here (default: <first run>/compare.json)"
    )
    args = ap.parse_args()
    dirs = [resolve(r) for r in args.runs]
    data = load(dirs)
    if not data:
        sys.exit("no eval.reuse.run summary.json found")
    full = {}
    for (bench, key), by_system in sorted(data.items()):
        prints = {s: _fingerprint(v) for s, v in by_system.items()}
        if len(set(prints.values())) > 1:
            print(f"\n  {bench}/{key}: systems ran on different rows or query orders, not compared:")
            for s, p in prints.items():
                print(f"    {s}: rows {p[0]}, {len(p[1])} queries")
            continue
        report = compare(by_system)
        print_report(f"{bench}: {key}", report)
        full[f"{bench}/{key}"] = report
    out = args.json or dirs[0] / "compare.json"
    out.write_text(json.dumps(full, indent=1, default=str))
    print(f"\n  Report written to {out}\n")


if __name__ == "__main__":
    main()
