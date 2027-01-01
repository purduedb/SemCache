PLAN_TITLE = "Plan — LLM calls without caching (one call per row sent; nothing is executed)"


def mode_lines(per_pass: int, modes: list[str], passes: dict[str, int] | None = None) -> list[str]:
    lines = []
    for m in modes:
        n = (passes or {}).get(m, 1)
        total = per_pass * n
        times = f" ({n} × {per_pass:,})" if n > 1 else ""
        if m == "none":
            lines.append(f"  {m:<17}{total:>14,} calls{times}  (exact)")
        else:
            extra = " + a few intent/judge calls per query" if m == "stateful" else ""
            lines.append(f"  {m:<17}{'≤ ' + format(total, ','):>14} calls{times}  (no reuse at all{extra})")
    return lines


def print_footer(per_pass: int, modes: list[str], passes: dict[str, int] | None = None) -> None:
    print("\n  By mode:")
    for line in mode_lines(per_pass, modes, passes):
        print(line)
    total = sum(per_pass * (passes or {}).get(m, 1) for m in modes)
    print(f"  {'whole run':<17}{'≤ ' + format(total, ','):>14} calls  (if nothing is reused)\n")
