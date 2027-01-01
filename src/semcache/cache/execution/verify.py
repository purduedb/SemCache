import math
import random
import time
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Any

from semcache.cache.core.types import DType, agree
from semcache.models.models import Usage


def sample_rows(rows: list[int], rate: float, rng: random.Random) -> list[int]:
    if not rows or rate <= 0:
        return []
    k = min(len(rows), math.ceil(rate * len(rows)))
    return sorted(rng.sample(rows, k))


@dataclass
class SelfCheck:
    rows: list[int]
    future: Future[tuple[dict[int, dict], Usage]]
    wait_s: float = 0.0

    def result(self) -> tuple[dict[int, dict], Usage]:
        t0 = time.perf_counter()
        try:
            return self.future.result()
        finally:
            self.wait_s = round(time.perf_counter() - t0, 4)


def report(groups: dict[str, list[int]], derived: dict[int, Any], direct: dict[int, Any], dtype: DType) -> dict:
    out_groups = []
    compared = agreed = 0
    for key, rows in groups.items():
        g_cmp = g_agree = g_sampled = 0
        for i in rows:
            if i not in derived:
                continue
            g_sampled += 1
            if direct.get(i) is None:
                continue
            g_cmp += 1
            g_agree += agree(direct[i], derived[i], dtype)
        compared += g_cmp
        agreed += g_agree
        out_groups.append(
            {"base": key, "rows": len(rows), "sampled": g_sampled, "agree": g_agree, "disagree": g_cmp - g_agree}
        )
    return {
        "at_risk": sum(len(r) for r in groups.values()),
        "sampled": len(derived),
        "compared": compared,
        "agreed": agreed,
        "agreement": round(agreed / compared, 4) if compared else None,
        "strata": out_groups,
    }
