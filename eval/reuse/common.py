import re
from collections import Counter
from typing import Any

import httpx

from eval.config import API_BASE
from eval.movies.queries import Ctx

SYSTEMS: dict[str, tuple[str, str]] = {
    "none": ("SemCache operators, caching disabled (forced=true): no reuse", "semcache"),
    "stateful": ("SemCache stateful cache (latent-attribute reuse)", "semcache"),
    "semviews": ("SemViews certified filter over semantic views (lotus-semviews, live through LOTUS)", "lotus"),
    "semweave": ("SemWeave (SemViews' reimplementation): top-k predicate relations decide rows", "lotus"),
    "octopus": ("OCTOPUS tag store: predicate relation match, tags reused per row", "semcache"),
}

ENVIRONMENTS = {
    "semcache": "uv run python -m eval.reuse.run",
    "lotus": (
        "uv run --no-project --python 3.12 --with-requirements baselines/lotus_requirements.txt "
        "python -m eval.reuse.run"
    ),
}


def usage(calls: int = 0, prompt_tokens: int = 0, completion_tokens: int = 0, **by_purpose: int) -> dict:
    return {
        "calls": calls,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "by_purpose": {k: v for k, v in by_purpose.items() if v},
    }


class Backend:
    name = "backend"

    def reset(self) -> None:
        pass

    def set_universe(self, table: dict) -> None:
        pass

    def set_langex(self, langex: dict[str, str]) -> None:
        pass

    def supports(self, table: dict) -> bool:
        return len(table["attributes"]) == 1

    def filter(self, inst: str, table: dict) -> tuple[list[str], dict, dict]:
        raise NotImplementedError

    def info(self) -> dict:
        return {}


def to_langex(inst: str, column: str) -> str:
    if "{" + column + "}" in inst:
        return inst
    marked, n = re.subn(rf"\b{re.escape(column)}\b", "{" + column + "}", inst, count=1)
    return marked if n else f"{inst.rstrip('.')}: {{{column}}}"


class BackendCtx(Ctx):
    def __init__(
        self,
        backend: Backend,
        client: httpx.Client | None,
        chunk: int = 0,
        verbose: bool = False,
        allowed_columns: list[list[str]] | None = None,
        plan: bool = False,
    ):
        super().__init__(client, mode="none", chunk=chunk, verbose=verbose, allowed_columns=allowed_columns, plan=plan)
        self.backend = backend
        self.by_purpose: Counter = Counter()
        self.details: list[dict] = []
        self.fallback: list[str] = []

    def filter(self, inst: str, table: dict) -> list[str]:
        if self.plan or not self.backend.supports(table):
            return self._fallback("filter", lambda: super(BackendCtx, self).filter(inst, table))
        if table["attributes"] not in self.allowed_columns:
            raise ValueError(f"refusing to send columns {table['attributes']} to the LLM")
        kept, used, details = self.backend.filter(inst, table)
        self.calls += used["calls"]
        self.prompt_tokens += used["prompt_tokens"]
        self.completion_tokens += used["completion_tokens"]
        self.tokens += used["total_tokens"]
        self.requests += 1
        self.by_purpose.update(used.get("by_purpose") or {})
        self.details.append({"inst": inst, "rows": len(table["ids"]), "calls": used["calls"], **details})
        return kept

    def project(self, inst: str, table: dict, output_schema: dict[str, str]) -> dict[str, dict]:
        return self._fallback("project", lambda: super(BackendCtx, self).project(inst, table, output_schema))

    def _fallback(self, op: str, run) -> Any:
        before = self.calls
        if not self.plan and self.client is None:
            raise RuntimeError(
                f"{self.backend.name} has no {op} over these columns; it runs without reuse through "
                f"SemCache (forced=true), which needs the server at {API_BASE}"
            )
        out = run()
        self.fallback.append(op)
        self.by_purpose["no_reuse"] += self.calls - before
        return out
