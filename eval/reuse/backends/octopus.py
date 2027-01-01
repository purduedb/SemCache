import sys
from collections import defaultdict

import httpx
import litellm

from eval.config import MODEL, PROJECT_ROOT
from eval.movies.queries import Ctx
from eval.reuse import compat
from eval.reuse.common import Backend, usage

SCRIPTS = PROJECT_ROOT / "baselines" / "octopus_vision" / "scripts"


def _load_octopus():
    if not (SCRIPTS / "query_parser.py").exists():
        raise SystemExit(f"{SCRIPTS} is missing; clone the baselines with  bash baselines/setup.sh clone")
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    import connect_api
    import query_parser

    return connect_api, query_parser


class OctopusBackend(Backend):
    name = "octopus"

    def __init__(self, client: httpx.Client | None, chunk: int = 0):
        self.client = client
        self.chunk = chunk
        self.connect_api, self.qp = _load_octopus()
        self.qp._MAX_PG_IDENT_LEN = 10_000
        self.qp.DEFAULT_MODEL = MODEL["model"]
        self._match_usage: list[dict] = []
        self.connect_api.call_gemini_with_usage = self._complete
        self.connect_api.load_env = lambda *a, **k: None
        self.reset()

    def reset(self) -> None:
        self.tags: dict[str, dict[str, dict[str, bool]]] = defaultdict(lambda: defaultdict(dict))

    def _complete(self, prompt: str, *, model: str = "", temperature: float = 0.0, **_) -> dict:
        resp = litellm.completion(
            model=compat.litellm_model(MODEL["model"], MODEL["base_url"]),
            api_base=MODEL["base_url"],
            api_key=MODEL["secret"],
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            drop_params=True,
        )
        u = resp.usage
        used = {"prompt_tokens": int(u.prompt_tokens or 0), "output_tokens": int(u.completion_tokens or 0)}
        self._match_usage.append(used)
        return {"text": resp.choices[0].message.content or "", "usage": used}

    def filter(self, inst: str, table: dict) -> tuple[list[str], dict, dict]:
        qp = self.qp
        store = self.tags[table["attributes"][0]]
        ids = table["ids"]

        self._match_usage.clear()
        existing = sorted(c for c, values in store.items() if values)
        pred = qp.SemanticPredicate(nl=inst, predicate_type="subjective_semantic", agent_prompt=inst)
        col, rel, why = qp.match_predicate_to_cached(pred.nl, existing)
        if col is not None:
            pred.tag_column, pred.tag_relation = col, rel
            pred.tag_negated = rel == "NEGATION"
            pred.tag_inherit = {"BROADER": "TRUE", "NARROWER": "FALSE"}.get(rel)

        settled: dict[str, bool] = {}
        if col is not None:
            cached = store[col]
            for rid in ids:
                value = cached.get(rid)
                if value is None:
                    continue
                if pred.tag_negated:
                    value = not value
                if pred.tag_inherit is not None and value != (pred.tag_inherit == "TRUE"):
                    continue
                settled[rid] = value

        pending = [i for i, rid in enumerate(ids) if rid not in settled]
        direct = Ctx(self.client, mode="none", chunk=self.chunk, allowed_columns=[table["attributes"]])
        if pending:
            sub = {
                "attributes": table["attributes"],
                "ids": [ids[i] for i in pending],
                "data": [table["data"][i] for i in pending],
            }
            passed = set(direct.filter(inst, sub))
            settled.update({ids[i]: ids[i] in passed for i in pending})

        store[qp.tag_write_column(pred)].update(settled)

        match_prompt = sum(u["prompt_tokens"] for u in self._match_usage)
        match_out = sum(u["output_tokens"] for u in self._match_usage)
        used = usage(
            direct.calls + len(self._match_usage),
            direct.prompt_tokens + match_prompt,
            direct.completion_tokens + match_out,
            rows=direct.calls,
            match=len(self._match_usage),
        )
        details = {
            "relation": rel,
            "cached_tag": col,
            "why": why,
            "reused_rows": len(ids) - len(pending),
            "write_tag": qp.tag_write_column(pred),
            "tags": len(existing),
        }
        return [rid for rid in ids if settled.get(rid)], used, details

    def info(self) -> dict:
        return {
            "relation_model": MODEL["model"],
            "rows": "SemCache sem_filter, forced=true",
            "recheck": "none (RECHECK_TAU 0: every tag trusted)",
        }
