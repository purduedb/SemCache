import logging
import time

import lotus
import numpy as np
import pandas as pd
from lotus.ast import LazyFrame
from lotus.models import LM
from lotus.types import CascadeArgs
from semviews.adapters.lotus.judge import FLIP, MAP, SYSTEM, _cond
from semviews.adapters.lotus.optimizer import LotusOracle, ViewFilterNode, ViewOptimizer
from semviews.baselines import Ctx as SVCtx
from semviews.baselines import semweave
from semviews.catalog import UNKNOWN, Catalog, View
from semviews.ids import row_id
from semviews.operators.region_filter import CertConfig
from semviews.operators.reuse_filter import Targets
from semviews.relate import Embedder, predicate_text

from eval.config import MODEL
from eval.reuse import compat
from eval.reuse.common import Backend, to_langex, usage

PAPER_OPERATOR = dict(
    active_rounds=8,
    active_chunk=50,
    active_chunk_frac=0.05,
    without_replacement=True,
    plan_margin=0.5,
    delta_splits=(0.5, 0.7, 0.9),
)


class _CapturingOptimizer(ViewOptimizer):
    def optimize(self, nodes, train_data=None):
        out = super().optimize(nodes, train_data)
        self.created = [n for n in out if isinstance(n, ViewFilterNode)]
        return out


def _usage(lm: LM) -> tuple[int, int]:
    u = lm.stats.physical_usage
    return int(u.prompt_tokens), int(u.completion_tokens)


def make_lm(batch: int = 64, rpm: int | None = None) -> LM:
    logging.getLogger("lotus").setLevel(logging.ERROR)
    lm = LM(
        model=compat.litellm_model(MODEL["model"], MODEL["base_url"]),
        api_base=MODEL["base_url"],
        api_key=MODEL["secret"],
        max_batch_size=batch,
        rate_limit=rpm,
    )
    lotus.settings.configure(lm=lm, enable_cache=False)
    return lm


class _LotusBackend(Backend):
    def __init__(self, lm: LM):
        self.lm = lm
        self.langex: dict[str, str] = {}
        self.record = "text"

    def set_langex(self, langex: dict[str, str]) -> None:
        self.langex = dict(langex)

    def expression(self, inst: str, column: str) -> str:
        return self.langex.get(inst) or to_langex(inst, column)

    @staticmethod
    def frame(table: dict) -> tuple[str, pd.DataFrame]:
        col = table["attributes"][0]
        return col, pd.DataFrame({col: [row[0] for row in table["data"]]})


class SemViewsBackend(_LotusBackend):
    name = "semviews"

    def __init__(self, lm: LM, precision: float = 0.9, recall: float = 0.9, delta: float = 0.05, op_seed: int = 0):
        super().__init__(lm)
        self.targets = CascadeArgs(precision_target=precision, recall_target=recall, failure_probability=delta)
        self.cfg = CertConfig(**PAPER_OPERATOR, use_views=True)
        self.op_seed = op_seed
        self.reset()

    def reset(self) -> None:
        self.catalog = Catalog("reuse", 0)
        self.n = 0

    def filter(self, inst: str, table: dict) -> tuple[list[str], dict, dict]:
        col, df = self.frame(table)
        langex = self.expression(inst, col)
        before = _usage(self.lm)
        opt = _CapturingOptimizer(self.catalog, cfg=self.cfg, seed=self.op_seed * 100_003 + self.n)
        self.n += 1
        lf = LazyFrame().sem_filter(langex, cascade_args=self.targets.model_copy(), return_all=True)
        out = lf.optimize([opt]).execute(df)
        stats = (opt.created[0].last_stats if opt.created else None) or {}
        mask = out.iloc[:, -1].to_numpy().astype(bool)
        after = _usage(self.lm)
        by_purpose = {k: int(v) for k, v in (stats.get("by_purpose") or {}).items()}
        used = usage(int(stats.get("oracle_calls", 0)), after[0] - before[0], after[1] - before[1], **by_purpose)
        details = {
            "langex": langex,
            "views": len(self.catalog.views),
            "semviews": {
                k: stats[k]
                for k in ("views", "n_shape", "n_refit", "plan_x", "plan_a", "plan_o", "n_x", "n_a", "close_steps")
                if k in stats
            },
        }
        return [table["ids"][i] for i in np.flatnonzero(mask)], used, details

    def info(self) -> dict:
        return {
            "operator": PAPER_OPERATOR,
            "targets": {
                "precision": self.targets.precision_target,
                "recall": self.targets.recall_target,
                "delta": self.targets.failure_probability,
            },
            "helper_model": None,
        }


class SemWeaveBackend(_LotusBackend):
    name = "semweave"

    def __init__(self, lm: LM, k: int = 5):
        super().__init__(lm)
        self.k = k
        self.embedder = Embedder()
        self.reset()

    def reset(self) -> None:
        self.catalog = Catalog("reuse", 0)
        self.texts: dict[str, str] = {}
        self.pred_emb: dict[str, np.ndarray] = {}
        self.relations: dict[tuple[str, str], str] = {}
        self.n = 0

    def _judge(self, pairs: list[tuple[str, str]]) -> int:
        todo, seen = [], set()
        for q, p in pairs:
            if (q, p) in self.relations or frozenset((q, p)) in seen:
                continue
            seen.add(frozenset((q, p)))
            if self.texts[q] == self.texts[p]:
                self.relations[(q, p)] = self.relations[(p, q)] = "equivalent"
            else:
                todo.append((q, p))
        if not todo:
            return 0
        msgs = [
            [
                {"role": "system", "content": SYSTEM},
                {
                    "role": "user",
                    "content": f"Records are {self.record}s.\nA: {_cond(self.texts[q], self.record)}\n"
                    f"B: {_cond(self.texts[p], self.record)}",
                },
            ]
            for q, p in todo
        ]
        outputs = self.lm(msgs, show_progress_bar=False).outputs
        for (q, p), o in zip(todo, outputs):
            label = (o or "").strip().strip(".").lower().replace(" ", "_")
            rel = MAP.get(label) or next((v for key, v in MAP.items() if key in label), "unrelated")
            self.relations[(q, p)] = rel
            self.relations[(p, q)] = FLIP.get(rel, rel)
        return len(todo)

    def filter(self, inst: str, table: dict) -> tuple[list[str], dict, dict]:
        col, df = self.frame(table)
        langex = self.expression(inst, col)
        positions = self.catalog.ensure_rows([row_id([row[0]]) for row in table["data"]])
        pid = f"p{self.n:03d}"
        self.n += 1
        self.texts[pid] = langex
        self.pred_emb[pid] = self.embedder.embed([predicate_text(langex)])[0]
        before = _usage(self.lm)

        q = self.pred_emb[pid]
        cands = sorted(
            (c for c in self.catalog.views if c in self.pred_emb), key=lambda c: -float(self.pred_emb[c] @ q)
        )[: self.k]
        judge_calls = self._judge([(pid, c) for c in cands])
        if any(self.relations.get((pid, c)) == "exclusive" for c in cands):
            implied = [a for a in cands if self.relations.get((pid, a)) in ("implies", "equivalent")]
            judge_calls += self._judge([(a, c) for a in implied for c in cands if a != c])
        judged = _usage(self.lm)

        sub = Catalog("filter", len(positions))
        for vid, v in self.catalog.views.items():
            sub.register(View(vid, v.text, v.model, v.labels[positions].copy(), v.provenance[positions].copy()))
        oracle = LotusOracle(self.lm, df, langex, np.arange(len(positions)), pid)
        ctx = SVCtx(oracle, sub, self.texts, pred_emb=self.pred_emb, relations=self.relations)
        t0 = time.perf_counter()
        res = semweave(ctx, pid, Targets(), np.random.default_rng(0), k=self.k)
        label_s = time.perf_counter() - t0
        after = _usage(self.lm)

        v = sub.get(pid)
        labels = np.full(self.catalog.n_rows, UNKNOWN, dtype=np.int8)
        prov = np.zeros(self.catalog.n_rows, dtype=np.int8)
        labels[positions], prov[positions] = v.labels, v.provenance
        self.catalog.register(View(pid, langex, self.lm.model, labels, prov))

        rows = int(oracle.meter.calls)
        used = usage(rows + judge_calls, after[0] - before[0], after[1] - before[1], rows=rows, judge=judge_calls)
        used["judge_tokens"] = (judged[0] - before[0]) + (judged[1] - before[1])
        details = {
            "langex": langex,
            "pid": pid,
            "reused_rows": res.stats.get("reused_rows"),
            "relations": res.stats.get("relations"),
            "label_s": round(label_s, 2),
        }
        return [table["ids"][i] for i in np.flatnonzero(res.mask)], used, details

    def info(self) -> dict:
        return {
            "k": self.k,
            "judge": "semviews.adapters.lotus.judge prompt, live, one call per unordered pair",
            "embedder": "sentence-transformers/all-MiniLM-L6-v2 (SemViews' Embedder)",
        }
