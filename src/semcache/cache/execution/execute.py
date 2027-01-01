import contextvars
import json
import logging
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Literal

from semcache.cache.catalog.store import StatefulStore
from semcache.cache.core.config import StatefulConfig
from semcache.cache.core.llm import UsageMeter, batch_json
from semcache.cache.core.types import (
    Concept,
    Edge,
    Intent,
    Task,
    canonical_json,
    coerce,
    content_hash,
    to_dtype,
)
from semcache.cache.execution.verify import SelfCheck, report, sample_rows
from semcache.cache.judging.joint_judge import JointPlan, JointTask, judge_window
from semcache.cache.judging.judge import Judge
from semcache.cache.planning.containment import common_words, literals, prefilter, rule_match
from semcache.cache.planning.decompose import mapping_messages, resolve_unmatched
from semcache.cache.planning.evolve import Evolution, evolve, finalize
from semcache.cache.planning.match import (
    MatchResult,
    _derive_from_verdict,
    _record,
    candidate_concepts,
    match,
    new_judgment,
    record_match,
    unmatched,
)
from semcache.cache.planning.normalize import build_tasks, normalize
from semcache.cache.planning.reactive import resolve_reactive
from semcache.llm_client import tracing
from semcache.models.models import ModelConfig, OperatorResult, TableData, Usage
from semcache.operators.sem_filter import semantic_filter_operator
from semcache.operators.sem_project import semantic_project_operator

logger = logging.getLogger(__name__)

JOINT_MODES = ("joint", "hybrid")

_CHECK_WORKERS = 16

_EXTRACT_PROMPT = """\
You are a data extraction operator. Given one data row, return JSON only with exactly this key:
- "value" ({dtype}): {description}
"""


@dataclass
class Request:
    op_kind: Literal["filter", "project"]
    inst: str
    output_schema: dict[str, str] | None
    model_config: ModelConfig
    plan_config: ModelConfig


@dataclass
class TaskRun:
    task: Task
    concept: Concept | None
    edge: Edge | None
    match_class: str
    via: str
    answer_hashes: list[str] = field(default_factory=list)
    extracted: set[int] = field(default_factory=set)
    known: set[int] = field(default_factory=set)
    hashes: list[str] = field(default_factory=list)
    base: list[Any] = field(default_factory=list)
    derived: list[Any] = field(default_factory=list)
    answer: list[Any] = field(default_factory=list)
    source: list[str | None] = field(default_factory=list)
    groups: dict[str, list[int]] = field(default_factory=dict)
    misses: list[int] = field(default_factory=list)
    unresolved: list[int] = field(default_factory=list)
    check: dict[int, Any] = field(default_factory=dict)
    check_direct: dict[int, Any] = field(default_factory=dict)
    self_check: SelfCheck | None = None
    evolution: Evolution | None = None
    reactive: dict | None = None
    speculation: str | None = None
    prefilter: dict | None = None

    @property
    def hit_rows(self) -> set[int]:
        return {i for rows in self.groups.values() for i in rows}


@dataclass
class PlanInput:
    op_kind: Literal["filter", "project"]
    model_config: ModelConfig
    inst: str
    table: TableData
    output_schema: dict[str, str] | None = None


@dataclass
class WindowGroup:
    key: str
    intent: Intent
    size: int
    concept: Concept | None = None


@dataclass
class GroupMember:
    group: WindowGroup
    match_class: str
    derivation: str | None
    confidence: float
    reason: str


@dataclass
class Speculation:
    meter: UsageMeter
    mode: str = "parallel"
    intents: dict[str, Intent | None] = field(default_factory=dict)
    matches: dict[str, MatchResult] = field(default_factory=dict)
    groups: dict[str, GroupMember] = field(default_factory=dict)
    prefilter: dict[str, dict] = field(default_factory=dict)
    rank: int | None = None


@dataclass
class PlannedOp:
    req: Request
    table: TableData
    tasks: list[Task]
    runs: list[TaskRun]
    meter: UsageMeter
    check: SelfCheck | None = None


def _extract_messages(concept: Concept, row: dict) -> list[dict]:
    desc = f"{concept.name}: {concept.definition}"
    dtype = concept.dtype
    if dtype == "list":
        dtype = "array of strings"
        desc += (
            f" Return a JSON array of every value that applies to this row (an empty array if none),"
            f" from {json.dumps(concept.domain)}; add another value only if none of these fits."
        )
    elif concept.domain:
        desc += f" Use one of {json.dumps(concept.domain)} when applicable."
    return [
        {"role": "system", "content": _EXTRACT_PROMPT.format(dtype=dtype, description=desc)},
        {"role": "user", "content": f"Row: {json.dumps({c: row[c] for c in concept.input_cols})}"},
    ]


class StatefulExecutor:
    def __init__(self, store: StatefulStore, cfg: StatefulConfig, judge: Judge):
        self.store = store
        self.cfg = cfg
        self.judge = judge
        self.rng = random.Random(cfg.seed)
        self._check_pool = (
            ThreadPoolExecutor(max_workers=_CHECK_WORKERS, thread_name_prefix="semcache-check") if cfg.verify else None
        )

    def start_check(self, inp: PlanInput) -> SelfCheck | None:
        if self._check_pool is None or not inp.table.data:
            return None
        try:
            return self._start_check(inp)
        except Exception:
            logger.exception("could not start the self-check of %r", inp.inst)
            return None

    def _start_check(self, inp: PlanInput) -> SelfCheck | None:
        table = inp.table
        tasks = build_tasks(inp.op_kind, inp.inst, table, inp.model_config.model, inp.output_schema)
        if not tasks:
            return None
        rows = [dict(zip(table.attributes, r)) for r in table.data]
        open_rows: set[int] = set()
        for task in tasks:
            stored = self.store.lookup_answers(task.sig, [content_hash(r, task.input_cols) for r in rows])
            open_rows.update(i for i, v in enumerate(stored) if v is None)
        sampled = sample_rows(sorted(open_rows), self.cfg.verify_rate, self.rng)
        if not sampled:
            return None
        req = Request(inp.op_kind, inp.inst, inp.output_schema, inp.model_config, inp.model_config)
        with tracing(phase="verify"):
            ctx = contextvars.copy_context()
        return SelfCheck(sampled, self._check_pool.submit(ctx.run, self._direct, tasks, table, sampled, req))

    def _resolve(
        self,
        plan_config: ModelConfig,
        tasks: list[Task],
        table: TableData,
        meter: UsageMeter,
        spec: Speculation | None = None,
    ) -> list[TaskRun]:
        runs: list[TaskRun | None] = [None] * len(tasks)
        model = tasks[0].model
        unresolved: list[int] = []
        for i, task in enumerate(tasks):
            edge = self.store.get_active_edge(task.sig)
            concept = self.store.get_concept(edge.concept_id) if edge else None
            if edge and concept:
                runs[i] = TaskRun(task, concept, edge, "EXACT" if edge.is_identity else "DERIVABLE", "task_sig")
            else:
                unresolved.append(i)

        if not unresolved:
            return runs

        can_base, can_task = "base" in self.cfg.create_concepts, "task" in self.cfg.create_concepts

        reactive = self.cfg.lift == "reactive"
        joint_first = spec is not None and spec.mode in JOINT_MODES and tasks[unresolved[0]].sig in spec.matches
        if (
            can_task
            and not reactive
            and not joint_first
            and len(self.store.usable_concepts(model, table.attributes)) < self.cfg.lift_min_neighbors
        ):
            first, unresolved = unresolved[0], unresolved[1:]
            concept, edge, _ = resolve_unmatched(self.store, self.cfg, tasks[first], None, neighbors=0)
            runs[first] = TaskRun(tasks[first], concept, edge, "NONE", "task_cache")
        if not unresolved:
            return runs

        if not can_base and not self.store.usable_concepts(model, table.attributes, kinds=self.cfg.match_concepts):
            for i in unresolved:
                concept, edge, _ = resolve_unmatched(self.store, self.cfg, tasks[i], None, neighbors=0)
                runs[i] = TaskRun(tasks[i], concept, edge, "NONE", "task_cache" if concept else "no_concept")
            return runs

        if self.cfg.intent or (spec is not None and spec.mode in ("rule", *JOINT_MODES)):
            intents = self._intents(plan_config, [tasks[i] for i in unresolved], table, meter, spec)
        else:
            intents = [None] * len(unresolved)
        prefilters: dict[int, dict] = {}
        for i, intent in zip(unresolved, intents):
            task = tasks[i]
            result, used = self._match(plan_config, task, intent, table, meter, spec)
            if result.prefilter is not None:
                prefilters[i] = result.prefilter
            if result.concept is not None:
                edge = self.store.create_edge(
                    task.sig,
                    result.concept.concept_id,
                    result.kind,
                    result.expr,
                    {"matched_by": result.judge, "class": result.match_class},
                    judge=result.judge,
                    force_verify=result.force_verify,
                    uncertain_values=result.uncertain_values,
                )
                if result.judgment_id:
                    self.store.attach_judgment(result.judgment_id, edge.deriv_id)
                runs[i] = TaskRun(
                    task,
                    result.concept,
                    edge,
                    result.match_class,
                    "rule" if used == "rule" else "judge",
                    speculation=used,
                )
            else:
                member = spec.groups.get(task.sig) if spec is not None else None
                if member is not None:
                    runs[i] = self._apply_group(task, member, intent, table, result)
                    continue
                if intent is None and can_base:
                    intent = normalize(plan_config, [task], table, meter)[0]
                evo = (
                    evolve(self.store, self.cfg, plan_config, task, intent, result.judgments, table, meter)
                    if self.cfg.evolve and self.cfg.intent and can_base
                    else None
                )
                if evo is not None:
                    runs[i] = TaskRun(
                        task,
                        evo.concept,
                        evo.edge,
                        result.match_class,
                        f"evolve:{evo.action}",
                        evolution=evo,
                        speculation=used,
                    )
                    continue
                if reactive:
                    out = resolve_reactive(self.store, self.cfg, task, intent)
                    runs[i] = TaskRun(
                        task, out.concept, out.edge, result.match_class, out.via, reactive=out.info, speculation=used
                    )
                    continue
                neighbors = len(self.store.usable_concepts(task.model, table.attributes))
                concept, edge, lifted = resolve_unmatched(self.store, self.cfg, task, intent, neighbors)
                via = "lift" if lifted else "task_cache" if concept else "no_concept"
                runs[i] = TaskRun(task, concept, edge, result.match_class, via, speculation=used)
        for i, pre in prefilters.items():
            if runs[i] is not None:
                runs[i].prefilter = pre
        return runs

    def _intents(
        self,
        plan_config: ModelConfig,
        tasks: list[Task],
        table: TableData,
        meter: UsageMeter,
        spec: Speculation | None,
    ) -> list[Intent | None]:
        have = spec.intents if spec else {}
        missing = [t for t in tasks if t.sig not in have]
        read = dict(zip((t.sig for t in missing), normalize(plan_config, missing, table, meter))) if missing else {}
        return [have[t.sig] if t.sig in have else read[t.sig] for t in tasks]

    def _match(
        self,
        plan_config: ModelConfig,
        task: Task,
        intent: Intent | None,
        table: TableData,
        meter: UsageMeter,
        spec: Speculation | None,
    ) -> tuple[MatchResult, str | None]:
        if spec is not None and spec.mode == "rule":
            return rule_match(self.store, self.cfg, task, intent, table), "rule"
        pre = spec.matches.get(task.sig) if spec else None
        if pre is None or (spec.intents.get(task.sig) is not intent):
            return match(self.store, self.cfg, self.judge, plan_config, task, intent, table, meter), None
        if pre.concept is not None and pre.concept.concept_id not in {
            c.concept_id for c in candidate_concepts(self.store, self.cfg, task, table.attributes)
        }:
            dropped = unmatched(pre.judgments)
            dropped.candidates, dropped.label = pre.candidates, pre.label
            record_match(self.store, task, dropped)
            return dropped, "dropped"
        record_match(self.store, task, pre)
        return pre, "reused"

    def _apply_group(
        self,
        task: Task,
        member: GroupMember,
        intent: Intent | None,
        table: TableData,
        result: MatchResult,
    ) -> TaskRun:
        g = member.group
        if g.concept is not None and self.store.get_concept(g.concept.concept_id) is not None:
            expr = member.derivation
            if not expr and g.concept.dtype == task.dtype:
                expr = "value"
            ok = bool(expr) and self.store.expr_ok(expr, g.concept.dtype, task.dtype)
            if ok or (g.concept.dtype != "list" and 0 < len(g.concept.domain) <= 50):
                cls = "EXACT" if ok and expr.strip().lower() == "value" else "DERIVABLE"
                edge = self.store.create_edge(
                    task.sig,
                    g.concept.concept_id,
                    "expr" if ok else "map",
                    expr if ok else None,
                    {"matched_by": "joint_group", "group": g.key, "class": cls, "reason": member.reason},
                    judge="jointjudge:group",
                )
                logger.info(
                    "joint group %s: task %r reads %r via %s",
                    g.key,
                    task.instruction,
                    g.concept.name,
                    edge.expr or "value map",
                )
                return TaskRun(task, g.concept, edge, cls, "joint_group", speculation="group")
        lift_intent = replace(
            g.intent,
            derivation=member.derivation,
            input_cols=(intent.input_cols if intent and intent.input_cols else g.intent.input_cols or task.input_cols),
            decomposable=intent.decomposable if intent is not None else True,
            confidence=member.confidence,
        )
        neighbors = len(self.store.usable_concepts(task.model, table.attributes))
        concept, edge, lifted = resolve_unmatched(
            self.store, self.cfg, task, lift_intent, neighbors, reuse_evidence=True if g.size > 1 else None
        )
        if lifted:
            g.concept = concept
        via = "lift" if lifted else "task_cache" if concept else "no_concept"
        return TaskRun(task, concept, edge, result.match_class, via, speculation="group")

    def _prepare(self, run: TaskRun, table: TableData, req: Request, meter: UsageMeter) -> None:
        n = len(table.data)
        rows = [dict(zip(table.attributes, r)) for r in table.data]
        run.answer = [None] * n
        run.source = [None] * n

        run.answer_hashes = [content_hash(r, run.task.input_cols) for r in rows]
        for i, v in enumerate(self.store.lookup_answers(run.task.sig, run.answer_hashes)):
            if v is not None:
                run.answer[i], run.source[i] = v, "reused"
                run.known.add(i)

        if run.concept is None:
            run.misses = [i for i in range(n) if i not in run.known]
            return

        run.hashes = [content_hash(r, run.concept.input_cols) for r in rows]
        run.base = self.store.lookup(run.concept, run.hashes)
        for i in run.known:
            run.base[i] = None
        if run.concept.kind == "base":
            self._extract_base(run, rows, req.model_config, meter)
        run.misses = [i for i in range(n) if run.base[i] is None and i not in run.known]

        if run.edge.kind == "map":
            self._lift_distinct_values(run, req.plan_config, meter)
        run.derived = self.store.derive(run.concept, run.edge, run.base)

        groups: dict[str, list[int]] = defaultdict(list)
        for i in range(n):
            if run.base[i] is None:
                continue
            if run.derived[i] is None:
                run.unresolved.append(i)
            elif run.concept.dtype == "list":
                groups["derived:" + canonical_json(run.derived[i])].append(i)
            else:
                groups[canonical_json(run.base[i])].append(i)
        run.groups = dict(groups)

    def _extract_base(self, run: TaskRun, rows: list[dict], data_config: ModelConfig, meter: UsageMeter) -> None:
        pending: dict[str, int] = {}
        for i, value in enumerate(run.base):
            if value is None and i not in run.known:
                pending.setdefault(run.hashes[i], i)
        if not pending:
            return
        messages = [_extract_messages(run.concept, rows[i]) for i in pending.values()]
        with tracing(phase="extract"):
            results = batch_json(data_config, messages, meter)
        canon = self.store.canonicalize(run.concept, [(r or {}).get("value") for r in results])
        self.store.upsert_values(run.concept, [(h, v, "extracted") for h, v in zip(pending, canon)])
        values = dict(zip(pending, canon))
        for i, h in enumerate(run.hashes):
            if run.base[i] is None and i not in run.known and values.get(h) is not None:
                run.base[i] = values[h]
                run.extracted.add(i)

    def _lift_distinct_values(self, run: TaskRun, plan_config: ModelConfig, meter: UsageMeter) -> None:
        mapping = self.store.get_value_map(run.edge.deriv_id)
        pending = sorted({canonical_json(b) for b in run.base if b is not None} - mapping.keys())
        if not pending:
            return
        with tracing(phase="value_map"):
            results = batch_json(
                plan_config, [mapping_messages(run.task, run.concept, json.loads(k)) for k in pending], meter
            )
        new = {k: coerce((r or {}).get("answer"), run.task.dtype) for k, r in zip(pending, results)}
        self.store.put_value_map(run.edge.deriv_id, new)
        logger.info("mapped %d distinct %r values for task %r", len(new), run.concept.name, run.task.instruction)

    def _requests(self, runs: list[TaskRun]) -> dict[int, list[int]]:
        requests: dict[int, list[int]] = defaultdict(list)
        for r, run in enumerate(runs):
            for i in (*run.misses, *run.unresolved):
                requests[i].append(r)
        return requests

    @staticmethod
    def _direct(tasks: list[Task], table: TableData, row_ids: list[int], req: Request) -> tuple[dict[int, dict], Usage]:
        sub = TableData(
            attributes=table.attributes, ids=[str(i) for i in row_ids], data=[table.data[i] for i in row_ids]
        )
        if req.op_kind == "filter":
            result = semantic_filter_operator(req.model_config, req.inst, sub)
            kept = set(result.data.ids or [])
            return {i: {"answer_0": str(i) in kept} for i in row_ids}, result.usage
        result = semantic_project_operator(req.model_config, req.inst, sub, req.output_schema or {})
        out: dict[int, dict] = {}
        for i, values in zip(row_ids, result.data.data):
            projected = dict(zip(result.data.attributes, values))
            out[i] = {f"answer_{r}": projected.get(task.output_attr) for r, task in enumerate(tasks)}
        return out, result.usage

    def _answer_directly(self, planned: "PlannedOp") -> None:
        req, table, runs, meter, check = planned.req, planned.table, planned.runs, planned.meter, planned.check
        requests = self._requests(runs)
        results: dict[int, dict] = {}

        def direct(row_ids: list[int]) -> None:
            if row_ids:
                with tracing(phase="direct"):
                    answers, usage = self._direct(planned.tasks, table, row_ids, req)
                results.update(answers)
                meter.add_usage(usage, req.model_config.model)

        sampled = set(check.rows) if check else set()
        direct(sorted(set(requests) - sampled))
        if check:
            try:
                checked, usage = check.result()
            except Exception:
                logger.exception("self-check of %r failed; nothing is compared", req.inst)
                direct(sorted(set(requests) & sampled))
            else:
                meter.add_usage(usage, req.model_config.model)
                results.update(checked)
                for r, run in enumerate(runs):
                    run.self_check = check
                    for i in sampled & run.hit_rows:
                        run.check[i] = run.derived[i]
                        run.check_direct[i] = coerce(checked[i].get(f"answer_{r}"), run.task.dtype)
        self._absorb(runs, requests, results)

    def _absorb(self, runs: list[TaskRun], requests: dict[int, list[int]], results: dict[int, dict]) -> None:
        task_values: dict[int, list[tuple[str, Any, str]]] = defaultdict(list)
        answers: dict[int, list[tuple[str, Any]]] = defaultdict(list)
        for i, fields in requests.items():
            res = results.get(i, {})
            for r in fields:
                run = runs[r]
                ans = coerce(res.get(f"answer_{r}"), run.task.dtype)
                run.answer[i] = ans
                answers[r].append((run.answer_hashes[i], ans))
                run.source[i] = "extracted"
                if run.concept is not None and run.concept.kind == "task" and run.edge.is_identity:
                    task_values[r].append((run.hashes[i], ans, "direct"))

        for r, items in answers.items():
            self.store.upsert_answers(runs[r].task.sig, items)
        for r, values in task_values.items():
            self.store.upsert_values(runs[r].concept, values)

    def _finish(self, run: TaskRun, n: int, meter_calls: int) -> dict:
        cfg = self.cfg
        drawn = {
            "drawn": len(run.self_check.rows) if run.self_check else 0,
            "wait_s": run.self_check.wait_s if run.self_check else 0.0,
        }
        if run.concept is None:
            llm_rows = n - len(run.known)
            summary = {
                "task": run.task.output_attr or "filter",
                "match_class": "EXACT" if run.known else "NONE",
                "via": run.via,
                "plan": "reuse" if llm_rows == 0 else "direct",
                "reused_answers": len(run.known),
                "reactive": run.reactive,
                "speculation": run.speculation,
                "prefilter": run.prefilter,
                "n": n,
                "hits": 0,
                "misses": llm_rows,
                "verified": 0,
                "agreed": 0,
                "strata": [],
                "sample_agreement": None,
                "verification": {**drawn, "at_risk": 0, "sampled": 0, "compared": 0, "agreed": 0, "agreement": None}
                if cfg.verify
                else None,
            }
            self.store.log_execution(
                {
                    "task_sig": run.task.sig,
                    "op_kind": run.task.op_kind,
                    "instruction": run.task.instruction,
                    "match_class": summary["match_class"],
                    "plan": summary["plan"],
                    "concept_id": None,
                    "deriv_id": None,
                    "n": n,
                    "hits": len(run.known),
                    "misses": llm_rows,
                    "n_verified": 0,
                    "n_agree": 0,
                    "strata": [],
                    "calls": meter_calls,
                    "sample_agreement": None,
                }
            )
            return summary
        for i in run.hit_rows:
            if run.answer[i] is None:
                run.answer[i] = coerce(run.derived[i], run.task.dtype)
                run.source[i] = "extracted" if i in run.extracted else "reused" if run.edge.is_identity else "derived"

        groups = {k: [i for i in rows if run.answer[i] is not None] for k, rows in run.groups.items()}
        check = report(groups, run.check, run.check_direct, run.task.dtype) if cfg.verify else None
        observed = check["compared"] if check else 0
        observed_agree = check["agreed"] if check else 0
        self.store.record_outcome(run.edge.deriv_id, observed, observed_agree)
        if check and check["agreement"] is not None and check["agreement"] < 1.0:
            logger.info(
                "self-check %r on %r: %d/%d sampled derived answers agree with direct execution",
                run.task.instruction,
                run.concept.name,
                observed_agree,
                observed,
            )

        hits = len(run.hit_rows) + len(run.unresolved)
        reused_hits = hits - len(run.extracted)
        misses = len(run.misses) + len(run.extracted)
        match_class = run.match_class
        if match_class in ("EXACT", "DERIVABLE") and misses and reused_hits:
            match_class = "PARTIAL"
        llm_rows = sum(1 for s in run.source if s == "extracted")
        plan = (
            "reuse"
            if llm_rows == 0
            else "extract"
            if len(run.extracted) == n
            else "direct"
            if llm_rows == n
            else "partial_reuse"
        )
        summary = {
            "reused_answers": len(run.known),
            "task": run.task.output_attr or "filter",
            "match_class": match_class,
            "via": run.via,
            "plan": plan,
            "concept": run.concept.name,
            "concept_kind": run.concept.kind,
            "created_concept": {
                "concept_id": run.concept.concept_id,
                "name": run.concept.name,
                "kind": run.concept.kind,
                "definition": run.concept.definition,
                "dtype": run.concept.dtype,
                "domain": run.concept.domain,
                "input_cols": run.concept.input_cols,
                "supersedes": run.concept.supersedes,
            }
            if run.via in ("lift", "task_cache", "first_sighting", "evolve:generalize", "evolve:family", "evolve:new")
            else None,
            "reactive": run.reactive,
            "speculation": run.speculation,
            "prefilter": run.prefilter,
            "evolution": run.evolution.summary() if run.evolution else None,
            "derivation": run.edge.expr if run.edge.kind == "expr" else "value_map",
            "judge": run.edge.judge,
            "n": n,
            "hits": reused_hits,
            "misses": misses,
            "extracted": len(run.extracted),
            "verified": observed,
            "agreed": observed_agree,
            "sample_agreement": check["agreement"] if check else None,
            "verification": {
                **drawn,
                **{k: check[k] for k in ("at_risk", "sampled", "compared", "agreed", "agreement")},
            }
            if check
            else None,
            "strata": check["strata"]
            if check
            else [
                {"base": k, "rows": len(rows), "sampled": 0, "agree": 0, "disagree": 0} for k, rows in groups.items()
            ],
            "verified_mode": cfg.verify,
        }
        self.store.log_execution(
            {
                "task_sig": run.task.sig,
                "op_kind": run.task.op_kind,
                "instruction": run.task.instruction,
                "match_class": match_class,
                "plan": plan,
                "concept_id": run.concept.concept_id,
                "deriv_id": run.edge.deriv_id,
                "n": n,
                "hits": reused_hits,
                "misses": misses,
                "n_verified": observed,
                "n_agree": observed_agree,
                "strata": summary["strata"],
                "calls": meter_calls,
                "sample_agreement": summary["sample_agreement"],
            }
        )
        return summary

    def plan(self, inp: PlanInput, spec: Speculation | None = None) -> "PlannedOp":
        meter = spec.meter if spec else UsageMeter()
        tasks = build_tasks(inp.op_kind, inp.inst, inp.table, inp.model_config.model, inp.output_schema)
        req = Request(
            inp.op_kind, inp.inst, inp.output_schema, inp.model_config, self.cfg.plan_config(inp.model_config)
        )
        if not inp.table.data or not tasks:
            return PlannedOp(req, inp.table, tasks, [], meter)
        runs = self._resolve(req.plan_config, tasks, inp.table, meter, spec)
        return PlannedOp(req, inp.table, tasks, runs, meter)

    def speculate(
        self,
        inputs: list[PlanInput],
        wrap: Callable[[int], AbstractContextManager] | None = None,
        workers: int | None = None,
        mode: str = "parallel",
        wrap_window: Callable[[], AbstractContextManager] | None = None,
        order: bool = False,
    ) -> list[Speculation | None]:
        jobs: dict[int, tuple[ModelConfig, list[Task], TableData]] = {}
        neighbors: dict[tuple, int] = {}
        can_base, can_task = "base" in self.cfg.create_concepts, "task" in self.cfg.create_concepts
        for i, inp in enumerate(inputs):
            if not inp.table.data:
                continue
            tasks = build_tasks(inp.op_kind, inp.inst, inp.table, inp.model_config.model, inp.output_schema)
            todo = [t for t in tasks if self.store.get_active_edge(t.sig) is None]
            if not todo:
                continue
            model, attrs = inp.model_config.model, inp.table.attributes
            key = (model, tuple(attrs))
            if key not in neighbors:
                neighbors[key] = len(self.store.usable_concepts(model, attrs))
            if can_task and self.cfg.lift != "reactive" and neighbors[key] < self.cfg.lift_min_neighbors:
                if mode not in JOINT_MODES:
                    todo = todo[1:]
                neighbors[key] += 1
            if (
                not can_base
                and not self.store.usable_concepts(model, attrs, kinds=self.cfg.match_concepts)
                and not (can_task and "task" in self.cfg.match_concepts and neighbors[key])
            ):
                continue
            if todo:
                jobs[i] = (self.cfg.plan_config(inp.model_config), todo, inp.table)

        def work(i: int) -> Speculation | None:
            plan_config, todo, table = jobs[i]
            spec = Speculation(UsageMeter(), mode)
            try:
                with wrap(i) if wrap else nullcontext():
                    if self.cfg.intent or mode in ("rule", *JOINT_MODES):
                        intents = normalize(plan_config, todo, table, spec.meter)
                    else:
                        intents = [None] * len(todo)
                    for task, intent in zip(todo, intents):
                        spec.intents[task.sig] = intent
                        if mode == "parallel":
                            spec.matches[task.sig] = match(
                                self.store,
                                self.cfg,
                                self.judge,
                                plan_config,
                                task,
                                intent,
                                table,
                                spec.meter,
                                record=False,
                            )
            except Exception:
                logger.exception("speculative planning of op %d failed; it is planned sequentially", i)
                return None
            return spec

        out: list[Speculation | None] = [None] * len(inputs)
        if jobs:
            with ThreadPoolExecutor(
                max_workers=max(1, min(workers or len(jobs), len(jobs))), thread_name_prefix="semcache-plan"
            ) as pool:
                for i, spec in zip(jobs, pool.map(work, list(jobs))):
                    out[i] = spec
        if mode in JOINT_MODES:
            self._joint(inputs, jobs, out, wrap, wrap_window, order, filtered=mode == "hybrid")
        return out

    def _joint(
        self,
        inputs: list[PlanInput],
        jobs: dict,
        specs: list[Speculation | None],
        wrap,
        wrap_window,
        order: bool = False,
        filtered: bool = False,
    ) -> None:
        entries: list[tuple[int, Task, TableData, JointTask]] = []
        concepts: dict[str, tuple[Concept, list]] = {}
        observed: dict[str, list] = {}
        for i in jobs:
            spec = specs[i]
            if spec is None:
                continue
            _, todo, table = jobs[i]
            for task in todo:
                cands = candidate_concepts(self.store, self.cfg, task, table.attributes)
                if filtered:
                    kept, dropped, common = [], [], common_words(cands)
                    for c in cands:
                        if c.concept_id not in observed:
                            observed[c.concept_id] = self.store.observed_values(c.concept_id, 20)
                        keep, why = prefilter(
                            self.cfg, task, spec.intents.get(task.sig), c, observed[c.concept_id], common
                        )
                        (kept if keep else dropped).append(c)
                        logger.debug("prefilter %r vs %r: %s (%s)", task.instruction, c.name, keep, why)
                    spec.prefilter[task.sig] = {"kept": [c.name for c in kept], "dropped": [c.name for c in dropped]}
                    cands = kept
                for c in cands:
                    if c.concept_id not in concepts:
                        concepts[c.concept_id] = (
                            c,
                            observed.get(c.concept_id) or self.store.observed_values(c.concept_id, 20),
                        )
                jt = JointTask(
                    f"t{len(entries)}",
                    task,
                    spec.intents.get(task.sig),
                    [c.concept_id for c in cands],
                    rows=len(table.data),
                )
                entries.append((i, task, table, jt))
        if not entries:
            return
        first = entries[0][0]
        plan_config = jobs[first][0]
        label = f"{'hybridjudge' if filtered else 'jointjudge'}:{plan_config.model}"
        if filtered and len(entries) == 1 and not concepts:
            i, task, _, _ = entries[0]
            specs[i].matches[task.sig] = _record(self.store, task, [], None, None, label, record=False)
            logger.info("hybrid: no candidate left for %r; no judge call", task.instruction)
            return
        if filtered:
            logger.info(
                "hybrid prefilter: %d tasks, %d of %d candidate pairs kept, %d concepts to the judge",
                len(entries),
                sum(len(e[3].candidates) for e in entries),
                sum(
                    len(specs[e[0]].prefilter[e[1].sig]["kept"]) + len(specs[e[0]].prefilter[e[1].sig]["dropped"])
                    for e in entries
                ),
                len(concepts),
            )
        ctx = wrap_window() if wrap_window else (wrap(first) if wrap else nullcontext())
        try:
            with ctx:
                plan = judge_window(plan_config, [e[3] for e in entries], concepts, specs[first].meter, order)
        except Exception:
            logger.exception("joint judge failed; the window's tasks are judged one by one")
            plan = None
        if plan is None:
            logger.warning("joint judge gave no plan; the window's tasks are judged one by one")
            return
        groups = self._window_groups(plan, entries)
        if plan.order:
            pos = {tid: k for k, tid in enumerate(plan.order)}
            for i, _, _, jt in entries:
                k = pos.get(jt.task_id)
                if k is not None and (specs[i].rank is None or k < specs[i].rank):
                    specs[i].rank = k
        for i, task, table, jt in entries:
            v = plan.verdicts.get(jt.task_id)
            if v is None:
                continue
            spec = specs[i]
            rows = [dict(zip(table.attributes, r)) for r in table.data]
            judgments, result, chosen = [], None, None
            if v.concept_id is not None:
                j = new_judgment(self.store, self.cfg, concepts[v.concept_id][0], rows)
                j.decision = v.match_class
                j.probs = {"confidence": round(v.confidence, 4), "derivation": v.derivation, "joint": True}
                j.reasons = [v.reason]
                judgments = [j]
                if v.match_class in ("EXACT", "DERIVABLE"):
                    result = _derive_from_verdict(self.store, task, j, v.derivation, label)
                    chosen = j if result is not None else None
            spec.matches[task.sig] = _record(self.store, task, judgments, result, chosen, label, record=False)
            if v.group is not None and v.group in groups:
                spec.groups[task.sig] = GroupMember(
                    groups[v.group], v.match_class, v.derivation, v.confidence, v.reason
                )

    def _window_groups(self, plan: JointPlan, entries: list) -> dict[str, WindowGroup]:
        by_id = {jt.task_id: (task, jt) for _, task, _, jt in entries}
        out: dict[str, WindowGroup] = {}
        for key, ids in plan.members.items():
            g = plan.groups[key]
            dtype = to_dtype(g.dtype) if g.dtype != "list" else "list"
            domain = [d for d in (coerce(x, "string" if dtype == "list" else dtype) for x in g.domain) if d is not None]
            if dtype in ("string", "list"):
                for tid in ids:
                    for lit in literals(plan.verdicts[tid].derivation):
                        lit = lit.replace("''", "'")
                        if lit.lower() not in {str(d).lower() for d in domain}:
                            domain.append(lit)
            owner_task, owner = by_id[ids[0]]
            cols = owner.intent.input_cols if owner.intent and owner.intent.input_cols else owner_task.input_cols
            out[key] = WindowGroup(
                key,
                Intent(
                    concept=g.name,
                    definition=g.definition,
                    dtype=dtype,
                    domain=domain,
                    input_cols=list(cols),
                    decomposable=True,
                ),
                size=len(ids),
            )
        return out

    def remaining(self, planned: "PlannedOp") -> dict[str, int]:
        rows_needed: set[int] = set()
        value_map = 0
        rows = [dict(zip(planned.table.attributes, r)) for r in planned.table.data]
        for run in planned.runs:
            stored = self.store.lookup_answers(run.task.sig, [content_hash(r, run.task.input_cols) for r in rows])
            open_rows = [i for i, v in enumerate(stored) if v is None]
            if not open_rows:
                continue
            if run.concept is None:
                rows_needed.update(open_rows)
                continue
            base = self.store.lookup(run.concept, [content_hash(rows[i], run.concept.input_cols) for i in open_rows])
            rows_needed.update(i for i, b in zip(open_rows, base) if b is None)
            if run.edge.kind == "map":
                mapping = self.store.get_value_map(run.edge.deriv_id)
                value_map += len({canonical_json(b) for b in base if b is not None} - mapping.keys())
        return {"rows": len(rows_needed), "value_map": value_map}

    def pending_work(self, planned: "PlannedOp") -> tuple[set, set]:
        needed: set = set()
        produced: set = set()
        rows = [dict(zip(planned.table.attributes, r)) for r in planned.table.data]
        for run in planned.runs:
            answer_hashes = [content_hash(r, run.task.input_cols) for r in rows]
            stored = self.store.lookup_answers(run.task.sig, answer_hashes)
            open_rows = [i for i, v in enumerate(stored) if v is None]
            if not open_rows:
                continue
            if run.concept is None:
                needed.update(("direct", run.task.sig, answer_hashes[i]) for i in open_rows)
                continue
            hashes = [content_hash(rows[i], run.concept.input_cols) for i in open_rows]
            base = self.store.lookup(run.concept, hashes)
            missing = {("concept", run.concept.concept_id, h) for h, b in zip(hashes, base) if b is None}
            needed |= missing
            if run.concept.kind == "base" or run.edge.is_identity:
                produced |= missing
            if run.edge.kind == "map":
                mapping = self.store.get_value_map(run.edge.deriv_id)
                needed.update(
                    ("map", run.edge.deriv_id, k)
                    for k in {canonical_json(b) for b in base if b is not None} - mapping.keys()
                )
        return needed, produced

    def execute(self, planned: "PlannedOp") -> OperatorResult:
        req, table, runs, meter = planned.req, planned.table, planned.runs, planned.meter
        if not runs:
            return self._assemble(req.op_kind, table, planned.tasks, [], meter, [])
        n = len(table.data)
        for run in runs:
            self._prepare(run, table, req, meter)

        self._answer_directly(planned)
        for run in runs:
            if run.evolution is not None:
                finalize(self.store, self.cfg, run.evolution)

        summaries = [self._finish(run, n, meter.calls) for run in runs]
        for s in summaries:
            logger.info(
                "stateful %s %r: %s via %s, plan=%s, hits=%d misses=%d verified=%d sample_agreement=%s",
                req.op_kind,
                req.inst,
                s["match_class"],
                s["via"],
                s["plan"],
                s["hits"],
                s["misses"],
                s["verified"],
                s["sample_agreement"],
            )
        return self._assemble(req.op_kind, table, planned.tasks, runs, meter, summaries)

    def run(self, inp: PlanInput) -> OperatorResult:
        check = self.start_check(inp)
        planned = self.plan(inp)
        planned.check = check
        return self.execute(planned)

    def _assemble(
        self,
        op_kind: str,
        table: TableData,
        tasks: list[Task],
        runs: list[TaskRun],
        meter: UsageMeter,
        summaries: list[dict],
    ) -> OperatorResult:
        details: dict[str, Any] = {"tasks": summaries, "jev": meter.jev_summary(), "by_model": meter.by_model}
        if op_kind == "filter":
            keep = [i for i in range(len(table.data)) if runs and runs[0].answer[i] is True]
            data = TableData(
                attributes=table.attributes,
                ids=[table.ids[i] for i in keep] if table.ids else None,
                data=[table.data[i] for i in keep],
            )
            details["provenance"] = [runs[0].source[i] for i in keep] if runs else []
        else:
            attrs = [t.output_attr for t in tasks]
            data = TableData(
                attributes=attrs,
                ids=table.ids,
                data=[["" if run.answer[i] is None else run.answer[i] for run in runs] for i in range(len(table.data))],
            )
            details["provenance"] = [
                {run.task.output_attr: run.source[i] for run in runs} for i in range(len(table.data))
            ]
        return OperatorResult(data=data, usage=meter.to_usage(), details=details)
