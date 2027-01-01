import json
import logging
from dataclasses import dataclass, field
from typing import Any

from semcache.cache.catalog.store import StatefulStore
from semcache.cache.core.config import StatefulConfig
from semcache.cache.core.llm import UsageMeter, complete_json
from semcache.cache.core.types import (
    Concept,
    Intent,
    MatchClass,
    Task,
    canonical_json,
    content_hash,
    sql_literal,
)
from semcache.cache.judging import jev as J
from semcache.cache.judging.judge import Judge
from semcache.cache.judging.llm_judge import LLMJudge
from semcache.llm_client import tracing
from semcache.models.models import ModelConfig, TableData

logger = logging.getLogger(__name__)

_MAX_MAP_DOMAIN = 50

_LLM_JUDGE_PROMPT = """\
You decide whether a new semantic task can be answered from attributes that were already extracted \
for the same rows. You see only attribute definitions and observed values, never the rows.

Classify the relationship between the task and the best candidate attribute:
- EXACT: the task answer IS the attribute value (same meaning, same type).
- DERIVABLE: the task answer is a deterministic function of the attribute value for every row.
- NEAR_MISS: related but not the same latent attribute (e.g. manufacturer vs brand vs seller, \
cpu vendor vs laptop brand, overall sentiment vs sentiment about the acting). Look for these actively; \
reusing a near-miss silently gives wrong answers.
- NONE: no candidate determines the answer.

For DERIVABLE, give "derivation": a DuckDB SQL expression over the single column `value` using only \
comparisons, IN, AND/OR/NOT, CASE, CAST and simple string/number functions, written against the \
observed values (e.g. "value = 'negative'", "value IN ('Intel', 'AMD')"). Use null if the function is \
deterministic but not expressible that way (e.g. "is the manufacturer a US company?"). \
For a list-valued (dtype list) attribute, `value` is a list of strings: use list_contains(value, 'x') or list_has_any(value, ['x', 'y']).

Respond with JSON only: {"class": "...", "concept_id": "<id or null>", "derivation": "<expr or null>", \
"reason": "<one sentence>"}
"""


@dataclass
class Judgment:
    concept: Concept
    top_values: list[tuple[Any, int]]
    hits: int
    tau_accept: float
    probs: dict[str, float] = field(default_factory=dict)
    decision: str = "ESCALATE"
    reasons: list[str] = field(default_factory=list)
    judgment_id: str | None = None
    escalated: bool = False


@dataclass
class MatchResult:
    match_class: MatchClass
    concept: Concept | None = None
    kind: str | None = None
    expr: str | None = None
    judge: str | None = None
    force_verify: bool = False
    uncertain_values: list[str] = field(default_factory=list)
    judgment_id: str | None = None
    judgments: list[Judgment] = field(default_factory=list)
    candidates: list[str] = field(default_factory=list)
    chosen: Judgment | None = None
    label: str | None = None
    prefilter: dict | None = None


def _type_compatible(task: Task, concept: Concept) -> bool:
    if concept.dtype == "list":
        return task.dtype == "boolean"
    if task.dtype == "number":
        return concept.dtype == "number"
    return True


def _classify(j: Judgment, cfg: StatefulConfig) -> None:
    p = j.probs
    fwd, rev = p["forward"], p["reverse"]
    near = max(p["divergence"], p["extra_condition"])
    if near >= cfg.tau_high:
        if fwd >= cfg.tau_high and rev >= cfg.tau_high:
            j.decision, j.reasons = "ESCALATE", ["same-attribute answer contradicts divergence/extra-condition"]
        else:
            j.decision = "NEAR_MISS"
    elif fwd <= cfg.tau_low:
        j.decision = "NONE"
    elif fwd >= j.tau_accept:
        j.decision = "EXACT" if rev >= cfg.tau_high else "DERIVABLE"
    else:
        j.decision, j.reasons = "ESCALATE", [f"forward={fwd:.2f} inside the uncertain band"]


def _accept_mass(probs: dict[str, float]) -> float:
    return probs.get("EXACT", 0.0) + probs.get("DERIVABLE", 0.0)


def _classify_choice(j: Judgment, cfg: StatefulConfig) -> None:
    p = j.probs
    accept = _accept_mass(p)
    top = max(J.MATCH_CLASSES, key=lambda c: p.get(c, 0.0))
    if p.get("NEAR_MISS", 0.0) >= cfg.tau_high:
        j.decision = "NEAR_MISS"
    elif accept <= cfg.tau_low:
        j.decision = "NEAR_MISS" if p.get("NEAR_MISS", 0.0) > p.get("NONE", 0.0) else "NONE"
    elif accept >= j.tau_accept:
        if top in ("EXACT", "DERIVABLE"):
            j.decision = top
        else:
            j.decision, j.reasons = "ESCALATE", [f"accept mass {accept:.2f} but Jev's top class is {top}"]
    else:
        j.decision, j.reasons = "ESCALATE", [f"accept mass {accept:.2f} inside the uncertain band"]


def _probe(j: Judgment, probe: dict[str, float] | None, cfg: StatefulConfig) -> None:
    side = j.probs["forward"] >= cfg.probe_flip
    answers = {k: j.probs[k] for k in ("forward_paraphrase",) if k in j.probs}
    answers.update(probe or {})
    flips = [k for k, v in answers.items() if (v >= cfg.probe_flip) != side]
    if flips:
        j.decision = "ESCALATE"
        j.reasons.append(f"probe flips: {', '.join(flips)}")


def _judge_with_jev(
    jev: Judge,
    cfg: StatefulConfig,
    task: Task,
    intent: Intent,
    judgments: list[Judgment],
    meter: UsageMeter,
) -> None:
    choice = cfg.jev_relation_primitive == "choice"
    states = [J.pair_state(task, j.concept, j.top_values) for j in judgments]
    if choice:
        answers = [
            None if a is None else {**a["relation"], "forward": _accept_mass(a["relation"])}
            for a in jev.ask_choice_many([(st, J.RELATION_CHOICE) for st in states], meter)
        ]
    else:
        answers = jev.ask_many([(st, J.RELATION_QUESTIONS) for st in states], meter)
    for j, probs in zip(judgments, answers):
        if probs is None:
            j.reasons = ["jev unavailable"]
            continue
        j.probs = probs
        (_classify_choice if choice else _classify)(j, cfg)

    accepted = [j for j in judgments if j.decision in ("EXACT", "DERIVABLE")]
    jobs, owners = [], []
    for j in accepted:
        for k, state in enumerate(J.probe_states(task, j.concept, j.top_values, intent)):
            jobs.append(state)
            owners.append((j, ("forward_no_name", "forward_intent")[k]))
    if choice:
        probe_results = [
            None if a is None else _accept_mass(a["relation"])
            for a in jev.ask_choice_many([(st, J.RELATION_CHOICE) for st in jobs], meter)
        ]
    else:
        probe_results = [
            None if a is None else a["forward"] for a in jev.ask_many([(st, J.PROBE_QUESTION) for st in jobs], meter)
        ]
    probe_answers: dict[int, dict[str, float]] = {}
    for (j, name), ans in zip(owners, probe_results):
        if ans is not None:
            probe_answers.setdefault(id(j), {})[name] = ans
    for j in accepted:
        _probe(j, probe_answers.get(id(j)), cfg)


def _llm_judge(
    store: StatefulStore,
    model_config: ModelConfig,
    task: Task,
    intent: Intent,
    candidates: list[Judgment],
    meter: UsageMeter,
) -> tuple[str, Judgment | None, str | None, str]:
    meter.jev_escalations += len(candidates)
    user = json.dumps(
        {
            "task": {
                "op": task.op_kind,
                "instruction": task.instruction,
                "answer_type": task.dtype,
                "output_attribute": task.output_attr,
            },
            "task_reading": {
                "concept": intent.concept,
                "definition": intent.definition,
                "derivation": intent.derivation,
            },
            "candidates": [
                {
                    "concept_id": j.concept.concept_id,
                    "name": j.concept.name,
                    "definition": j.concept.definition,
                    "dtype": j.concept.dtype,
                    "observed_values": [v for v, _ in j.top_values] or j.concept.domain[:15],
                }
                for j in candidates
            ],
        },
        indent=1,
    )
    with tracing(phase="judge_escalation"):
        verdict = (
            complete_json(
                model_config,
                [{"role": "system", "content": _LLM_JUDGE_PROMPT}, {"role": "user", "content": user}],
                meter,
            )
            or {}
        )
    cls = str(verdict.get("class") or "NONE").upper()
    chosen = next((j for j in candidates if j.concept.concept_id == verdict.get("concept_id")), None)
    logger.info(
        "llm judge: task=%r class=%s concept=%s reason=%r",
        task.instruction,
        cls,
        chosen.concept.name if chosen else None,
        verdict.get("reason"),
    )
    reason = str(verdict.get("reason") or "")
    if cls not in ("EXACT", "DERIVABLE", "NEAR_MISS") or (cls != "NEAR_MISS" and chosen is None):
        return "NONE", None, None, reason
    return cls, chosen, verdict.get("derivation"), reason


def _derive(
    store: StatefulStore,
    cfg: StatefulConfig,
    jev: Judge,
    task: Task,
    intent: Intent,
    j: Judgment,
    cls: str,
    proposed_expr: str | None,
    judge: str,
    meter: UsageMeter,
) -> MatchResult | None:
    concept = j.concept
    values = [v for v, _ in store.observed_values(concept.concept_id, cfg.max_group_b_values + 1)]
    for d in concept.domain:
        if d not in values:
            values.append(d)
    base = dict(concept=concept, judge=judge)

    if cls == "EXACT" and task.dtype != "boolean" and (concept.dtype == task.dtype or task.dtype == "string"):
        return MatchResult("EXACT", kind="expr", expr="value", **base)

    if (
        task.dtype == "boolean"
        and concept.dtype in ("string", "boolean", "list")
        and 0 < len(values) <= cfg.max_group_b_values
    ):
        if not jev.available:
            if concept.dtype == "list":
                return None
            return MatchResult("DERIVABLE", kind="map", **base)
        probs = jev.ask(
            J.pair_state(task, concept, j.top_values), J.value_questions(values, member=concept.dtype == "list"), meter
        )
        if probs is None:
            return MatchResult("DERIVABLE", kind="map", **base)
        p = [probs[f"v{i}"] for i in range(len(values))]
        chosen = [v for v, pv in zip(values, p) if pv >= cfg.tau_value]
        uncertain = [canonical_json(v) for v, pv in zip(values, p) if cfg.tau_low < pv < cfg.tau_high]
        j.probs["group_b"] = {canonical_json(v): round(pv, 4) for v, pv in zip(values, p)}
        if not chosen:
            j.reasons.append("group B selected no value")
            return None
        if concept.dtype == "list":
            expr = f"list_has_any(value, [{', '.join(sql_literal(v, 'string') for v in chosen)}])"
        else:
            expr = f"value IN ({', '.join(sql_literal(v, concept.dtype) for v in chosen)})"
        if not store.expr_ok(expr, concept.dtype, task.dtype):
            return None
        return MatchResult(
            "DERIVABLE",
            kind="expr",
            expr=expr,
            uncertain_values=uncertain,
            force_verify=len(chosen) == len(values),
            **base,
        )

    expr = proposed_expr or intent.derivation
    if expr and store.expr_ok(expr, concept.dtype, task.dtype):
        if not jev.available:
            return MatchResult("DERIVABLE", kind="expr", expr=expr, **base)
        probs = jev.ask(J.pair_state(task, concept, j.top_values, derivation=expr), J.expression_question(), meter)
        if probs is not None:
            j.probs["group_c"] = round(probs["expr_matches"], 4)
            if probs["expr_matches"] >= j.tau_accept:
                return MatchResult("DERIVABLE", kind="expr", expr=expr, **base)
    if 0 < len(values) <= _MAX_MAP_DOMAIN and concept.dtype != "list":
        return MatchResult("DERIVABLE", kind="map", **base)
    return None


def _derive_from_verdict(
    store: StatefulStore,
    task: Task,
    j: Judgment,
    expr: str | None,
    judge: str,
) -> MatchResult | None:
    concept = j.concept
    base = dict(concept=concept, judge=judge)
    same_type = concept.dtype == task.dtype or task.dtype == "string"
    if j.decision == "EXACT" and task.dtype != "boolean" and same_type:
        return MatchResult("EXACT", kind="expr", expr="value", **base)
    if expr and store.expr_ok(expr, concept.dtype, task.dtype):
        if expr.strip().lower() == "value":
            return MatchResult("EXACT", kind="expr", expr="value", **base) if same_type else None
        return MatchResult("DERIVABLE", kind="expr", expr=expr, **base)
    if expr:
        j.reasons.append(f"derivation rejected by DuckDB (invalid or not of type {task.dtype}): {expr}")
    values = {canonical_json(v) for v, _ in store.observed_values(concept.concept_id, _MAX_MAP_DOMAIN + 1)}
    values |= {canonical_json(d) for d in concept.domain}
    if 0 < len(values) <= _MAX_MAP_DOMAIN and concept.dtype != "list":
        return MatchResult("DERIVABLE", kind="map", **base)
    return None


def _match_with_llm(
    store: StatefulStore,
    cfg: StatefulConfig,
    judge: LLMJudge,
    task: Task,
    intent: Intent | None,
    judgments: list[Judgment],
    meter: UsageMeter,
) -> tuple[MatchResult | None, Judgment | None]:
    verdicts = judge.judge_task(task, intent, [(j.concept, j.top_values) for j in judgments], meter)
    for j in judgments:
        v = (verdicts or {}).get(j.concept.concept_id)
        if v is None:
            j.decision = "NONE"
            j.reasons = ["llm judge unavailable" if verdicts is None else "no verdict for this concept"]
            continue
        j.decision = v.match_class
        j.probs = {"confidence": round(v.confidence, 4), "derivation": v.derivation}
        j.reasons = [v.reason]

    accepted = sorted(
        (j for j in judgments if j.decision in ("EXACT", "DERIVABLE")),
        key=lambda j: (j.decision == "EXACT", j.probs["confidence"], j.hits),
        reverse=True,
    )
    for j in accepted:
        result = _derive_from_verdict(store, task, j, j.probs["derivation"], judge.label)
        if result is not None:
            return result, j
    return None, None


def candidate_concepts(store: StatefulStore, cfg: StatefulConfig, task: Task, attributes: list[str]) -> list[Concept]:
    return [
        c
        for c in store.usable_concepts(task.model, attributes, kinds=cfg.match_concepts, current_only=True)
        if _type_compatible(task, c)
    ]


def new_judgment(store: StatefulStore, cfg: StatefulConfig, concept: Concept, rows: list[dict]) -> Judgment:
    stored = [v for v in store.lookup(concept, [content_hash(r, concept.input_cols) for r in rows]) if v is not None]
    return Judgment(concept, store.observed_values(concept.concept_id, 20), len(stored), cfg.tau_high)


def match(
    store: StatefulStore,
    cfg: StatefulConfig,
    jev: Judge,
    model_config: ModelConfig,
    task: Task,
    intent: Intent | None,
    table: TableData,
    meter: UsageMeter,
    record: bool = True,
) -> MatchResult:
    concepts = candidate_concepts(store, cfg, task, table.attributes)
    if not concepts:
        return MatchResult("NONE")
    pre = None
    if cfg.prefilter and intent is not None:
        concepts, pre = _prefilter(store, cfg, task, intent, concepts)
        if not concepts:
            logger.info(
                "prefilter: no candidate left for %r (%d dropped); no judge call", task.instruction, len(pre["dropped"])
            )
            return MatchResult("NONE", prefilter=pre)
    result = _match(store, cfg, jev, model_config, task, intent, table, meter, record, concepts)
    result.prefilter = pre
    return result


def _prefilter(
    store: StatefulStore, cfg: StatefulConfig, task: Task, intent: Intent, concepts: list[Concept]
) -> tuple[list[Concept], dict]:
    from semcache.cache.planning.containment import common_words, prefilter

    kept, dropped, common = [], [], common_words(concepts)
    for c in concepts:
        keep, why = prefilter(cfg, task, intent, c, store.observed_values(c.concept_id, 20), common)
        (kept if keep else dropped).append(c)
        logger.debug("prefilter %r vs %r: %s (%s)", task.instruction, c.name, keep, why)
    if dropped:
        logger.info("prefilter %r: %d of %d candidates kept", task.instruction, len(kept), len(concepts))
    return kept, {"kept": [c.name for c in kept], "dropped": [c.name for c in dropped]}


def _match(
    store: StatefulStore,
    cfg: StatefulConfig,
    jev: Judge,
    model_config: ModelConfig,
    task: Task,
    intent: Intent | None,
    table: TableData,
    meter: UsageMeter,
    record: bool,
    concepts: list[Concept],
) -> MatchResult:
    rows = [dict(zip(table.attributes, r)) for r in table.data]
    judgments = [new_judgment(store, cfg, c, rows) for c in concepts]

    if intent is None and not isinstance(jev, LLMJudge):
        jev = LLMJudge(cfg)
    jev = jev.bind(model_config)
    if isinstance(jev, LLMJudge):
        result, chosen = _match_with_llm(store, cfg, jev, task, intent, judgments, meter)
        return _record(store, task, judgments, result, chosen, jev.label, record)

    if jev.available:
        _judge_with_jev(jev, cfg, task, intent, judgments, meter)
    jev_label = jev.label if jev.available else "llm"
    if jev.available and cfg.jev_relation_primitive == "choice":
        jev_label += "+choice"

    accepted = sorted(
        (j for j in judgments if j.decision in ("EXACT", "DERIVABLE")),
        key=lambda j: (j.decision == "EXACT", j.probs["forward"], j.hits),
        reverse=True,
    )
    escalated = [j for j in judgments if j.decision == "ESCALATE"]

    result, chosen = None, None
    for j in accepted:
        result = _derive(store, cfg, jev, task, intent, j, j.decision, None, jev_label, meter)
        if result is not None:
            chosen = j
            break
    if result is None and escalated:
        cls, picked, proposed, reason = _llm_judge(store, model_config, task, intent, escalated, meter)
        for j in escalated:
            j.escalated = True
            j.reasons.append(f"llm judge: {cls}" + (f" ({reason})" if reason else ""))
        if picked is not None and cls in ("EXACT", "DERIVABLE"):
            picked.decision = cls
            result = _derive(store, cfg, jev, task, intent, picked, cls, proposed, "llm", meter)
            chosen = picked if result is not None else None
        elif cls == "NEAR_MISS":
            for j in escalated:
                j.decision = "NEAR_MISS"

    return _record(store, task, judgments, result, chosen, jev_label, record)


def unmatched(judgments: list[Judgment]) -> MatchResult:
    near = any(j.decision == "NEAR_MISS" for j in judgments)
    return MatchResult("NEAR_MISS" if near else "NONE", judgments=judgments)


def _record(
    store: StatefulStore,
    task: Task,
    judgments: list[Judgment],
    result: MatchResult | None,
    chosen: Judgment | None,
    label: str,
    record: bool = True,
) -> MatchResult:
    if result is None:
        result = unmatched(judgments)
        logger.info("match: task=%r candidates=%d -> %s", task.instruction, len(judgments), result.match_class)
    else:
        logger.info(
            "match: task=%r candidates=%d -> %s %r via %s (%s)",
            task.instruction,
            len(judgments),
            result.match_class,
            result.concept.name,
            result.expr or "value map",
            result.judge,
        )
        result.judgments = judgments
    result.candidates = [j.concept.concept_id for j in judgments]
    result.chosen, result.label = chosen, label
    if record:
        record_match(store, task, result)
    return result


def record_match(store: StatefulStore, task: Task, result: MatchResult) -> None:
    for j in result.judgments:
        escalated = j.escalated or j.decision == "ESCALATE"
        j.judgment_id = store.log_judgment(
            task,
            j.concept.concept_id,
            "llm" if escalated else result.label,
            {**j.probs, "tau_accept": round(j.tau_accept, 4), "hits": j.hits, "reasons": j.reasons},
            j.decision,
            escalated,
            result.match_class if j is result.chosen else "not_chosen",
        )
        if j is result.chosen:
            result.judgment_id = j.judgment_id
