import json
import logging
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from semcache.cache.catalog.store import StatefulStore
from semcache.cache.core.config import StatefulConfig
from semcache.cache.core.llm import UsageMeter, complete_structured
from semcache.cache.core.types import Concept, Edge, Intent, Task, agree, canonical_json
from semcache.llm_client import tracing
from semcache.models.models import ModelConfig, TableData

logger = logging.getLogger(__name__)

GAPS = ("missing_value", "cardinality", "granularity", "sibling", "extra_condition", "unrelated")
ACTIONS = ("extend", "generalize", "family", "new", "none")

_MAX_CONTEXT_CONCEPTS = 20
_TOP_VALUES = 20

_SYSTEM_PROMPT = """\
You maintain a catalog of attributes (concepts) extracted by an LLM from the rows of a table, so that \
later semantic tasks over the same rows can be answered from stored attribute values instead of new \
LLM calls. A new task could not be answered from any existing concept. Decide how the catalog should \
evolve so that this task AND likely future tasks over these rows can be answered from it.

You see the task, a reading of it, and the existing concepts over the same columns: definition, type, \
domain, most frequent stored values, the tasks that read each concept and how, and for the concepts \
the judge called NEAR_MISS (related but not reusable), the judge's evidence. You never see rows.

1. For every near-missed concept, diagnose the gap between it and the task:
   - missing_value: the same attribute, but its domain lacks the value the task needs.
   - cardinality: the same attribute, but it holds one value per row while rows can have several \
(e.g. a "primary emotion" when texts express several emotions at once).
   - granularity: the same attribute at a coarser or finer level than the task needs.
   - sibling: a different attribute of the same family (e.g. "mentions shipping" vs "mentions cables", \
"arrived damaged" vs "poor build quality").
   - extra_condition: the concept plus a condition it cannot express.
   - unrelated: a genuinely different attribute.

2. Choose ONE action:
   - extend: (missing_value, granularity) add values to ONE existing base concept whose meaning \
already covers the task. Give target_concept_id, add_values, and recheck_values: the existing values \
whose rows might now belong to an added value (e.g. adding "nervousness" to an emotion concept -> \
recheck "fear", "other"). Keep name/definition/dtype/domain of the target.
   - generalize: (cardinality, granularity) replace one or more same-attribute concepts with a \
broader one, usually dtype "list" (every value that applies to a row). List them in supersedes.
   - family: (sibling) two or more existing concepts are different members of one family: create one \
dtype "list" concept whose vocabulary covers every sibling and the task. List them in supersedes.
   - new: (extra_condition, unrelated) create a new concept, defined so it does not overlap the \
existing ones.
   - none: no reusable attribute determines the answer (free-form generation, judgments over many \
factors).

3. For generalize, family and new, give name (snake_case), definition (one sentence, independent of any \
single task), dtype ("list" for multi-valued; "string", "boolean" or "number" otherwise) and domain. \
Write the domain as a reusable vocabulary for the whole family of likely tasks, not just this task: \
lowercase snake_case values, at most {max_domain}, covering every value of the superseded concepts and \
every value existing readers rely on. Single-valued string domains may end with "other"; list \
vocabularies should not need a catch-all.

4. task_derivation: a DuckDB SQL expression over the single column `value` of the target concept that \
yields this task's answer, using comparisons, IN, AND/OR/NOT, CASE and simple functions. For a list \
concept, `value` is a list of strings: use list_contains(value, 'x') or list_has_any(value, ['x', 'y']). \
Write literals exactly as domain values. Use null only for action none.

5. migrations: for extend, generalize and family, one entry per existing reader (by deriv_id) of every \
extended or superseded concept: the derivation over the target concept that reproduces that reader's \
answers, or null if it cannot.

confidence: your probability (0 to 1) that the action is right and the task derivation is exact.
"""

_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "concept_evolution",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "diagnoses": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "concept_id": {"type": "string"},
                            "gap": {"type": "string", "enum": list(GAPS)},
                            "explanation": {"type": "string"},
                        },
                        "required": ["concept_id", "gap", "explanation"],
                        "additionalProperties": False,
                    },
                },
                "action": {"type": "string", "enum": list(ACTIONS)},
                "target_concept_id": {"type": ["string", "null"]},
                "supersedes": {"type": "array", "items": {"type": "string"}},
                "name": {"type": "string"},
                "definition": {"type": "string"},
                "dtype": {"type": "string", "enum": ["string", "boolean", "number", "list"]},
                "domain": {"type": "array", "items": {"type": "string"}},
                "add_values": {"type": "array", "items": {"type": "string"}},
                "recheck_values": {"type": "array", "items": {"type": "string"}},
                "task_derivation": {"type": ["string", "null"]},
                "migrations": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"deriv_id": {"type": "string"}, "derivation": {"type": ["string", "null"]}},
                        "required": ["deriv_id", "derivation"],
                        "additionalProperties": False,
                    },
                },
                "confidence": {"type": "number"},
                "reason": {"type": "string"},
            },
            "required": [
                "diagnoses",
                "action",
                "target_concept_id",
                "supersedes",
                "name",
                "definition",
                "dtype",
                "domain",
                "add_values",
                "recheck_values",
                "task_derivation",
                "migrations",
                "confidence",
                "reason",
            ],
            "additionalProperties": False,
        },
    },
}


class Diagnosis(BaseModel):
    model_config = ConfigDict(extra="ignore")
    concept_id: str
    gap: Literal["missing_value", "cardinality", "granularity", "sibling", "extra_condition", "unrelated"]
    explanation: str = ""


class MigrationProposal(BaseModel):
    model_config = ConfigDict(extra="ignore")
    deriv_id: str
    derivation: str | None = None


class Proposal(BaseModel):
    model_config = ConfigDict(extra="ignore")
    diagnoses: list[Diagnosis] = Field(default_factory=list)
    action: Literal["extend", "generalize", "family", "new", "none"]
    target_concept_id: str | None = None
    supersedes: list[str] = Field(default_factory=list)
    name: str = ""
    definition: str = ""
    dtype: Literal["string", "boolean", "number", "list"] = "string"
    domain: list[str] = Field(default_factory=list)
    add_values: list[str] = Field(default_factory=list)
    recheck_values: list[str] = Field(default_factory=list)
    task_derivation: str | None = None
    migrations: list[MigrationProposal] = Field(default_factory=list)
    confidence: float = 0.0
    reason: str = ""


@dataclass
class Evolution:
    action: str
    concept: Concept
    edge: Edge
    evolution_id: str
    proposal: dict[str, Any]
    migrations: list[dict[str, Any]] = field(default_factory=list)
    dropped: int = 0

    def summary(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "concept_id": self.concept.concept_id,
            "concept": self.concept.name,
            "version": self.concept.version,
            "dtype": self.concept.dtype,
            "supersedes": self.concept.supersedes,
            "added_values": self.proposal.get("add_values") if self.action == "extend" else None,
            "dropped_values": self.dropped,
            "diagnoses": self.proposal.get("diagnoses"),
            "confidence": self.proposal.get("confidence"),
            "migrations": [
                {k: m.get(k) for k in ("instruction", "old_expr", "new_expr", "outcome", "n", "agreement")}
                for m in self.migrations
            ],
        }


def _concept_state(store: StatefulStore, c: Concept, judgment: Any | None) -> dict[str, Any]:
    state = {
        "concept_id": c.concept_id,
        "name": c.name,
        "kind": c.kind,
        "definition": c.definition,
        "dtype": c.dtype,
        "domain": c.domain[:60],
        "top_values": [{"value": v, "count": n} for v, n in store.observed_values(c.concept_id, _TOP_VALUES)],
        "readers": [
            {
                "deriv_id": r["deriv_id"],
                "task": r["instruction"],
                "derivation": r["expr"] if r["kind"] == "expr" else "value_map",
            }
            for r in store.readers(c.concept_id)
        ],
    }
    if judgment is not None:
        state["judge"] = {
            "decision": judgment.decision,
            "probabilities": {
                k: round(v, 3)
                for k, v in judgment.probs.items()
                if k
                in (
                    "EXACT",
                    "DERIVABLE",
                    "NEAR_MISS",
                    "NONE",
                    "forward",
                    "reverse",
                    "divergence",
                    "extra_condition",
                    "confidence",
                )
                and isinstance(v, (int, float))
            },
            "reasons": judgment.reasons,
        }
    return state


def _slug(text: str) -> str:
    s = re.sub(r"[^0-9a-z]+", "_", str(text).strip().lower()).strip("_")
    return s or "value"


def _clean_domain(values: list[str], limit: int) -> list[str]:
    out: list[str] = []
    for v in values:
        v = str(v).strip()
        if v and v.casefold() not in {x.casefold() for x in out}:
            out.append(v)
    return out[:limit]


def _unique_name(store: StatefulStore, model: str, cols: list[str], name: str, ignore: set[str]) -> str:
    taken = {c.name for c in store.usable_concepts(model, cols, current_only=True) if c.concept_id not in ignore}
    if name not in taken:
        return name
    k = 2
    while f"{name}_v{k}" in taken:
        k += 1
    return f"{name}_v{k}"


def evolve(
    store: StatefulStore,
    cfg: StatefulConfig,
    model_config: ModelConfig,
    task: Task,
    intent: Intent,
    judgments: list[Any],
    table: TableData,
    meter: UsageMeter,
) -> Evolution | None:
    current = store.usable_concepts(task.model, table.attributes, current_only=True)
    if not current:
        return None
    by_judgment = {j.concept.concept_id: j for j in judgments}
    near = [
        c
        for c in current
        if by_judgment.get(c.concept_id) is not None and by_judgment[c.concept_id].decision == "NEAR_MISS"
    ]
    others = [c for c in current if c not in near][-max(_MAX_CONTEXT_CONCEPTS - len(near), 0) :]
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
                "dtype": intent.dtype,
                "domain": intent.domain,
                "derivation": intent.derivation,
            },
            "columns": table.attributes,
            "near_missed_concepts": [_concept_state(store, c, by_judgment.get(c.concept_id)) for c in near],
            "other_concepts": [_concept_state(store, c, by_judgment.get(c.concept_id)) for c in others],
        },
        indent=1,
        default=str,
    )
    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT.format(max_domain=cfg.evolve_max_domain)},
        {"role": "user", "content": user},
    ]
    logger.info("concept evolution payload: %s", user)
    with tracing(phase="refine"):
        raw = complete_structured(model_config, messages, meter, _SCHEMA, "concept evolution")
    logger.info("concept evolution output: %s", json.dumps(raw, indent=1, default=str))

    near_ids = [c.concept_id for c in near]
    try:
        proposal = Proposal.model_validate(raw) if isinstance(raw, dict) else None
    except ValidationError as exc:
        logger.warning("concept evolution: invalid proposal for %r: %s", task.instruction, exc)
        proposal = None
    if proposal is None:
        _log_fallback(store, task, None, near_ids, "no valid proposal")
        return None
    plan = proposal.model_dump()
    if proposal.action == "none" or proposal.confidence < cfg.evolve_confidence:
        _log_fallback(
            store,
            task,
            plan,
            near_ids,
            "action none" if proposal.action == "none" else f"confidence {proposal.confidence:.2f}",
        )
        return None

    applied = _apply(store, cfg, task, intent, proposal, {c.concept_id: c for c in current}, table)
    if isinstance(applied, str):
        _log_fallback(store, task, plan, near_ids, applied)
        return None
    action, concept, edge, migrations, dropped = applied
    evolution_id = store.log_evolution(
        {
            "task_sig": task.sig,
            "instruction": task.instruction,
            "action": action,
            "applied": True,
            "concept_id": concept.concept_id,
            "proposal": plan,
            "near_misses": near_ids,
            "migrations": [{**m, "outcome": "pending"} for m in migrations],
            "note": proposal.reason,
        }
    )
    logger.info(
        "concept evolution: %s for task %r -> %r (v%d, %s), %d migration(s) pending",
        action,
        task.instruction,
        concept.name,
        concept.version,
        concept.dtype,
        len(migrations),
    )
    return Evolution(action, concept, edge, evolution_id, plan, migrations, dropped)


def _log_fallback(store: StatefulStore, task: Task, plan: dict | None, near_ids: list[str], note: str) -> None:
    logger.info("concept evolution: falling back to lifting for %r (%s)", task.instruction, note)
    store.log_evolution(
        {
            "task_sig": task.sig,
            "instruction": task.instruction,
            "action": "fallback",
            "applied": False,
            "proposal": plan,
            "near_misses": near_ids,
            "note": note,
        }
    )


def _apply(
    store: StatefulStore,
    cfg: StatefulConfig,
    task: Task,
    intent: Intent,
    p: Proposal,
    current: dict[str, Concept],
    table: TableData,
) -> tuple[str, Concept, Edge, list[dict], int] | str:
    expr = (p.task_derivation or "").strip()
    if not store.validate_expr(expr):
        return f"invalid task derivation {expr!r}"
    proposed = {m.deriv_id: (m.derivation or "").strip() or None for m in p.migrations}
    intent_meta = {"evolved": p.action, "reason": p.reason}

    def pending_for(sources: list[Concept]) -> list[dict]:
        out = []
        for c in sources:
            for r in store.readers(c.concept_id):
                if r["task_sig"] == task.sig:
                    continue
                out.append(
                    {
                        "deriv_id": r["deriv_id"],
                        "task_sig": r["task_sig"],
                        "instruction": r["instruction"],
                        "from_concept": c.concept_id,
                        "old_expr": r["expr"] if r["kind"] == "expr" else "value_map",
                        "new_expr": proposed.get(r["deriv_id"]),
                    }
                )
        return out

    if p.action == "extend":
        target = current.get(p.target_concept_id or "")
        if target is None or target.kind != "base" or target.dtype not in ("string", "list"):
            return f"extend needs an existing base string/list concept, got {p.target_concept_id!r}"
        folded = {str(d).casefold() for d in target.domain}
        add = [v for v in _clean_domain(p.add_values, cfg.evolve_max_domain) if v.casefold() not in folded]
        if not add:
            return "extend proposed no new value"
        if len(target.domain) + len(add) > cfg.evolve_max_domain:
            return f"extend would grow {target.name!r} past {cfg.evolve_max_domain} values"
        observed = {canonical_json(v) for v, _ in store.observed_values(target.concept_id, 200)} | {
            canonical_json(v) for v in target.domain
        }
        recheck = [v for v in p.recheck_values if canonical_json(v) in observed]
        if not store.expr_ok(expr, target.dtype, task.dtype):
            return f"task derivation {expr!r} does not return a {task.dtype} over {target.name!r}"
        dropped = store.extend_concept(target, add, recheck)
        edge = store.create_edge(
            task.sig, target.concept_id, "expr", expr, {**asdict(intent), **intent_meta}, judge="evolve"
        )
        changed = [m for m in pending_for([target]) if m["new_expr"] and m["new_expr"] != m["old_expr"]]
        return "extend", target, edge, changed, dropped

    if p.action in ("generalize", "family"):
        sources = [current[c] for c in dict.fromkeys(p.supersedes) if c in current]
        if not sources:
            return f"{p.action} names no existing concept to supersede"
        action = p.action
        if action == "family" and len(sources) < cfg.evolve_family_min:
            action = "generalize"
    elif p.action == "new":
        sources, action = [], "new"
    else:
        return f"unknown action {p.action!r}"

    domain = _clean_domain(p.domain, cfg.evolve_max_domain)
    if p.dtype in ("string", "list") and not domain:
        return f"{action} proposed an empty domain"
    if p.dtype == "boolean":
        domain = [True, False]
    elif p.dtype == "number":
        domain = []
    if not store.expr_ok(expr, p.dtype, task.dtype):
        return f"task derivation {expr!r} does not return a {task.dtype} over a {p.dtype} concept"
    cols = sorted(
        (set(intent.input_cols) | {c for s in sources for c in s.input_cols}) & set(table.attributes)
    ) or sorted(table.attributes)
    name = _unique_name(
        store, task.model, table.attributes, _slug(p.name or intent.concept), ignore={s.concept_id for s in sources}
    )
    concept = store.create_concept(
        name,
        p.definition or intent.definition,
        p.dtype,
        domain,
        cols,
        task.model,
        "base",
        supersedes=[s.concept_id for s in sources],
    )
    if sources:
        store.supersede([s.concept_id for s in sources], concept.concept_id)
    edge = store.create_edge(
        task.sig, concept.concept_id, "expr", expr, {**asdict(intent), **intent_meta}, judge="evolve"
    )
    return action, concept, edge, pending_for(sources), 0


def finalize(store: StatefulStore, cfg: StatefulConfig, evo: Evolution) -> list[dict]:
    concept = store.get_concept(evo.concept.concept_id) or evo.concept
    for m in evo.migrations:
        old = store.get_edge(m["deriv_id"])
        if old is None or old.status != "active":
            m["outcome"] = "skipped: edge no longer active"
            continue
        if not m["new_expr"] or not store.validate_expr(m["new_expr"]):
            m["outcome"] = "kept: no valid derivation proposed"
            continue
        pairs = store.answers_vs_values(old.task_sig, concept)
        answers, values = [a for a, _ in pairs], [v for _, v in pairs]
        source = store.get_concept(old.concept_id)
        if len(pairs) < cfg.evolve_min_overlap and source is not None:
            covered = store.co_covered(source.concept_id, concept.concept_id)
            answers, values = store.derive(source, old, [a for a, _ in covered]), [v for _, v in covered]
        derived = store.derive(concept, Edge("", old.task_sig, concept.concept_id, "expr", m["new_expr"]), values)
        dtype = _answer_dtype(answers)
        scored = [(a, d) for a, d in zip(answers, derived) if a is not None and d is not None]
        n = len(scored)
        agreed = sum(agree(a, d, dtype) for a, d in scored)
        m["n"], m["agreement"] = n, round(agreed / n, 4) if n else None
        if n < cfg.evolve_min_overlap:
            m["outcome"] = f"kept: only {n} inputs to validate on"
        elif agreed / n < cfg.evolve_min_agreement:
            m["outcome"] = f"kept: agreement {agreed / n:.2f} < {cfg.evolve_min_agreement}"
        else:
            store.create_edge(
                old.task_sig,
                concept.concept_id,
                "expr",
                m["new_expr"],
                {"migrated_from": old.deriv_id, "evolution": evo.evolution_id},
                n_verified=float(n),
                n_agree=float(agreed),
                judge="evolve",
            )
            store.set_edge_status(old, "superseded")
            m["outcome"] = "migrated"
        logger.info(
            "concept evolution: migration of %r (%s -> %s): %s",
            m["instruction"],
            m["old_expr"],
            m["new_expr"],
            m["outcome"],
        )
    store.update_evolution_migrations(evo.evolution_id, evo.migrations)
    return evo.migrations


def _answer_dtype(answers: list[Any]) -> str:
    first = next((a for a in answers if a is not None), None)
    if isinstance(first, bool):
        return "boolean"
    if isinstance(first, (int, float)):
        return "number"
    return "string"
