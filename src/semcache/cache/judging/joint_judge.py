import copy
import json
import logging
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from semcache.cache.core.llm import UsageMeter, complete_structured
from semcache.cache.core.types import Concept, Intent, Task
from semcache.cache.judging.llm_judge import candidate_state
from semcache.llm_client import tracing
from semcache.models.models import ModelConfig

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """\
You plan a window of semantic tasks over tables so that they share extracted attributes (concepts) \
wherever that gives the same answers. Some concepts were already extracted for the rows (the catalog); \
you see each one's definition, type and most frequent observed values, never the rows. For every task \
you see its instruction and a reading of it: the latent concept it depends on, its definition, type, \
domain and a derivation over that concept's `value`.

Decide for EVERY task:
1. Catalog match. If a catalog concept listed among the task's candidates determines its answer, give \
its concept_id with match_class EXACT (the answer IS the value) or DERIVABLE (a deterministic function \
of the value for every row) and a derivation written against that concept's observed values. Look \
actively for NEAR_MISS: related but not the same attribute (overall sentiment vs sentiment about the \
acting, primary emotion vs whether an emotion is present at all); a near miss reused as a match silently \
gives wrong answers. A derivation that compares with values the concept never takes answers nothing.
2. Shared new concept. Otherwise, tasks of this window that depend on the same latent attribute should \
share ONE new concept: give them the same "group" and define the group once in "groups" (name, \
definition, dtype, domain). The domain must contain every value any member's derivation uses, and enough \
others to be reusable later. Each member gets its own derivation over the group concept's `value`. A \
group may have a single member; prefer the task's own reading then.
3. Neither: match_class NONE (or NEAR_MISS with the near-missed concept_id), group null.

Derivations are DuckDB SQL expressions over the single column `value`, using only comparisons, IN, \
AND/OR/NOT, CASE, CAST and simple string/number functions, e.g. "value = 'negative'", \
"value IN ('anger', 'annoyance')", "value > 100", or "value" when the answer is the concept itself. For a \
list-valued (dtype list) concept, `value` is a list of strings: use list_contains(value, 'x') or \
list_has_any(value, ['x', 'y']). A boolean task over a boolean concept with the same meaning is "value".

"confidence" is your probability (0 to 1) that the decision is correct.

Respond with JSON only:
{"groups": [{"group": "g1", "name": "...", "definition": "...", "dtype": "string|number|boolean|list", \
"domain": ["..."]}],
 "tasks": [{"task_id": "t0", "match_class": "EXACT|DERIVABLE|NEAR_MISS|NONE", "concept_id": "<catalog id \
or null>", "group": "<group or null>", "derivation": "<expression or null>", "confidence": 0.0, \
"reason": "<one sentence>"}]}
"""

_ORDER_PROMPT = """
Also return "order": every task_id exactly once, the order in which the tasks will be executed, one after \
another. Choose it so that answers arrive as early as possible on average. Costs: a task matched to a \
catalog concept whose observed values already cover its rows needs no LLM call; the first task executed in \
a group extracts the shared concept for all its rows (one LLM call per row, "rows" in the task), after \
which the group's other members need none; a task with neither costs one call per row. So free tasks \
first, then the work that frees the most other tasks for its cost. Add "order": ["t..", ...] to the JSON.
"""

_RESPONSE_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "window_plan",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "groups": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "group": {"type": "string"},
                            "name": {"type": "string"},
                            "definition": {"type": "string"},
                            "dtype": {"type": "string", "enum": ["string", "number", "boolean", "list"]},
                            "domain": {"type": "array", "items": {"type": "string"}},
                        },
                        "required": ["group", "name", "definition", "dtype", "domain"],
                        "additionalProperties": False,
                    },
                },
                "tasks": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "task_id": {"type": "string"},
                            "match_class": {"type": "string", "enum": ["EXACT", "DERIVABLE", "NEAR_MISS", "NONE"]},
                            "concept_id": {"type": ["string", "null"]},
                            "group": {"type": ["string", "null"]},
                            "derivation": {"type": ["string", "null"]},
                            "confidence": {"type": "number"},
                            "reason": {"type": "string"},
                        },
                        "required": [
                            "task_id",
                            "match_class",
                            "concept_id",
                            "group",
                            "derivation",
                            "confidence",
                            "reason",
                        ],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["groups", "tasks"],
            "additionalProperties": False,
        },
    },
}


def _schema(order: bool) -> dict:
    if not order:
        return _RESPONSE_SCHEMA
    schema = copy.deepcopy(_RESPONSE_SCHEMA)
    inner = schema["json_schema"]["schema"]
    inner["properties"]["order"] = {"type": "array", "items": {"type": "string"}}
    inner["required"].append("order")
    schema["json_schema"]["name"] = "window_plan_and_order"
    return schema


class _Group(BaseModel):
    model_config = ConfigDict(extra="ignore")
    group: str
    name: str
    definition: str
    dtype: Literal["string", "number", "boolean", "list"] = "string"
    domain: list[Any] = Field(default_factory=list)


class _Verdict(BaseModel):
    model_config = ConfigDict(extra="ignore")
    task_id: str
    match_class: Literal["EXACT", "DERIVABLE", "NEAR_MISS", "NONE"]
    concept_id: str | None = None
    group: str | None = None
    derivation: str | None = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    reason: str = ""


@dataclass
class JointTask:
    task_id: str
    task: Task
    intent: Intent | None
    candidates: list[str]
    rows: int = 0


@dataclass
class JointPlan:
    verdicts: dict[str, _Verdict] = field(default_factory=dict)
    groups: dict[str, _Group] = field(default_factory=dict)
    members: dict[str, list[str]] = field(default_factory=dict)
    order: list[str] | None = None


def _intent_state(intent: Intent | None) -> dict | None:
    if intent is None:
        return None
    return {
        "concept": intent.concept,
        "definition": intent.definition,
        "dtype": intent.dtype,
        "domain": intent.domain,
        "derivation": intent.derivation,
    }


def judge_window(
    model_config: ModelConfig,
    tasks: list[JointTask],
    concepts: dict[str, tuple[Concept, list[tuple[Any, int]]]],
    meter: UsageMeter,
    order: bool = False,
) -> JointPlan | None:
    if not tasks:
        return None
    payload = {
        "catalog": [candidate_state(c, top) for c, top in concepts.values()],
        "tasks": [
            {
                "task_id": t.task_id,
                "op": t.task.op_kind,
                "instruction": t.task.instruction,
                "answer_type": t.task.dtype,
                "output_attribute": t.task.output_attr,
                "input_columns": t.task.input_cols,
                "rows": t.rows,
                "reading": _intent_state(t.intent),
                "candidates": t.candidates,
            }
            for t in tasks
        ],
    }
    user = json.dumps(payload, indent=1, default=str)
    system = _SYSTEM_PROMPT + (_ORDER_PROMPT if order else "")
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    with tracing(phase="judge"):
        raw = complete_structured(model_config, messages, meter, _schema(order), "joint judge")
    logger.info(
        "joint judge output (%s, %d tasks, %d concepts): %s",
        model_config.model,
        len(tasks),
        len(concepts),
        json.dumps(raw, default=str),
    )
    return _parse(raw, tasks, order)


def _parse(raw: dict | None, tasks: list[JointTask], order: bool = False) -> JointPlan | None:
    if not isinstance(raw, dict):
        return None
    plan = JointPlan()
    for item in raw.get("groups") or []:
        try:
            g = _Group.model_validate(item)
        except ValidationError:
            continue
        plan.groups.setdefault(g.group, g)
    by_id = {t.task_id: t for t in tasks}
    for item in raw.get("tasks") or []:
        try:
            v = _Verdict.model_validate(item)
        except ValidationError:
            continue
        t = by_id.get(v.task_id)
        if t is None or v.task_id in plan.verdicts:
            continue
        if v.derivation is not None and not v.derivation.strip():
            v.derivation = None
        if v.concept_id is not None and v.concept_id not in t.candidates:
            v.concept_id = None
        if v.match_class in ("EXACT", "DERIVABLE") and v.concept_id is None:
            v.match_class = "NONE"
        if v.match_class in ("EXACT", "DERIVABLE") or v.group not in plan.groups:
            v.group = None
        plan.verdicts[v.task_id] = v
        if v.group is not None:
            plan.members.setdefault(v.group, []).append(v.task_id)
    if not plan.verdicts:
        return None
    for g, ids in plan.members.items():
        plan.members[g] = sorted(ids, key=[t.task_id for t in tasks].index)
    if order and isinstance(raw.get("order"), list):
        seen = list(dict.fromkeys(str(x) for x in raw["order"] if str(x) in by_id))
        if seen:
            plan.order = seen + [t.task_id for t in tasks if t.task_id not in seen]
    return plan
