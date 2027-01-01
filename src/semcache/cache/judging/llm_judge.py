import copy
import json
import logging
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from typesafe_sdk import Choice

from semcache.cache.core.config import StatefulConfig
from semcache.cache.core.llm import UsageMeter, complete_structured
from semcache.cache.core.types import Concept, Intent, Task
from semcache.cache.judging.judge import Judge
from semcache.llm_client import tracing
from semcache.models.models import ModelConfig

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """\
You decide whether a new semantic task over a table can be answered from attributes (concepts) that \
were already extracted for the same rows. You see each concept's definition, type and most frequent \
observed values, never the rows themselves.

Judge EVERY candidate concept independently and classify its relationship to the task:
- EXACT: the task answer IS the concept value (same meaning, same type).
- DERIVABLE: the task answer is a deterministic function of the concept value, for every row, with no \
other information needed (e.g. "find negative reviews" from sentiment: value = 'negative').
- NEAR_MISS: related, but not the same latent attribute, so reuse would give wrong answers for some \
rows (e.g. laptop brand vs CPU vendor, manufacturer vs seller, overall sentiment vs sentiment about \
the acting). Look for these actively: a near miss reused as a match silently gives wrong answers.
- NONE: the concept value does not determine the task answer.

For each concept also give "derivation": a DuckDB SQL expression over the single column `value` (the \
concept value) that yields the task answer, using only comparisons, IN, AND/OR/NOT, CASE, CAST and \
simple string/number functions. Write literals exactly as they appear in the observed values, e.g. \
"value = 'negative'", "value IN ('Intel', 'AMD')", "value > 100", or "value" when the answer is the \
concept itself. Use null for NEAR_MISS and NONE, and for a deterministic function that cannot be \
written as such an expression (e.g. "is the manufacturer a US company?"). For a list-valued (dtype list) attribute, `value` is a list of strings: use list_contains(value, 'x') or list_has_any(value, ['x', 'y']).

"confidence" is your probability (0 to 1) that the class is correct.

Respond with JSON only, one verdict per candidate, using the given concept_id:
{"verdicts": [{"concept_id": "...", "match_class": "EXACT|DERIVABLE|NEAR_MISS|NONE", \
"derivation": "<expression or null>", "confidence": 0.0, "reason": "<one sentence>"}]}
"""

MatchLabel = Literal["EXACT", "DERIVABLE", "NEAR_MISS", "NONE"]


class Verdict(BaseModel):
    model_config = ConfigDict(extra="ignore")

    concept_id: str
    match_class: MatchLabel
    derivation: str | None = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    reason: str = ""


class Verdicts(BaseModel):
    verdicts: list[Verdict]


_RESPONSE_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "match_verdicts",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "verdicts": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "concept_id": {"type": "string"},
                            "match_class": {"type": "string", "enum": ["EXACT", "DERIVABLE", "NEAR_MISS", "NONE"]},
                            "derivation": {"type": ["string", "null"]},
                            "confidence": {"type": "number"},
                            "reason": {"type": "string"},
                        },
                        "required": ["concept_id", "match_class", "derivation", "confidence", "reason"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["verdicts"],
            "additionalProperties": False,
        },
    },
}


def candidate_state(concept: Concept, top_values: list[tuple[Any, int]]) -> dict:
    return {
        "concept_id": concept.concept_id,
        "name": concept.name,
        "kind": concept.kind,
        "definition": concept.definition,
        "dtype": concept.dtype,
        "observed_values": [{"value": v, "count": c} for v, c in top_values]
        or [{"value": v, "count": 0} for v in concept.domain[:20]],
    }


def _parse(raw: dict | None, candidates: dict[str, Concept]) -> dict[str, Verdict] | None:
    if raw is None:
        return None
    try:
        parsed = Verdicts.model_validate(raw)
    except ValidationError:
        items = raw.get("verdicts") if isinstance(raw, dict) else None
        if not isinstance(items, list):
            return None
        parsed = Verdicts(verdicts=[])
        for item in items:
            try:
                parsed.verdicts.append(Verdict.model_validate(item))
            except ValidationError:
                continue
    out: dict[str, Verdict] = {}
    for v in parsed.verdicts:
        if v.concept_id in candidates and v.concept_id not in out:
            if v.derivation is not None and not v.derivation.strip():
                v.derivation = None
            out[v.concept_id] = v
    return out


class LLMJudge(Judge):
    name = "llm"

    def __init__(self, cfg: StatefulConfig, model_config: ModelConfig | None = None):
        super().__init__(cfg)
        self.model_config = cfg.plan_config(model_config) if model_config else None
        self.available = self.model_config is not None

    @property
    def label(self) -> str:
        return f"llmjudge:{self.model_config.model if self.model_config else 'unbound'}"

    def bind(self, model_config: ModelConfig | None) -> "LLMJudge":
        if model_config is None:
            return self
        bound = copy.copy(self)
        bound.model_config, bound.available = self.cfg.plan_config(model_config), True
        return bound

    def ask(self, state: dict, questions: dict[str, str], meter: UsageMeter) -> dict[str, float] | None:
        return None

    def ask_choice(
        self, state: dict, questions: dict[str, Choice], meter: UsageMeter
    ) -> dict[str, dict[str, float]] | None:
        return None

    def judge_task(
        self,
        task: Task,
        intent: Intent | None,
        candidates: list[tuple[Concept, list[tuple[Any, int]]]],
        meter: UsageMeter,
    ) -> dict[str, Verdict] | None:
        if not self.available or not candidates:
            return None
        payload: dict[str, Any] = {
            "task": {
                "op": task.op_kind,
                "instruction": task.instruction,
                "answer_type": task.dtype,
                "output_attribute": task.output_attr,
            },
        }
        if intent is not None:
            payload["task_reading"] = {
                "concept": intent.concept,
                "definition": intent.definition,
                "derivation": intent.derivation,
            }
        payload["candidates"] = [candidate_state(c, top) for c, top in candidates]
        user = json.dumps(payload, indent=1, default=str)
        messages = [{"role": "system", "content": _SYSTEM_PROMPT}, {"role": "user", "content": user}]
        logger.info("LLM judge payload (%s): %s", self.model_config.model, user)

        with tracing(phase="judge"):
            raw = complete_structured(self.model_config, messages, meter, _RESPONSE_SCHEMA, "LLM judge")
        logger.info("LLM judge output (%s): %s", self.model_config.model, json.dumps(raw, indent=1, default=str))

        verdicts = _parse(raw, {c.concept_id: c for c, _ in candidates})
        if verdicts is None:
            logger.warning("LLM judge: unparseable output for task %r", task.instruction)
            return None
        self.model_version = self.model_config.model
        return verdicts
