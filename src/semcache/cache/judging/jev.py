import json
import logging
import os
import threading
from typing import Any

from typesafe_sdk import Choice, Noul, SystemOneResponse, TypeSafeClient, TypeSafeError

from semcache.cache.core.config import StatefulConfig
from semcache.cache.core.llm import UsageMeter
from semcache.cache.core.types import Concept, Intent, Task
from semcache.cache.judging.judge import Judge

logger = logging.getLogger(__name__)

_MAX_QUESTIONS = 50

RELATION_QUESTIONS = {
    "forward": "If you knew only an item's value of the attribute described in `concept`, could you answer "
    "`task.instruction` for that item with no other information?",
    "forward_paraphrase": "Is the answer to `task.instruction` fully determined by the item's `concept` value alone?",
    "reverse": "If you knew the answer to `task.instruction` for an item, could you determine its `concept` "
    "value exactly?",
    "divergence": "Could an item's `concept` value differ from the property that `task.instruction` asks about? "
    "(For example, a laptop's brand versus the maker of its CPU.)",
    "extra_condition": "Does answering `task.instruction` require information beyond what `concept.definition` "
    "describes?",
}
PROBE_QUESTION = {"forward": RELATION_QUESTIONS["forward"]}

MATCH_CLASSES = ("EXACT", "DERIVABLE", "NEAR_MISS", "NONE")
RELATION_CHOICE = {
    "relation": Choice(
        instructions="How is the answer to `task.instruction` for an item related to that item's `concept` value?",
        criteria={
            "EXACT": "The task answer is the `concept` value itself: same meaning and same type.",
            "DERIVABLE": "The task answer is a deterministic function of the `concept` value for every item (for "
            "example a comparison or a set of values), with no other information needed.",
            "NEAR_MISS": "The `concept` is related to, but not the same as, the property `task.instruction` asks about "
            "(for example a laptop's brand versus the maker of its CPU, or overall sentiment versus "
            "sentiment about the acting), so reusing it would give wrong answers for some items.",
            "NONE": "The `concept` value does not determine the task answer.",
        },
    )
}

_GROUP_B = "For an item whose `concept` value is {value}, is `task.instruction` true for that item?"
_GROUP_B_MEMBER = (
    "For an item whose `concept` values include {value} (an item can have several values), "
    "is `task.instruction` true for that item?"
)
_GROUP_C = (
    "Does evaluating the SQL expression in `derivation` on an item's `concept` value (bound to the "
    "column `value`) give exactly the answer to `task.instruction` for every item?"
)


def task_state(task: Task, instruction: str | None = None) -> dict:
    state = {"instruction": instruction or task.instruction, "op_kind": task.op_kind, "output_type": task.dtype}
    if task.output_attr:
        state["output_attribute"] = task.output_attr
    return state


def concept_state(concept: Concept, top_values: list[tuple[Any, int]], withhold_name: bool = False) -> dict:
    state = {
        "definition": concept.definition,
        "dtype": concept.dtype,
        "top_values": [f"{json.dumps(v)} ({c})" for v, c in top_values] or [json.dumps(v) for v in concept.domain[:20]],
    }
    if not withhold_name:
        state = {"name": concept.name, **state}
    return state


def pair_state(task: Task, concept: Concept, top_values: list[tuple[Any, int]], **extra: Any) -> dict:
    return {"task": task_state(task), "concept": concept_state(concept, top_values), **extra}


def probe_states(task: Task, concept: Concept, top_values: list[tuple[Any, int]], intent: Intent) -> list[dict]:
    intent_phrasing = f"Determine the item's {intent.concept} ({intent.definition}), then answer: {task.instruction}"
    return [
        {"task": task_state(task), "concept": concept_state(concept, top_values, withhold_name=True)},
        {"task": task_state(task, intent_phrasing), "concept": concept_state(concept, top_values)},
    ]


def value_questions(values: list[Any], member: bool = False) -> dict[str, str]:
    template = _GROUP_B_MEMBER if member else _GROUP_B
    return {f"v{i}": template.format(value=json.dumps(v)) for i, v in enumerate(values)}


def expression_question() -> dict[str, str]:
    return {"expr_matches": _GROUP_C}


class JevJudge(Judge):
    name = "jev"

    def __init__(self, cfg: StatefulConfig):
        super().__init__(cfg)
        self._client: TypeSafeClient | None = None
        self._lock = threading.Lock()
        self.available = bool(os.environ.get("TYPESAFE_API_KEY", "").strip())
        if not self.available:
            logger.warning("TYPESAFE_API_KEY is not set: stateful matching falls back to the LLM judge")

    @property
    def label(self) -> str:
        return f"jev:{self.model_version or self.cfg.jev_model}"

    def _get_client(self) -> TypeSafeClient:
        with self._lock:
            if self._client is None:
                self._client = TypeSafeClient(model=self.cfg.jev_model)
            return self._client

    def _call(self, state: dict, questions: dict, meter: UsageMeter) -> SystemOneResponse | None:
        logger.info(
            "Jev payload: %s",
            json.dumps(
                {"state": state, "questions": {n: q.model_dump(exclude_none=True) for n, q in questions.items()}},
                indent=1,
                default=str,
            ),
        )
        try:
            response = self._get_client().system_one(state=state, questions=questions)
        except TypeSafeError as exc:
            logger.warning("Jev call failed: %s", exc)
            return None
        meter.add_jev(response.usage.input_tokens)
        self.model_version = response.model
        logger.info(
            "Jev output (%s, %d input tokens): %s",
            response.model,
            response.usage.input_tokens,
            json.dumps({n: a.model_dump() for n, a in response.answers.items()}, indent=1, default=str),
        )
        return response

    def ask(self, state: dict, questions: dict[str, str], meter: UsageMeter) -> dict[str, float] | None:
        if not self.available:
            return None
        out: dict[str, float] = {}
        names = list(questions)
        for start in range(0, len(names), _MAX_QUESTIONS):
            chunk = names[start : start + _MAX_QUESTIONS]
            response = self._call(state, {n: Noul(instructions=questions[n]) for n in chunk}, meter)
            if response is None:
                return None
            out.update({n: a.noul for n, a in response.nouls.items()})
        return out if all(n in out for n in names) else None

    def ask_choice(
        self, state: dict, questions: dict[str, Choice], meter: UsageMeter
    ) -> dict[str, dict[str, float]] | None:
        if not self.available:
            return None
        response = self._call(state, questions, meter)
        if response is None:
            return None
        out = {n: dict(a.probabilities) for n, a in response.choices.items()}
        return out if all(n in out for n in questions) else None
