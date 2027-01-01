import json

from semcache.cache.core.llm import UsageMeter, complete_json
from semcache.cache.core.types import Intent, Task, coerce, to_dtype
from semcache.llm_client import tracing
from semcache.models.models import ModelConfig, TableData

_SAMPLE_ROWS = 3
_SAMPLE_CHARS = 200

_SYSTEM_PROMPT = """\
You analyze semantic operator tasks over a table. Most tasks are "extract a latent attribute of the \
row, then apply a cheap function to it". For each task, identify that latent attribute (the base \
concept) and the function.

Respond with JSON only: {"tasks": [{...}, ...]}, one object per task in the given order, each with:
- "concept": snake_case name of the latent row attribute the answer is a function of, defined \
independently of this particular task (e.g. "Is this made by Intel?" -> "manufacturer"; \
"find negative reviews" -> "sentiment"). Prefer reusable, low-cardinality categorical attributes.
- "definition": one sentence defining the concept, without reference to this task.
- "dtype": "string", "number" or "boolean" (type of the concept value).
- "domain": list of canonical concept values if categorical (at most 20, consistent casing), else [].
- "input_cols": the columns needed to determine the concept.
- "derivation": a DuckDB SQL expression over the single column `value` (the concept value) that \
yields the task answer, using only comparisons, IN, AND/OR/NOT, CASE, CAST and simple string/number \
functions, e.g. "value = 'Intel'", "value IN ('a', 'b')", "value > 100", or "value" when the task \
answer is the concept itself. Use null if the answer is a deterministic function of the concept \
value that cannot be written as such an expression (e.g. "is the manufacturer a US company?").
- "decomposable": false if no reusable attribute determines the answer (free-form generation, \
judgments combining many factors); true otherwise.
- "confidence": 0..1, your confidence that for EVERY row the task answer equals derivation(concept). \
Lower it when the question is ambiguous between related attributes (e.g. "Is this Intel?" on a Dell \
laptop with an Intel CPU: brand vs cpu_vendor).
"""


def build_tasks(
    op_kind: str,
    inst: str,
    table: TableData,
    model: str,
    output_schema: dict[str, str] | None = None,
) -> list[Task]:
    if op_kind == "filter":
        return [Task("filter", inst, "boolean", list(table.attributes), model)]
    return [
        Task("project", inst, to_dtype(t), list(table.attributes), model, output_attr=attr)
        for attr, t in (output_schema or {}).items()
    ]


def _sample(table: TableData) -> str:
    rows = []
    for row in table.data[:_SAMPLE_ROWS]:
        rows.append(json.dumps({a: str(v)[:_SAMPLE_CHARS] for a, v in zip(table.attributes, row)}))
    return "\n".join(rows)


def _task_line(i: int, task: Task) -> str:
    if task.op_kind == "filter":
        return f"[{i}] filter (boolean answer): {task.instruction}"
    return f"[{i}] project output attribute '{task.output_attr}' ({task.dtype}): {task.instruction}"


def normalize(model_config: ModelConfig, tasks: list[Task], table: TableData, meter: UsageMeter) -> list[Intent]:
    if not tasks:
        return []
    user = f"Columns: {json.dumps(table.attributes)}\nSample rows:\n{_sample(table)}\n\nTasks:\n" + "\n".join(
        _task_line(i, t) for i, t in enumerate(tasks)
    )
    with tracing(phase="intent"):
        parsed = complete_json(
            model_config,
            [{"role": "system", "content": _SYSTEM_PROMPT}, {"role": "user", "content": user}],
            meter,
        )
    items = (parsed or {}).get("tasks") or []
    intents = []
    for i, task in enumerate(tasks):
        raw = items[i] if i < len(items) and isinstance(items[i], dict) else {}
        intents.append(_to_intent(raw, task, table.attributes))
    return intents


def _to_intent(raw: dict, task: Task, attributes: list[str]) -> Intent:
    dtype = to_dtype(raw.get("dtype") or task.dtype)
    cols = [c for c in raw.get("input_cols") or [] if c in attributes] or list(attributes)
    domain = [d for d in (coerce(v, dtype) for v in raw.get("domain") or []) if d is not None]
    try:
        confidence = float(raw.get("confidence") or 0.0)
    except (TypeError, ValueError):
        confidence = 0.0
    concept = str(raw.get("concept") or "").strip()
    return Intent(
        concept=concept or (task.output_attr or "task_answer"),
        definition=str(raw.get("definition") or task.describe()),
        dtype=dtype,
        domain=domain,
        input_cols=cols,
        derivation=raw.get("derivation") or None,
        decomposable=bool(raw.get("decomposable")) and bool(concept),
        confidence=confidence,
    )
