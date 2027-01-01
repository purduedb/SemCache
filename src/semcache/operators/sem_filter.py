import json
from typing import Any

from semcache.models.models import ModelConfig, OperatorResult, TableData
from semcache.operators.common import complete_rows, sum_usage

_SYSTEM_PROMPT = """\
You are a data filter. Given a row of data and a filter instruction, decide whether the row passes.
Respond with JSON only: {{"include": true}} or {{"include": false}}.
"""


def _passes(response: Any) -> bool:
    try:
        return bool(json.loads(response.choices[0].message.content).get("include", False))
    except (json.JSONDecodeError, AttributeError):
        return True


def semantic_filter_operator(model_config: ModelConfig, inst: str, data: TableData) -> OperatorResult:
    responses = complete_rows(model_config, _SYSTEM_PROMPT, inst, data)
    kept = [i for i, response in enumerate(responses) if _passes(response)]
    return OperatorResult(
        data=TableData(
            attributes=data.attributes,
            ids=[data.ids[i] for i in kept] if data.ids else None,
            data=[data.data[i] for i in kept],
        ),
        usage=sum_usage(responses),
    )
