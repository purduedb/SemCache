import json

from semcache.models.models import ModelConfig, OperatorResult, TableData
from semcache.operators.common import complete_rows, sum_usage

_SYSTEM_PROMPT = """\
You are a data projection operator. Given a row and an instruction, transform the row into the \
specified output attributes and types.
Respond with JSON only matching this schema: {output_schema}
"""


def _schema_description(output_schema: dict[str, str]) -> str:
    fields = ", ".join(f'"{k}": <{v}>' for k, v in output_schema.items())
    return "{" + fields + "}"


def semantic_project_operator(
    model_config: ModelConfig, inst: str, data: TableData, output_schema: dict[str, str]
) -> OperatorResult:
    prompt = _SYSTEM_PROMPT.format(output_schema=_schema_description(output_schema))
    responses = complete_rows(model_config, prompt, inst, data)
    results = [json.loads(r.choices[0].message.content) for r in responses]
    attributes = list(output_schema)
    return OperatorResult(
        data=TableData(
            attributes=attributes,
            ids=data.ids,
            data=[[row.get(attr, "") for attr in attributes] for row in results],
        ),
        usage=sum_usage(responses),
    )
