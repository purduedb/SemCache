import json
from typing import Any

from semcache import llm_client
from semcache.models.models import ModelConfig, TableData, Usage


def complete_rows(model_config: ModelConfig, system_prompt: str, inst: str, table: TableData) -> list[Any]:
    messages = [
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Instruction: {inst}\nRow: {json.dumps(dict(zip(table.attributes, row)))}"},
        ]
        for row in table.data
    ]
    return llm_client.batch_completion(
        model=model_config.model,
        messages=messages,
        api_base=model_config.base_url,
        api_key=model_config.secret,
        response_format={"type": "json_object"},
    )


def sum_usage(responses: list[Any]) -> Usage:
    successful = [r for r in responses if not isinstance(r, Exception)]
    return Usage(
        prompt_tokens=sum(r.usage.prompt_tokens for r in successful),
        completion_tokens=sum(r.usage.completion_tokens for r in successful),
        total_tokens=sum(r.usage.total_tokens for r in successful),
        calls=len(responses),
    )
