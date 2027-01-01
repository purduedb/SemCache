import json
import logging
import threading
from typing import Any

import litellm

from semcache import llm_client
from semcache.models.models import ModelConfig, Usage

logger = logging.getLogger(__name__)


class UsageMeter:
    def __init__(self):
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.calls = 0
        self.jev_calls = 0
        self.jev_input_tokens = 0
        self.jev_escalations = 0
        self.by_model: dict[str, dict[str, int]] = {}
        self._lock = threading.Lock()

    def _record(self, model: str, calls: int, prompt: int, completion: int, total: int) -> None:
        with self._lock:
            self.calls += calls
            self.prompt_tokens += prompt
            self.completion_tokens += completion
            self.total_tokens += total
            m = self.by_model.setdefault(
                model, {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            )
            m["calls"] += calls
            m["prompt_tokens"] += prompt
            m["completion_tokens"] += completion
            m["total_tokens"] += total

    def add(self, response: Any, model: str) -> None:
        usage = getattr(response, "usage", None)
        if usage is None:
            self._record(model, 1, 0, 0, 0)
            return
        self._record(model, 1, usage.prompt_tokens or 0, usage.completion_tokens or 0, usage.total_tokens or 0)

    def add_usage(self, usage: Usage, model: str) -> None:
        self._record(model, usage.calls, usage.prompt_tokens, usage.completion_tokens, usage.total_tokens)

    def add_jev(self, input_tokens: int | None) -> None:
        with self._lock:
            self.jev_calls += 1
            self.jev_input_tokens += input_tokens or 0

    def jev_summary(self) -> dict:
        return {"calls": self.jev_calls, "input_tokens": self.jev_input_tokens, "escalations": self.jev_escalations}

    def to_usage(self) -> Usage:
        return Usage(
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            total_tokens=self.total_tokens,
            calls=self.calls,
            is_cached=self.calls == 0,
        )


def _parse(response: Any) -> dict | None:
    if isinstance(response, Exception):
        logger.warning("LLM call failed: %s", response)
        return None
    try:
        parsed = json.loads(response.choices[0].message.content)
    except (json.JSONDecodeError, AttributeError, IndexError, TypeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def complete_json(
    model_config: ModelConfig,
    messages: list[dict],
    meter: UsageMeter,
    response_format: dict | None = None,
) -> dict | None:
    response = llm_client.completion(
        model=model_config.model,
        messages=messages,
        api_base=model_config.base_url,
        api_key=model_config.secret,
        response_format=response_format or {"type": "json_object"},
    )
    meter.add(response, model_config.model)
    return _parse(response)


def batch_json(model_config: ModelConfig, messages: list[list[dict]], meter: UsageMeter) -> list[dict | None]:
    if not messages:
        return []
    responses = llm_client.batch_completion(
        model=model_config.model,
        messages=messages,
        api_base=model_config.base_url,
        api_key=model_config.secret,
        response_format={"type": "json_object"},
    )
    for r in responses:
        meter.add(r, model_config.model)
    return [_parse(r) for r in responses]


_NO_SCHEMA: set[str] = set()


def complete_structured(
    model_config: ModelConfig,
    messages: list[dict],
    meter: UsageMeter,
    schema: dict,
    label: str = "structured call",
) -> dict | None:
    formats = ([schema] if model_config.model not in _NO_SCHEMA else []) + [None]
    for fmt in formats:
        try:
            return complete_json(model_config, messages, meter, fmt)
        except Exception as exc:
            if fmt is None:
                logger.warning("%s failed: %s", label, exc)
                return None
            if isinstance(exc, (litellm.BadRequestError, litellm.UnsupportedParamsError)):
                _NO_SCHEMA.add(model_config.model)
            logger.warning("%s: structured output failed (%s); retrying in JSON mode", label, exc)
    return None
