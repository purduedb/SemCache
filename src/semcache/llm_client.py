import contextvars
import json
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import litellm

logger = logging.getLogger(__name__)

_MINUTE, _DAY = 60.0, 86_400.0

_KINDS = {"rpm": ("requests", _MINUTE), "tpm": ("tokens", _MINUTE), "rpd": ("requests", _DAY), "tpd": ("tokens", _DAY)}


_providers: dict[tuple[str, str | None], str | None] = {}


def _provider(model: str, api_base: str | None) -> str | None:
    key = (model, api_base)
    if key not in _providers:
        quiet, litellm.suppress_debug_info = litellm.suppress_debug_info, True
        try:
            litellm.get_llm_provider(model=model, api_base=api_base)
            _providers[key] = None
        except Exception:
            _providers[key] = "openai" if api_base else None
            if api_base:
                logger.info(
                    "litellm does not know model %r; calling it as an OpenAI-compatible model at %s", model, api_base
                )
        finally:
            litellm.suppress_debug_info = quiet
    return _providers[key]


def _env_int(name: str) -> int | None:
    value = os.environ.get(name, "").strip()
    return int(value) if value else None


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name, "").strip()
    return float(value) if value else default


@dataclass(frozen=True)
class RateLimits:
    rpm: int | None = None
    tpm: int | None = None
    rpd: int | None = None
    tpd: int | None = None

    def merged(self, override: dict) -> "RateLimits":
        if unknown := set(override) - set(_KINDS):
            raise ValueError(f"SEMCACHE_RATE_LIMITS: unknown limit(s) {sorted(unknown)}; expected {sorted(_KINDS)}")
        return RateLimits(**{k: override.get(k, getattr(self, k)) for k in _KINDS})

    def describe(self) -> str:
        return ", ".join(f"{k}={getattr(self, k):,}" for k in _KINDS if getattr(self, k)) or "unlimited"


@dataclass(frozen=True)
class LLMClientConfig:
    defaults: RateLimits
    per_model: dict[str, RateLimits]
    burst_s: float = 1.0
    max_concurrency: int = 100
    retries: int = 0
    timeout_s: float = 120.0

    @classmethod
    def from_env(cls) -> "LLMClientConfig":
        defaults = RateLimits(**{k: _env_int(f"SEMCACHE_{k.upper()}") for k in _KINDS})
        raw = json.loads(os.environ.get("SEMCACHE_RATE_LIMITS", "").strip() or "{}")
        return cls(
            defaults=defaults,
            per_model={model: defaults.merged(limits) for model, limits in raw.items()},
            burst_s=float(os.environ.get("SEMCACHE_RATE_BURST_S", "1") or 1),
            max_concurrency=_env_int("SEMCACHE_MAX_CONCURRENCY") or 100,
            retries=_env_int("SEMCACHE_LLM_RETRIES") or 0,
            timeout_s=_env_float("SEMCACHE_LLM_TIMEOUT", 120.0),
        )

    def limits_for(self, model: str) -> RateLimits:
        return self.per_model.get(model, self.defaults)


_trace_ctx: contextvars.ContextVar[dict] = contextvars.ContextVar("semcache_trace", default={})


@contextmanager
def tracing(**fields: Any):
    token = _trace_ctx.set({**_trace_ctx.get(), **fields})
    try:
        yield
    finally:
        _trace_ctx.reset(token)


class _Bucket:
    def __init__(self, limit: int, period: float, capacity: float):
        self.rate = limit / period
        self.capacity = capacity
        self.level = capacity
        self.last = time.monotonic()

    def _refill(self, now: float) -> None:
        self.level = min(self.capacity, self.level + (now - self.last) * self.rate)
        self.last = now

    def wait(self, cost: float, now: float) -> float:
        self._refill(now)
        need = min(cost, self.capacity)
        return 0.0 if self.level >= need else (need - self.level) / self.rate

    def charge(self, cost: float) -> None:
        self.level -= cost


class _ModelLimiter:
    def __init__(self, model: str, limits: RateLimits, burst_s: float):
        self.model = model
        self.limits = limits
        self.buckets: list[tuple[str, _Bucket]] = []
        for kind, (unit, period) in _KINDS.items():
            limit = getattr(limits, kind)
            if limit:
                capacity = max(1.0, limit * burst_s / period) if period == _MINUTE else float(limit)
                self.buckets.append((unit, _Bucket(limit, period, capacity)))
        self.lock = threading.Lock()

    def acquire(self, tokens: int) -> float:
        waited = 0.0
        while True:
            with self.lock:
                now = time.monotonic()
                delay = max((b.wait(tokens if unit == "tokens" else 1, now) for unit, b in self.buckets), default=0.0)
                if delay <= 0:
                    for unit, b in self.buckets:
                        b.charge(tokens if unit == "tokens" else 1)
                    return waited
            time.sleep(delay)
            waited += delay

    def correct(self, estimated: int, actual: int) -> None:
        with self.lock:
            for unit, b in self.buckets:
                if unit == "tokens":
                    b.charge(actual - estimated)


class LLMClient:
    def __init__(self, config: LLMClientConfig | None = None):
        self.config = config or LLMClientConfig.from_env()
        self._limiters: dict[str, _ModelLimiter] = {}
        self._lock = threading.Lock()
        self._slots = threading.BoundedSemaphore(self.config.max_concurrency)
        trace = os.environ.get("SEMCACHE_TRACE", "").strip()
        self.trace_path = os.path.abspath(trace) if trace else None
        if self.trace_path:
            os.makedirs(os.path.dirname(self.trace_path), exist_ok=True)
            logger.info("tracing LLM calls to %s", self.trace_path)
        self._trace_lock = threading.Lock()
        self._trace_failed = False

    def _limiter(self, model: str) -> _ModelLimiter | None:
        limits = self.config.limits_for(model)
        if limits == RateLimits():
            return None
        with self._lock:
            if model not in self._limiters:
                self._limiters[model] = _ModelLimiter(model, limits, self.config.burst_s)
                logger.info("LLM rate limits for %s: %s", model, limits.describe())
            return self._limiters[model]

    @staticmethod
    def _estimate_tokens(model: str, messages: list[dict]) -> int:
        try:
            return int(litellm.token_counter(model=model, messages=messages))
        except Exception:
            return sum(len(str(m.get("content", ""))) for m in messages) // 4 + 8

    def _trace(
        self, ctx: dict, kwargs: dict, response: Any, error: Exception | None, latency_s: float, waited: float
    ) -> None:
        message = response.choices[0].message if response is not None and getattr(response, "choices", None) else None
        usage = getattr(response, "usage", None)
        record = {
            "ts": datetime.now().isoformat(),
            "phase": ctx.get("phase", "operator"),
            **{k: v for k, v in ctx.items() if k != "phase"},
            "model": kwargs["model"],
            "response_format": kwargs.get("response_format"),
            "messages": kwargs.get("messages"),
            "output": getattr(message, "content", None),
            "reasoning": getattr(message, "reasoning_content", None),
            "usage": usage.model_dump() if hasattr(usage, "model_dump") else None,
            "latency_s": round(latency_s, 3),
            "rate_wait_s": round(waited, 3),
            "error": None if error is None else repr(error),
        }
        line = json.dumps(record, default=str)
        with self._trace_lock:
            try:
                with open(self.trace_path, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
            except OSError as exc:
                if not self._trace_failed:
                    logger.warning(
                        "SEMCACHE_TRACE: cannot write %s (%s); calls continue untraced", self.trace_path, exc
                    )
                self._trace_failed = True

    def _complete(self, kwargs: dict, ctx: dict | None = None) -> tuple[Any, float]:
        if not self.trace_path:
            return self._call(kwargs)
        ctx = _trace_ctx.get() if ctx is None else ctx
        t0 = time.monotonic()
        try:
            response, waited = self._call(kwargs)
        except Exception as exc:
            self._safe_trace(ctx, kwargs, None, exc, time.monotonic() - t0, 0.0)
            raise
        self._safe_trace(ctx, kwargs, response, None, time.monotonic() - t0 - waited, waited)
        return response, waited

    def _safe_trace(self, *args: Any) -> None:
        try:
            self._trace(*args)
        except Exception:
            logger.exception("SEMCACHE_TRACE: could not record an LLM call")

    def _call(self, kwargs: dict) -> tuple[Any, float]:
        model = kwargs["model"]
        limiter = self._limiter(model)
        if self.config.retries and "num_retries" not in kwargs:
            kwargs["num_retries"] = self.config.retries
        if self.config.timeout_s > 0:
            kwargs.setdefault("timeout", self.config.timeout_s)
        if "custom_llm_provider" not in kwargs and (provider := _provider(model, kwargs.get("api_base"))):
            kwargs["custom_llm_provider"] = provider
        waited = 0.0
        with self._slots:
            estimate = self._estimate_tokens(model, kwargs.get("messages") or []) if limiter else 0
            if limiter:
                waited = limiter.acquire(estimate)
            response = litellm.completion(**kwargs)
        if limiter:
            usage = getattr(response, "usage", None)
            if usage is not None and getattr(usage, "total_tokens", None):
                limiter.correct(estimate, usage.total_tokens)
        return response, waited

    def _log_throttle(self, model: str, calls: int, elapsed: float, waited: float) -> None:
        limiter = self._limiters.get(model)
        if limiter and waited >= 1.0:
            logger.info(
                "rate limit: %d call(s) to %s took %.1fs; mean wait %.2fs per call (%s)",
                calls,
                model,
                elapsed,
                waited / max(calls, 1),
                limiter.limits.describe(),
            )

    def completion(self, **kwargs: Any) -> Any:
        t0 = time.monotonic()
        response, waited = self._complete(kwargs)
        self._log_throttle(kwargs["model"], 1, time.monotonic() - t0, waited)
        return response

    def batch_completion(self, model: str, messages: list[list[dict]], **kwargs: Any) -> list[Any]:
        if not messages:
            return []
        waits: list[float] = []
        ctx = _trace_ctx.get()

        def one(m: list[dict]) -> Any:
            try:
                response, waited = self._complete({"model": model, "messages": m, **kwargs}, ctx)
                waits.append(waited)
                return response
            except Exception as exc:
                return exc

        t0 = time.monotonic()
        with ThreadPoolExecutor(max_workers=min(len(messages), self.config.max_concurrency)) as pool:
            out = list(pool.map(one, messages))
        self._log_throttle(model, len(messages), time.monotonic() - t0, sum(waits))
        return out


client = LLMClient()


def completion(**kwargs: Any) -> Any:
    return client.completion(**kwargs)


def batch_completion(model: str, messages: list[list[dict]], **kwargs: Any) -> list[Any]:
    return client.batch_completion(model, messages, **kwargs)
