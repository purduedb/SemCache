import json
import os
import threading
import time
from datetime import datetime

_DROPPABLE = ("max_tokens", "temperature")
_dropped: set[str] = set()
_lock = threading.Lock()
_installed = False
_tags: dict = {}


def litellm_model(model: str, base_url: str | None) -> str:
    import litellm

    quiet, litellm.suppress_debug_info = litellm.suppress_debug_info, True
    try:
        litellm.get_llm_provider(model=model, api_base=base_url)
        return model
    except Exception:
        return f"openai/{model}" if base_url else model
    finally:
        litellm.suppress_debug_info = quiet


def set_tags(tags: dict) -> None:
    global _tags
    _tags = dict(tags)


def _trace(kwargs: dict, result, error: Exception | None, latency_s: float) -> None:
    path = os.environ.get("SEMCACHE_TRACE", "").strip()
    if not path:
        return
    try:
        resp = (
            result.parse()
            if result is not None and not hasattr(result, "choices") and hasattr(result, "parse")
            else result
        )
        message = resp.choices[0].message if resp is not None and getattr(resp, "choices", None) else None
        usage = getattr(resp, "usage", None)
        record = {
            "ts": datetime.now().isoformat(),
            "phase": "baseline",
            **_tags,
            "source": "client",
            "model": kwargs.get("model"),
            "response_format": kwargs.get("response_format"),
            "messages": kwargs.get("messages"),
            "output": getattr(message, "content", None),
            "reasoning": getattr(message, "reasoning_content", None),
            "usage": usage.model_dump() if hasattr(usage, "model_dump") else None,
            "latency_s": round(latency_s, 3),
            "rate_wait_s": 0.0,
            "error": None if error is None else repr(error),
        }
        line = (json.dumps(record, default=str) + "\n").encode("utf-8")
        fd = os.open(os.path.abspath(path), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(fd, line)
        finally:
            os.close(fd)
    except Exception:
        pass


def _rejected(exc: Exception) -> str | None:
    msg = str(exc)
    if "nsupported" not in msg:
        return None
    return next((p for p in _DROPPABLE if f"'{p}'" in msg), None)


def _strip(kwargs: dict) -> dict:
    return {k: v for k, v in kwargs.items() if k not in _dropped}


def install() -> None:
    global _installed
    if _installed:
        return
    _installed = True
    from openai.resources.chat import completions as chat

    def wrap_sync(create):
        def wrapped(self, *args, **kwargs):
            while True:
                sent = _strip(kwargs)
                t0 = time.monotonic()
                try:
                    result = create(self, *args, **sent)
                    _trace(sent, result, None, time.monotonic() - t0)
                    return result
                except Exception as exc:
                    param = _rejected(exc)
                    if param is None or param not in sent:
                        _trace(sent, None, exc, time.monotonic() - t0)
                        raise
                    with _lock:
                        _dropped.add(param)

        return wrapped

    def wrap_async(create):
        async def wrapped(self, *args, **kwargs):
            while True:
                sent = _strip(kwargs)
                t0 = time.monotonic()
                try:
                    result = await create(self, *args, **sent)
                    _trace(sent, result, None, time.monotonic() - t0)
                    return result
                except Exception as exc:
                    param = _rejected(exc)
                    if param is None or param not in sent:
                        _trace(sent, None, exc, time.monotonic() - t0)
                        raise
                    with _lock:
                        _dropped.add(param)

        return wrapped

    chat.Completions.create = wrap_sync(chat.Completions.create)
    chat.AsyncCompletions.create = wrap_async(chat.AsyncCompletions.create)


def adaptations() -> list[str]:
    with _lock:
        return [f"dropped {p} (rejected by the endpoint)" for p in sorted(_dropped)]
