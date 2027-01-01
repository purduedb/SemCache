import uuid

from semcache.llm_client import tracing


def new_request_id() -> str:
    return uuid.uuid4().hex[:12]


def trace_request(op: str, request, request_id: str | None = None, **extra):
    cache = "none" if request.forced else "stateful"
    return tracing(request=request_id or new_request_id(), cache=cache, op=op, inst=request.inst, **extra)
