import json
import logging
import sys

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool

from semcache.batch import cancel_all
from semcache.cache import stateful_cache
from semcache.llm_client import tracing
from semcache.routers import batch, catalog, filter, join, project

_handler = logging.StreamHandler(sys.stdout)
_handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
_semcache_log = logging.getLogger("semcache")
_semcache_log.setLevel(logging.INFO)
_semcache_log.addHandler(_handler)

app = FastAPI(title="SemCache")

TRACE_TAGS_HEADER = "x-semcache-trace-tags"


def _parse_tags(raw: str | None) -> dict:
    try:
        parsed = json.loads(raw) if raw else None
    except ValueError:
        return {}
    if not isinstance(parsed, dict):
        return {}
    return {str(k): v for k, v in parsed.items() if v is None or isinstance(v, (str, int, float, bool))}


@app.middleware("http")
async def trace_tags(request: Request, call_next):
    with tracing(**_parse_tags(request.headers.get(TRACE_TAGS_HEADER))):
        return await call_next(request)


@app.get("/")
async def root():
    return {"message": "SemCache: Caching for Semantic Operators"}


@app.post("/eval/reset", tags=["eval"])
async def reset_cache():
    cancelled = cancel_all()
    await run_in_threadpool(stateful_cache.clear)
    return {"cleared": True, "cancelled_batches": cancelled, "stateful": stateful_cache.store.counts()}


for module in (filter, project, join, batch, catalog):
    app.include_router(module.router)
