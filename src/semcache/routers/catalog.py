from fastapi import APIRouter

from semcache.cache import stateful_cache

router = APIRouter(prefix="/stateful", tags=["stateful"])


@router.get("/stats")
async def stats():
    return stateful_cache.store.counts()


@router.get("/concepts")
async def concepts(top_values: int = 10, model: str | None = None):
    return stateful_cache.store.describe_concepts(top_values, model)


@router.get("/executions")
async def executions(limit: int = 100):
    return stateful_cache.store.executions(limit)


@router.get("/judgments")
async def judgments(limit: int = 100):
    return stateful_cache.store.judgments(limit)


@router.get("/judge_quality")
async def judge_quality():
    return stateful_cache.store.judge_quality()


@router.get("/evolutions")
async def evolutions(limit: int = 100):
    return stateful_cache.store.evolutions(limit)


@router.get("/pending")
async def pending(limit: int = 100):
    return stateful_cache.store.pending_concepts(limit)
