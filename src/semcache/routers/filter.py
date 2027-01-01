from fastapi import APIRouter

from semcache.cache import stateful_cache
from semcache.models.models import FilterRequest, OperatorResult
from semcache.operators.sem_filter import semantic_filter_operator
from semcache.routers.common import trace_request

router = APIRouter(prefix="/filter", tags=["filter"])


@router.post("")
async def filter_rows(request: FilterRequest):
    with trace_request("filter", request):
        return run_filter(request)


def run_filter(request: FilterRequest) -> OperatorResult:
    if request.forced:
        return semantic_filter_operator(request.model, request.inst, request.table)
    return stateful_cache.filter(request.model, request.inst, request.table)
