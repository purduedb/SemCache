from fastapi import APIRouter

from semcache.models.models import JoinRequest, OperatorResult
from semcache.routers.common import trace_request
from semcache.routers.filter import run_filter

router = APIRouter(prefix="/join", tags=["join"])


@router.post("")
async def join_rows(request: JoinRequest):
    with trace_request("join", request):
        return run_join(request)


def run_join(request: JoinRequest) -> OperatorResult:
    return run_filter(request.as_filter())
