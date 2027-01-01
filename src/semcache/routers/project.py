from fastapi import APIRouter

from semcache.cache import stateful_cache
from semcache.models.models import OperatorResult, ProjectRequest
from semcache.operators.sem_project import semantic_project_operator
from semcache.routers.common import trace_request

router = APIRouter(prefix="/project", tags=["project"])


@router.post("")
async def project_rows(request: ProjectRequest):
    with trace_request("project", request):
        return run_project(request)


def run_project(request: ProjectRequest) -> OperatorResult:
    if request.forced:
        return semantic_project_operator(request.model, request.inst, request.table, request.output_schema)
    return stateful_cache.project(request.model, request.inst, request.table, request.output_schema)
