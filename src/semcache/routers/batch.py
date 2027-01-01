import asyncio
import json
import queue
import threading

from fastapi import APIRouter
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse

from semcache.batch import run_batch
from semcache.models.models import BatchRequest

router = APIRouter(prefix="/batch", tags=["batch"])


@router.post("")
async def batch(request: BatchRequest):
    if request.stream:
        return StreamingResponse(_stream(request), media_type="application/x-ndjson")
    results: list[dict] = []
    done = await run_in_threadpool(run_batch, request, results.append)
    return {**done, "results": sorted(results, key=lambda r: r["index"])}


async def _stream(request: BatchRequest):
    events: queue.Queue = queue.Queue()
    cancel = threading.Event()

    def work() -> None:
        try:
            events.put(run_batch(request, events.put, cancel))
        except Exception as exc:
            events.put({"event": "error", "error": f"{type(exc).__name__}: {exc}"})
        finally:
            events.put(None)

    threading.Thread(target=work, daemon=True, name="semcache-batch").start()
    try:
        while True:
            try:
                event = await asyncio.to_thread(events.get, True, 1.0)
            except queue.Empty:
                continue
            if event is None:
                return
            yield json.dumps(event, default=str) + "\n"
    finally:
        cancel.set()
