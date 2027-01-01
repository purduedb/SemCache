import logging
import threading
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Callable

from fastapi import HTTPException

from semcache.cache import PlanInput, PlannedOp, stateful_cache
from semcache.llm_client import tracing
from semcache.models.models import (
    BatchFilterOp,
    BatchJoinOp,
    BatchMode,
    BatchPlanning,
    BatchProjectOp,
    BatchRequest,
    BatchSchedule,
    OperatorResult,
    as_table,
)
from semcache.routers.common import new_request_id, trace_request
from semcache.routers.filter import run_filter
from semcache.routers.join import run_join
from semcache.routers.project import run_project

logger = logging.getLogger(__name__)

Emit = Callable[[dict], None]


@dataclass
class _Item:
    index: int
    op: BatchFilterOp | BatchProjectOp | BatchJoinOp
    request_id: str = field(default_factory=new_request_id)
    planned: PlannedOp | None = None
    remaining: dict[str, int] | None = None
    error: str | None = None
    rank: int | None = None

    @property
    def stateful(self) -> bool:
        return not self.op.forced

    def plan_input(self) -> PlanInput:
        if self.op.op == "join":
            return PlanInput("filter", self.op.model, self.op.inst, as_table(self.op.pairs))
        return PlanInput(
            self.op.op, self.op.model, self.op.inst, self.op.table, getattr(self.op, "output_schema", None)
        )

    @property
    def hit(self) -> bool:
        return self.remaining is not None and not any(self.remaining.values())


def _rows(op) -> int:
    return len(as_table(op.pairs if op.op == "join" else op.rows).data)


def pick_next(items: list[_Item]) -> _Item:
    work = {
        it.index: stateful_cache.pending_work(it.planned) if it.planned is not None else (None, set()) for it in items
    }

    def cost(it: _Item) -> float:
        needed, _ = work[it.index]
        if it.error is not None:
            return 0.0
        return float(len(needed)) if needed is not None else float(_rows(it.op))

    def weight(it: _Item) -> float:
        _, produced = work[it.index]
        w = 1.0
        if produced:
            for other in items:
                needed, _ = work[other.index]
                if other is not it and needed:
                    w += len(needed & produced) / len(needed)
        return w

    return min(items, key=lambda it: (cost(it) / weight(it), it.index))


_active: dict[str, threading.Event] = {}
_active_lock = threading.Lock()


def cancel_all() -> int:
    with _active_lock:
        for event in _active.values():
            event.set()
        return len(_active)


class BatchRunner:
    def __init__(self, request: BatchRequest, emit: Emit, cancel: threading.Event | None = None):
        self.request = request
        self.emit = emit
        self.cancel = cancel or threading.Event()
        self.batch_id = new_request_id()
        self.t0 = time.perf_counter()
        self.order: list[int] = []
        self.windows: list[dict] = []

    def _elapsed(self) -> float:
        return round(time.perf_counter() - self.t0, 4)

    def _trace(self, item: _Item, phase: str):
        return trace_request(
            item.op.op, item.op, item.request_id, batch=self.batch_id, batch_index=item.index, batch_phase=phase
        )

    def run(self) -> dict:
        items = [_Item(i, op) for i, op in enumerate(self.request.ops)]
        with _active_lock:
            _active[self.batch_id] = self.cancel
        try:
            if self.request.mode == BatchMode.serial:
                for item in items:
                    self._execute(item, "serial", window=None)
            else:
                k = self.request.window
                for w, start in enumerate(range(0, len(items), k)):
                    self._run_window(items[start : start + k], w)
        finally:
            with _active_lock:
                _active.pop(self.batch_id, None)
        if self.cancel.is_set():
            logger.warning("batch %s cancelled after %d of %d ops", self.batch_id, len(self.order), len(items))
        return {
            "event": "done",
            "batch": self.batch_id,
            "mode": self.request.mode.value,
            "window": self.request.window if self.request.mode == BatchMode.batched else None,
            "planning": self.request.planning.value if self.request.mode == BatchMode.batched else None,
            "schedule": self.request.schedule.value if self.request.mode == BatchMode.batched else None,
            "order": self.order,
            "windows": self.windows,
            "elapsed_s": self._elapsed(),
            "cancelled": self.cancel.is_set(),
        }

    def _run_window(self, window: list[_Item], w: int) -> None:
        lock = stateful_cache.lock if any(it.stateful for it in window) else nullcontext()
        with lock:
            planned_at = self._elapsed()
            stateful, inputs, checks = [], [], []
            for item in window:
                if not item.stateful:
                    continue
                try:
                    inp = item.plan_input()
                except Exception as exc:
                    logger.exception("batch %s: reading the rows of op %d failed", self.batch_id, item.index)
                    item.error = _error(exc)
                    continue
                stateful.append(item)
                inputs.append(inp)
                with self._trace(item, "verify"):
                    checks.append(None if self.cancel.is_set() else stateful_cache.start_check(inp))
            specs = [None] * len(stateful)
            planning = self.request.planning
            if (
                planning != BatchPlanning.sequential
                and stateful
                and not self.cancel.is_set()
                and (planning != BatchPlanning.parallel or len(stateful) > 1)
            ):
                specs = stateful_cache.speculate(
                    inputs,
                    wrap=lambda j: self._trace(stateful[j], "plan"),
                    workers=self.request.planning_workers or self.request.window,
                    mode=planning.value,
                    order=self.request.schedule == BatchSchedule.llm,
                    wrap_window=lambda: tracing(
                        request=f"{self.batch_id}-w{w}",
                        cache="stateful",
                        op="window",
                        inst=None,
                        batch=self.batch_id,
                        batch_window=w,
                        batch_indices=[it.index for it in stateful],
                        batch_phase="plan",
                    ),
                )
            speculated_s = self._elapsed() - planned_at
            for item, inp, spec, check in zip(stateful, inputs, specs, checks):
                item.rank = spec.rank if spec is not None else None
                if self.cancel.is_set():
                    break
                try:
                    with self._trace(item, "plan"):
                        item.planned = stateful_cache.plan(inp, spec)
                    item.planned.check = check
                except Exception as exc:
                    logger.exception("batch %s: planning op %d failed", self.batch_id, item.index)
                    item.error = _error(exc)
            for item in window:
                if item.planned is not None:
                    item.remaining = stateful_cache.remaining(item.planned)
            hits = [it for it in window if it.hit]
            misses = [it for it in window if not it.hit]
            planning_s = round(self._elapsed() - planned_at, 4)
            self.windows.append(
                {
                    "window": w,
                    "ops": [it.index for it in window],
                    "planning_s": planning_s,
                    "planning": planning.value,
                    "speculation_s": round(speculated_s, 4) if any(specs) else None,
                    "speculated": sum(1 for sp in specs if sp is not None),
                }
            )
            pre = [p for sp in specs if sp is not None for p in sp.prefilter.values()]
            if pre:
                self.windows[-1]["prefilter"] = {
                    "kept": sum(len(p["kept"]) for p in pre),
                    "of": sum(len(p["kept"]) + len(p["dropped"]) for p in pre),
                }
            logger.info(
                "batch %s window %d: %d ops planned in %.2fs%s, hits %s, misses %s",
                self.batch_id,
                w,
                len(window),
                planning_s,
                f" ({sum(1 for sp in specs if sp)} speculated, {planning.value}, {speculated_s:.2f}s)"
                if any(specs)
                else "",
                [it.index for it in hits],
                [it.index for it in misses],
            )
            if self.request.schedule == BatchSchedule.llm and any(it.rank is not None for it in window):
                self._run_llm_schedule(window, w)
                return
            for item in hits:
                self._execute(item, "hit", window=w)
            if self.request.schedule == BatchSchedule.smith:
                self._run_smith_schedule(misses, w)
            else:
                for item in misses:
                    self._execute(item, "miss" if item.stateful else "unplanned", window=w)

    def _run_smith_schedule(self, misses: list[_Item], w: int) -> None:
        remaining = list(misses)
        order = []
        while remaining and not self.cancel.is_set():
            free = [
                it
                for it in remaining
                if it.planned is not None
                and it.error is None
                and not any(stateful_cache.remaining(it.planned).values())
            ]
            for item in free:
                remaining.remove(item)
                order.append(item.index)
                self._execute(item, "unlocked", window=w)
            if not remaining:
                break
            item = pick_next(remaining)
            remaining.remove(item)
            order.append(item.index)
            self._execute(item, "miss" if item.stateful else "unplanned", window=w)
        self.windows[-1]["miss_order"] = order
        logger.info("batch %s window %d: misses run in order %s (smith schedule)", self.batch_id, w, order)

    def _run_llm_schedule(self, window: list[_Item], w: int) -> None:
        unranked = [it for it in window if it.rank is None]
        order = (
            [it for it in unranked if it.hit]
            + sorted((it for it in window if it.rank is not None), key=lambda it: (it.rank, it.index))
            + [it for it in unranked if not it.hit]
        )
        self.windows[-1]["miss_order"] = [it.index for it in order if not it.hit]
        self.windows[-1]["llm_order"] = [it.index for it in order]
        logger.info(
            "batch %s window %d: ops run in order %s (llm schedule)", self.batch_id, w, [it.index for it in order]
        )
        for item in order:
            if self.cancel.is_set():
                break
            if item.hit:
                phase = "hit"
            elif (
                item.planned is not None
                and item.error is None
                and not any(stateful_cache.remaining(item.planned).values())
            ):
                phase = "unlocked"
            else:
                phase = "miss" if item.stateful else "unplanned"
            self._execute(item, phase, window=w)

    def _execute(self, item: _Item, phase: str, window: int | None) -> None:
        if self.cancel.is_set():
            return
        started = self._elapsed()
        result: OperatorResult | None = None
        error = item.error
        if error is None:
            try:
                with self._trace(item, "execute"):
                    result = stateful_cache.execute(item.planned) if item.planned is not None else _dispatch(item.op)
            except Exception as exc:
                logger.exception("batch %s: op %d failed", self.batch_id, item.index)
                error = _error(exc)
        self.order.append(item.index)
        self.emit(
            {
                "event": "result",
                "index": item.index,
                "op": item.op.op,
                "inst": item.op.inst,
                "phase": phase,
                "window": window,
                "position": len(self.order) - 1,
                "remaining": item.remaining,
                "window_planning_s": self.windows[-1]["planning_s"] if window is not None and self.windows else None,
                "started_s": started,
                "finished_s": self._elapsed(),
                "result": result.model_dump(mode="json") if result is not None else None,
                "error": error,
            }
        )


def run_batch(request: BatchRequest, emit: Emit, cancel: threading.Event | None = None) -> dict:
    return BatchRunner(request, emit, cancel).run()


def _dispatch(op) -> OperatorResult:
    if op.op == "filter":
        return run_filter(op)
    if op.op == "project":
        return run_project(op)
    return run_join(op)


def _error(exc: Exception) -> str:
    if isinstance(exc, HTTPException):
        return f"{exc.status_code}: {exc.detail}"
    return f"{type(exc).__name__}: {exc}"
