import json
import logging
from dataclasses import asdict
from typing import Any

from semcache.cache.catalog.store import StatefulStore
from semcache.cache.core.config import StatefulConfig
from semcache.cache.core.types import Concept, Edge, Intent, Task

logger = logging.getLogger(__name__)

_MAX_MAP_DOMAIN = 50

_MAP_PROMPT = """\
You answer a task about a data row knowing only one attribute of that row.
Respond with JSON only: {{"answer": <{dtype}>}}
"""


def _good_base(intent: Intent) -> bool:
    if (intent.derivation or "").strip().lower() == "value":
        return True
    if intent.dtype in ("boolean", "number"):
        return True
    return 0 < len(intent.domain) <= _MAX_MAP_DOMAIN


def _lift_edge(store: StatefulStore, intent: Intent, task: Task | None) -> tuple[bool, bool]:
    expr = intent.derivation
    out = task.dtype if task is not None else None
    expr_ok = bool(expr) and store.expr_ok(expr, intent.dtype, out)
    wrong_type = bool(expr) and not expr_ok and store.validate_expr(expr)
    can_map = (not expr or wrong_type) and intent.dtype != "list" and 0 < len(intent.domain) <= _MAX_MAP_DOMAIN
    return expr_ok, can_map


def liftable(store: StatefulStore, cfg: StatefulConfig, intent: Intent | None, task: Task | None = None) -> bool:
    if "base" not in cfg.create_concepts or intent is None:
        return False
    expr_ok, can_map = _lift_edge(store, intent, task)
    return (
        intent.decomposable and intent.confidence >= cfg.lift_confidence and _good_base(intent) and (expr_ok or can_map)
    )


def resolve_unmatched(
    store: StatefulStore,
    cfg: StatefulConfig,
    task: Task,
    intent: Intent | None,
    neighbors: int,
    reuse_evidence: bool | None = None,
) -> tuple[Concept | None, Edge | None, bool]:
    can_task = "task" in cfg.create_concepts
    gate = (neighbors >= cfg.lift_min_neighbors or not can_task) if reuse_evidence is None else reuse_evidence
    if gate and liftable(store, cfg, intent, task):
        expr = intent.derivation
        expr_ok, _ = _lift_edge(store, intent, task)
        concept = store.create_concept(
            intent.concept,
            intent.definition,
            intent.dtype,
            intent.domain,
            intent.input_cols,
            task.model,
            "base",
        )
        edge = store.create_edge(
            task.sig, concept.concept_id, "expr" if expr_ok else "map", expr if expr_ok else None, asdict(intent)
        )
        logger.info("lifted task %r onto %r via %s", task.instruction, concept.name, edge.expr or "value map")
        return concept, edge, True

    if not can_task:
        logger.info(
            "no concept for task %r: not liftable and task concepts disabled (SEMCACHE_CREATE_CONCEPTS=%s)",
            task.instruction,
            ",".join(sorted(cfg.create_concepts)) or "none",
        )
        return None, None, False

    definition = task.describe()
    concept = store.create_concept(
        f"task:{task.output_attr or 'filter'}",
        definition,
        task.dtype,
        [True, False] if task.dtype == "boolean" else [],
        task.input_cols,
        task.model,
        "task",
    )
    edge = store.create_edge(task.sig, concept.concept_id, "expr", "value", asdict(intent) if intent else {})
    logger.info(
        "no lift for task %r (neighbors=%d, decomposable=%s, confidence=%.2f); task-specific concept %s",
        task.instruction,
        neighbors,
        intent.decomposable if intent else None,
        intent.confidence if intent else 0.0,
        concept.concept_id,
    )
    return concept, edge, False


def mapping_messages(task: Task, concept: Concept, value: Any) -> list[dict]:
    return [
        {"role": "system", "content": _MAP_PROMPT.format(dtype=task.dtype)},
        {
            "role": "user",
            "content": (
                f"Known attribute: {concept.name} = {json.dumps(value)} ({concept.definition})\nTask: {task.describe()}"
            ),
        },
    ]
