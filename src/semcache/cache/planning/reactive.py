import logging
import re
from dataclasses import asdict, dataclass, replace
from typing import Any

from semcache.cache.catalog.store import StatefulStore
from semcache.cache.core.config import StatefulConfig
from semcache.cache.core.types import Concept, Edge, Intent, Task
from semcache.cache.planning.decompose import _MAX_MAP_DOMAIN, liftable, resolve_unmatched

logger = logging.getLogger(__name__)

_STOP = {
    "a",
    "an",
    "the",
    "of",
    "in",
    "on",
    "to",
    "for",
    "and",
    "or",
    "is",
    "has",
    "text",
    "row",
    "review",
    "level",
    "type",
    "kind",
    "category",
    "label",
    "flag",
    "presence",
    "present",
    "whether",
    "detected",
    "express",
    "expression",
    "indicate",
    "indicat",
    "indication",
    "mention",
    "contain",
    "convey",
}
_SUFFIXES = ("ing", "es", "ed", "al", "s")
_TEXTUAL = ("string", "list")


def _stem(word: str) -> str:
    for suffix in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


def name_tokens(name: str) -> set[str]:
    words = re.split(r"[^a-z0-9]+", re.sub(r"([a-z])([A-Z])", r"\1_\2", name).lower())
    return {t for t in (_stem(w) for w in words if w) if t not in _STOP}


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def _norm_domain(domain: list[Any]) -> set[str]:
    return {str(v).strip().lower() for v in domain if v is not None and str(v).strip()}


def similarity(intent: Intent, pending: dict[str, Any]) -> float:
    a, b = intent.dtype, pending["dtype"]
    if a != b and not (a in _TEXTUAL and b in _TEXTUAL):
        return 0.0
    if intent.concept.strip().lower() == str(pending["name"]).strip().lower():
        return 1.0
    score = _jaccard(name_tokens(intent.concept), name_tokens(pending["name"]))
    if a in _TEXTUAL and b in _TEXTUAL:
        da, db = _norm_domain(intent.domain), _norm_domain(pending["domain"])
        if len(da) >= 2 and len(db) >= 2:
            score = max(score, _jaccard(da, db))
    return score


def find_pending(store: StatefulStore, cfg: StatefulConfig, model: str, intent: Intent) -> tuple[dict | None, float]:
    best, best_sim = None, 0.0
    for p in store.open_pending(model, intent.input_cols):
        sim = similarity(intent, p)
        if sim > best_sim:
            best, best_sim = p, sim
    return (best, best_sim) if best is not None and best_sim >= cfg.lift_similarity else (None, best_sim)


def _merge_domain(intent: Intent, pending: dict[str, Any]) -> Intent:
    if intent.dtype not in _TEXTUAL or pending["dtype"] not in _TEXTUAL:
        return intent
    seen = _norm_domain(intent.domain)
    extra = [v for v in pending["domain"] if str(v).strip().lower() not in seen]
    room = max(0, _MAX_MAP_DOMAIN - len(intent.domain))
    return replace(intent, domain=[*intent.domain, *extra[:room]]) if extra and room else intent


@dataclass
class ReactiveOutcome:
    concept: Concept | None
    edge: Edge | None
    lifted: bool
    via: str
    info: dict[str, Any]


def resolve_reactive(store: StatefulStore, cfg: StatefulConfig, task: Task, intent: Intent | None) -> ReactiveOutcome:
    if not liftable(store, cfg, intent, task):
        concept, edge, _ = resolve_unmatched(store, cfg, task, intent, neighbors=0, reuse_evidence=False)
        return ReactiveOutcome(concept, edge, False, "task_cache" if concept else "no_concept", {})

    pending, sim = find_pending(store, cfg, task.model, intent)
    if pending is None:
        pending_id = store.add_pending(task.sig, task.instruction, asdict(intent), task.model)
        concept, edge, _ = resolve_unmatched(store, cfg, task, intent, neighbors=0, reuse_evidence=False)
        info = {"pending_id": pending_id, "proposed": intent.concept, "closest_similarity": round(sim, 3)}
        return ReactiveOutcome(concept, edge, False, "first_sighting", info)

    merged = _merge_domain(intent, pending)
    concept, edge, lifted = resolve_unmatched(store, cfg, task, merged, neighbors=0, reuse_evidence=True)
    store.promote_pending(pending["pending_id"], concept.concept_id, task.sig, sim)
    logger.info(
        "second sighting: task %r lifts %r (pending %s %r from task %r, similarity %.2f)",
        task.instruction,
        concept.name,
        pending["pending_id"],
        pending["name"],
        pending["instruction"],
        sim,
    )
    info = {
        "pending_id": pending["pending_id"],
        "pending_name": pending["name"],
        "first_instruction": pending["instruction"],
        "similarity": round(sim, 3),
    }
    return ReactiveOutcome(concept, edge, lifted, "lift", info)
