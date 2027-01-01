import logging
import re

from semcache.cache.catalog.store import StatefulStore
from semcache.cache.core.config import StatefulConfig
from semcache.cache.core.types import Concept, Intent, Task
from semcache.cache.planning.match import (
    Judgment,
    MatchResult,
    _derive_from_verdict,
    _record,
    candidate_concepts,
    new_judgment,
)
from semcache.models.models import TableData

logger = logging.getLogger(__name__)

LABEL = "rule:jaccard"

_STOP = set(
    "the a an of by or and to in is are text conveyed conveys expressed expresses expressing whether "
    "primary dominant predominant main overall that which this be for with true if row satisfies "
    "condition".split()
)


def _stem(w: str) -> str:
    for suf in ("ional", "ness", "al", "ing", "ed", "es", "s", "ly"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[: -len(suf)] + ("ion" if suf == "ional" else "")
    return w


def words(s: str | None) -> set[str]:
    return {_stem(w) for w in re.findall(r"[a-z]+", (s or "").lower()) if w not in _STOP}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def literals(expr: str | None) -> list[str]:
    return re.findall(r"'((?:[^']|'')*)'", expr or "")


def literals_in(expr: str | None, allowed: set[str]) -> bool:
    low = {a.lower() for a in allowed}
    return all(lit.replace("''", "'").lower() in low for lit in literals(expr))


def _task_instruction(concept: Concept) -> str:
    d = concept.definition or ""
    return d.split(":", 1)[1].strip() if ":" in d else d


def judge_rule(store: StatefulStore, cfg: StatefulConfig, task: Task, intent: Intent | None, j: Judgment) -> None:
    c = j.concept
    if c.kind == "task":
        sim = jaccard(words(task.instruction), words(_task_instruction(c)))
        expr = "value" if sim >= cfg.rule_tau else None
        j.probs = {"similarity": round(sim, 4), "derivation": expr, "confidence": round(sim, 4)}
        j.decision = "EXACT" if expr else "NONE"
        j.reasons = [f"instruction jaccard {sim:.2f} vs tau {cfg.rule_tau}"]
        return
    if intent is None:
        j.decision, j.reasons = "NONE", ["no intent"]
        return
    sim = jaccard(words(intent.definition), words(c.definition))
    j.probs = {"similarity": round(sim, 4), "derivation": None, "confidence": round(sim, 4)}
    if sim < cfg.rule_tau:
        j.decision, j.reasons = "NONE", [f"definition jaccard {sim:.2f} < {cfg.rule_tau}"]
        return
    if intent.dtype == "boolean" or c.dtype == "boolean":
        ok = intent.dtype == c.dtype == "boolean"
        j.probs["derivation"] = "value" if ok else None
        j.decision = "EXACT" if ok else "NONE"
        j.reasons = [f"definition jaccard {sim:.2f}" + ("" if ok else "; boolean vs non-boolean")]
        return
    expr = intent.derivation
    if not expr:
        j.decision, j.reasons = "NONE", ["intent has no derivation"]
        return
    allowed = {str(v) for v in c.domain} | {str(v) for v, _ in j.top_values}
    ok = literals_in(expr, allowed)
    j.probs.update(derivation=expr if ok else None, literals_ok=ok)
    if not ok:
        j.decision = "NONE"
        j.reasons = [f"definition jaccard {sim:.2f}; derivation literals not in the concept's values: {expr}"]
        return
    j.decision = "EXACT" if expr.strip().lower() == "value" else "DERIVABLE"
    j.reasons = [f"definition jaccard {sim:.2f}; literals contained"]


def rule_match(
    store: StatefulStore,
    cfg: StatefulConfig,
    task: Task,
    intent: Intent | None,
    table: TableData,
    record: bool = True,
) -> MatchResult:
    concepts = candidate_concepts(store, cfg, task, table.attributes)
    if not concepts:
        return MatchResult("NONE")
    rows = [dict(zip(table.attributes, r)) for r in table.data]
    judgments = [new_judgment(store, cfg, c, rows) for c in concepts]
    for j in judgments:
        judge_rule(store, cfg, task, intent, j)
    accepted = sorted(
        (j for j in judgments if j.decision in ("EXACT", "DERIVABLE")),
        key=lambda j: (j.probs["similarity"], j.decision == "EXACT", j.hits),
        reverse=True,
    )
    result, chosen = None, None
    for j in accepted:
        result = _derive_from_verdict(store, task, j, j.probs["derivation"], LABEL)
        if result is not None:
            chosen = j
            break
    return _record(store, task, judgments, result, chosen, LABEL, record)


def _values(xs) -> set[str]:
    return {str(x).strip().lower() for x in xs or [] if x is not None and str(x).strip()}


def _close(a: str, b: str) -> bool:
    if a == b:
        return True
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n >= max(3, min(len(a), len(b)) - 2)


def _shared(a: set[str], b: set[str]) -> list[str]:
    return sorted(x for x in a if any(_close(x, y) for y in b))


def concept_words(concept: Concept) -> set[str]:
    if concept.kind == "task":
        return words(_task_instruction(concept))
    return words(concept.name) | words(concept.definition)


def common_words(concepts: list[Concept]) -> set[str]:
    if len(concepts) < 3:
        return set()
    return set.intersection(*(concept_words(c) for c in concepts))


def prefilter(
    cfg: StatefulConfig,
    task: Task,
    intent: Intent | None,
    concept: Concept,
    top_values: list[tuple] | None = None,
    common: set[str] | None = None,
) -> tuple[bool, str]:
    common = common or set()
    if intent is None:
        return True, "no intent"
    tau = cfg.hybrid_tau
    inst_w = words(task.instruction)
    if concept.kind == "task":
        other = words(_task_instruction(concept))
        sim = jaccard(inst_w - common, other - common)
        if sim >= tau:
            return True, f"instruction jaccard {sim:.2f}"
        shared = _shared(inst_w | words(intent.definition) | words(intent.concept), other - common)
        return (True, f"shared words {shared[:3]}") if shared else (False, f"instruction jaccard {sim:.2f}")
    sim = jaccard(words(intent.definition) - common, words(concept.definition) - common)
    if sim >= tau:
        return True, f"definition jaccard {sim:.2f}"
    if _shared(words(intent.concept), words(concept.name)):
        return True, "name"
    cvals = _values(v for v in concept.domain if not isinstance(v, bool)) | _values(
        v for v, _ in (top_values or []) if not isinstance(v, bool)
    )
    ivals = _values(lit.replace("''", "'") for lit in literals(intent.derivation)) | _values(
        v for v in intent.domain if not isinstance(v, bool)
    )
    if ivals & cvals:
        return True, f"values {sorted(ivals & cvals)[:3]}"
    cval_w = set().union(*(words(v) for v in cvals)) if cvals else set()
    ival_w = set().union(*(words(v) for v in ivals)) if ivals else set()
    shared = _shared(ival_w | inst_w | words(intent.concept), cval_w)
    if shared:
        return True, f"value words {shared[:3]}"
    shared = _shared(inst_w | words(intent.definition), concept_words(concept) - common)
    if shared:
        return True, f"shared words {shared[:3]}"
    return False, f"definition jaccard {sim:.2f}, nothing shared"
