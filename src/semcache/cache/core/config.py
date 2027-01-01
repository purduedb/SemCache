import os
from dataclasses import dataclass, field

from semcache.models.models import ModelConfig


def _env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def _env_bool(name: str, default: bool) -> bool:
    return os.environ.get(name, str(int(default))).strip().lower() in ("1", "true", "yes")


CONCEPT_KINDS = ("base", "task")
LIFT_POLICIES = ("eager", "reactive")
JUDGES = ("llm", "jev")
JEV_PRIMITIVES = ("noul", "choice")


def _env_kinds(name: str) -> frozenset[str]:
    raw = os.environ.get(name, ",".join(CONCEPT_KINDS)).strip().lower()
    kinds = frozenset(k.strip() for k in raw.split(",") if k.strip() and k.strip() != "none")
    if unknown := kinds - set(CONCEPT_KINDS):
        raise ValueError(
            f"{name}: unknown concept kind(s) {sorted(unknown)}; expected a subset of {CONCEPT_KINDS} or 'none'"
        )
    return kinds


@dataclass
class StatefulConfig:
    db_path: str = field(default_factory=lambda: os.environ.get("SEMCACHE_STATE_DB", ":memory:"))

    verify: bool = field(default_factory=lambda: _env_bool("SEMCACHE_VERIFY", False))
    verify_rate: float = field(default_factory=lambda: _env_float("SEMCACHE_VERIFY_RATE", 0.05))

    lift_confidence: float = 0.7
    lift_min_neighbors: int = 1
    rule_tau: float = field(default_factory=lambda: _env_float("SEMCACHE_RULE_TAU", 0.3))
    hybrid_tau: float = field(default_factory=lambda: _env_float("SEMCACHE_HYBRID_TAU", 0.1))
    prefilter: bool = field(default_factory=lambda: _env_bool("SEMCACHE_PREFILTER", False))

    evolve: bool = field(default_factory=lambda: _env_bool("SEMCACHE_EVOLVE", False))
    evolve_confidence: float = field(default_factory=lambda: _env_float("SEMCACHE_EVOLVE_CONFIDENCE", 0.6))
    evolve_min_agreement: float = field(default_factory=lambda: _env_float("SEMCACHE_EVOLVE_MIN_AGREEMENT", 0.9))
    evolve_min_overlap: int = 20
    evolve_family_min: int = 2
    evolve_max_domain: int = 60

    create_concepts: frozenset[str] = field(default_factory=lambda: _env_kinds("SEMCACHE_CREATE_CONCEPTS"))
    match_concepts: frozenset[str] = field(default_factory=lambda: _env_kinds("SEMCACHE_MATCH_CONCEPTS"))

    intent: bool = field(default_factory=lambda: _env_bool("SEMCACHE_INTENT", True))

    lift: str = field(default_factory=lambda: os.environ.get("SEMCACHE_LIFT", "eager").strip().lower())
    lift_similarity: float = field(default_factory=lambda: _env_float("SEMCACHE_LIFT_SIMILARITY", 0.5))

    judge: str = field(default_factory=lambda: os.environ.get("SEMCACHE_JUDGE", "llm").strip().lower())
    plan_model: str | None = field(default_factory=lambda: os.environ.get("LLM_PLAN_MODEL") or None)
    plan_base_url: str = field(default_factory=lambda: os.environ.get("LLM_PLAN_BASE_URL", ""))
    plan_api_key: str = field(default_factory=lambda: os.environ.get("LLM_PLAN_API_KEY", ""))

    jev_model: str = field(default_factory=lambda: os.environ.get("TYPESAFE_DEFAULT_MODEL", "jev-latest"))
    jev_workers: int = 8
    jev_relation_primitive: str = field(
        default_factory=lambda: os.environ.get("SEMCACHE_JEV_PRIMITIVE", "noul").strip().lower()
    )
    tau_high: float = 0.85
    tau_low: float = 0.15
    tau_value: float = 0.5
    probe_flip: float = 0.5
    max_group_b_values: int = 50

    seed: int | None = None

    def __post_init__(self):
        if self.judge not in JUDGES:
            raise ValueError(f"SEMCACHE_JUDGE: unknown judge {self.judge!r}; expected one of {JUDGES}")
        if self.jev_relation_primitive not in JEV_PRIMITIVES:
            raise ValueError(
                f"SEMCACHE_JEV_PRIMITIVE: unknown primitive {self.jev_relation_primitive!r}; "
                f"expected one of {JEV_PRIMITIVES}"
            )
        if self.lift not in LIFT_POLICIES:
            raise ValueError(f"SEMCACHE_LIFT: unknown policy {self.lift!r}; expected one of {LIFT_POLICIES}")
        if self.lift == "reactive" and not self.intent:
            raise ValueError(
                "SEMCACHE_LIFT=reactive needs the intent before matching (SEMCACHE_INTENT=1): "
                "the intent's proposed base concept is what identifies a second sighting"
            )

    def plan_config(self, model_config: ModelConfig) -> ModelConfig:
        if not self.plan_model:
            return model_config
        return ModelConfig(
            base_url=self.plan_base_url or model_config.base_url,
            model=self.plan_model,
            secret=self.plan_api_key or model_config.secret,
        )
