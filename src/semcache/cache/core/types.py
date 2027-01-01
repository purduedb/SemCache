import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any, Literal

DType = Literal["string", "number", "boolean", "list"]
MatchClass = Literal["EXACT", "DERIVABLE", "PARTIAL", "NEAR_MISS", "NONE"]

_NUMBER_TYPES = {"number", "integer", "int", "float", "double", "decimal", "numeric"}
_BOOLEAN_TYPES = {"boolean", "bool"}
_LIST_TYPES = {"list", "array", "set", "list[str]", "list[string]"}


def to_dtype(type_name: str) -> DType:
    t = (type_name or "").strip().lower()
    if t in _NUMBER_TYPES:
        return "number"
    if t in _BOOLEAN_TYPES:
        return "boolean"
    if t in _LIST_TYPES:
        return "list"
    return "string"


def coerce(value: Any, dtype: DType) -> Any:
    if value is None:
        return None
    if dtype == "list":
        return _coerce_list(value)
    if dtype == "boolean":
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
        s = str(value).strip().lower()
        if s in {"true", "yes", "y", "1"}:
            return True
        if s in {"false", "no", "n", "0"}:
            return False
        return None
    if dtype == "number":
        if isinstance(value, bool):
            return int(value)
        try:
            f = float(value)
        except (TypeError, ValueError):
            return None
        if math.isnan(f):
            return None
        return int(f) if f.is_integer() else f
    s = str(value).strip()
    return s or None


def _coerce_list(value: Any) -> list[str] | None:
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("["):
            try:
                value = json.loads(text)
            except json.JSONDecodeError:
                value = text.strip("[]").split(",")
        else:
            value = text.split(",") if text else []
    if not isinstance(value, (list, tuple, set)):
        value = [value]
    items = {str(v).strip().strip("'\"") for v in value if v is not None}
    return sorted(i for i in items if i)


def agree(a: Any, b: Any, dtype: DType) -> bool:
    a, b = coerce(a, dtype), coerce(b, dtype)
    if a is None or b is None:
        return a is b
    if dtype == "number":
        return math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-9)
    if dtype == "string":
        return a.casefold() == b.casefold()
    if dtype == "list":
        return {x.casefold() for x in a} == {x.casefold() for x in b}
    return a == b


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def content_hash(row: dict[str, Any], cols: list[str]) -> str:
    payload = canonical_json({c: "" if row.get(c) is None else str(row.get(c)) for c in sorted(cols)})
    return hashlib.sha256(payload.encode()).hexdigest()


@dataclass
class Task:
    op_kind: Literal["filter", "project"]
    instruction: str
    dtype: DType
    input_cols: list[str]
    model: str
    output_attr: str | None = None

    @property
    def sig(self) -> str:
        payload = canonical_json(
            {
                "op": self.op_kind,
                "inst": " ".join(self.instruction.split()).lower(),
                "out": self.output_attr,
                "dtype": self.dtype,
                "cols": sorted(self.input_cols),
                "model": self.model,
            }
        )
        return hashlib.sha256(payload.encode()).hexdigest()

    def describe(self) -> str:
        if self.op_kind == "filter":
            return f"true if the row satisfies the condition: {self.instruction}"
        return f"value of output attribute '{self.output_attr}' ({self.dtype}) for the instruction: {self.instruction}"


@dataclass
class Concept:
    concept_id: str
    name: str
    definition: str
    dtype: DType
    domain: list[Any]
    input_cols: list[str]
    model: str
    kind: Literal["base", "task"] = "base"
    version: int = 1
    supersedes: list[str] = field(default_factory=list)
    superseded_by: str | None = None


@dataclass
class Edge:
    deriv_id: str
    task_sig: str
    concept_id: str
    kind: Literal["expr", "map"]
    expr: str | None
    n_verified: float = 0.0
    n_agree: float = 0.0
    status: Literal["active", "demoted", "superseded"] = "active"
    judge: str | None = None
    force_verify: bool = False
    uncertain_values: list[str] = field(default_factory=list)

    @property
    def is_identity(self) -> bool:
        return self.kind == "expr" and (self.expr or "").strip().lower() == "value"


@dataclass
class Intent:
    concept: str
    definition: str
    dtype: DType
    domain: list[Any] = field(default_factory=list)
    input_cols: list[str] = field(default_factory=list)
    derivation: str | None = None
    decomposable: bool = False
    confidence: float = 0.0

    def text(self) -> str:
        return f"{self.concept}: {self.definition}"


def sql_literal(value: Any, dtype: DType) -> str:
    if dtype == "list":
        return "[" + ", ".join(sql_literal(v, "string") for v in (_coerce_list(value) or [])) + "]"
    if dtype == "boolean":
        return "true" if value else "false"
    if dtype == "number":
        return repr(value)
    return "'" + str(value).replace("'", "''") + "'"
