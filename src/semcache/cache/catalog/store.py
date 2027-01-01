import json
import logging
import threading
import uuid
from typing import Any, Iterable

import duckdb
import pandas as pd

from semcache.cache.core.types import Concept, DType, Edge, canonical_json, coerce

logger = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS concepts (
    concept_id  VARCHAR PRIMARY KEY,
    name        VARCHAR,
    definition  VARCHAR,
    dtype       VARCHAR,
    domain      JSON,
    input_cols  VARCHAR[],
    model       VARCHAR,
    kind        VARCHAR,
    version     INTEGER DEFAULT 1,
    created_at  TIMESTAMP DEFAULT current_timestamp,
    stats       JSON,
    supersedes  JSON,
    superseded_by VARCHAR
);
CREATE TABLE IF NOT EXISTS sem_values (
    concept_id   VARCHAR,
    content_hash VARCHAR,
    value        JSON,
    confidence   DOUBLE,
    source       VARCHAR,
    model        VARCHAR,
    created_at   TIMESTAMP DEFAULT current_timestamp,
    PRIMARY KEY (concept_id, content_hash)
);
CREATE TABLE IF NOT EXISTS derivations (
    deriv_id    VARCHAR PRIMARY KEY,
    task_sig    VARCHAR,
    intent      JSON,
    concept_id  VARCHAR,
    kind        VARCHAR,
    expr        VARCHAR,
    n_verified  DOUBLE,
    n_agree     DOUBLE,
    status      VARCHAR,
    judge       VARCHAR,
    force_verify BOOLEAN DEFAULT false,
    uncertain_values JSON,
    created_at  TIMESTAMP DEFAULT current_timestamp
);
CREATE TABLE IF NOT EXISTS judgments (
    judgment_id  VARCHAR PRIMARY KEY,
    ts           TIMESTAMP DEFAULT current_timestamp,
    task_sig     VARCHAR,
    instruction  VARCHAR,
    concept_id   VARCHAR,
    deriv_id     VARCHAR,
    judge        VARCHAR,
    probs        JSON,
    decision     VARCHAR,
    escalated    BOOLEAN,
    final        VARCHAR,
    outcome_n    DOUBLE DEFAULT 0,
    outcome_agree DOUBLE DEFAULT 0
);
CREATE TABLE IF NOT EXISTS task_values (
    task_sig     VARCHAR,
    content_hash VARCHAR,
    value        JSON,
    created_at   TIMESTAMP DEFAULT current_timestamp,
    PRIMARY KEY (task_sig, content_hash)
);
CREATE TABLE IF NOT EXISTS value_maps (
    deriv_id    VARCHAR,
    base_value  VARCHAR,
    mapped      JSON,
    PRIMARY KEY (deriv_id, base_value)
);
CREATE TABLE IF NOT EXISTS value_dict (
    concept_id      VARCHAR,
    raw_value       VARCHAR,
    canonical_value JSON,
    PRIMARY KEY (concept_id, raw_value)
);
CREATE TABLE IF NOT EXISTS executions (
    exec_id       VARCHAR,
    ts            TIMESTAMP DEFAULT current_timestamp,
    task_sig      VARCHAR,
    op_kind       VARCHAR,
    instruction   VARCHAR,
    match_class   VARCHAR,
    plan          VARCHAR,
    concept_id    VARCHAR,
    deriv_id      VARCHAR,
    n             INTEGER,
    hits          INTEGER,
    misses        INTEGER,
    n_verified    INTEGER,
    n_agree       INTEGER,
    strata        JSON,
    calls         INTEGER,
    sample_agreement DOUBLE
);
CREATE TABLE IF NOT EXISTS evolutions (
    evolution_id  VARCHAR PRIMARY KEY,
    ts            TIMESTAMP DEFAULT current_timestamp,
    task_sig      VARCHAR,
    instruction   VARCHAR,
    action        VARCHAR,
    applied       BOOLEAN,
    concept_id    VARCHAR,
    proposal      JSON,
    near_misses   JSON,
    migrations    JSON,
    note          VARCHAR
);
CREATE TABLE IF NOT EXISTS pending_concepts (
    pending_id    VARCHAR PRIMARY KEY,
    ts            TIMESTAMP DEFAULT current_timestamp,
    task_sig      VARCHAR,
    instruction   VARCHAR,
    name          VARCHAR,
    definition    VARCHAR,
    dtype         VARCHAR,
    domain        JSON,
    input_cols    VARCHAR[],
    model         VARCHAR,
    intent        JSON,
    promoted_to   VARCHAR,
    promoted_by   VARCHAR,
    similarity    DOUBLE
);
"""

_MAX_DOMAIN = 100

_TABLES = [
    "concepts",
    "sem_values",
    "task_values",
    "derivations",
    "value_maps",
    "value_dict",
    "executions",
    "judgments",
    "evolutions",
    "pending_concepts",
]

_ALLOWED_CLASSES = {
    "COLUMN_REF",
    "CONSTANT",
    "COMPARISON",
    "CONJUNCTION",
    "OPERATOR",
    "FUNCTION",
    "CASE",
    "CAST",
    "BETWEEN",
}
_ALLOWED_FUNCTIONS = {
    "lower",
    "upper",
    "lcase",
    "ucase",
    "trim",
    "ltrim",
    "rtrim",
    "strip_accents",
    "length",
    "contains",
    "starts_with",
    "ends_with",
    "prefix",
    "suffix",
    "regexp_matches",
    "abs",
    "round",
    "floor",
    "ceil",
    "coalesce",
    "list_contains",
    "list_has",
    "list_has_any",
    "list_has_all",
    "list_value",
    "len",
    "array_length",
    "array_contains",
    "array_has",
    "array_has_any",
    "array_has_all",
    "~~",
    "!~~",
    "~~*",
    "!~~*",
    "+",
    "-",
    "*",
    "/",
    "%",
}

_SQL_TYPE = {"string": "VARCHAR", "number": "DOUBLE", "boolean": "BOOLEAN", "list": "VARCHAR[]"}
_NUMERIC_TYPES = {
    "DOUBLE",
    "FLOAT",
    "REAL",
    "TINYINT",
    "SMALLINT",
    "INTEGER",
    "BIGINT",
    "HUGEINT",
    "UTINYINT",
    "USMALLINT",
    "UINTEGER",
    "UBIGINT",
    "UHUGEINT",
}

_CAST = {
    "string": "json_extract_string({col}, '$')",
    "number": "TRY_CAST(json_extract_string({col}, '$') AS DOUBLE)",
    "boolean": "TRY_CAST(json_extract_string({col}, '$') AS BOOLEAN)",
    "list": "from_json({col}, '[\"VARCHAR\"]')",
}


def _expr_nodes_ok(node: Any) -> bool:
    if isinstance(node, list):
        return all(_expr_nodes_ok(n) for n in node)
    if not isinstance(node, dict):
        return True
    cls = node.get("class")
    if cls is not None:
        if cls not in _ALLOWED_CLASSES:
            return False
        if cls == "COLUMN_REF" and node.get("column_names") != ["value"]:
            return False
        if cls == "FUNCTION" and (node.get("function_name") not in _ALLOWED_FUNCTIONS or node.get("filter")):
            return False
    return all(_expr_nodes_ok(v) for v in node.values())


class StatefulStore:
    def __init__(self, db_path: str = ":memory:"):
        self._con = duckdb.connect(db_path)
        self._con.execute(_SCHEMA)

        self._lock = threading.RLock()

    def reset(self) -> None:
        with self._lock:
            for t in _TABLES:
                self._con.execute(f"DELETE FROM {t}")

    def counts(self) -> dict[str, int]:
        with self._lock:
            return {t: self._con.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in _TABLES}

    def validate_expr(self, expr: str | None) -> bool:
        if not expr or ";" in expr:
            return False
        with self._lock:
            try:
                ast = json.loads(self._con.execute("SELECT json_serialize_sql(?)", [f"SELECT {expr}"]).fetchone()[0])
            except duckdb.Error:
                return False
        if ast.get("error") or len(ast.get("statements", [])) != 1:
            return False
        node = ast["statements"][0]["node"]
        if (
            node.get("type") != "SELECT_NODE"
            or node.get("from_table", {}).get("type") != "EMPTY"
            or node.get("where_clause") is not None
            or node.get("modifiers")
            or len(node.get("select_list", [])) != 1
        ):
            return False
        return _expr_nodes_ok(node["select_list"][0])

    def expr_dtype(self, expr: str, in_dtype: DType) -> DType | None:
        with self._lock:
            try:
                t = self._con.execute(
                    f"SELECT typeof(({expr})) FROM (SELECT CAST(NULL AS {_SQL_TYPE[in_dtype]}) AS value)"
                ).fetchone()[0]
            except duckdb.Error:
                return None
        t = str(t).upper()
        if t == "BOOLEAN":
            return "boolean"
        if t in ("VARCHAR", "STRING") or t.startswith("ENUM"):
            return "string"
        if t.endswith("[]"):
            return "list"
        if t in _NUMERIC_TYPES or t.startswith("DECIMAL"):
            return "number"
        return None

    def expr_ok(self, expr: str | None, in_dtype: DType | None = None, out_dtype: DType | None = None) -> bool:
        if not self.validate_expr(expr):
            return False
        if in_dtype is None or out_dtype is None:
            return True
        got = self.expr_dtype(expr, in_dtype)
        if got == out_dtype or (out_dtype == "string" and got == "number"):
            return True
        logger.info(
            "derivation %r returns %s over a %s concept, task needs %s: rejected", expr, got, in_dtype, out_dtype
        )
        return False

    def _row_to_concept(self, r: tuple) -> Concept:
        return Concept(
            concept_id=r[0],
            name=r[1],
            definition=r[2],
            dtype=r[3],
            domain=json.loads(r[4]) if r[4] else [],
            input_cols=list(r[5]),
            model=r[6],
            kind=r[7],
            version=r[8] or 1,
            supersedes=json.loads(r[9]) if r[9] else [],
            superseded_by=r[10],
        )

    _CONCEPT_COLS = (
        "concept_id, name, definition, dtype, domain, input_cols, model, kind, version, supersedes, superseded_by"
    )

    def create_concept(
        self,
        name: str,
        definition: str,
        dtype: DType,
        domain: list[Any],
        input_cols: list[str],
        model: str,
        kind: str,
        supersedes: list[str] | None = None,
    ) -> Concept:
        concept_id = f"c_{uuid.uuid4().hex[:12]}"
        supersedes = supersedes or []
        with self._lock:
            self._con.execute(
                "INSERT INTO concepts (concept_id, name, definition, dtype, domain, input_cols, model, kind, stats, supersedes)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, '{}', ?)",
                [
                    concept_id,
                    name,
                    definition,
                    dtype,
                    json.dumps(domain),
                    sorted(input_cols),
                    model,
                    kind,
                    json.dumps(supersedes),
                ],
            )
        logger.info("created %s concept %s %r over %s", kind, concept_id, name, input_cols)
        return Concept(
            concept_id,
            name,
            definition,
            dtype,
            list(domain),
            sorted(input_cols),
            model,
            kind,
            supersedes=list(supersedes),
        )

    def get_concept(self, concept_id: str) -> Concept | None:
        with self._lock:
            r = self._con.execute(
                f"SELECT {self._CONCEPT_COLS} FROM concepts WHERE concept_id = ?", [concept_id]
            ).fetchone()
        return self._row_to_concept(r) if r else None

    def usable_concepts(
        self,
        model: str,
        attributes: list[str],
        exclude: set[str] = frozenset(),
        kinds: Iterable[str] | None = None,
        current_only: bool = False,
    ) -> list[Concept]:
        with self._lock:
            rows = self._con.execute(
                f"SELECT {self._CONCEPT_COLS} FROM concepts"
                " WHERE model = ? AND list_has_all(?::VARCHAR[], input_cols) ORDER BY created_at",
                [model, attributes],
            ).fetchall()
        concepts = [self._row_to_concept(r) for r in rows if r[0] not in exclude]
        if current_only:
            concepts = [c for c in concepts if not c.superseded_by]
        return concepts if kinds is None else [c for c in concepts if c.kind in kinds]

    def describe_concepts(self, top_values: int = 10, model: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            cur = self._con.execute(
                "SELECT c.concept_id, c.name, c.definition, c.dtype, c.kind, c.model, c.input_cols, c.domain::VARCHAR AS domain,"
                " c.version, c.supersedes::VARCHAR AS supersedes, c.superseded_by,"
                " c.created_at, (SELECT count(*) FROM sem_values v WHERE v.concept_id = c.concept_id) AS n_values"
                " FROM concepts c WHERE ? IS NULL OR c.model = ? ORDER BY c.created_at",
                [model, model],
            )
            names = [d[0] for d in cur.description]
            concepts = [dict(zip(names, r)) for r in cur.fetchall()]
            edges = self._con.execute(
                "SELECT d.concept_id, d.deriv_id, d.kind, d.expr, d.status, d.judge, d.n_verified, d.n_agree,"
                " d.force_verify, (SELECT any_value(j.instruction) FROM judgments j WHERE j.deriv_id = d.deriv_id) AS judged_task,"
                " (SELECT any_value(e.instruction) FROM executions e WHERE e.deriv_id = d.deriv_id) AS task"
                " FROM derivations d ORDER BY d.created_at"
            ).fetchall()
        by_concept: dict[str, list[dict]] = {}
        for cid, deriv_id, kind, expr, status, judge, n_ver, n_agree, force, judged_task, task in edges:
            by_concept.setdefault(cid, []).append(
                {
                    "deriv_id": deriv_id,
                    "task": task or judged_task,
                    "derivation": expr if kind == "expr" else "value_map",
                    "status": status,
                    "judge": judge,
                    "n_verified": n_ver,
                    "n_agree": n_agree,
                    "force_verify": force,
                }
            )
        for c in concepts:
            c["input_cols"] = list(c["input_cols"])
            c["domain"] = json.loads(c["domain"]) if c["domain"] else []
            c["supersedes"] = json.loads(c["supersedes"]) if c["supersedes"] else []
            c["top_values"] = [{"value": v, "count": n} for v, n in self.observed_values(c["concept_id"], top_values)]
            c["derivations"] = by_concept.get(c["concept_id"], [])
        return concepts

    def observed_values(self, concept_id: str, limit: int = 20) -> list[tuple[Any, int]]:
        with self._lock:
            dtype = self._con.execute("SELECT dtype FROM concepts WHERE concept_id = ?", [concept_id]).fetchone()
            if dtype and dtype[0] == "list":
                rows = self._con.execute(
                    "SELECT to_json(e)::VARCHAR, count(*) AS c FROM (SELECT unnest(from_json(value, '[\"VARCHAR\"]')) AS e"
                    " FROM sem_values WHERE concept_id = ?) GROUP BY 1 ORDER BY c DESC LIMIT ?",
                    [concept_id, limit],
                ).fetchall()
            else:
                rows = self._con.execute(
                    "SELECT value::VARCHAR, count(*) AS c FROM sem_values WHERE concept_id = ?"
                    " GROUP BY 1 ORDER BY c DESC LIMIT ?",
                    [concept_id, limit],
                ).fetchall()
        return [(json.loads(v), c) for v, c in rows]

    def canonicalize(self, concept: Concept, raws: list[Any]) -> list[Any]:
        out: list[Any] = []
        with self._lock:
            known = dict(
                self._con.execute(
                    "SELECT raw_value, canonical_value::VARCHAR FROM value_dict WHERE concept_id = ?",
                    [concept.concept_id],
                ).fetchall()
            )
            by_fold = {str(d).casefold(): d for d in concept.domain}
            new_dict: list[tuple[str, str]] = []
            domain_changed = False

            def canon_of(v: str) -> Any:
                nonlocal domain_changed
                if v in known:
                    return json.loads(known[v])
                canon = by_fold.get(v.casefold())
                if canon is None:
                    canon = v
                    by_fold[v.casefold()] = v
                    if concept.kind == "base" and len(concept.domain) < _MAX_DOMAIN:
                        concept.domain.append(v)
                        domain_changed = True
                elif canon != v:
                    known[v] = canonical_json(canon)
                    new_dict.append((v, canonical_json(canon)))
                return canon

            for raw in raws:
                v = coerce(raw, concept.dtype)
                if v is None or concept.dtype not in ("string", "list"):
                    out.append(v)
                elif concept.dtype == "list":
                    out.append(sorted({canon_of(x) for x in v}))
                else:
                    out.append(canon_of(v))
            if new_dict:
                self._con.executemany(
                    "INSERT OR REPLACE INTO value_dict VALUES (?, ?, ?::JSON)",
                    [(concept.concept_id, r, c) for r, c in new_dict],
                )
            if domain_changed:
                self._con.execute(
                    "UPDATE concepts SET domain = ? WHERE concept_id = ?",
                    [json.dumps(concept.domain), concept.concept_id],
                )
        return out

    def lookup(self, concept: Concept, hashes: list[str]) -> list[Any]:
        df = pd.DataFrame({"idx": range(len(hashes)), "h": hashes})
        with self._lock:
            self._con.register("_lookup_batch", df)
            try:
                rows = self._con.execute(
                    "SELECT b.idx, v.value::VARCHAR FROM _lookup_batch b"
                    " LEFT JOIN sem_values v ON v.concept_id = ? AND v.content_hash = b.h ORDER BY b.idx",
                    [concept.concept_id],
                ).fetchall()
            finally:
                self._con.unregister("_lookup_batch")
        return [json.loads(v) if v is not None else None for _, v in rows]

    def upsert_values(self, concept: Concept, items: list[tuple[str, Any, str]]) -> None:
        items = [i for i in items if i[1] is not None]
        if not items:
            return
        df = pd.DataFrame(
            {
                "concept_id": concept.concept_id,
                "content_hash": [h for h, _, _ in items],
                "value": [canonical_json(v) for _, v, _ in items],
                "source": [s for _, _, s in items],
                "model": concept.model,
            }
        )
        with self._lock:
            self._con.register("_upsert_batch", df)
            try:
                self._con.execute(
                    "INSERT OR REPLACE INTO sem_values (concept_id, content_hash, value, confidence, source, model)"
                    " SELECT concept_id, content_hash, value::JSON, NULL, source, model FROM _upsert_batch"
                )
            finally:
                self._con.unregister("_upsert_batch")

    def lookup_answers(self, task_sig: str, hashes: list[str]) -> list[Any]:
        df = pd.DataFrame({"idx": range(len(hashes)), "h": hashes})
        with self._lock:
            self._con.register("_answer_batch", df)
            try:
                rows = self._con.execute(
                    "SELECT b.idx, t.value::VARCHAR FROM _answer_batch b"
                    " LEFT JOIN task_values t ON t.task_sig = ? AND t.content_hash = b.h ORDER BY b.idx",
                    [task_sig],
                ).fetchall()
            finally:
                self._con.unregister("_answer_batch")
        return [json.loads(v) if v is not None else None for _, v in rows]

    def upsert_answers(self, task_sig: str, items: list[tuple[str, Any]]) -> None:
        items = [(h, v) for h, v in items if v is not None]
        if not items:
            return
        df = pd.DataFrame({"h": [h for h, _ in items], "v": [canonical_json(v) for _, v in items]})
        with self._lock:
            self._con.register("_answer_upsert", df)
            try:
                self._con.execute(
                    "INSERT OR REPLACE INTO task_values (task_sig, content_hash, value)"
                    " SELECT ?, h, v::JSON FROM _answer_upsert",
                    [task_sig],
                )
            finally:
                self._con.unregister("_answer_upsert")

    def derive(self, concept: Concept, edge: Edge, values: list[Any]) -> list[Any]:
        if edge.kind == "map":
            mapping = self.get_value_map(edge.deriv_id)
            return [None if v is None else mapping.get(canonical_json(v)) for v in values]
        df = pd.DataFrame({"idx": range(len(values)), "j": [None if v is None else canonical_json(v) for v in values]})
        cast = _CAST[concept.dtype].format(col="j::JSON")
        with self._lock:
            self._con.register("_derive_batch", df)
            try:
                rows = self._con.execute(
                    f"SELECT idx, ({edge.expr}) AS d FROM (SELECT idx, {cast} AS value FROM _derive_batch) ORDER BY idx"
                ).fetchall()
            except duckdb.Error as exc:
                logger.warning("derivation %s failed (%s): %s", edge.deriv_id, edge.expr, exc)
                return [None] * len(values)
            finally:
                self._con.unregister("_derive_batch")
        return [d for _, d in rows]

    _EDGE_COLS = (
        "deriv_id, task_sig, concept_id, kind, expr, n_verified, n_agree, status, judge, force_verify, uncertain_values"
    )

    @staticmethod
    def _row_to_edge(r: tuple) -> Edge:
        return Edge(*r[:9], force_verify=bool(r[9]), uncertain_values=json.loads(r[10]) if r[10] else [])

    def get_active_edge(self, task_sig: str) -> Edge | None:
        with self._lock:
            r = self._con.execute(
                f"SELECT {self._EDGE_COLS} FROM derivations WHERE task_sig = ? AND status = 'active'"
                " ORDER BY n_agree DESC LIMIT 1",
                [task_sig],
            ).fetchone()
        return self._row_to_edge(r) if r else None

    def create_edge(
        self,
        task_sig: str,
        concept_id: str,
        kind: str,
        expr: str | None,
        intent: dict,
        n_verified: float = 0.0,
        n_agree: float = 0.0,
        judge: str | None = None,
        force_verify: bool = False,
        uncertain_values: list[str] | None = None,
    ) -> Edge:
        deriv_id = f"d_{uuid.uuid4().hex[:12]}"
        uncertain_values = uncertain_values or []
        with self._lock:
            self._con.execute(
                "INSERT INTO derivations (deriv_id, task_sig, intent, concept_id, kind, expr, n_verified, n_agree,"
                " status, judge, force_verify, uncertain_values) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?, ?)",
                [
                    deriv_id,
                    task_sig,
                    json.dumps(intent),
                    concept_id,
                    kind,
                    expr,
                    n_verified,
                    n_agree,
                    judge,
                    force_verify,
                    json.dumps(uncertain_values),
                ],
            )
        return Edge(
            deriv_id,
            task_sig,
            concept_id,
            kind,
            expr,
            n_verified,
            n_agree,
            "active",
            judge,
            force_verify,
            uncertain_values,
        )

    def set_edge_status(self, edge: Edge, status: str) -> None:
        edge.status = status
        with self._lock:
            self._con.execute("UPDATE derivations SET status = ? WHERE deriv_id = ?", [status, edge.deriv_id])

    def get_value_map(self, deriv_id: str) -> dict[str, Any]:
        with self._lock:
            rows = self._con.execute(
                "SELECT base_value, mapped::VARCHAR FROM value_maps WHERE deriv_id = ?", [deriv_id]
            ).fetchall()
        return {b: json.loads(m) for b, m in rows}

    def put_value_map(self, deriv_id: str, mapping: dict[str, Any]) -> None:
        rows = [(deriv_id, b, canonical_json(m)) for b, m in mapping.items() if m is not None]
        if rows:
            with self._lock:
                self._con.executemany("INSERT OR REPLACE INTO value_maps VALUES (?, ?, ?::JSON)", rows)

    def log_judgment(
        self,
        task: Any,
        concept_id: str,
        judge: str,
        probs: dict[str, Any],
        decision: str,
        escalated: bool,
        final: str,
    ) -> str:
        judgment_id = uuid.uuid4().hex
        with self._lock:
            self._con.execute(
                "INSERT INTO judgments (judgment_id, task_sig, instruction, concept_id, judge, probs, decision,"
                " escalated, final) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    judgment_id,
                    task.sig,
                    task.instruction,
                    concept_id,
                    judge,
                    json.dumps(probs),
                    decision,
                    escalated,
                    final,
                ],
            )
        return judgment_id

    def attach_judgment(self, judgment_id: str, deriv_id: str) -> None:
        with self._lock:
            self._con.execute("UPDATE judgments SET deriv_id = ? WHERE judgment_id = ?", [deriv_id, judgment_id])

    def record_outcome(self, deriv_id: str, n: float, agree: float) -> None:
        if n <= 0:
            return
        with self._lock:
            self._con.execute(
                "UPDATE judgments SET outcome_n = outcome_n + ?, outcome_agree = outcome_agree + ? WHERE deriv_id = ?",
                [n, agree, deriv_id],
            )

    def judgments(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            cur = self._con.execute("SELECT * FROM judgments ORDER BY ts DESC LIMIT ?", [limit])
            names = [d[0] for d in cur.description]
            return [dict(zip(names, r)) for r in cur.fetchall()]

    def judge_quality(self) -> list[dict[str, Any]]:
        with self._lock:
            cur = self._con.execute(
                "SELECT judge, final, count(*) AS judgments, sum(outcome_n) AS verified,"
                " sum(outcome_agree) / nullif(sum(outcome_n), 0) AS agreement"
                " FROM judgments WHERE deriv_id IS NOT NULL GROUP BY ALL ORDER BY ALL"
            )
            names = [d[0] for d in cur.description]
            return [dict(zip(names, r)) for r in cur.fetchall()]

    def log_execution(self, row: dict[str, Any]) -> None:
        cols = [
            "task_sig",
            "op_kind",
            "instruction",
            "match_class",
            "plan",
            "concept_id",
            "deriv_id",
            "n",
            "hits",
            "misses",
            "n_verified",
            "n_agree",
            "strata",
            "calls",
            "sample_agreement",
        ]
        with self._lock:
            self._con.execute(
                f"INSERT INTO executions (exec_id, {', '.join(cols)}) VALUES (?, {', '.join('?' * len(cols))})",
                [uuid.uuid4().hex] + [json.dumps(row[c]) if c == "strata" else row.get(c) for c in cols],
            )

    def executions(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            cur = self._con.execute("SELECT * FROM executions ORDER BY ts DESC LIMIT ?", [limit])
            names = [d[0] for d in cur.description]
            return [dict(zip(names, r)) for r in cur.fetchall()]

    def readers(self, concept_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._con.execute(
                "SELECT d.deriv_id, d.task_sig, d.kind, d.expr,"
                " coalesce((SELECT any_value(e.instruction) FROM executions e WHERE e.task_sig = d.task_sig),"
                "          (SELECT any_value(j.instruction) FROM judgments j WHERE j.task_sig = d.task_sig)) AS instruction"
                " FROM derivations d WHERE d.concept_id = ? AND d.status = 'active' ORDER BY d.created_at",
                [concept_id],
            ).fetchall()
        return [{"deriv_id": r[0], "task_sig": r[1], "kind": r[2], "expr": r[3], "instruction": r[4]} for r in rows]

    def get_edge(self, deriv_id: str) -> Edge | None:
        with self._lock:
            r = self._con.execute(
                f"SELECT {self._EDGE_COLS} FROM derivations WHERE deriv_id = ?", [deriv_id]
            ).fetchone()
        return self._row_to_edge(r) if r else None

    def extend_concept(self, concept: Concept, add_values: list[Any], recheck_values: list[Any]) -> int:
        with self._lock:
            for v in add_values:
                if v not in concept.domain:
                    concept.domain.append(v)
            concept.version += 1
            self._con.execute(
                "UPDATE concepts SET domain = ?, version = ? WHERE concept_id = ?",
                [json.dumps(concept.domain), concept.version, concept.concept_id],
            )
            if concept.dtype == "list":
                where, params = "concept_id = ?", [concept.concept_id]
            else:
                keys = [canonical_json(v) for v in recheck_values]
                if not keys:
                    return 0
                where = f"concept_id = ? AND value::VARCHAR IN ({', '.join('?' * len(keys))})"
                params = [concept.concept_id, *keys]
            dropped = self._con.execute(f"SELECT count(*) FROM sem_values WHERE {where}", params).fetchone()[0]
            self._con.execute(f"DELETE FROM sem_values WHERE {where}", params)
        logger.info(
            "extended concept %s %r to v%d (+%s), dropped %d values for re-extraction",
            concept.concept_id,
            concept.name,
            concept.version,
            add_values,
            dropped,
        )
        return dropped

    def supersede(self, old_ids: list[str], new_id: str) -> None:
        with self._lock:
            for cid in old_ids:
                self._con.execute("UPDATE concepts SET superseded_by = ? WHERE concept_id = ?", [new_id, cid])

    def answers_vs_values(self, task_sig: str, concept: Concept) -> list[tuple[Any, Any]]:
        with self._lock:
            rows = self._con.execute(
                "SELECT t.value::VARCHAR, v.value::VARCHAR FROM task_values t JOIN sem_values v"
                " ON t.content_hash = v.content_hash WHERE t.task_sig = ? AND v.concept_id = ?",
                [task_sig, concept.concept_id],
            ).fetchall()
        return [(json.loads(a), json.loads(v)) for a, v in rows]

    def log_evolution(self, row: dict[str, Any]) -> str:
        evolution_id = uuid.uuid4().hex
        with self._lock:
            self._con.execute(
                "INSERT INTO evolutions (evolution_id, task_sig, instruction, action, applied, concept_id, proposal,"
                " near_misses, migrations, note) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    evolution_id,
                    row["task_sig"],
                    row["instruction"],
                    row["action"],
                    row["applied"],
                    row.get("concept_id"),
                    json.dumps(row.get("proposal")),
                    json.dumps(row.get("near_misses") or []),
                    json.dumps(row.get("migrations") or []),
                    row.get("note"),
                ],
            )
        return evolution_id

    def update_evolution_migrations(self, evolution_id: str, migrations: list[dict]) -> None:
        with self._lock:
            self._con.execute(
                "UPDATE evolutions SET migrations = ? WHERE evolution_id = ?", [json.dumps(migrations), evolution_id]
            )

    def evolutions(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            cur = self._con.execute("SELECT * FROM evolutions ORDER BY ts DESC LIMIT ?", [limit])
            names = [d[0] for d in cur.description]
            out = [dict(zip(names, r)) for r in cur.fetchall()]
        for r in out:
            for k in ("proposal", "near_misses", "migrations"):
                r[k] = json.loads(r[k]) if isinstance(r[k], str) else r[k]
        return out

    def add_pending(self, task_sig: str, instruction: str, intent: dict[str, Any], model: str) -> str:
        pending_id = f"p_{uuid.uuid4().hex[:12]}"
        with self._lock:
            self._con.execute(
                "INSERT INTO pending_concepts (pending_id, task_sig, instruction, name, definition, dtype, domain,"
                " input_cols, model, intent) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    pending_id,
                    task_sig,
                    instruction,
                    intent["concept"],
                    intent["definition"],
                    intent["dtype"],
                    json.dumps(intent.get("domain") or []),
                    sorted(intent.get("input_cols") or []),
                    model,
                    json.dumps(intent, default=str),
                ],
            )
        logger.info("pending concept %s %r (first sighting, task %r)", pending_id, intent["concept"], instruction)
        return pending_id

    def open_pending(self, model: str, input_cols: list[str]) -> list[dict[str, Any]]:
        with self._lock:
            cur = self._con.execute(
                "SELECT pending_id, task_sig, instruction, name, definition, dtype, domain::VARCHAR AS domain"
                " FROM pending_concepts WHERE promoted_to IS NULL AND model = ? AND input_cols = ?::VARCHAR[]"
                " ORDER BY ts",
                [model, sorted(input_cols)],
            )
            names = [d[0] for d in cur.description]
            out = [dict(zip(names, r)) for r in cur.fetchall()]
        for r in out:
            r["domain"] = json.loads(r["domain"]) if r["domain"] else []
        return out

    def promote_pending(self, pending_id: str, concept_id: str, task_sig: str, similarity: float) -> None:
        with self._lock:
            self._con.execute(
                "UPDATE pending_concepts SET promoted_to = ?, promoted_by = ?, similarity = ? WHERE pending_id = ?",
                [concept_id, task_sig, similarity, pending_id],
            )

    def pending_concepts(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            cur = self._con.execute(
                "SELECT pending_id, ts, task_sig, instruction, name, definition, dtype, domain::VARCHAR AS domain,"
                " input_cols, model, intent::VARCHAR AS intent, promoted_to, promoted_by, similarity"
                " FROM pending_concepts ORDER BY ts DESC LIMIT ?",
                [limit],
            )
            names = [d[0] for d in cur.description]
            out = [dict(zip(names, r)) for r in cur.fetchall()]
        for r in out:
            for k in ("domain", "intent"):
                r[k] = json.loads(r[k]) if r[k] else None
        return out
