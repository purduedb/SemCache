import statistics
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable

import httpx

from eval.config import API_BASE, MODEL
from eval.movies.data import LLM_COLUMN, PAIR_COLUMNS, Review, Reviews, pair_table, review_table

TAKEN_3 = "taken_3"
ANT_MAN = "ant_man_and_the_wasp_quantumania"

_SCORE_INST = """\
Score from 1 to 5 how much did the reviewer like the movie, based on the movie review (reviewText) and the provided rubrics.

Rubrics:
5: Very positive. Strong positive sentiment, indicating high satisfaction.
4: Positive. Noticeably positive sentiment, indicating general satisfaction.
3: Neutral. Expresses no clear positive or negative sentiment. May be factual or descriptive without emotional language.
2: Negative. Noticeably negative sentiment, indicating some level of dissatisfaction but without strong anger or frustration.
1: Very negative. Strong negative sentiment, indicating high dissatisfaction, frustration, or anger."""

MODES = ["none", "stateful"]

_ALLOWED_COLUMNS = [[LLM_COLUMN], PAIR_COLUMNS]

Truth = dict[str, str]


@dataclass
class QueryResult:
    columns: list[str]
    rows: list[list[Any]]
    raw: dict[str, Any] = field(default_factory=dict)


class Ctx:
    def __init__(
        self,
        client: httpx.Client | None,
        mode: str = "stateful",
        chunk: int = 0,
        verbose: bool = False,
        allowed_columns: list[list[str]] | None = None,
        plan: bool = False,
    ):
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
        self.client = client
        self.allowed_columns = allowed_columns or _ALLOWED_COLUMNS
        self.mode = mode
        self.plan = plan
        self.chunk = chunk
        self.verbose = verbose
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.tokens = 0
        self.calls = 0
        self.requests = 0
        self.cached_requests = 0
        self.provenance: Counter = Counter()
        self.tasks: list[dict] = []
        self.jev: list[dict] = []
        self.by_model: dict[str, Counter] = {}

    def _post(self, operator: str, payload: dict, table: dict) -> list[dict]:
        if table["attributes"] not in self.allowed_columns:
            raise ValueError(
                f"refusing to send columns {table['attributes']} to the LLM; only {self.allowed_columns} are allowed"
            )
        n = len(table["data"])
        size = self.chunk if self.chunk > 0 else max(n, 1)
        bodies = []
        for start in range(0, max(n, 1), size):
            part = {
                "attributes": table["attributes"],
                "ids": table["ids"][start : start + size],
                "data": table["data"][start : start + size],
            }
            if self.verbose:
                print(
                    f"    {'plan' if self.plan else 'POST'} /{operator} rows {start}..{start + len(part['data'])} of {n}",
                    flush=True,
                )
            if self.plan:
                self.calls += len(part["data"])
                self.requests += 1
                bodies.append({"data": {"attributes": [], "ids": [], "data": []}, "usage": {}})
                continue
            resp = self.client.post(
                f"{API_BASE}/{operator}",
                json={**payload, "model": MODEL, "rows": part, "forced": self.mode == "none"},
                timeout=None,
            )
            resp.raise_for_status()
            bodies.append(self.absorb(resp.json()))
        return bodies

    def absorb(self, body: dict) -> dict:
        usage = body.get("usage", {})
        self.prompt_tokens += usage.get("prompt_tokens", 0)
        self.completion_tokens += usage.get("completion_tokens", 0)
        self.tokens += usage.get("total_tokens", 0)
        self.calls += usage.get("calls", 0)
        self.requests += 1
        self.cached_requests += bool(usage.get("is_cached"))
        details = body.get("details") or {}
        self.tasks.extend(details.get("tasks") or [])
        if details.get("jev"):
            self.jev.append(details["jev"])
        for model, used in (details.get("by_model") or {}).items():
            self.by_model.setdefault(model, Counter()).update(used)
        for p in details.get("provenance") or []:
            if isinstance(p, dict):
                self.provenance.update(p.values())
            else:
                self.provenance[p] += 1
        return body

    def filter(self, inst: str, table: dict) -> list[str]:
        bodies = self._post("filter", {"inst": inst}, table)
        return [id_ for b in bodies for id_ in (b["data"].get("ids") or [])]

    def project(self, inst: str, table: dict, output_schema: dict[str, str]) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for b in self._post("project", {"inst": inst, "output_schema": output_schema}, table):
            attrs = b["data"]["attributes"]
            for id_, row in zip(b["data"].get("ids") or [], b["data"]["data"]):
                out[id_] = dict(zip(attrs, row))
        return out


def _expand(reviews: list[Review], keep: set[str]) -> list[list[Any]]:
    return [[r.review_id] for r in reviews if r.review_id in keep for _ in range(r.count)]


def _filter_reviews(ctx: Ctx, reviews: list[Review], inst: str) -> set[str]:
    return set(ctx.filter(inst, review_table(reviews)))


def _pair_filter(ctx: Ctx, reviews: list[Review], inst: str) -> QueryResult:
    by_id = {r.review_id: r for r in reviews}
    kept = ctx.filter(inst, pair_table(reviews))
    rows = []
    for pid in kept:
        a, b = (by_id[x] for x in pid.split(":"))
        rows.extend([[a.movie, a.review_id, b.review_id]] * (a.count * b.count))
    return QueryResult(["id", "reviewId1", "reviewId2"], rows, {"kept": set(kept)})


def _score(value: Any) -> int | None:
    try:
        s = int(float(value))
    except (TypeError, ValueError):
        return None
    return s if 1 <= s <= 5 else None


def _project_scores(ctx: Ctx, reviews: list[Review]) -> dict[str, int | None]:
    out = ctx.project(_SCORE_INST, review_table(reviews), {"score": "integer"})
    return {rid: _score(v.get("score")) for rid, v in out.items()}


def _prf(predicted: set, truth: set) -> dict[str, float]:
    tp = len(predicted & truth)
    p = tp / len(predicted) if predicted else 0.0
    r = tp / len(truth) if truth else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}


def _positives(reviews: list[Review], truth: Truth) -> set[str]:
    return {r.review_id for r in reviews if truth[r.review_id] == "POSITIVE"}


def _pair_truth(reviews: list[Review], truth: Truth, same: bool) -> set[str]:
    return {
        f"{a.review_id}:{b.review_id}"
        for a in reviews
        for b in reviews
        if a.review_id != b.review_id and (truth[a.review_id] == truth[b.review_id]) == same
    }


def _polarity_accuracy(reviews: list[Review], scores: dict[str, int | None], truth: Truth) -> float:
    def polarity(s):
        return "POSITIVE" if s and s >= 4 else "NEGATIVE" if s and s <= 2 else None

    hits = sum(polarity(scores.get(r.review_id)) == truth[r.review_id] for r in reviews)
    return round(hits / len(reviews), 4) if reviews else 0.0


def q1(ctx: Ctx, db: Reviews) -> QueryResult:
    reviews = db.of()
    kept = _filter_reviews(ctx, reviews, "The following movie review (reviewText) is clearly positive.")
    return QueryResult(["reviewId"], _expand(reviews, kept), {"kept": kept})


def any_movie_score(res: QueryResult, db: Reviews, truth: Truth) -> dict:
    return _prf(res.raw["kept"], _positives(db.of(), truth))


def q2(ctx: Ctx, db: Reviews) -> QueryResult:
    reviews = db.of(TAKEN_3)
    kept = _filter_reviews(ctx, reviews, "The following movie review (reviewText) is positive.")
    return QueryResult(["reviewId"], _expand(reviews, kept), {"kept": kept})


def taken_3_score(res: QueryResult, db: Reviews, truth: Truth) -> dict:
    return _prf(res.raw["kept"], _positives(db.of(TAKEN_3), truth))


def q3(ctx: Ctx, db: Reviews) -> QueryResult:
    reviews = db.of(TAKEN_3)
    kept = _filter_reviews(ctx, reviews, "The following movie review (reviewText) is positive.")
    count = sum(r.count for r in reviews if r.review_id in kept)
    return QueryResult(["positive_review_cnt"], [[count]], {"kept": kept})


def q3_score(res: QueryResult, db: Reviews, truth: Truth) -> dict:
    reviews = db.of(TAKEN_3)
    expected = sum(r.count for r in reviews if truth[r.review_id] == "POSITIVE")
    return {"truth": expected, **taken_3_score(res, db, truth)}


def q4(ctx: Ctx, db: Reviews) -> QueryResult:
    reviews = db.of(TAKEN_3)
    kept = _filter_reviews(ctx, reviews, "The following movie review (reviewText) is positive.")
    total = sum(r.count for r in reviews)
    ratio = sum(r.count for r in reviews if r.review_id in kept) / total
    return QueryResult(["positivity_ratio"], [[round(ratio, 4)]], {"kept": kept})


def q4_score(res: QueryResult, db: Reviews, truth: Truth) -> dict:
    reviews = db.of(TAKEN_3)
    expected = sum(r.count for r in reviews if truth[r.review_id] == "POSITIVE") / sum(r.count for r in reviews)
    return {"truth": round(expected, 4), **taken_3_score(res, db, truth)}


def q5(ctx: Ctx, db: Reviews) -> QueryResult:
    return _pair_filter(
        ctx,
        db.of(ANT_MAN),
        (
            "These two movie reviews (r1.reviewText) and (r2.reviewText) express the same sentiment"
            " - either both are positive or both are negative."
        ),
    )


def same_score(res: QueryResult, db: Reviews, truth: Truth) -> dict:
    return _prf(res.raw["kept"], _pair_truth(db.of(ANT_MAN), truth, same=True))


def q6(ctx: Ctx, db: Reviews) -> QueryResult:
    return _pair_filter(
        ctx,
        db.of(ANT_MAN),
        (
            "These two movie reviews (r1.reviewText) and (r2.reviewText) express the opposite sentiment"
            " - one is positive and the other is negative."
        ),
    )


def q7(ctx: Ctx, db: Reviews) -> QueryResult:
    return _pair_filter(
        ctx,
        db.of(ANT_MAN),
        (
            "These two movie reviews (r1.reviewText) and (r2.reviewText) express opposite sentiments,"
            " either positive or negative."
        ),
    )


def opposite_score(res: QueryResult, db: Reviews, truth: Truth) -> dict:
    return _prf(res.raw["kept"], _pair_truth(db.of(ANT_MAN), truth, same=False))


def q8(ctx: Ctx, db: Reviews) -> QueryResult:
    reviews = db.of(TAKEN_3)
    out = ctx.project(
        "Is the sentiment of the following movie review (reviewText) either positive or negative.",
        review_table(reviews),
        {"sentiment": "string"},
    )
    labels = {rid: str(v.get("sentiment", "")).strip().upper() for rid, v in out.items()}
    counts: Counter = Counter()
    for r in reviews:
        counts[labels.get(r.review_id, "")] += r.count
    return QueryResult(["sentiment", "count"], [[k, v] for k, v in counts.most_common()], {"labels": labels})


def q8_score(res: QueryResult, db: Reviews, truth: Truth) -> dict:
    reviews = db.of(TAKEN_3)
    labels = res.raw["labels"]
    expected: Counter = Counter()
    for r in reviews:
        expected[truth[r.review_id]] += r.count
    accuracy = sum(labels.get(r.review_id) == truth[r.review_id] for r in reviews) / len(reviews)
    return {"accuracy": round(accuracy, 4), "truth": dict(expected)}


def q9(ctx: Ctx, db: Reviews) -> QueryResult:
    reviews = db.of(ANT_MAN)
    scores = _project_scores(ctx, reviews)
    rows = [[r.movie, scores.get(r.review_id)] for r in reviews for _ in range(r.count)]
    return QueryResult(["id", "reviewScore"], rows, {"scores": scores})


def q9_score(res: QueryResult, db: Reviews, truth: Truth) -> dict:
    scores = res.raw["scores"]
    return {
        "polarity_accuracy": _polarity_accuracy(db.of(ANT_MAN), scores, truth),
        "unparsed": sum(s is None for s in scores.values()),
        "distribution": dict(sorted(Counter(s for s in scores.values() if s is not None).items())),
    }


def q10(ctx: Ctx, db: Reviews) -> QueryResult:
    reviews = db.of()
    scores = _project_scores(ctx, reviews)
    per_movie: dict[str, list[int]] = {}
    for r in reviews:
        s = scores.get(r.review_id)
        if s is not None:
            per_movie.setdefault(r.movie, []).extend([s] * r.count)
    rows = [[m, round(statistics.fmean(v), 4)] for m, v in per_movie.items()]
    return QueryResult(["id", "movieScore"], rows, {"scores": scores})


def q10_score(res: QueryResult, db: Reviews, truth: Truth) -> dict:
    reviews = db.of()
    positive: dict[str, list[bool]] = {}
    for r in reviews:
        positive.setdefault(r.movie, []).extend([truth[r.review_id] == "POSITIVE"] * r.count)
    movies = [m for m, _ in res.rows]
    xs = [score for _, score in res.rows]
    ys = [statistics.fmean(positive[m]) for m in movies]
    corr = statistics.correlation(xs, ys) if len(set(xs)) > 1 and len(set(ys)) > 1 else None
    scores = res.raw["scores"]
    return {
        "polarity_accuracy": _polarity_accuracy(reviews, scores, truth),
        "unparsed": sum(s is None for s in scores.values()),
        "corr_with_positive_ratio": round(corr, 4) if corr is not None else None,
    }


@dataclass
class Query:
    id: str
    description: str
    operator: str
    run: Callable[[Ctx, Reviews], QueryResult]
    score: Callable[[QueryResult, Reviews, Truth], dict]


QUALITY_KEYS = [("f1", "F1"), ("accuracy", "acc"), ("polarity_accuracy", "pol. acc")]


def primary_quality(metrics: dict) -> tuple[float, str] | None:
    for key, name in QUALITY_KEYS:
        value = metrics.get(key)
        if isinstance(value, (int, float)):
            return float(value), name
    return None


def match_summary(tasks: list[dict]) -> str | None:
    classes = list(dict.fromkeys(t["match_class"] for t in tasks if t.get("match_class")))
    return "+".join(classes) or None


QUERIES: list[Query] = [
    Query("q1", "Clearly positive reviews (any movie)", "filter", q1, any_movie_score),
    Query("q2", "Positive reviews for taken_3", "filter", q2, taken_3_score),
    Query("q3", "Count of positive reviews for taken_3", "filter", q3, q3_score),
    Query("q4", "Positivity ratio for taken_3", "filter", q4, q4_score),
    Query("q5", "Review pairs with the same sentiment (ant_man)", "join", q5, same_score),
    Query("q6", "Review pairs with opposite sentiment (ant_man)", "join", q6, opposite_score),
    Query("q7", "Review pairs with opposite sentiments, paraphrased (ant_man)", "join", q7, opposite_score),
    Query("q8", "Positive/negative counts for taken_3", "project", q8, q8_score),
    Query("q9", "1-5 score per review (ant_man)", "project", q9, q9_score),
    Query("q10", "Average 1-5 score per movie (all reviews)", "project", q10, q10_score),
]
