# SemCache

Semantic operators evaluate natural-language instructions over tables with a large language model (LLM). Their cost and latency grow with the number of rows that reach the model. Exploratory workloads common to semantic operator engines issue many related semantic operators over the same data. Their instructions and outputs may differ, but they often depend on the same latent property of a row, e.g., a review’s sentiment. Existing reuse systems store the outputs of earlier predicates, so they help only when a new predicate is logically related to an earlier one. We present SemCache, a semantic cache layer between a semantic engine and the LLM that stores these latent attributes as concepts and answers later operators through derivations, i.e., SQL expressions over the stored values. SemCache reads the intent of each operator, matches it against the cached concepts with an LLM judge, and decides when a task should be lifted onto a reusable concept. Additionally, for concurrent operators, SemCache plans a window of operators together that share concepts, and orders their execution so that the operators that save the most work run first. SemCache makes 42% fewer LLM calls than no-cache execution, uses 44% fewer tokens and finishes 39% earlier. For concurrent operators, shared execution makes 63% fewer LLM calls and finishes 41% earlier.

This repository contains the system and the evaluation of the paper.

## Setup

Requirements: Linux or macOS, [uv](https://docs.astral.sh/uv/), and an OpenAI-compatible LLM endpoint.

```bash
uv sync
cp .env.example .env                                     # set LLM_BASE_URL, LLM_MODEL and LLM_API_KEY
uv run --group data python data/semviews/fetch.py
bash baselines/setup.sh
```

## Run the system

```bash
uv run --env-file .env uvicorn semcache.app:app
```

| Endpoint | Purpose |
|---|---|
| `POST /filter` | Rows that satisfy `inst` |
| `POST /project` | One value per attribute of `output_schema` for every row |
| `POST /join` | Candidate `pairs` (one row per pair, columns of both sides) that satisfy `inst` |
| `POST /batch` | Several operators with shared execution |
| `POST /eval/reset` | Clears the cache |

## Configuration

Set these in the environment of the server, e.g., in `.env`.

| Variable | Default | Meaning |
|---|---|---|
| `SEMCACHE_STATE_DB` | `:memory:` | DuckDB file of the catalog |
| `SEMCACHE_JUDGE` | `llm` | Task matching judge: `llm`, or `jev` (needs `TYPESAFE_API_KEY`) |
| `LLM_PLAN_MODEL`, `LLM_PLAN_BASE_URL`, `LLM_PLAN_API_KEY` | the request's model | Separate plan model |

## Reproduce the evaluation

```bash
bash eval/reuse/run_all.sh -n 3 -b movies   -o results/movies
bash eval/reuse/run_all.sh -n 3 -b semviews -o results/wr
uv run python -m eval.reuse.compare results/movies/run1 
```

## Code

| Path | Contents |
|---|---|
| `src/semcache/app.py`, `routers/` | REST service |
| `src/semcache/operators/` | Direct execution, one LLM call per row |
| `src/semcache/llm_client.py` | LLM client |
| `src/semcache/batch.py` | Shared execution |
| `src/semcache/cache/catalog/` | DuckDB catalog and derivations |
| `src/semcache/cache/judging/` | LLM judge, decision judge (Jev), joint judge |
| `src/semcache/cache/planning/` | Intent, matching, prefilter and rule, lifting, concept evolution |
| `src/semcache/cache/execution/` | Planner, base extraction, verification |
| `eval/` | Workloads, runners and baseline adapters |
