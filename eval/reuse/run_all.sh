#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."

usage() {
  cat <<'USAGE'
Usage: bash eval/reuse/run_all.sh [options]

  -n N               repetitions (1)
  -o DIR             output directory (results/<timestamp>-reuse); finished workloads in it are skipped
  -b BENCHES         "movies", "semviews" or "movies semviews" (both)
  -s SYSTEMS         systems to run ("none stateful semviews semweave octopus")
  -p PORT            port of the SemCache server this script starts (8123)
  --movies-args A    eval.reuse.run arguments for movies ("")
  --sv-args A        eval.reuse.run arguments for semviews ("--datasets goemotions --workloads WR")
USAGE
}

N=1
OUT=results/$(date +%Y%m%d-%H%M%S)-reuse
PORT=8123
BENCHES="movies semviews"
SYSTEMS="none stateful semviews semweave octopus"
MOVIES_ARGS=""
SV_ARGS="--datasets goemotions --workloads WR"
while [[ $# -gt 0 ]]; do
  case $1 in
    -n) N=$2; shift 2 ;;
    -o) OUT=$2; shift 2 ;;
    -b) BENCHES=$2; shift 2 ;;
    -s) SYSTEMS=$2; shift 2 ;;
    -p) PORT=$2; shift 2 ;;
    --movies-args) MOVIES_ARGS=$2; shift 2 ;;
    --sv-args) SV_ARGS=$2; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

[[ -f .env ]] || { echo "missing .env, copy .env.example and fill it in" >&2; exit 1; }
if [[ " $SYSTEMS " == *" octopus "* && ! -d baselines/octopus_vision ]]; then
  echo "OCTOPUS is not cloned, run: bash baselines/setup.sh" >&2
  exit 1
fi

SEMCACHE_PY=(uv run --env-file .env python)
LOTUS_PY=(uv run --env-file .env --no-project --python 3.12 --with-requirements baselines/lotus_requirements.txt python)

mkdir -p "$OUT"
OUT=$(realpath "$OUT")
URL=http://127.0.0.1:$PORT
if curl -s -o /dev/null "$URL/"; then
  echo "port $PORT is in use, pick another with -p" >&2
  exit 1
fi
export SEMCACHE_URL=$URL SEMCACHE_TRACE=$OUT/trace.jsonl SEMCACHE_STATE_DB=:memory:

"${SEMCACHE_PY[@]}" -m uvicorn semcache.app:app --port "$PORT" >> "$OUT/server.log" 2>&1 &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true' EXIT
for _ in $(seq 120); do
  curl -s -o /dev/null "$URL/" && break
  kill -0 "$SERVER_PID" 2>/dev/null || { echo "server failed to start, see $OUT/server.log" >&2; exit 1; }
  sleep 1
done
"${SEMCACHE_PY[@]}" -m eval.preflight

for i in $(seq "$N"); do
  RUN_DIR=$OUT/run$i
  mkdir -p "$RUN_DIR/logs"
  for bench in $BENCHES; do
    [[ $bench == movies ]] && ARGS=$MOVIES_ARGS || ARGS=$SV_ARGS
    for system in $SYSTEMS; do
      case $system in
        semviews|semweave) PY=("${LOTUS_PY[@]}") ;;
        *) PY=("${SEMCACHE_PY[@]}") ;;
      esac
      LOG=$RUN_DIR/logs/$bench-$system.log
      echo "[$(date +%T)] run $i/$N, $bench, $system (log: $LOG)"
      "${PY[@]}" -m eval.reuse.run --system "$system" --bench "$bench" --tag "run$i" --out "$RUN_DIR" --resume $ARGS \
        > "$LOG" 2>&1 || { tail -5 "$LOG" >&2; exit 1; }
    done
  done
  "${SEMCACHE_PY[@]}" -m eval.reuse.compare "$RUN_DIR" | tee "$RUN_DIR/compare.txt"
done
