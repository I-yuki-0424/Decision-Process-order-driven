#!/usr/bin/env bash
# MLflow tools on a host without numpy/mlflow (the VPS): run them in a container that reuses an existing venv volume.
#   bash scripts/mlflow_env.sh ingest [mlflow_ingest.py args]    e.g. ingest --root output output/phase1 output/failures
#   bash scripts/mlflow_env.sh report <mlflow_report.py args>    e.g. report summary
#   bash scripts/mlflow_env.sh test   <unittest args>            e.g. test tests.test_mlflow_ingest
# This checkout is mounted at its own path (relative paths are relative to its root; paths outside it are not visible).
# The store defaults to the MAIN checkout's mlflow_local/, also when called from a worktree (override: MLFLOW_LOCAL_DIR, an
# absolute or checkout-relative dir; --store works for paths inside a mounted dir). `test` never mounts the store.
# Rootless docker: root in the container is the calling user on the host, so written files keep their owner.
set -euo pipefail

usage() { echo "usage: $0 ingest|report|test [args...]" >&2; exit 2; }
[ $# -ge 1 ] || usage
cmd=$1; shift

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
MAIN=$(dirname "$(git -C "$REPO" rev-parse --path-format=absolute --git-common-dir)")
VOLUME=${MLFLOW_VENV_VOLUME:-dpod-kaggle-venv}
IMAGE=${MLFLOW_IMAGE:-python:3.12-slim}
docker volume inspect "$VOLUME" >/dev/null || { echo "venv volume $VOLUME not found (not creating it)" >&2; exit 1; }

# the image has no git: pass the commit in for `ingest --record-failure`
run=(docker run --rm --pull never --network none --cpus 2 --memory 4g -v "$VOLUME:/venv:ro" -v "$REPO:$REPO" -w "$REPO"
     -e PYTHONDONTWRITEBYTECODE=1 -e MLFLOW_DISABLE_TELEMETRY=true -e MLFLOW_DISABLE_AGENT_HINT=1
     -e "GIT_COMMIT=$(git -C "$REPO" rev-parse HEAD)")

store_mount() {
  local store=${MLFLOW_LOCAL_DIR:-$MAIN/mlflow_local}
  case $store in /*) ;; *) store=$REPO/$store ;; esac
  # report must not create an empty store by accident; ingest may create it
  if [ "$cmd" = report ] && [ ! -f "$store/mlflow.db" ]; then echo "no store at $store/mlflow.db" >&2; exit 1; fi
  mkdir -p "$store"
  run+=(-v "$store:$store" -e "MLFLOW_LOCAL_DIR=$store")
}

case $cmd in
  ingest) store_mount; exec "${run[@]}" "$IMAGE" /venv/bin/python scripts/mlflow_ingest.py "$@" ;;
  report) store_mount; exec "${run[@]}" "$IMAGE" /venv/bin/python scripts/mlflow_report.py "$@" ;;
  test) exec "${run[@]}" "$IMAGE" /venv/bin/python -m unittest "$@" ;;
  *) usage ;;
esac
