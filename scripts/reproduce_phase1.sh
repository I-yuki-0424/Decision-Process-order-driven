#!/usr/bin/env bash
# Rerun runs of docs/Latex/phase1_interim/evidence/MANIFEST.csv and print the difference to the originals.
#
#   scripts/reproduce_phase1.sh [--local] ARM SEED [ARM SEED ...]
#
# Default: per recorded commit, a temporary git worktree of that commit, one private Kaggle 2 x T4 kernel built with that
# commit's scripts/kaggle_predab.py (all pairs of one commit share it), push (waits while both GPU slots are in use), wait,
# fetch, compare. --local: run the recorded command in that worktree with the current python instead (needs a CUDA GPU and
# the pinned versions of the manifest run). The command is the recorded one except for the output paths.
# A rerun is a reproduction, not a result: files are named REPRO__<arm>__s<seed>.json below
# docs/experiments/2026-12-26_phase1_final/results/REPRO/<name>/, never replace an original, never count as a seed and are
# not ingested into MLflow. Rerun parameters are not kept (their SHA-256 is: params.SHA256SUMS).
# GPU runs are not bit-reproducible. Env: REPRO_PUSH_TRIES (default 72, 10 min apart), REPRO_WAIT_MIN (default 720).
set -euo pipefail

die() { echo "reproduce_phase1: $*" >&2; exit 1; }
REPO=$(git -C "$(dirname "$(readlink -f "$0")")" rev-parse --show-toplevel)
HELPER="$REPO/scripts/paper/reproduce_run.py"
OUTROOT="$REPO/docs/experiments/2026-12-26_phase1_final/results/REPRO"
LOCAL=0
if [ "${1:-}" = "--local" ]; then LOCAL=1; shift; fi
case "${1:-}" in ""|-*) sed -n '2,14p' "$0"; exit 2 ;; esac
PLAN=$(python3 "$HELPER" plan "$@")

if [ "$LOCAL" = 1 ]; then
    nvidia-smi -L >/dev/null 2>&1 || die "--local needs a CUDA GPU (nvidia-smi failed)"
    python - <<'PY' || die "--local needs the pinned versions"
import sys
from importlib import metadata
want = {"jax": "0.12.1", "jaxlib": "0.12.1", "flax": "0.12.12", "optax": "0.2.9", "craftax": "1.7.0", "numpy": "2.5.5"}
bad = {p: (v, metadata.version(p)) for p, v in want.items() if metadata.version(p) != v}
if bad:
    sys.exit(f"versions differ (wanted, installed): {bad}")
import jax
if jax.default_backend() != "gpu":
    sys.exit(f"jax backend is {jax.default_backend()}, not gpu")
PY
fi

while read -r COMMIT PAIRS <&3; do
    NAME="repro-${COMMIT:0:7}-$(date -u +%m%d-%H%M%S)"
    TMP=$(mktemp -d)
    WT="$TMP/wt"
    DEST="$OUTROOT/$NAME"
    echo "== $NAME: $PAIRS at $COMMIT (worktree $WT)"
    trap 'echo "reproduce_phase1: stopped; the worktree $WT is kept (kernel files: kaggle_kernel_t046/$NAME). Remove it with: git worktree remove --force $WT" >&2' EXIT
    GIT_LFS_SKIP_SMUDGE=1 git -C "$REPO" worktree add --quiet --detach "$WT" "$COMMIT"
    mkdir -p "$DEST"
    if [ "$LOCAL" = 1 ]; then
        for PAIR in ${PAIRS//,/ }; do
            OUT="$DEST/REPRO__${PAIR%:*}__s${PAIR#*:}.json"
            mapfile -d '' CMD < <(python3 "$HELPER" local "$PAIR" "$OUT" "$TMP/params")
            (cd "$WT" && "${CMD[@]}" </dev/null)
        done
    else
        python3 "$HELPER" jobs "$PAIRS" "$TMP/jobs.json"
        cp "$TMP/jobs.json" "$DEST/jobs.json"
        python3 "$WT/scripts/kaggle_predab.py" build --kernel "$NAME" --jobs "$TMP/jobs.json"
        for TRY in $(seq "${REPRO_PUSH_TRIES:-72}"); do
            if LOG=$(python3 "$WT/scripts/kaggle_predab.py" push --kernel "$NAME" 2>&1); then echo "$LOG"; break; fi
            echo "$LOG"
            grep -qi "session count" <<<"$LOG" || die "push failed"
            [ "$TRY" -lt "${REPRO_PUSH_TRIES:-72}" ] || die "no free GPU slot after $TRY tries"
            echo "both GPU slots in use; next try in 10 min"
            sleep 600
        done
        python3 "$WT/scripts/kaggle_predab.py" wait --kernel "$NAME" --limit-min "${REPRO_WAIT_MIN:-720}"
        python3 "$WT/scripts/kaggle_predab.py" fetch --kernel "$NAME" "$DEST"
    fi
    if [ -f "$DEST/params/SHA256SUMS" ]; then
        mv "$DEST/params/SHA256SUMS" "$DEST/params.SHA256SUMS"
        rm -rf "$DEST/params"
    fi
    python3 "$HELPER" compare "$PAIRS" "$DEST" | tee "$DEST/comparison.txt"
    git -C "$REPO" worktree remove --force "$WT"
    rm -rf "$TMP"
    trap - EXIT
done 3<<<"$PLAN"
