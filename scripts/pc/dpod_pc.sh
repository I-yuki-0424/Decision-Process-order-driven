#!/usr/bin/env bash
# Compute lane on the owner's PC (WSL over the tailnet). Everything on the PC lives under /root/dpod; nothing on the Windows
# side is written. Usage rules and measured timings: docs/experiments/2026-12-22_phase1_recovery/PC_COMPUTE.md
#
#   dpod_pc.sh probe                                cores, load, memory, GPU memory, venv package versions
#   dpod_pc.sh install                              venv /root/dpod/venv + code of the current git HEAD
#   dpod_pc.sh run NAME --gpu|--cpu N -- CMD...     detached job, cwd = synced code of HEAD, log /root/dpod/logs/NAME.log
#                                                 the PC setting (`jobd pc`) is enforced: unavailable or unknown refuses every
#                                                 job, half refuses --gpu and allows 8 CPU threads in total
#   dpod_pc.sh status [NAME]                        jobs, log tails, GPU
#   dpod_pc.sh pull REMOTE_DIR LOCAL_DIR            copy result files back (REMOTE_DIR relative to /root/dpod)
#   dpod_pc.sh push LOCAL_DIR REMOTE_DIR            copy a directory to the PC (REMOTE_DIR relative to /root/dpod, new or empty)
#   dpod_pc.sh stop [NAME]                          stop one job, or all running ones
#
# Env: DPOD_PC (address; default: tailscale lookup of desktop-4ksitl5), DPOD_PC_USER, DPOD_PC_KEY, DPOD_PC_DISTRO,
#      DPOD_GPU_THREADS (host threads pinned to a GPU job, default 2; counted in the 12-thread limit).
set -euo pipefail

ROOT=/root/dpod
MAX_THREADS=12
HALF_THREADS=8
GPU_THREADS=${DPOD_GPU_THREADS:-2}
PKGS=("jax[cuda12]==0.12.1" "flax==0.12.12" "optax==0.2.9" "craftax==1.7.0" "numpy==2.5.5" "xgboost-cpu==3.5.0")
PAYLOAD=(src scripts tests docs/experiments/MODEL_REGISTRY.yaml)
EVALUATOR_FILES=(src/environment/craftax_env_adapter.py src/pipeline/epa_harness.py)   # as in epa_harness.EVALUATOR_FILES
REPO=$(git -C "$(dirname "$(readlink -f "$0")")" rev-parse --show-toplevel)

die() { echo "dpod_pc: $*" >&2; exit 2; }

pc_addr() {
    local a=${DPOD_PC:-}
    [ -n "$a" ] || a=$(tailscale status | awk '/desktop-4ksitl5/{print $1; exit}')
    [ -n "$a" ] || die "desktop-4ksitl5 not found in 'tailscale status' (set DPOD_PC)"
    echo "$a"
}

# Run the bash script given on stdin inside WSL. The remote login shell is cmd.exe, so the script travels on stdin only.
# The brace group makes bash read the whole script before running it, so no command in it can consume the rest.
remote() {
    local addr
    addr=$(pc_addr)
    { printf '{\nset -euo pipefail\nROOT=%q\n' "$ROOT"; cat; printf '\nexit 0\n} </dev/null\n'; } |
        ssh -i "${DPOD_PC_KEY:-$HOME/.ssh/id_ed25519_pc}" -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 \
            "${DPOD_PC_USER:-sigure}@$addr" "wsl -d ${DPOD_PC_DISTRO:-Ubuntu-24.04} -- bash -s" |
        tr -d '\000'
}

check_name() { [[ $1 =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || die "bad job name '$1' (letters, digits, . _ -)"; }

# Job helpers shared by the remote scripts. A job is "live" only if its recorded pid still runs its own job script.
job_lib() {
    cat <<'EOF'
alive() { local p; p=$(cat "$ROOT/jobs/$1.pid" 2>/dev/null) || return 1
          tr '\0' ' ' 2>/dev/null < "/proc/$p/cmdline" | grep -qF "$ROOT/jobs/$1.sh"; }
state() { if [ -f "$ROOT/jobs/$1.exit" ]; then echo "done rc=$(cat "$ROOT/jobs/$1.exit")"
          elif alive "$1"; then if [ -f "$ROOT/jobs/$1.started" ]; then echo running; else echo queued; fi
          else echo "dead (no exit code: killed or distro restarted)"; fi; }
names() { local f; for f in "$ROOT"/jobs/*.sh; do [ -e "$f" ] && basename "$f" .sh; done; return 0; }
EOF
}

gpu_line() { echo "nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader | sed 's/^/GPU: /'"; }

cmd_probe() {
    {
        cat <<'EOF'
echo "host: $(hostname)  cores: $(nproc)  load: $(cut -d' ' -f1-3 /proc/loadavg)"
free -g | sed -n '1,2p'
df -h /root | tail -n 1 | awk '{print "disk /root: " $4 " free"}'
EOF
        gpu_line
        cat <<'EOF'
if [ -x "$ROOT/venv/bin/python" ]; then
    "$ROOT/venv/bin/python" -B - <<'PY'
import platform
from importlib import metadata
print("python", platform.python_version())
for p in ("jax", "jaxlib", "jax-cuda12-plugin", "flax", "optax", "craftax", "gymnax", "chex", "numpy"):
    try:
        print(p, metadata.version(p))
    except metadata.PackageNotFoundError:
        print(p, "missing")
PY
else
    echo "venv: missing (run install)"
fi
EOF
    } | remote
}

# Upload the committed tree of HEAD to $ROOT/code/<short-sha> (no-op when already there).
sync_code() {
    local sha=$1 eval_commit
    if echo "test -f \$ROOT/code/$sha/.dpod_env && echo present || echo absent" | remote | grep -qx present; then
        return 0
    fi
    eval_commit=$(git -C "$REPO" log -1 --format=%H "$sha" -- "${EVALUATOR_FILES[@]}")
    {
        cat <<EOF
dest=\$ROOT/code/$sha
mkdir -p "\$ROOT/code"
tmp=\$(mktemp -d "\$ROOT/code/.tmp.XXXXXX")
base64 -d <<'B64' | tar -xzf - -C "\$tmp"
EOF
        git -C "$REPO" archive --format=tar.gz "$sha" -- "${PAYLOAD[@]}" | base64
        cat <<EOF
B64
printf 'export GIT_COMMIT=%s GIT_DIRTY=0 EVALUATOR_COMMIT=%s\n' $(git -C "$REPO" rev-parse "$sha") $eval_commit > "\$tmp/.dpod_env"
rm -rf "\$dest"
mv "\$tmp" "\$dest"
echo "synced code $sha -> \$dest"
EOF
    } | remote
}

head_sha() {
    [ -z "$(git -C "$REPO" status --porcelain -- "${PAYLOAD[@]}")" ] ||
        echo "dpod_pc: warning: uncommitted changes in ${PAYLOAD[*]} are NOT sent (HEAD only)" >&2
    git -C "$REPO" rev-parse --short=7 HEAD
}

# Keep every write of pip, matplotlib, XLA etc. under $ROOT.
pc_env() {
    cat <<'EOF'
export HOME=$ROOT/home TMPDIR=$ROOT/tmp XDG_CACHE_HOME=$ROOT/home/.cache PIP_CACHE_DIR=$ROOT/home/.cache/pip
mkdir -p "$HOME" "$TMPDIR" "$ROOT/logs" "$ROOT/jobs" "$ROOT/out"
EOF
}

cmd_install() {
    {
        pc_env
        cat <<'EOF'
[ -x "$ROOT/venv/bin/python" ] || python3 -m venv "$ROOT/venv"
EOF
        printf '"$ROOT/venv/bin/pip" install --quiet --disable-pip-version-check'
        printf ' %q' "${PKGS[@]}"
        printf '\n"$ROOT/venv/bin/pip" check\n'
    } | remote
    sync_code "$(head_sha)"
    cmd_probe
}

cmd_run() {
    local name=${1:-} mode threads=0 sha cmd
    [ -n "$name" ] || die "run NAME --gpu|--cpu N -- CMD..."
    check_name "$name"
    case ${2:-} in
        --gpu) mode=gpu; threads=$GPU_THREADS; shift 2 ;;
        --cpu) mode=cpu; threads=${3:-}; [[ $threads =~ ^[1-9][0-9]*$ ]] || die "--cpu needs a thread count"; shift 3 ;;
        *) die "run NAME --gpu|--cpu N -- CMD..." ;;
    esac
    [ "${1:-}" = -- ] && [ $# -ge 2 ] || die "missing '-- CMD...'"
    shift
    cmd=$(printf '%q ' "$@")
    # The owner's dashboard setting, first line of `jobd pc`, e.g. "PC half: ...". No override.
    local pc max=$MAX_THREADS
    pc=$(jobd pc 2>/dev/null) || pc=
    case ${pc%%$'\n'*} in
        "PC available"*) ;;
        "PC half"*)
            [ "$mode" != gpu ] || die "refused: the PC is set to half (no GPU jobs). See the amendment in docs/experiments/2026-12-23_predictor_ab_oracle_limits/README.md and docs/experiments/2026-12-22_phase1_recovery/KAGGLE_COMPUTE.md"
            max=$HALF_THREADS ;;
        "PC unavailable"*) die "refused: the PC is set to unavailable" ;;
        *) die "refused: the PC setting cannot be read ('jobd pc')" ;;
    esac
    sha=$(head_sha)
    sync_code "$sha"
    {
        pc_env
        job_lib
        printf 'name=%q mode=%q threads=%q sha=%q max=%q gpu_threads=%q\n' "$name" "$mode" "$threads" "$sha" "$max" "$GPU_THREADS"
        printf 'cmd=%q\n' "$cmd"
        cat <<'EOF'
[ -x "$ROOT/venv/bin/python" ] || { echo "no venv: run install first"; exit 2; }
exec 8>"$ROOT/jobs/.launch.lock"
flock 8
if alive "$name"; then echo "job $name is already active"; exit 2; fi

# Thread budget: CPU jobs hold their own cores; GPU jobs are serialised, so together they hold one reservation.
used=" "; cpu_total=0; gpu_live=0
for n in $(names); do
    alive "$n" || continue
    read -r m t c < "$ROOT/jobs/$n.res"
    if [ "$m" = cpu ]; then cpu_total=$((cpu_total + t)); used+="${c//,/ } "; else gpu_live=1; fi
done
if [ "$mode" = cpu ]; then total=$((cpu_total + threads + gpu_live * gpu_threads)); else total=$((cpu_total + gpu_threads)); fi
[ "$total" -le "$max" ] || { echo "refused: $total CPU threads would exceed the limit of $max"; exit 2; }
# One logical CPU per physical core first (siblings are 0/1, 2/3, ...). GPU jobs take the last ones of this order.
order=($( (seq 0 2 $(($(nproc) - 1)); seq 1 2 $(($(nproc) - 1))) ))
if [ "$mode" = gpu ]; then
    cpus=("${order[@]: -$threads}")
else
    cpus=()
    for c in "${order[@]:0:${#order[@]}-$gpu_threads}"; do
        [ "${#cpus[@]}" -lt "$threads" ] && [[ $used != *" $c "* ]] && cpus+=("$c")
    done
    [ "${#cpus[@]}" -eq "$threads" ] || { echo "refused: not enough free CPUs"; exit 2; }
fi
cpulist=$(IFS=,; echo "${cpus[*]}")

job=$ROOT/jobs/$name.sh
rm -f "$ROOT/jobs/$name".{exit,started,pid}
[ -f "$ROOT/logs/$name.log" ] && mv "$ROOT/logs/$name.log" "$ROOT/logs/$name.log.prev"
echo "$mode $threads $cpulist" > "$ROOT/jobs/$name.res"
{
    printf 'ROOT=%q name=%q\n' "$ROOT" "$name"
    printf 'export HOME=%q TMPDIR=%q XDG_CACHE_HOME=%q\n' "$HOME" "$TMPDIR" "$XDG_CACHE_HOME"
    printf 'source %q\nsource %q\ncd %q\n' "$ROOT/venv/bin/activate" "$ROOT/code/$sha/.dpod_env" "$ROOT/code/$sha"
    printf 'export PYTHONUNBUFFERED=1\n'
    if [ "$mode" = gpu ]; then
        printf 'export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_FLAGS=--xla_gpu_autotune_level=0\n'
        printf 'exec 9>"$ROOT/gpu.lock"\nflock 9\n'
    else
        printf 'export JAX_PLATFORMS=cpu OMP_NUM_THREADS=%s OPENBLAS_NUM_THREADS=%s\n' "$threads" "$threads"
    fi
    printf 'touch "$ROOT/jobs/$name.started"\nt0=$(date +%%s)\n'
    printf 'echo "[dpod] start $(date -Is) mode=%s cpus=%s code=%s"\n' "$mode" "$cpulist" "$sha"
    printf 'taskset -c %s %s\n' "$cpulist" "$cmd"
    printf 'rc=$?\necho "[dpod] end $(date -Is) rc=$rc wall_seconds=$(($(date +%%s) - t0))"\necho $rc > "$ROOT/jobs/$name.exit"\n'
} > "$job"
setsid nohup nice -n 10 bash "$job" > "$ROOT/logs/$name.log" 2>&1 < /dev/null 8>&- &
echo $! > "$ROOT/jobs/$name.pid"
sleep 2
echo "job $name: $(state "$name"), mode=$mode cpus=$cpulist code=$sha log=$ROOT/logs/$name.log"
EOF
    } | remote
}

cmd_status() {
    local name=${1:-}
    [ -z "$name" ] || check_name "$name"
    {
        job_lib
        printf 'only=%q\n' "$name"
        cat <<'EOF'
for n in ${only:-$(names)}; do
    [ -f "$ROOT/jobs/$n.sh" ] || { echo "$n: unknown job"; continue; }
    s=$(state "$n")
    echo "== $n: state=$s ($(cut -d' ' -f1,3 "$ROOT/jobs/$n.res"))"
    lines=0
    case $s in running|queued|dead*) lines=4 ;; esac
    [ -z "$only" ] || lines=20
    [ "$lines" -eq 0 ] || tail -n "$lines" "$ROOT/logs/$n.log" | cut -c1-240
done
echo "load: $(cut -d' ' -f1-3 /proc/loadavg)"
EOF
        gpu_line
    } | remote
}

cmd_pull() {
    local src=${1:-} dst=${2:-}
    [ -n "$src" ] && [ -n "$dst" ] || die "pull REMOTE_DIR LOCAL_DIR"
    tmp=$(mktemp -d)   # global: the EXIT trap runs after this function returns
    trap 'rm -rf "$tmp"' EXIT
    {
        printf 'src=%q\n' "$src"
        cat <<'EOF'
dir=$(cd "$ROOT" && realpath -e -- "$src")
case $dir/ in "$ROOT"/*) ;; *) echo "not under $ROOT: $dir"; exit 2 ;; esac
[ -d "$dir" ] || { echo "not a directory: $dir"; exit 2; }
echo __B64_BEGIN__
tar -czf - -C "$dir" . | base64
echo __B64_END__
EOF
    } | remote > "$tmp/stream" || { cat "$tmp/stream" >&2; exit 1; }
    sed -n '/^__B64_BEGIN__$/,/^__B64_END__$/{//!p}' "$tmp/stream" | base64 -d > "$tmp/a.tar.gz"
    mkdir -p "$dst"
    tar -xzvf "$tmp/a.tar.gz" -C "$dst" --no-same-owner
}

cmd_push() {
    local src=${1:-} dst=${2:-}
    [ -n "$src" ] && [ -n "$dst" ] || die "push LOCAL_DIR REMOTE_DIR"
    [ -d "$src" ] || die "not a directory: $src"
    # plain relative path only: it is also used on a cmd.exe command line
    [[ $dst =~ ^[A-Za-z0-9._][A-Za-z0-9._/-]*$ && /$dst/ != */../* ]] || die "bad REMOTE_DIR '$dst' (relative to $ROOT)"
    local out
    out=$({
        printf 'dst=%q\n' "$dst"
        cat <<'EOF'
dir=$(cd "$ROOT" && realpath -m -- "$dst")
case $dir/ in "$ROOT"/?*) ;; *) echo "not under $ROOT: $dir"; exit 2 ;; esac
mkdir -p "$dir"
[ -z "$(ls -A "$dir")" ] || { echo "not empty: $dir"; exit 2; }
echo __PUSH_OK__
EOF
    } | remote) || { echo "$out" >&2; exit 1; }
    grep -qx __PUSH_OK__ <<<"$out" || { echo "$out" >&2; exit 1; }
    # the archive is the whole stdin (binary), so it does not go through remote()
    tar -cf - -C "$src" . | gzip -1 |
        ssh -i "${DPOD_PC_KEY:-$HOME/.ssh/id_ed25519_pc}" -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 \
            "${DPOD_PC_USER:-sigure}@$(pc_addr)" "wsl -d ${DPOD_PC_DISTRO:-Ubuntu-24.04} -- tar -xzf - --no-same-owner -C $ROOT/$dst"
    echo "pushed $src -> $ROOT/$dst"
}

cmd_stop() {
    local name=${1:-}
    [ -z "$name" ] || check_name "$name"
    {
        job_lib
        printf 'only=%q\n' "$name"
        cat <<'EOF'
stopped=0
for n in ${only:-$(names)}; do
    alive "$n" || continue
    p=$(cat "$ROOT/jobs/$n.pid")    # setsid leader: its pid is the process group of the whole job
    kill -TERM -- "-$p" 2>/dev/null || true
    for _ in $(seq 20); do kill -0 -- "-$p" 2>/dev/null || break; sleep 1; done
    kill -KILL -- "-$p" 2>/dev/null || true
    echo 143 > "$ROOT/jobs/$n.exit"
    echo "stopped $n"
    stopped=1
done
[ "$stopped" = 1 ] || echo "no active job"
EOF
    } | remote
}

sub=${1:-}
[ $# -eq 0 ] || shift
case $sub in
    probe) cmd_probe ;;
    install) cmd_install ;;
    run) cmd_run "$@" ;;
    status) cmd_status "$@" ;;
    pull) cmd_pull "$@" ;;
    push) cmd_push "$@" ;;
    stop) cmd_stop "$@" ;;
    *) sed -n '2,/^set -euo/{/^set/!p}' "$0"; exit 2 ;;
esac
