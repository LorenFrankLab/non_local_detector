#!/bin/bash
# Record one point of the benchmark record: run every case for one commit,
# then write, compare and commit the point. Self-driving and idempotent:
# start it in tmux on the measuring host and leave it; killed and started
# again with the same arguments, it resumes where it stopped.
#
#   usage: queue_runner.sh REF [NAME]
#     REF   a branch of origin (main, ...) or a commit; resolved to a commit
#           once, at the first start, and kept in status/run_NAME.sha
#     NAME  names this run's status and log files (default: REF with / as _);
#           a finished NAME is not run again, so each new run needs its own;
#           a new NAME runs again the processes of its cases that left an error
#           row for this commit, and keeps the ok ones
#
#   tmux new -d -s nld_record_main 'bash /cumulus/edeno/nld-benchmark-record/tools/benchmarks/record/queue_runner.sh main'
#
# Per case: three plain processes, then one instrumented (run_case.py). A
# process is done when its row file exists; a contaminated one (another
# person's job appeared on the GPU) is set aside and run again in a later
# pass. After the cases, finish_point.py writes rows/<date>_<sha7>.jsonl with
# the movement rows, rewrites LATEST.md and the report, and commits in
# record/. The push is tried from here; where this host cannot push (breeze),
# push_loop.sh on a host that can (zephyr) pushes the waiting commits.
#
# GPUs are shared. A GPU is taken only when, over 60 s, its utilization is 0%
# and other people's processes hold under 2 GiB, and it holds no lock of any
# queue. The lock is a directory LOCK_ROOT/gpulock_<host>/<gpu>, the same
# lock the other queues on these hosts use, so the record counts against
# LOCK_ROOT/MAX_GPUS; while LOCK_ROOT/PAUSE exists nothing new starts.
#
# Environment (defaults in brackets):
#   RECORD_ROOT [/cumulus/edeno/nld-benchmark-record]  tools/ record/ venv/ trees/ raw/ status/ logs/
#   LOCK_ROOT [/cumulus/edeno/lowocc/benchmark/eval]   MAX_GPUS, PAUSE, gpulock_<host>/
#   CASES [every case in the record]   space-separated case names, to run a
#     subset; a name that is no case is refused
#   REF_KIND [main for REF=main, else branch]   REF_NAME [REF]   written into the rows;
#     a past main commit given by SHA: REF_KIND=main REF_NAME=main
#   GPU_CANDIDATES [9 8 7 6 5 4 3 2 1 0]   CPU_CORES [0-7]   CASE_TIMEOUT [6h]
#   PUSH [1]   0 skips the push attempt
set -u
ROOT=${RECORD_ROOT:-/cumulus/edeno/nld-benchmark-record}
LR=${LOCK_ROOT:-/cumulus/edeno/lowocc/benchmark/eval}
TOOLS=$ROOT/tools
PY=$ROOT/venv/bin/python
REF=${1:?usage: queue_runner.sh REF [NAME]}
NAME=${2:-${REF//\//_}}
HOST=$(hostname -s)
read -r -a CANDIDATES <<< "${GPU_CANDIDATES:-9 8 7 6 5 4 3 2 1 0}"
CPU_CORES=${CPU_CORES:-0-7}
TIMEOUT=${CASE_TIMEOUT:-6h}
REPETITIONS=3
mkdir -p "$ROOT/status" "$ROOT/logs" "$ROOT/trees" "$ROOT/raw" "$LR/gpulock_$HOST"
RUNLOG=$ROOT/logs/runner_$NAME.log
log() { echo "$(date '+%F %T') $*" >> "$RUNLOG"; }

# --- the commit, resolved once -------------------------------------------------
SHAFILE=$ROOT/status/run_$NAME.sha
if [[ -e $ROOT/status/FINISHED_$NAME ]]; then
  echo "run $NAME has finished ($(cat "$SHAFILE")); give the next run a new NAME" >&2
  exit 2
fi
if [[ -s $SHAFILE ]]; then
  SHA=$(cat "$SHAFILE")
else
  git -C "$TOOLS" fetch -q origin
  SHA=$(git -C "$TOOLS" rev-parse --verify -q "origin/$REF^{commit}" ||
        git -C "$TOOLS" rev-parse --verify -q "$REF^{commit}")
  [[ -n $SHA ]] || { log "cannot resolve $REF"; exit 2; }
fi
DATE=$(git -C "$TOOLS" log -1 --format=%cI "$SHA")
KIND=${REF_KIND:-$([[ $REF == main ]] && echo main || echo branch)}
REFNAME=${REF_NAME:-$REF}
TREE=$ROOT/trees/$SHA
RAW=$ROOT/raw/$SHA
STATUS=$ROOT/status/$SHA
log "runner $NAME start pid=$$ ref=$REF sha=$SHA date=$DATE kind=$KIND"
if [[ ! -d $TREE ]]; then
  mkdir -p "$TREE.tmp" && git -C "$TOOLS" archive "$SHA" src | tar -x -C "$TREE.tmp" && mv "$TREE.tmp" "$TREE"
  rc=$?
  log "tree $TREE written (rc=$rc)"
  [[ $rc == 0 ]] || exit 1
fi

# --- the cases -----------------------------------------------------------------
# "name device" per line, for the cases in the record (or those in CASES).
case_list() {
  CASES="${CASES:-}" "$PY" - "$TOOLS/benchmarks" <<'PYEOF'
import os, sys
sys.path.insert(0, sys.argv[1])
from record import cases
wanted = os.environ["CASES"].split()
unknown = sorted(set(wanted) - {case.name for case in cases.CASES})
if unknown:
    sys.exit(f"no case {', '.join(unknown)}; run_case.py --list shows the cases")
for case in cases.CASES:
    if (case.name in wanted) if wanted else case.in_record:
        print(case.name, case.device)
PYEOF
}
LISTED=$(case_list 2>> "$RUNLOG") || { log "cannot list the cases"; exit 2; }
mapfile -t LIST <<< "$LISTED"
log "${#LIST[@]} cases: $(printf '%s ' "${LIST[@]%% *}")"
if [[ ! -s $SHAFILE ]]; then
  # The first start of this NAME: an error row left by an earlier run is not
  # this run's result. Its done mark goes, so the process runs again.
  for entry in "${LIST[@]}"; do
    dir=${entry% *}; dir=${dir//\//__}
    for mark in "$STATUS/$dir"/*.done; do
      row=$RAW/$dir/$(basename "$mark" .done).json
      if [[ -e $mark ]] && grep -q '"exit_status": "error"' "$row"; then
        rm "$mark"
        log "failed before, to run again: $dir/$(basename "$mark" .done)"
      fi
    done
  done
  echo "$SHA" > "$SHAFILE"
fi

# --- GPUs ----------------------------------------------------------------------
apps() {  # GPU -> "pid MiB ours|foreign" per compute process
  nvidia-smi -i "$1" --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null |
    while IFS=', ' read -r pid mem; do
      [[ -z $pid ]] && continue
      if tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | grep -q -- "$ROOT/"; then
        echo "$pid $mem ours"
      else
        echo "$pid $mem foreign"
      fi
    done
}
foreign_mem() { apps "$1" | awk '$3 == "foreign" {s += $2} END {print s + 0}'; }
foreign_pids() { apps "$1" | awk '$3 == "foreign" {print $1}' | sort | tr '\n' ' '; }
util() { nvidia-smi -i "$1" --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr -d ' '; }
n_locks() { find "$LR" -mindepth 2 -maxdepth 2 -path "$LR/gpulock_*/*" -type d | wc -l; }
cap() { local c; c=$(tr -dc '0-9' < "$LR/MAX_GPUS" 2>/dev/null); echo "${c:-8}"; }
LOCK=""
mine() { [[ "$(cat "$LR/gpulock_$HOST/$1/owner" 2>/dev/null)" == "record $NAME $$" ]]; }
take() {  # GPU -> 0 if locked for us within the cap
  mkdir "$LR/gpulock_$HOST/$1" 2>/dev/null || return 1
  echo "record $NAME $$" > "$LR/gpulock_$HOST/$1/owner"
  if (( $(n_locks) > $(cap) )); then rm -rf "$LR/gpulock_$HOST/$1"; return 1; fi
  LOCK=$1
}
release() { [[ -n $LOCK ]] && mine "$LOCK" && rm -rf "$LR/gpulock_$HOST/$LOCK"; LOCK=""; }
# Locks left by an earlier runner of this NAME that was killed.
for owner in "$LR/gpulock_$HOST"/*/owner; do
  read -r who name pid < "$owner" 2>/dev/null || continue
  if [[ $who == record && $name == "$NAME" ]] && ! kill -0 "$pid" 2>/dev/null; then
    rm -rf "$(dirname "$owner")"
    log "removed the lock of dead runner $pid: $(dirname "$owner")"
  fi
done
idle() {  # GPU [CHECKS] -> 0 if idle at CHECKS checks 10 s apart (default 7: 60 s), not locked by another queue
  local i n=${2:-7}
  for (( i = 1; i <= n; i++ )); do
    [[ -d $LR/gpulock_$HOST/$1 ]] && ! mine "$1" && return 1
    [[ "$(util "$1")" == "0" && $(foreign_mem "$1") -lt 2048 ]] || return 1
    (( i < n )) && sleep 10
  done
  return 0
}
wait_while_paused() { while [[ -e $LR/PAUSE ]]; do log "PAUSE present"; sleep 120; done; }
acquire() {  # sets LOCK to an idle GPU of ours, keeping the current one while it is idle
  local g logged=0
  while true; do
    wait_while_paused
    if [[ -n $LOCK ]]; then
      idle "$LOCK" 1 && return 0
      log "gpu $LOCK no longer idle (util $(util "$LOCK"), foreign $(foreign_mem "$LOCK") MiB); releasing"
      release
    fi
    for g in "${CANDIDATES[@]}"; do
      [[ -d $LR/gpulock_$HOST/$g ]] && continue
      # PAUSE can appear during the idle check.
      if idle "$g" && [[ ! -e $LR/PAUSE ]] && take "$g"; then log "took gpu $g ($(n_locks) of $(cap) locks)"; return 0; fi
    done
    [[ $logged == 0 ]] && { log "no idle gpu within the cap ($(n_locks) of $(cap) locks); waiting"; logged=1; }
    sleep 120
  done
}

(  # load log beside the timings, while the runner lives
  while kill -0 $$ 2>/dev/null; do
    { echo "=== $(date '+%F %T')"; uptime
      nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
      for g in "${CANDIDATES[@]}"; do apps "$g" | sed "s/^/APPS $g /"; done
    } >> "$ROOT/logs/load_$NAME.log" 2>&1
    sleep 60
  done
) &
LOADPID=$!
# timeout runs the case in its own process group, so a hangup of the tmux
# session does not reach it: stop it here, or it runs on without a lock.
CHILD=""
trap 'kill $LOADPID 2>/dev/null; [[ -n $CHILD ]] && kill -TERM "$CHILD" 2>/dev/null; release' EXIT
trap 'exit 129' HUP
trap 'exit 143' TERM

# --- one process ---------------------------------------------------------------
run_step() {  # case device kind repetition pass
  local case=$1 device=$2 kind=$3 rep=$4 pass=$5 dir id envs pin flags start_foreign rc now fm contaminated t0
  dir=${case//\//__}
  id=$dir/$kind-r$rep
  [[ -e $STATUS/$id.done ]] && return 0
  mkdir -p "$STATUS/$dir" "$RAW/$dir" "$ROOT/logs/$SHA/$dir"
  wait_while_paused
  flags=()
  [[ $kind == instrumented ]] && flags=(--instrumented)
  if [[ $device == gpu ]]; then
    acquire
    envs=(CUDA_VISIBLE_DEVICES="$LOCK")
    pin=()
    start_foreign=$(foreign_pids "$LOCK")
  else
    release  # a CPU step holds no GPU
    envs=(CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu)
    pin=(taskset -c "$CPU_CORES")
    start_foreign=""
  fi
  log "start $id pass $pass gpu=${LOCK:-cpu} load=$(cut -d' ' -f1-3 /proc/loadavg) foreign=[$start_foreign]"
  t0=$(date +%s)
  env -u JAX_COMPILATION_CACHE_DIR "${envs[@]}" PYTHONPATH="$TREE/src" \
    OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
    timeout "$TIMEOUT" nice -n 19 ionice -c3 "${pin[@]}" /usr/bin/time -v \
    "$PY" "$TOOLS/benchmarks/record/run_case.py" --case "$case" --repetition "$rep" "${flags[@]}" \
    --output "$RAW/$dir" --commit "$SHA" --commit-date "$DATE" --ref-kind "$KIND" --ref-name "$REFNAME" \
    > "$ROOT/logs/$SHA/$id.pass$pass.log" 2>&1 < /dev/null &
  CHILD=$!
  contaminated=""
  while kill -0 "$CHILD" 2>/dev/null; do
    sleep 10
    if [[ $device == gpu ]]; then
      now=$(foreign_pids "$LOCK"); fm=$(foreign_mem "$LOCK")
      [[ "$now" != "$start_foreign" || $fm -ge 2048 ]] && contaminated="foreign now=[$now] start=[$start_foreign] mem=${fm}MiB"
    fi
  done
  wait "$CHILD"
  rc=$?
  CHILD=""
  log "end $id pass $pass rc=$rc seconds=$(( $(date +%s) - t0 )) gpu=${LOCK:-cpu} ${contaminated:+CONTAMINATED $contaminated}"
  echo "$rc" > "$STATUS/$id.rc"
  if [[ -n $contaminated ]]; then
    [[ -e $RAW/$dir/$kind-r$rep.json ]] && mv "$RAW/$dir/$kind-r$rep.json" "$RAW/$dir/$kind-r$rep.json.contaminated.$(date +%s)"
    release
    return 1
  fi
  # A row (ok, or an error row) is a result; no row at all is run again.
  [[ -e $RAW/$dir/$kind-r$rep.json ]] && touch "$STATUS/$id.done"
}

for pass in 1 2 3; do
  missing=0
  for entry in "${LIST[@]}"; do
    case=${entry% *}; device=${entry#* }
    for rep in $(seq 0 $((REPETITIONS - 1))); do
      run_step "$case" "$device" plain "$rep" "$pass" || missing=1
      [[ -e $STATUS/${case//\//__}/plain-r$rep.done ]] || missing=1
    done
    run_step "$case" "$device" instrumented 0 "$pass" || missing=1
    [[ -e $STATUS/${case//\//__}/instrumented-r0.done ]] || missing=1
  done
  [[ $missing == 0 ]] && break
done
release
[[ $missing == 0 ]] || log "some processes have no row after 3 passes; the point is finished without them"

# --- the point -----------------------------------------------------------------
"$PY" "$TOOLS/benchmarks/record/finish_point.py" "$ROOT/record" "$RAW" --commit "$SHA" --tree "$TREE" \
  >> "$RUNLOG" 2>&1
rc=$?
log "finish_point rc=$rc"
[[ $rc == 0 ]] || { log "the point is not written; fix and start the runner again"; exit 1; }
if [[ ${PUSH:-1} == 1 ]]; then
  GIT_TERMINAL_PROMPT=0 timeout 120 git -C "$ROOT/record" push -q origin benchmark-record >> "$RUNLOG" 2>&1
  rc=$?
  if [[ $rc == 0 ]]; then log "pushed"; else log "push rc=$rc: left for push_loop.sh"; fi
fi
log "runner $NAME finished"
touch "$ROOT/status/FINISHED_$NAME"
