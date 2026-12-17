#!/bin/bash
# Push the benchmark record's waiting commits, from a host that can push
# (zephyr; the measuring host, breeze, cannot). It pushes only the record
# branch, and only when the clone on /cumulus is ahead of GitHub.
#
#   usage: push_loop.sh [SECONDS]     check every SECONDS (default 600)
#   tmux new -d -s nld_record_push 'bash /cumulus/edeno/nld-benchmark-record/tools/benchmarks/record/push_loop.sh'
#
# A rejected push (someone pushed to the record branch from elsewhere) is
# logged and tried again each round; bring the clone up to date by hand
# (git -C record pull --rebase origin benchmark-record).
set -u
ROOT=${RECORD_ROOT:-/cumulus/edeno/nld-benchmark-record}
EVERY=${1:-600}
LOG=$ROOT/logs/push_loop_$(hostname -s).log
mkdir -p "$ROOT/logs"
echo "$(date '+%F %T') push loop start pid=$$ every ${EVERY}s" >> "$LOG"
while true; do
  GIT_TERMINAL_PROMPT=0 timeout 120 git -C "$ROOT/record" fetch -q origin benchmark-record >> "$LOG" 2>&1
  ahead=$(git -C "$ROOT/record" rev-list --count origin/benchmark-record..benchmark-record 2>> "$LOG")
  if [[ ${ahead:-0} -gt 0 ]]; then
    GIT_TERMINAL_PROMPT=0 timeout 120 git -C "$ROOT/record" push -q origin benchmark-record >> "$LOG" 2>&1
    rc=$?
    echo "$(date '+%F %T') $ahead commit(s) ahead; push rc=$rc" >> "$LOG"
  fi
  sleep "$EVERY"
done
