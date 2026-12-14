#!/bin/bash
# Replay one PR onto main with the integration branch's conflict resolutions.
#   replay_pr.sh PR BRANCH STEP [EXTRA]
# STEP is the integration commit whose tree main must have after this PR merges;
# EXTRA is a later integration commit whose file changes this PR also carries.
# Refuses to merge if the result's tree differs from STEP (or EXTRA).
set -euo pipefail
pr=$1; branch=$2; step=$3; extra=${4:-}
repo=LorenFrankLab/non_local_detector
cd /Users/edeno/Documents/GitHub/non_local_detector/.claude/worktrees/mrf-integration
git fetch -q origin
git checkout -q --detach "origin/$branch"
pushed=no
if ! git merge -q --no-edit origin/main >/dev/null 2>&1; then
  conflicted=$(git diff --name-only --diff-filter=U)
  echo "conflicts: $conflicted (taken from $step)"
  for f in $conflicted; do git checkout "$step" -- "$f"; done
  git add -A
  git commit -q --no-edit
fi
target=$step
if [ -n "$extra" ]; then
  files=$(git diff --name-only "$step" "$extra")
  git checkout "$extra" -- $files
  git commit -q -m "$(git log -1 --format=%B "$extra")"
  target=$extra
fi
if ! git diff --quiet "$target" HEAD; then
  echo "TREE DIFFERS from $target:"; git diff --stat "$target" HEAD; exit 1
fi
if [ "$(git rev-list -1 HEAD)" != "$(git rev-parse "origin/$branch")" ] && \
   [ "$(git rev-list --count "origin/$branch"..HEAD)" -gt 0 ] && \
   { [ -n "${conflicted:-}" ] || [ -n "$extra" ]; }; then
  git push -q origin "HEAD:$branch"
  pushed=yes
fi
head=$(git rev-parse "origin/$branch")
[ $pushed = yes ] && head=$(git rev-parse HEAD)
base=$(gh api "repos/$repo/pulls/$pr" --jq .base.ref)
[ "$base" != main ] && gh pr edit "$pr" --repo $repo --base main >/dev/null
merged=no
for attempt in 1 2 3 4 5 6; do  # GitHub needs a moment to compute mergeability after a push
  if gh pr merge "$pr" --repo $repo --merge --match-head-commit "$head" >/dev/null 2>&1; then
    merged=yes; break
  fi
  sleep 15
done
[ $merged = yes ] || { echo "merge of #$pr failed"; exit 1; }
git fetch -q origin
if git diff --quiet "$target" origin/main; then
  echo "#$pr merged; main tree == $target (pushed branch: $pushed)"
else
  echo "#$pr merged but main differs from $target:"; git diff --stat "$target" origin/main
fi
