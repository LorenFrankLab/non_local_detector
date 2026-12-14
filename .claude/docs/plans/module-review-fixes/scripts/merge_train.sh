#!/bin/bash
# usage: merge_train.sh PR BRANCH
# Merge origin/main into origin/BRANCH in the merge-train worktree. A conflict
# confined to CHANGELOG.md is resolved by keeping both sides (the PR's sections
# first), and the merge commit is pushed on top of the branch (no force). Then
# the PR is merged with --match-head-commit. Stops on any other conflict.
set -euo pipefail
pr=$1
branch=$2
wt=/Users/edeno/Documents/GitHub/non_local_detector/.claude/worktrees/merge-train
cd "$wt"
git fetch -q origin
git checkout -q --detach "origin/$branch"
if git merge -q --no-edit origin/main; then
  echo "#$pr: merged main cleanly"
else
  conflicted=$(git diff --name-only --diff-filter=U)
  if [ "$conflicted" != "CHANGELOG.md" ]; then
    echo "#$pr: conflicts beyond CHANGELOG: $conflicted"
    git merge --abort
    exit 1
  fi
  python3 - <<'EOF'
import re
path = "CHANGELOG.md"
text = open(path).read()
pattern = re.compile(r"<<<<<<< [^\n]*\n(.*?)=======\n(.*?)>>>>>>> [^\n]*\n", re.S)
text, n = pattern.subn(lambda m: m.group(1).rstrip("\n") + "\n\n" + m.group(2), text)
assert n > 0 and not re.search(r"^(<<<<<<<|=======|>>>>>>>)", text, re.M)
open(path, "w").write(text)
print(f"resolved {n} CHANGELOG conflict block(s)")
EOF
  git add CHANGELOG.md
  git commit -q --no-edit
  echo "#$pr: resolved CHANGELOG"
fi
if [ "$(git rev-parse HEAD)" != "$(git rev-parse "origin/$branch")" ]; then
  git push -q origin "HEAD:$branch"
fi
sha=$(git rev-parse HEAD)
for i in 1 2 3 4 5 6; do
  if gh pr merge "$pr" --merge --match-head-commit "$sha" >/dev/null 2>&1; then
    echo "#$pr: merged at $sha"
    break
  fi
  echo "#$pr: merge attempt $i failed, retrying"
  sleep 10
done
git fetch -q origin
gh pr view "$pr" --json state -q '"#'"$pr"' state: \(.state)"'
git log --oneline -1 origin/main
