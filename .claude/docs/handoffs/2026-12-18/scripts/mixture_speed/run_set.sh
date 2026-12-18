#!/bin/bash
# usage: run_set.sh <tree> <tag> <gpu> case...
S=${NLD_REC_ROOT:-/cumulus/edeno/nld-review-2026-12-18}; tree=$1; tag=$2; gpu=$3; shift 3
sha=$(git -C $tree rev-parse HEAD); date=$(git -C $tree log -1 --format=%cI)
for c in "$@"; do
  out=$S/rec/out/$tag/${c//\//_}; mkdir -p $out
  echo "$(date +%T) start $c" >> $S/rec/out/$tag.log
  ( cd $S/rec && CUDA_VISIBLE_DEVICES=$gpu PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$S/rec:$tree/src \
    ${PY:-python} prof_case.py --case $c --repetition 0 --output $out \
      --instrumented --commit $sha --commit-date $date --ref-kind branch --ref-name $tag ) > $out/log.txt 2>&1
  echo "$(date +%T) end $c rc=$?" >> $S/rec/out/$tag.log
done
echo DONE >> $S/rec/out/$tag.log
