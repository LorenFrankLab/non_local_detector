# non_local_detector benchmark record

This branch holds measurements of `non_local_detector` across commits: speed,
memory, accuracy and the time of each internal step, for a fixed list of
cases. It is never merged into `main`. The code that measures and reads it
lives on `main` under `benchmarks/record/`; `benchmarks/README.md` ("The
benchmark record") describes the cases, the measurements and the comparison
rules.

Read it from any checkout, without switching branches:

```bash
git fetch origin benchmark-record
uv run python benchmarks/record/show.py
uv run python benchmarks/record/show.py --case spine/clusterless_kde --measurement fit_first_s
```

## Contents

- `rows/<commit date>_<sha7>.jsonl`: one file per recorded point (commit).
  Run rows (`kind` "run", one per process) and movement rows (`kind`
  "movement", how far the saved outputs moved against the previous point and
  the reference). Written by `benchmarks/record/finish_point.py`; not edited
  by hand.
- `reports/<date>_<sha7>.md`: the comparison report written when the point
  was recorded.
- `LATEST.md`: open flags, acknowledged flags and each case's current numbers.
  Regenerate it with `benchmarks/record/report.py <this checkout>` after any
  change here.
- `reference.json`: the reference point, `{"commit": "<sha>"}`.
- `acknowledged.jsonl`: flags accepted as intended, one JSON line each
  (`case`, `measurement`, `commit`, `reason`, `date`).

Raw outputs (saved arrays, logs, `/usr/bin/time` output) stay on the lab
server under `/cumulus/edeno/nld-benchmark-record/`.
