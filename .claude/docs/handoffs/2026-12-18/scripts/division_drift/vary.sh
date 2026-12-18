#!/bin/bash
cd "$(dirname "$0")"
export XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_VISIBLE_DEVICES=${GPU:-0} PYTHONPATH=${NLD_SRC:?set NLD_SRC to a non_local_detector src/}:.
PY=${PY:-python}
echo "== default (div.full)"
for a in "1024 256" "1024 0" "1024 1" "256 256" "4096 256" "4096 0" "1024 256 float64"; do $PY run.py tmp.npz $a 2>&1 | grep -E "^gpu|Error"; done
echo "== -nvptx-prec-divf32=2 (div.rn)"
for a in "1024 256" "1024 0" "4096 256" "4096 0"; do XLA_FLAGS=--xla_backend_extra_options=-nvptx-prec-divf32=2 $PY run.py tmp.npz $a 2>&1 | grep -E "^gpu|Error"; done
echo done
