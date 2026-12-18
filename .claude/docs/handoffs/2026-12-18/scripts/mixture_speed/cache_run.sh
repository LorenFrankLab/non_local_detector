S=${NLD_REC_ROOT:-/cumulus/edeno/nld-review-2026-12-18}; cd $S/rec
for k in 1 2; do
  JAX_COMPILATION_CACHE_DIR=$S/rec/jaxcache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0 JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES=0 OPENBLAS_NUM_THREADS=32 CUDA_VISIBLE_DEVICES=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$S/rec:${NLD_SRC:?set NLD_SRC} ${PY:-python} fit_only.py spine/clusterless_probe_mixture 2>&1 | grep "^fit s" | sed "s/^/run $k /" >> $S/rec/out/cache.log
done; echo DONE >> $S/rec/out/cache.log
