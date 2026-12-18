"""Run one benchmark-record case, also logging every XLA compilation by function."""
import atexit, json, logging, os, re, sys, time

MSG = re.compile(r"Finished XLA compilation of (\S+) in ([0-9.e-]+) sec")
events = []
t0 = time.perf_counter()


class H(logging.Handler):
    def emit(self, record):
        m = MSG.search(record.getMessage())
        if m:
            events.append((time.perf_counter() - t0, m.group(1), float(m.group(2))))


h = H(level=logging.DEBUG)
for name in ("jax._src.dispatch", "jax._src.interpreters.pxla", "jax._src.compiler"):
    lg = logging.getLogger(name)
    lg.addHandler(h)
    lg.setLevel(logging.DEBUG)

out = sys.argv[sys.argv.index("--output") + 1]


@atexit.register
def dump():
    with open(os.path.join(out, "compiles.json"), "w") as f:
        json.dump(events, f)


from benchmarks.record import run_case  # noqa: E402

sys.exit(run_case.main(sys.argv[1:]))
