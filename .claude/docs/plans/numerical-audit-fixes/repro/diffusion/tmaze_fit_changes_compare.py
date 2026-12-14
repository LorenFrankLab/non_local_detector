"""Compare T-maze fits across main, branch head (unscaled MRF basis) and fix."""

import numpy as np

D = "/Users/edeno/.cache/nld-audit-fixes/phase3/"
main = np.load(D + "measure_main.npz")
head = np.load(D + "measure_head.npz")
fixed = np.load(D + "measure_fixed.npz")


def rel(a, b):
    return np.abs(a - b) / np.abs(b)


for case in ("tmaze_equal", "tmaze_short_link"):
    print(case, "bin widths", np.unique(np.round(fixed[f"{case}_widths"], 4)))
    for kind in ("mrf_None", "mrf_100000.0", "diff"):
        key = f"{case}_{kind}"
        f, h, m = fixed[key], head[key], main[key]
        same_as_head = np.array_equal(f, h)
        line = (
            f"  {kind:13s} fix==head bitwise: {same_as_head} (max rel {rel(f, h).max():.2e}); "
            f"fix vs main max rel {rel(f, m).max():.3e} (rates > 1 Hz {rel(f, m)[m > 1].max():.3e})"
        )
        if kind.startswith("mrf"):
            line += (
                f"; lambda fix {fixed[key + '_lambda']:.4g} head {head[key + '_lambda']:.4g}"
                f" main {main[key + '_lambda']:.4g}"
            )
        print(line)
        print(
            f"    constant 5 Hz cell: fix [{f[0].min():.3f}, {f[0].max():.3f}] "
            f"head [{h[0].min():.3f}, {h[0].max():.3f}] main [{m[0].min():.3f}, {m[0].max():.3f}]"
        )
