"""Interleave paired conditional/analog allocations after cache warm-up."""

import json
from pathlib import Path
import numpy as np
from study128_wax import simulate, models, out

N = 2**19


def benchmark():
    import cupy as cp

    kernel = cp.RawKernel(Path(__file__).with_name("study128_wax.cu").read_text(), "simulate")
    table = {}
    for j, (name, pars) in enumerate(models.items()):
        for conditional in (False, True):
            simulate(kernel, pars, N, 128, conditional)
        times = [[], []]
        for i in range(12):
            for arm in (i % 2, 1 - i % 2):
                res = simulate(kernel, pars, N, 6500 + 256 * j + 8 * i, bool(arm), repeats=4)
                times[arm].append(res["ms"])
        print(
            name,
            "median ms",
            np.median(times, axis=1),
            "quartiles",
            np.percentile(times, [25, 75], axis=1),
        )
        table[name] = times
    (out / "wax-timing.json").write_text(json.dumps(dict(count_per_angle=N * 4, times=table)))


if __name__ == "__main__":
    benchmark()
