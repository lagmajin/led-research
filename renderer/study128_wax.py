"""GPU cross-check of two estimators for the wax measurement in Donner et al."""

import argparse, json, runpy, time
from pathlib import Path
import numpy as np
from study128_run import experiment, out

reference = runpy.run_path(str(experiment / "wax.py"))
angles = reference["THETA"]
models = reference["MODELS"]


def simulate(kernel, params, count, seed, conditional=True, az=0.0, repeats=1):
    import cupy as cp

    assert count % 256 == 0
    # Reuse a small workspace for each set of view directions.
    block = 4
    buf = cp.empty((block, count // 32, 7), dtype=cp.float64)
    raw = np.zeros((len(angles), 7), np.float64)
    start = cp.cuda.Event()
    stop = cp.cuda.Event()
    start.record()
    for rep in range(repeats):
        for index in range(0, len(angles), block):
            n = min(block, len(angles) - index)
            kernel(
                (count // 256, n),
                (256,),
                (
                    buf,
                    np.int32(count),
                    np.int32(n),
                    np.int32(index),
                    np.uint64(seed + rep),
                    np.int32(conditional),
                    *map(np.float32, params),
                    np.float32(az),
                ),
            )
            raw[index : index + n] += cp.asnumpy(buf[:n].sum(axis=1))
    stop.record()
    stop.synchronize()
    ms = cp.cuda.get_elapsed_time(start, stop)
    paths = count * repeats
    assert np.isfinite(raw).all() and raw[:, -1].sum() == 0
    means = (raw / paths).T
    a, b, c, d, e, steps, _ = means

    def se(x, y):
        return np.sqrt(np.maximum(0, y - x * x) / (paths - 1))

    return dict(
        count=paths,
        seed=seed,
        ms=float(ms),
        az=az,
        conditional=conditional,
        single=a.tolist(),
        multi=b.tolist(),
        single_se=se(a, c).tolist(),
        multi_se=se(b, d).tolist(),
        total_se=se(a + b, e).tolist(),
        steps=float(steps.mean()),
    )


def run(pow2=19, repeats=4, quick=False):
    import cupy as cp

    kernel = cp.RawKernel(Path(__file__).with_suffix(".cu").read_text(), "simulate")
    r = simulate(kernel, models["caption"], 4096, 0)
    print("smoke first", np.array(r["single"])[::5], "higher", np.array(r["multi"])[::5])
    records = {}
    for j, (key, pars) in enumerate(models.items()):
        if quick and j > 0:
            break
        for tag, cond, az in [("segment", True, 0.0), ("analog", False, 0.0), ("across", True, 90.0)]:
            n = 2**pow2
            if tag == "across" and key not in ("caption", "optical"):
                continue
            if quick:
                n = 131072
            k = key + "-" + tag
            simulated = simulate(kernel, pars, n, 1000 + j * 100, cond, az, repeats if not quick else 1)
            records[k] = simulated
            ss = np.array(simulated["single"])
            ms = np.array(simulated["multi"])
            trans = 1.0 - reference["fresnel"](np.cos(np.deg2rad(angles)), 1.0, pars[3])
            for label, x in [("total", ms + ss), ("multi", ms)]:
                print(
                    k,
                    label,
                    round(simulated["ms"], 2),
                    "ms",
                    np.round(reference["statistics"](x * trans), 5),
                    flush=True,
                )
            exact = np.array([reference["single"](a, pars, az) for a in angles])
            err = abs(ss - exact)
            print("worst single", err.max(), "mean steps", simulated["steps"], flush=True)
            assert np.all(err < 5.0e-6 + 6 * np.array(simulated["single_se"]))
    if not quick:
        (out / "wax-gpu.json").write_text(json.dumps(records, allow_nan=False))
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pow2", type=int, default=19)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    if not 8 <= args.pow2 <= 22 or not 1 <= args.repeats <= 96:
        parser.error("Use 8 to 22 for log2 paths per group and 1 to 96 independent groups.")
    run(args.pow2, args.repeats, args.quick)
