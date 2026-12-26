import cupy as cp
import json, numpy as np
from model96 import GPU, root, modes, reference, validation, shop, sphere

import sys

version = 97 if "--97" in sys.argv else 96
if version == 97:
    from gpu97 import GPU

    modes = (*modes, "fp32", "corrected32")
configs, points = validation()
r = np.array([reference(points, q) for q in configs])
fine = np.array([reference(points, q, 18) for q in configs])
models = {}
results = {}
for name in modes:
    before = cp.get_default_memory_pool().used_bytes()
    g = GPU(name)
    models[name] = g
    allocated = cp.get_default_memory_pool().used_bytes() - before
    y = np.stack(
        [
            g.bake(np.tile(points, (len(configs), 1)), configs, j).reshape(r.shape)
            for j in range(4)
        ]
    )
    assert np.isfinite(y).all() and y.min() > 0
    diff = abs(y - r)
    flux = abs(y.mean(2) / r.mean(1) - 1)
    results[name] = dict(
        modelBytes=sum(m.nbytes for _, m, _ in g.steps),
        poolBytes=allocated,
        rmse=np.sqrt(np.mean(diff**2)),
        max=diff.max(),
        p95=np.percentile(diff, 95),
        fine=np.sqrt(np.mean((y - fine) ** 2)),
        meanMax=abs(y.mean(0) - r).max(),
        min=y.min(),
        fluxMax=flux.max(),
        fluxMean=flux.mean(),
        groupRms=[
            float(
                np.sqrt(
                    np.mean(diff[:, (configs[:, 0] == a) & (configs[:, 1] == b)] ** 2)
                )
            )
            for a in range(2)
            for b in (1, 2, 3)
        ],
    )
    print(name, results[name], flush=True)
rng = np.random.default_rng(196)
for n, reps, q in [
    (33024 if version == 97 else 11016, 50, shop[None]),
    (1048576, 5, configs),
]:
    x = cp.asarray(
        sphere(n) if len(q) == 1 else np.tile(sphere(n // len(q)), (len(q), 1)),
        dtype="f",
    )
    q = cp.asarray(q, dtype="f")
    y = cp.empty(n, "f")
    for name, g in models.items():
        results[name][str(n)] = []
        g.call(x, q, y, 0)
    cp.cuda.Stream.null.synchronize()
    for _ in range(15):
        for name in rng.permutation(modes):
            g = models[name]
            t0, t1 = cp.cuda.Event(), cp.cuda.Event()
            t0.record()
            for j in range(reps):
                g.call(x, q, y, j % 4)
            t1.record()
            t1.synchronize()
            results[name][str(n)].append(cp.cuda.get_elapsed_time(t0, t1) / reps)
    for name in modes:
        print(n, name, np.percentile(results[name][str(n)], [25, 50, 75]))
(
    root / ("output97-vfull" if version == 97 else "output96-full") / "gpu.json"
).write_text(json.dumps(results, indent=2))
