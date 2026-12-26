"""GPU timing: interleaved CUDA events, material query only."""

import json
import cupy as cp
import numpy as np
from model95 import root, field, sphere, GPU, modes

models = {}
for name in modes:
    before = cp.get_default_memory_pool().used_bytes()
    m = GPU(name)
    models[name] = (m, cp.get_default_memory_pool().used_bytes() - before)
results = {}
points = sphere(16384, 0.327)
target = field(points)
fine = field(points, 18)
for name, (g, size) in models.items():
    values = np.stack([g.bake(points, i) for i in range(4)])
    assert np.isfinite(values).all() and values.min() > 0
    diff = abs(values - target)
    results[name] = dict(
        modelBytes=sum(m.nbytes for _, m, _ in g.steps),
        poolBytes=size,
        rmse=np.sqrt(np.mean(diff**2)),
        p95=np.percentile(diff, 95),
        maximum=diff.max(),
        avgMax=abs(values.mean(0) - target).max(),
        fine=np.sqrt(np.mean((values - fine) ** 2)),
        minimum=values.min(),
    )
    print(name, results[name])
    if name == "corrected":
        assert np.max(abs(values.mean(0) - models["full"][0].bake(points, 0))) < 1e-6
rng = np.random.default_rng(95)
for n, reps in [(11016, 60), (1048576, 8)]:
    x = cp.asarray(sphere(n), dtype="f")
    y = cp.empty(n, "f")
    for name, (g, _) in models.items():
        results[name][str(n)] = []
        g.call(x, y, 0)
    cp.cuda.Stream.null.synchronize()
    for _ in range(15):
        for name in rng.permutation(modes):
            g = models[name][0]
            t0, t1 = cp.cuda.Event(), cp.cuda.Event()
            t0.record()
            for j in range(reps):
                g.call(x, y, j % 4)
            t1.record()
            t1.synchronize()
            results[name][str(n)].append(cp.cuda.get_elapsed_time(t0, t1) / reps)
    for name in modes:
        print(n, name, np.percentile(results[name][str(n)], [25, 50, 75]))
    del x, y
(root / "output95-full" / "gpu.json").write_text(json.dumps(results, indent=2))
