from day166 import setup, mi, m, old, np, dest

sc, u = setup(0.3, True)
u(16, 11)
sun = mi.traverse(next(e for e in sc.emitters() if e.id() == "sun"))
beam = m.source(11, 16)[1]
rows = []
for power in [0, 50000]:
    sun["irradiance.values"] = mi.Float(
        np.maximum(1e-16, beam * power / (old.W @ beam))
    )
    sun.update()
    for seed in range(16600, 16616):
        rows.append([power, seed, *old.prev.meter(sc, 524288, seed)[:, 1]])
np.savetxt(
    dest.parents[1] / "experiments/radiometry/166-gloss/repeat.csv", rows, delimiter=","
)
