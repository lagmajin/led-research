from day167 import mi, d, np, m, old, camera, cases, limb, setup, dest as prev

dest = prev.with_name("output169")
dest.mkdir(exist_ok=True)


from day167 import delta

exp = dest.parents[1] / "experiments/radiometry/169-path"


def change(sc, mm):
    par = mi.traverse(sc)
    k = "WhiteWindowShading.positions"
    a = np.array(par[k])
    faces = np.array(par["WhiteWindowShading.faces"]).reshape(-1, 3)
    target = (a[:, 1] >= -5.158) & (a[:, 1] < -5)
    assert np.all(target[faces].all(1) == target[faces].any(1))
    original = -5.157 + (a[:, 1] + 5.157) / (1 + delta / 120)
    np.savetxt(
        exp / "geometry.csv",
        np.unique(np.c_[a[:, 1], original, target], axis=0),
        delimiter=",",
    )
    v = a.copy()
    v[~target, 1] = original[~target]
    v[target, 1] += mm / 1000 * (original[target] + 5.157) / 0.12
    par[k] = mi.TensorXf(v)
    par.update()


if __name__ == "__main__":
    b, z, down, _ = camera()
    rows = []
    for g in [0, 10]:
        for meters in [False, True]:
            sc, u = setup(0.08, meters)
            change(sc, g)
            if not meters:
                par = mi.traverse(sc.sensors()[0])
                par["to_world"] = mi.Transform4f(
                    d.T.look_at(
                        origin=b[:3].tolist(),
                        target=(b[:3] + z).tolist(),
                        up=(-down).tolist(),
                    )
                )
                par["x_fov"] = 110.0
                par.update()
            sun = mi.traverse(next(e for e in sc.emitters() if e.id() == "sun"))
            for day, t in cases:
                h = t / 10
                u(h, day)
                beam = m.source(day, h)[1]
                if meters:
                    for power in [0, 50000]:
                        sun["irradiance.values"] = mi.Float(
                            np.maximum(1e-16, beam * power / (old.W @ beam))
                        )
                        sun.update()
                        for seed in [142, 153]:
                            rows.append(
                                [
                                    day,
                                    t,
                                    g,
                                    power,
                                    seed,
                                    *old.prev.meter(sc, 524288, seed)[:, 1],
                                ]
                            )
                    continue
                for power in [1]:
                    total = 0
                    for j, (v, L) in enumerate(
                        zip(m.disk(m.position(day, h), 12), limb(12))
                    ):
                        sun["irradiance.values"] = mi.Float(
                            np.maximum(1e-16, beam * L * power)
                        )
                        sun["to_world"] = d.T.look_at(
                            origin=[0, 0, 0], target=(-v).tolist(), up=[0, 0, 1]
                        )
                        sun.update()
                        total += np.asarray(mi.render(sc, seed=15900 + j, spp=12))
                    np.save(dest / f"{day}_{t}_{g}_{power}.npy", total / 12)
                    print(day, t, g, power, flush=True)
            del sc, u, sun
        np.savetxt(dest / "meter.csv", rows, delimiter=",")
