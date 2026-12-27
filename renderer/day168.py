from day167 import mi, d, np, m, old, camera, cases, limb, setup, dest as prev

dest = prev.with_name("output168")
dest.mkdir(exist_ok=True)


def change(sc, g):
    p = mi.traverse(sc)
    key = "GreyTableTop.normals"
    a = np.array(p[key])
    top = a[:, 2] > 0.99
    assert top.sum() == 12
    n = np.array([0.0, 0.0, np.cos(np.radians(1))])
    n[abs(g) - 1] = np.sign(g) * np.sin(np.radians(1))
    a[top] = n
    p[key] = mi.TensorXf(a)
    p.update()
    return n


if __name__ == "__main__":
    b, z, down, _ = camera()
    rows = []
    for g in [-2, 2, -1, 1]:
        for meters in [False, True]:
            sc, u = setup(0.08, meters)
            n = change(sc, g)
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
                ray, _ = sc.sensors()[0].sample_ray(
                    0, 0.5, mi.Point2f(560 / 1920, 885 / 1080), mi.Point2f(0.5)
                )
                hit = sc.ray_intersect(ray)
                print(g, hit.sh_frame.n, hit.n, flush=True)
                assert np.allclose(np.asarray(hit.sh_frame.n).ravel(), n, atol=1e-5)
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
