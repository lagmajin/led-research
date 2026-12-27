from day160 import mi, d, np, m, delta, old, groups, camera, cases, limb, dest as prev

dest = prev.with_name("output167")
dest.mkdir(exist_ok=True)


def setup(alpha, meters):

    def edit(obj):
        T = d.T
        obj["WhiteWindowShading"]["to_world"] = (
            T.translate([0, -5.157, 0])
            @ T.scale([1, 1 + delta / 120, 1])
            @ T.translate([0, 5.157, 0])
        )
        for name in groups[2][1:]:
            rho = obj[name]["bsdf"]["material"]["reflectance"]
            assert 1.5 * np.fromstring(rho["values"], sep=",").max() < 1
            obj[name]["bsdf"] = dict(type="leaf160", rho=rho)

        if alpha:
            bs = obj["GreyTableTop"]["bsdf"]
            rho = bs["material"]["reflectance"]
            target, spec, base = np.loadtxt(
                dest.parents[1]
                / f"experiments/radiometry/167-energy/params{alpha}.csv",
                delimiter=",",
            ).T
            assert np.allclose(target, np.fromstring(rho["values"], sep=","))
            bs["material"] = dict(
                specular_reflectance=d.sp(spec),
                type="roughplastic",
                distribution="ggx",
                alpha=alpha,
                int_ior=1.5,
                ext_ior=1.0,
                diffuse_reflectance=d.sp(base),
            )

    return m.p.prepare(
        4, meters, suffix=f"out167{int(alpha * 100)}", customize=edit, source=m.source
    )


if __name__ == "__main__":
    b, z, down, _ = camera()
    rows = []
    for g in [0.3, 0.08]:
        for meters in [False, True]:
            sc, u = setup(g, meters)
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
                for power in [0, 1]:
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
