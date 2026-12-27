"""Hold the camera and spectral source fixed while varying outdoor diffuse albedos."""

from day158 import groups, delta, mi, d, np, m, old, dest as prior
from day147_camera import camera
from day146 import limb
from day148_fetch import cases

dest = prior.with_name("output159")
dest.mkdir(exist_ok=True)
gains = [1.0, 0.6, 1.5, 0.0]  # 0 labels the separate (1,1.5,1.5) control


def setup(g, meters):
    def edit(obj):
        T = d.T
        obj["WhiteWindowShading"]["to_world"] = (
            T.translate([0, -5.157, 0])
            @ T.scale([1, 1 + delta / 120, 1])
            @ T.translate([0, 5.157, 0])
        )
        for name in sum(groups, []):
            bs = obj[name]["bsdf"]["material"]
            key = "reflectance" if bs["type"] == "diffuse" else "diffuse_reflectance"
            val = bs[key]
            factor = g if g else (1.0 if name in groups[0] else 1.5)
            x = factor * (
                np.fromstring(val["values"], sep=",") if isinstance(val, dict) else val
            )
            assert np.max(x) <= 1, (name, np.max(x))
            bs[key] = d.sp(x) if isinstance(val, dict) else x

    return m.p.prepare(
        4, meters, suffix=f"out159{int(g * 10)}", customize=edit, source=m.source
    )


if __name__ == "__main__":
    b, z, down, _ = camera()
    import sys

    extra = "extra" in sys.argv
    rows = list(np.loadtxt(dest / "meter.csv", delimiter=",")[:48]) if extra else []
    for g in [0.0] if extra else gains:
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
                total = 0
                for j, (v, L) in enumerate(
                    zip(m.disk(m.position(day, h), 12), limb(12))
                ):
                    sun["irradiance.values"] = mi.Float(np.maximum(1e-16, beam * L))
                    sun["to_world"] = d.T.look_at(
                        origin=[0, 0, 0], target=(-v).tolist(), up=[0, 0, 1]
                    )
                    sun.update()
                    total += np.asarray(mi.render(sc, seed=15900 + j, spp=12))
                np.save(dest / f"{day}_{t}_{g}.npy", total / 12)
                print(day, t, g, flush=True)
            del sc, u, sun
        np.savetxt(dest / "meter.csv", rows, delimiter=",")
