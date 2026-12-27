"""Hold the camera and spectral source fixed while varying outdoor diffuse albedos."""

from day158 import groups, delta, mi, d, np, m, old, dest as prior
from day147_camera import camera
from day146 import limb
from day148_fetch import cases

dest = prior.with_name("output160")
dest.mkdir(exist_ok=True)
import leaf160

gains = [1, 2, 3, 4]


def setup(g, meters):
    def edit(obj):
        T = d.T
        obj["WhiteWindowShading"]["to_world"] = (
            T.translate([0, -5.157, 0])
            @ T.scale([1, 1 + delta / 120, 1])
            @ T.translate([0, 5.157, 0])
        )
        if g in [2, 4]:
            for name in ["pane0", "pane1"]:
                obj[name]["bsdf"]["specular_reflectance"] = 0.0
        if g in [3, 4]:
            for name in groups[2][1:]:
                rho = obj[name]["bsdf"]["material"]["reflectance"]
                assert 1.5 * np.fromstring(rho["values"], sep=",").max() < 1
                obj[name]["bsdf"] = dict(type="leaf160", rho=rho)

    return m.p.prepare(
        4, meters, suffix=f"out160{int(g * 10)}", customize=edit, source=m.source
    )


if __name__ == "__main__":
    b, z, down, _ = camera()
    rows = []
    for g in gains:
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
