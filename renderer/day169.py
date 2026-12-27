"""Connect the first visible tabletop to the finite sun through two thin panes."""

from day167 import mi, d, np, m, old, camera, cases, limb, setup, dest as prev
import drjit as dr
from day148_compare import WEIGHTS, cv2
from day144_direct import trans

dst = prev.with_name("output169")
dst.mkdir(exist_ok=True)
exp = prev.parents[1] / "experiments/radiometry/169-path"
sc, _ = setup(0.08, False)
b, z, down, _ = camera()
sensor = sc.sensors()[0]
par = mi.traverse(sensor)
par["to_world"] = mi.Transform4f(
    d.T.look_at(origin=b[:3].tolist(), target=(b[:3] + z).tolist(), up=(-down).tolist())
)
par["x_fov"] = 110.0
par.update()
objects = {o.id(): o for o in sc.shapes()}
y, x = np.indices((1080, 1920))
ray, _ = sensor.sample_ray(
    0,
    0.5,
    mi.Point2f(np.float32([(x.ravel() + 0.5) / 1920, (y.ravel() + 0.5) / 1080])),
    mi.Point2f(0.5),
)
hit = sc.ray_intersect(ray)
idx = dr.compress((hit.shape == objects["GreyTableTop"]) & (hit.n.z > 0.99))
si = dr.gather(mi.SurfaceInteraction3f, hit, idx)
si.wavelengths = mi.Spectrum(550)
bs = objects["GreyTableTop"].bsdf()
dif = mi.BSDFContext()
dif.type_mask = +mi.BSDFFlags.DiffuseReflection
gloss = mi.BSDFContext()
gloss.type_mask = +mi.BSDFFlags.GlossyReflection
_, s, r = np.loadtxt(exp.parent / "167-energy/params0.08.csv", delimiter=",").T
indices = np.asarray(idx)
mask = np.zeros((1080, 1920), bool)
mask.flat[indices] = True
print(len(indices), mask[780:990, 490:790].mean(), flush=True)


def trace(day, t, n):
    beam = m.source(day, t / 10)[1]
    acc = [mi.Float(0) for _ in range(8)]
    for j, (v, L) in enumerate(zip(m.disk(m.position(day, t / 10), n), limb(n))):
        direction = mi.Vector3f(v)
        wo = si.to_local(direction)
        rd = bs.eval(dif, si, wo)[0]
        rs = bs.eval(gloss, si, wo)[0]
        if not j:
            assert dr.allclose(rd + rs, bs.eval(mi.BSDFContext(), si, wo)[0], rtol=1e-5)
            if n == 12:
                for k in [0, 70, 270, 400]:
                    si.wavelengths = mi.Spectrum(380 + k)
                    assert dr.allclose(
                        bs.eval(mi.BSDFContext(), si, wo)[0],
                        rd * float(r[k] / r[170]) + rs * float(s[k] / s[170]),
                        rtol=2e-5,
                        atol=1e-6,
                    )
                si.wavelengths = mi.Spectrum(550)
            print(day, n, dr.mean(rd), dr.mean(rs), flush=True)
        light = beam * L * trans(abs(v[0])) * old.W / n
        D = rd * float(light @ r / r[170])
        G = rs * float(light @ s / s[170])
        ray = si.spawn_ray(direction)
        valid = mi.Bool(True)
        frame = shade = mi.Bool(False)
        for pane in ["pane1", "pane0"]:
            h = sc.ray_intersect(ray, active=valid)
            frame = frame | (valid & (h.shape == objects["WhiteWindowFrame"]))
            shade = shade | (valid & (h.shape == objects["WhiteWindowShading"]))
            valid = valid & (h.shape == objects[pane])
            ray = h.spawn_ray(direction)
        visible = valid & ~sc.ray_test(ray, active=valid)
        values = [
            mi.Float(valid) / n,
            mi.Float(visible) / n,
            D,
            G,
            dr.select(visible, D, 0),
            dr.select(visible, G, 0),
            mi.Float(frame) / n,
            mi.Float(shade) / n,
        ]
        acc = [a + b for a, b in zip(acc, values)]
        dr.eval(*acc)
    raw = np.zeros((8, 1080, 1920), "f")
    raw.reshape(8, -1)[:, indices] = np.array([np.asarray(a) for a in acc])
    return raw


if __name__ == "__main__":
    rows = []

    boards = []
    for day, t in cases:
        key = f"{day}_{t}"
        frames = []
        for n in [12, 48]:
            raw = trace(day, t, n)
            data = [cv2.GaussianBlur(a, (0, 0), 4) for a in raw]
            if n == 12:
                for p in [0, 1]:
                    y = np.load(prev / f"{key}_0.08_{p}.npy")[:, :, 1] * WEIGHTS[
                        :, 1
                    ].sum().astype("f")
                    data.append(cv2.GaussianBlur(y, (0, 0), 4))
            for a in data:
                for y in [780, 850, 920]:
                    rows.append(a[y : y + 70, 490:790].mean(0, dtype=float))
        np.savetxt(
            dst / f"{key}_wide.csv",
            np.array([a[850:920, 300:790].mean(0) for a in data]),
            delimiter=",",
        )
        for name, a in zip(
            [
                "panes",
                "visible",
                "free_diff",
                "free_spec",
                "diff",
                "spec",
                "frame",
                "shade",
            ],
            data,
        ):
            frame = np.uint8(
                255
                * np.clip(
                    a
                    / (1 if name in ["panes", "visible", "frame", "shade"] else 18000),
                    0,
                    1,
                )
                ** 0.45
            )
            assert cv2.imwrite(str(dst / f"{key}_{name}.png"), frame)
            if name in ["visible", "free_spec", "diff", "spec"]:
                frames.append(
                    cv2.resize(
                        frame[700:1080, 180:1080],
                        (450, 190),
                        interpolation=cv2.INTER_AREA,
                    )
                )
        if day != 9:
            boards.append(np.hstack(frames))
        np.savetxt(exp / "paths.csv", rows, delimiter=",", fmt="%.9g")
    cv2.imwrite(str(exp / "comparison.jpg"), np.vstack(boards))

    np.savetxt(
        exp / "wide.csv",
        np.vstack(
            [np.loadtxt(dst / f"{day}_{t}_wide.csv", delimiter=",") for day, t in cases]
        ),
        delimiter=",",
        fmt="%.9g",
    )
