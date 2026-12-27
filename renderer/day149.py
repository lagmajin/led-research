from day148_render import camera, d, mi, r, setup, np, out
from day148_compare import cv2, bgr, response, smooth, WEIGHTS
import runpy

dest = out.with_name("output149")
dest.mkdir(exist_ok=True)
audit = runpy.run_path(
    str(out.parents[1] / "experiments/radiometry/149-witness/check.py")
)
b, z, down, _ = camera()
sc, u = setup()
par = mi.traverse(sc.sensors()[0])
par["to_world"] = mi.Transform4f(
    d.T.look_at(origin=b[:3].tolist(), target=(b[:3] + z).tolist(), up=(-down).tolist())
)
par["x_fov"] = 110.0
par.update()
sun = mi.traverse(next(e for e in sc.emitters() if e.id() == "sun"))
gamma, scale, _ = np.loadtxt(out / "response.csv", delimiter=",")
mat = np.loadtxt(out / "camera.csv", delimiter=",")[:3]
rows = []
metrics = []
for day, h in [(11, 160), (17, 158), (13, 159)]:
    key = f"{day}_{h}"
    (i,) = np.flatnonzero((audit["day"] == day) & (audit["h"] == h / 10))
    q = float(audit["beam"][i, 0] / audit["D"][i, 0])
    u(h / 10, day)
    sun["irradiance.values"] = mi.Float(np.full(401, 1e-16))
    sun.update()
    skyfile = dest / f"sky_{key}.npy"
    if not skyfile.exists():
        sky = (
            sum(np.array(mi.render(sc, seed=14500 + j, spp=12)) for j in range(48)) / 48
        )
        np.save(skyfile, sky)
    sky = np.load(skyfile)
    base = np.load(out / f"ggx_{key}.npy")

    def display(x):
        return response(
            bgr(smooth(x * WEIGHTS[:, 1].sum().astype("f"))) @ mat, gamma, scale
        )

    ref, old = [cv2.imread(str(out / f"{name}_{key}.png")) for name in ["ref", "coat"]]
    assert np.array_equal(display(base), old)
    x = sky + q * (base - sky)
    new = display(x)
    assert new.shape == (1080, 1920, 3) and np.isfinite(x).all()
    cv2.imwrite(str(dest / f"beam_{key}.png"), new)
    rows.append(
        cv2.resize(
            np.hstack([ref, old, new]), (1440, 270), interpolation=cv2.INTER_AREA
        )
    )
    metrics.append(
        [
            day,
            h,
            q,
            *[np.abs(ref.astype(float) - img).mean() for img in [old, new]],
            (x[:, :, 1] < 0).mean(),
        ]
    )
    print(metrics[-1], flush=True)
    np.savetxt(dest / "scores.csv", metrics, delimiter=",")
    cv2.imwrite(str(dest / "comparison.jpg"), np.vstack(rows))

from day148_compare import roi

for row in metrics:
    key = f"{row[0]}_{row[1]}"
    sky = np.load(dest / f"sky_{key}.npy")
    x = sky + row[2] * (np.load(out / f"ggx_{key}.npy") - sky)
    y = smooth(x * WEIGHTS[:, 1].sum().astype("f"))[:, :, 1]
    row.append(np.median(roi(y, 1)) / np.median(roi(y, 0)))
np.savetxt(dest / "scores.csv", metrics, delimiter=",")
