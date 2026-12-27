from day160 import setup, camera, mi, d, np, m, limb, dest
from day148_compare import cv2, WEIGHTS

dst = dest.with_name("output164")
dst.mkdir(exist_ok=True)
b, z, down, _ = camera()
sc, u = setup(3, False)
par = mi.traverse(sc.sensors()[0])
par["to_world"] = mi.Transform4f(
    d.T.look_at(origin=b[:3].tolist(), target=(b[:3] + z).tolist(), up=(-down).tolist())
)
par["x_fov"] = 110.0
par.update()


for day, t in [(9, 160), (17, 158), (13, 159), (11, 160)]:
    h = t / 10
    key = f"{day}_{t}"
    u(h, day)
    sun = mi.traverse(next(e for e in sc.emitters() if e.id() == "sun"))
    sky = mi.traverse(next(e for e in sc.emitters() if e.id() == "sky").nested)
    A, B = m.minutes(day, h)[3:5].T
    sky["radiance.values"] = sky["radiance.values"] * float(A[1] / A[0])
    sky.update()
    beam = m.source(day, h)[1] * B[1] / B[0]
    total = 0
    for j, (v, L) in enumerate(zip(m.disk(m.position(day, h), 12), limb(12))):
        sun["irradiance.values"] = mi.Float(np.maximum(1e-16, beam * L))
        sun["to_world"] = d.T.look_at(
            origin=[0, 0, 0], target=(-v).tolist(), up=[0, 0, 1]
        )
        sun.update()
        total += np.asarray(mi.render(sc, seed=15900 + j, spp=12))

    pair = [np.load(dest / f"{key}_3.npy"), total / 12]
    pair = np.array(
        [cv2.GaussianBlur(a * WEIGHTS[:, 1].sum().astype("f"), (0, 0), 4) for a in pair]
    )
    assert pair.shape == (2, 1080, 1920, 3) and np.isfinite(pair).all()
    np.save(dst / f"{key}.npy", pair)
