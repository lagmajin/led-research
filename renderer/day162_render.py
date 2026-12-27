from day160 import setup, camera, mi, d, np, m, limb, dest
from day148_compare import cv2, out, bgr, response, WEIGHTS

dst = dest.with_name("output162")
dst.mkdir(exist_ok=True)
b, z, down, _ = camera()
sc, u = setup(3, False)
par = mi.traverse(sc.sensors()[0])
par["to_world"] = mi.Transform4f(
    d.T.look_at(origin=b[:3].tolist(), target=(b[:3] + z).tolist(), up=(-down).tolist())
)
par["x_fov"] = 110.0
par.update()
u(16, 11)
sun = mi.traverse(next(e for e in sc.emitters() if e.id() == "sun"))
sky = mi.traverse(next(e for e in sc.emitters() if e.id() == "sky").nested)
A, B = m.minutes(11, 16)[3:5].T
sky["radiance.values"] = sky["radiance.values"] * float(A[1] / A[0])
sky.update()
beam = m.source(11, 16)[1] * B[1] / B[0]
total = 0
for j, (v, L) in enumerate(zip(m.disk(m.position(11, 16), 12), limb(12))):
    sun["irradiance.values"] = mi.Float(np.maximum(1e-16, beam * L))
    sun["to_world"] = d.T.look_at(origin=[0, 0, 0], target=(-v).tolist(), up=[0, 0, 1])
    sun.update()
    total += np.asarray(mi.render(sc, seed=15900 + j, spp=12))
matrix = np.loadtxt(out / "camera.csv", delimiter=",")[:3]
gamma, scale, _ = np.loadtxt(out / "response.csv", delimiter=",")
xyz = total / 12 * WEIGHTS[:, 1].sum().astype("f")
img = response(bgr(cv2.GaussianBlur(xyz, (0, 0), 4)) @ matrix, gamma, scale)
assert img.shape == (1080, 1920, 3) and np.isfinite(xyz).all()
assert cv2.imwrite(str(dst / "lag.png"), img)
frames = [
    cv2.imread(str(dest.with_name("output161") / f"11_160_{k}.png"))
    for k in ("photo", "fit")
] + [img]
exp = dest.parents[1] / "experiments/radiometry/162-sky"
cv2.imwrite(
    str(exp / "comparison.jpg"),
    np.hstack(
        [cv2.resize(a, (512, 288), interpolation=cv2.INTER_AREA) for a in frames]
    ),
)
np.savetxt(
    exp / "rgb.csv",
    [cv2.absdiff(frames[0], a).mean(2).mean(1) for a in frames[1:]],
    delimiter=",",
)
