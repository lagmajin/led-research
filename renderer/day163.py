from day160 import setup, camera, mi, d, np, m, limb, dest
from day148_compare import cv2, out, bgr, response, WEIGHTS

dst = dest.with_name("output163")
dst.mkdir(exist_ok=True)
b, z, down, _ = camera()
sc, u = setup(3, False)
par = mi.traverse(sc.sensors()[0])
par["to_world"] = mi.Transform4f(
    d.T.look_at(origin=b[:3].tolist(), target=(b[:3] + z).tolist(), up=(-down).tolist())
)
par["x_fov"] = 110.0
par.update()

from day148_compare import roi

exp = dest.parents[1] / "experiments/radiometry/163-closure"
file = next((m.old.prev.root / "Measurements/SkyIrradiance/Raw_csv-txt").glob("DL_NL*"))
data = {
    s[:16]: list(map(float, s.split(",")[1:5]))
    for s in file.read_text(encoding="utf-8-sig").splitlines()[1:]
    if "/03/2020 1" in s and s[11:13] in ["15", "16"]
}
rows = []
for day, h in np.loadtxt(exp.parent / "145-disk/audit.csv", delimiter=",")[::3, :2]:
    day = int(day)
    dew = m.old.record("DewPointTemperature", day, h)[0]
    for k in (0, 1):
        n = round(h * 60) + k
        dni, dhi, proj, ghi = data[f"{day:02}/03/2020 {n // 60:02}:{n % 60:02}"]
        mu = m.position(day, n / 60)[2]
        rec = max(0, (ghi - dhi) / mu)
        rows.append(
            [day, h, k, dni, dhi, proj, ghi, mu, rec, *m.old.perez(mu, dhi, rec, dew)]
        )
np.savetxt(exp / "weather.csv", rows, delimiter=",")
real = cv2.imread(str(dest.with_name("output161") / "11_160_photo.png"))
frames = [real]
scores = []
for row in rows:
    if row[:2] != [11, 16]:
        continue
    u(16, 11)
    sun = mi.traverse(next(e for e in sc.emitters() if e.id() == "sun"))
    sky = mi.traverse(next(e for e in sc.emitters() if e.id() == "sky").nested)
    A, B = m.minutes(11, 16)[3:5].T
    sky["radiance.values"] = sky["radiance.values"] * float(row[-2] / A[0])
    sky.update()
    beam = m.source(11, 16)[1] * row[-1] / B[0]
    total = 0
    for j, (v, L) in enumerate(zip(m.disk(m.position(11, 16), 12), limb(12))):
        sun["irradiance.values"] = mi.Float(np.maximum(1e-16, beam * L))
        sun["to_world"] = d.T.look_at(
            origin=[0, 0, 0], target=(-v).tolist(), up=[0, 0, 1]
        )
        sun.update()
        total += np.asarray(mi.render(sc, seed=15900 + j, spp=12))
    matrix = np.loadtxt(out / "camera.csv", delimiter=",")[:3]
    gamma, scale, _ = np.loadtxt(out / "response.csv", delimiter=",")
    xyz = total / 12 * WEIGHTS[:, 1].sum().astype("f")
    img = response(bgr(cv2.GaussianBlur(xyz, (0, 0), 4)) @ matrix, gamma, scale)
    assert img.shape == (1080, 1920, 3) and np.isfinite(xyz).all()

    linear = bgr(cv2.GaussianBlur(xyz, (0, 0), 4)) @ matrix
    g = np.median(
        np.log2((roi(real, 3) + 0.5) / scale) / gamma
        - np.log2(np.maximum(roi(linear, 3), 1e-8))
    )
    for ev in [0, g]:
        frame = response(linear * 2**ev, gamma, scale)
        assert cv2.imwrite(str(dst / f"{len(frames)}.png"), frame)
        diff = cv2.absdiff(frame, real)
        scores.append(
            [row[2], ev, diff.mean(), *[roi(diff, j).mean() for j in range(5)]]
        )
        frames.append(frame)
np.savetxt(exp / "rgb.csv", scores, delimiter=",")
cv2.imwrite(
    str(exp / "comparison.jpg"),
    np.hstack(
        [cv2.resize(a, (320, 180), interpolation=cv2.INTER_AREA) for a in frames]
    ),
)
