from day169_render import setup, change, dest, exp, m, np, old, cases, d, limb
from day146 import aperture
from day148_compare import WEIGHTS, cv2, response, bgr, out

matrix = np.loadtxt(out / "camera.csv", delimiter=",")[:3]
gamma, scale, _ = np.loadtxt(out / "response.csv", delimiter=",")
n = 8192
L = limb(n)
uv = aperture(n)
rows = []
profiles = []
frames = []
for mm in [0, 10]:
    sc, _ = setup(0.08, True)
    change(sc, mm)
    for day, tick in cases:
        h = tick / 10
        w = m.position(day, h)
        q = m.disk(w, n)
        sp = m.source(day, h)[1]
        if old.W @ sp < 1.0e-7:
            sp = d.atmosphere(d.nm, w[2], 0)[0]
        y = sp * old.W / (old.W @ sp)
        grid = np.linspace(abs(q[:, 0]).min(), abs(q[:, 0]).max(), 16)
        T = np.array([m.trans(x) * y for x in grid])
        dark = L @ T.T
        pos = np.linspace(0, n - 1, n, dtype=int)
        g = (abs(q[:, 0]) - grid[0]) / (grid[-1] - grid[0]) * 15
        i = np.clip(g.astype(int), 0, 14)
        trans = dark[pos, i] * (1 - g + i) + dark[pos, i + 1] * (g - i)
        for eye, normal in zip(d.eyes, d.normals):
            j = 1 if normal[0] else 0

            def one(radius, dy=0, uniform=False):
                e = np.tile(eye, (n, 1))
                e[:, j] += uv[:, 0] * radius / 1000
                e[:, 2] += uv[:, 1] * radius / 1000
                e[:, 1] += dy / 1000
                v = m.visibility(sc, q, e.T.copy())
                t = (
                    np.interp(abs(q[:, 0]), grid, T.sum(1)) / ((1 + np.cos(m.R)) / 2)
                    if uniform
                    else trans
                )
                return np.mean(v * t * np.maximum(0, q @ normal))

            rows.append([mm, day, tick, one(8)])
        key = f"{day}_{tick}"
        xyz = cv2.GaussianBlur(
            np.load(dest / f"{key}_{mm}_1.npy") * WEIGHTS[:, 1].sum().astype("f"),
            (0, 0),
            4,
        )
        profiles.append(xyz[850:920, 490:790, 1].mean(0))
        frame = response(bgr(xyz) @ matrix, gamma, scale)
        assert cv2.imwrite(str(dest / f"{key}_{mm}.png"), frame)
np.savetxt(exp / "direct.csv", rows, delimiter=",")
np.savetxt(exp / "profiles.csv", profiles, delimiter=",")
(exp / "meter.csv").write_bytes((dest / "meter.csv").read_bytes())
for day, tick in cases[1:]:
    key = f"{day}_{tick}"
    imgs = [cv2.imread(str(dest.with_name("output161") / f"{key}_photo.png"))] + [
        cv2.imread(str(dest / f"{key}_{mm}.png")) for mm in [0, 10]
    ]
    frames.append(
        np.hstack(
            [cv2.resize(a, (480, 270), interpolation=cv2.INTER_AREA) for a in imgs]
        )
    )
cv2.imwrite(str(exp / "full.jpg"), np.vstack(frames))
