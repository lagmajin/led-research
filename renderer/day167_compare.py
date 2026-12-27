from day167 import dest, cases, np
from day165 import means
from day148_compare import WEIGHTS, cv2, bgr, response, out

exp = dest.parents[1] / "experiments/radiometry/167-energy"
matrix = np.loadtxt(out / "camera.csv", delimiter=",")[:3]
gamma, scale, _ = np.loadtxt(out / "response.csv", delimiter=",")
rows = []
boards = []
strips = []
ref = np.loadtxt(exp.parent / "166-gloss/strip.csv", delimiter=",").reshape(4, 7, 15)
for day, t in cases:
    key = f"{day}_{t}"
    strips.append(ref[len(strips) // 7, 0])
    frames = [cv2.imread(str(dest.with_name("output161") / f"{key}_photo.png"))]
    for g in [0, 0.3, 0.08]:
        for power in [0, 1]:
            xyz = cv2.GaussianBlur(
                np.load(
                    (dest if g else dest.with_name("output166"))
                    / f"{key}_{g}_{power}.npy"
                )
                * WEIGHTS[:, 1].sum().astype("f"),
                (0, 0),
                4,
            )
            assert xyz.shape == (1080, 1920, 3) and np.isfinite(xyz).all()
            strips.append(
                xyz[850:920, 490:790, 1].reshape(70, 15, 20).mean((0, 2), dtype=float)
                / WEIGHTS[:, 1].sum().astype("f")
            )
            rows.append([day, t, g, power, *means(xyz[:, :, 1])[544]])
            if not power:
                sky = xyz
        for tag, a in [("sky", sky), ("sun", xyz - sky), ("full", xyz)]:
            frame = response(bgr(a) @ matrix, gamma, scale)
            assert cv2.imwrite(str(dest / f"{key}_{g}_{tag}.png"), frame)
        frames.append(frame)
    if day != 9:
        boards.append(
            np.hstack(
                [
                    cv2.resize(f, (400, 225), interpolation=cv2.INTER_AREA)
                    for f in frames
                ]
            )
        )
cv2.imwrite(str(exp / "comparison.jpg"), np.vstack(boards))
np.savetxt(exp / "regions.csv", rows, delimiter=",")
np.savetxt(exp / "strip.csv", strips, delimiter=",")
np.savetxt(
    exp / "meter.csv",
    np.vstack(
        [
            np.loadtxt(exp.parent / "166-gloss/meter.csv", delimiter=",")[:16],
            np.loadtxt(dest / "meter.csv", delimiter=","),
        ]
    ),
    delimiter=",",
)
