"""Vary only linear image blur on the transmitted leaf renders."""

from pathlib import Path
from day148_compare import cv2, np, out, bgr, response, WEIGHTS

base = Path(__file__).parent
src = base / "output160"
dst = base / "output161"
dst.mkdir(exist_ok=True)
exp = base.parent / "experiments/radiometry/161-blur"
matrix = np.loadtxt(out / "camera.csv", delimiter=",")[:3]
gamma, scale, _ = np.loadtxt(out / "response.csv", delimiter=",")
edges = np.loadtxt(src / "edges.csv", delimiter=",").reshape(4, 5, -1, 6)
rows = []
boards = []
for i, key in enumerate(["9_160", "17_158", "13_159", "11_160"]):
    real = cv2.imread(str(src / f"real_{key}.png"))
    raw = np.load(src / f"{key}_3.npy") * WEIGHTS[:, 1].sum().astype("f")
    x, y = edges[i, 0, :, 2:4].astype(int).T
    delta = np.arange(-48, 49)

    def measure(a):
        gray = cv2.GaussianBlur(
            cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype("f"), (0, 0), 4
        )
        roof = -cv2.Sobel(gray, cv2.CV_32F, 0, 1) / 8
        shadow = -cv2.Sobel(gray, cv2.CV_32F, 1, 0)[920:1040, 830:1200] / 8
        return roof[y[:, None] + delta, x[:, None]], shadow

    R, S = measure(real)
    assert np.array_equal(delta[R.argmax(1)], edges[i, 0, :, 4])
    frames = [real]
    for sigma in [2, 4, 6, 8, 12, 16]:
        img = response(bgr(cv2.GaussianBlur(raw, (0, 0), sigma)) @ matrix, gamma, scale)
        if sigma == 2:
            assert np.array_equal(img, cv2.imread(str(src / f"view_{key}_3.png")))
        assert img.shape == (1080, 1920, 3)
        A, B = measure(img)
        row = [edges[i, 0, 0, 0], sigma, cv2.absdiff(real, img).mean()]
        for a, r in [(A, R), (B, S)]:
            dx = abs(a.argmax(1) - r.argmax(1))
            row.extend(
                [
                    dx.mean(),
                    dx.max(),
                    np.mean(abs(a.max(1) - r.max(1))),
                    np.median(r.max(1)),
                    np.median(a.max(1)),
                    np.median(r.argmax(1)),
                    np.median(a.argmax(1)),
                ]
            )
        rows.append(row)
        frames.append(img)
    if i == 0:
        pick = 1 + np.argmin(np.array(rows)[:, 5])
        print("selected", rows[pick - 1])
    for j, name in [(0, "photo"), (1, "base"), (pick, "fit"), (6, "soft")]:
        assert cv2.imwrite(str(dst / f"{key}_{name}.png"), frames[j])
    if i:
        boards.append(
            np.hstack(
                [
                    cv2.resize(frames[j], (400, 225), interpolation=cv2.INTER_AREA)
                    for j in (0, 1, pick, 6)
                ]
            )
        )
np.savetxt(exp / "metrics.csv", rows, delimiter=",", fmt="%.9g")
cv2.imwrite(str(exp / "preview.jpg"), np.vstack(boards))
