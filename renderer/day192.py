from day141 import root, solar, np, cv2
from pathlib import Path

out = Path(__file__).resolve().parents[1] / "experiments/radiometry/192-contrast"
a = np.loadtxt(out.parent / "190-yaw/d0.csv", delimiter=",").reshape(-1, 3, 4)
center = [468, 350] + np.median(
    np.loadtxt(out.parent / "184-track/meter.csv", delimiter=",")[:, 3:5], axis=0
)
rows = []
for day, h in a[:, 0, :2]:

    def delta(f):
        i, j, k = map(int, f.name.split("_")[4][:8].split("-"))
        return abs(i * 3600 + j * 60 + k - h * 3600)

    file = min(root.rglob(f"DL_NL_Sky_2003{int(day):02}*.hdr"), key=delta)
    assert delta(file) <= 5
    s = solar(h, date=f"2020-03-{int(day):02}")
    phi = np.arctan2(s[1], s[0]) - np.deg2rad(69)
    x, y = np.rint(
        center + 360 * np.sqrt(1 - s[2]) * np.array([np.cos(phi), np.sin(phi)])
    ).astype(int)
    img = cv2.imread(str(file), -1)
    yy, xx = np.ogrid[
        max(y - 40, 0) : min(y + 41, len(img)),
        max(x - 40, 0) : min(x + 41, img.shape[1]),
    ]
    z = img[yy, xx] @ np.array([0.0722, 0.7152, 0.2126])
    r = np.hypot(xx - x, yy - y)
    if __import__("os").getenv("VERIFY_FULL"):
        assert img.shape[:2] == (676, 901)
        full = img @ np.array([0.0722, 0.7152, 0.2126])
        np.testing.assert_allclose(z, full[yy, xx], rtol=1e-14, atol=0)
    ring = z[(r >= 24) & (r <= 40) & (z > 0)]
    rows.append(
        [
            day,
            h,
            delta(file),
            int("XXX" in file.name),
            x,
            y,
            np.median(ring),
            *[z[r < k].max() for k in [8, 16, 24]],
            np.percentile(z[r < 16], 95),
        ]
    )
np.savetxt(out / "contrast.csv", rows, delimiter=",")
