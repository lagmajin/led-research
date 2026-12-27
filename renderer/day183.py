from day141 import root, solar, cv2, np
from pathlib import Path

out = Path(__file__).resolve().parents[1] / "experiments/radiometry/183-center"
keys = np.loadtxt(out.parent / "173-direction/minutes.csv", delimiter=",")[:, :2]
idx = np.loadtxt(out.parent / "181-acceptance/meter.csv", delimiter=",")[::4, 0].astype(
    int
)
rows = []
for j in idx:
    day, h = keys[j]

    def lag(f):
        u, v, w = map(int, f.stem.split("_")[4].split("-"))
        return round(u * 3600 + v * 60 + w - h * 3600)

    file = min(
        root.rglob(f"DL_NL_Sky_2003{int(day):02}*.hdr"), key=lambda f: abs(lag(f))
    )
    raw = cv2.imread(str(file), -1) @ np.array([0.0722, 0.7152, 0.2126])
    s = solar(h + lag(file) / 3600, date=f"2020-03-{int(day):02}")
    phi = np.arctan2(s[1], s[0]) - np.radians(69)
    pred = 360 * np.sqrt(1 - s[2]) * np.array([np.cos(phi), np.sin(phi)]) + [468, 350]
    y, x = np.indices(raw.shape)
    near = np.hypot(x - pred[0], y - pred[1]) < 45
    peak = raw[near].max()
    pts = []
    for cut in [0.8, 0.95, 0.99]:
        mask = near & (raw >= cut * peak)
        pts.extend([x[mask].mean(), y[mask].mean(), mask.sum()])
    for radius in [30, 60]:
        near = np.hypot(x - pred[0], y - pred[1]) < radius
        for cut in [0.8, 0.95]:
            mask = near & (raw >= cut * raw[near].max())
            pts.extend([x[mask].mean(), y[mask].mean(), mask.sum()])
    rows.append([j, day, h, lag(file), *s, *pred, peak / np.median(raw[raw > 0]), *pts])
np.savetxt(out / "spots.csv", rows, delimiter=",")
