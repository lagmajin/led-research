from day141 import root, solar, cv2, np
from pathlib import Path

out = Path(__file__).resolve().parents[1] / "experiments/radiometry/184-track"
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
    for cut in [0.6, 0.8, 0.95]:
        n, labels, stats, centers = cv2.connectedComponentsWithStats(
            (raw >= cut * raw.max()).astype(np.uint8)
        )
        for k in np.argsort(-stats[1:, 4])[:6] + 1:
            rows.append(
                [j, cut, *centers[k], stats[k, 4], raw[labels == k].max() / raw.max()]
            )
np.savetxt(out / "peaks.csv", rows, delimiter=",")
