from day141 import root, cv2, np
from pathlib import Path

out = Path(__file__).resolve().parents[1] / "experiments/radiometry/186-rim"
keys = np.loadtxt(out.parent / "173-direction/minutes.csv", delimiter=",")[:, :2]
skip = np.loadtxt(out.parent / "183-center/spots.csv", delimiter=",")[:, 0]
phi = np.radians(np.arange(115, 166))[:, None]
r = np.arange(300, 391)
rows = []
for i, (day, h) in enumerate(keys):
    if i in skip:
        continue

    def lag(f):
        u, v, w = map(int, f.stem.split("_")[4].split("-"))
        return abs(u * 3600 + v * 60 + w - h * 3600)

    file = min(root.rglob(f"DL_NL_Sky_2003{int(day):02}*.hdr"), key=lag)
    raw = cv2.imread(str(file), -1) @ np.array([0.0722, 0.7152, 0.2126])
    a = cv2.remap(
        raw,
        (468 + r * np.cos(phi)).astype("f"),
        (350 + r * np.sin(phi)).astype("f"),
        cv2.INTER_LINEAR,
    )
    rows.append(a / np.median(a[:, :20]))
np.savetxt(out / "profiles.csv", np.median(rows, axis=0), delimiter=",")
np.savetxt(
    out / "folds.csv",
    np.stack(
        [
            np.median(
                np.array(rows)[keys[~np.isin(np.arange(len(keys)), skip), 0] != d],
                axis=0,
            )
            for d in [3, 9, 11, 13, 17]
        ]
    ).reshape(-1, len(r)),
    delimiter=",",
    fmt="%.8g",
)
print(np.median(rows, axis=0)[15:36:5, 20::3].round(2))
