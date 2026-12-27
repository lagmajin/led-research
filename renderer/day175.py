"""Sun-cap concentration from the unmasked sky, using experiment 141 projection."""

from day141 import root, solar, cv2, np
from pathlib import Path

p = Path(__file__).parent.parent / "experiments/radiometry"
a = np.loadtxt(p / "145-disk/audit.csv", delimiter=",")[::3]
y, x = np.indices((676, 901))
phi = np.arctan2(y - 350, x - 468) + np.radians(69)
mu = 1 - ((x - 468) ** 2 + (y - 350) ** 2) / 360**2
t = np.sqrt(np.maximum(0, 1 - mu**2))
rows = []
for day, h in np.loadtxt(p / "173-direction/minutes.csv", delimiter=",")[:, :2]:

    def lag(f):
        u, v, w = map(int, f.stem.split("_")[4].split("-"))
        return round(u * 3600 + v * 60 + w - h * 3600)

    f = min(root.rglob(f"DL_NL_Sky_2003{int(day):02}*.hdr"), key=lambda f: abs(lag(f)))
    raw = cv2.imread(str(f), -1) @ np.array([0.0722, 0.7152, 0.2126])
    s = solar(h, date=f"2020-03-{int(day):02}")
    dot = t * (np.cos(phi) * s[0] + np.sin(phi) * s[1]) + mu * s[2]
    ok = (mu > 0) & (raw > 0)
    cap = ok & (dot > np.cos(np.radians(8)))
    ratio = raw[cap].sum() / (raw[ok & ~cap] * mu[ok & ~cap]).sum()
    rows.append(
        [
            day,
            h,
            lag(f),
            ratio,
            raw[cap].max() / np.median(raw[ok]),
            *[
                raw[ok & (dot > np.cos(np.radians(r)))].sum() / raw[cap].sum()
                for r in (1, 2, 4)
            ],
            raw[cap].max() / np.median(raw[cap]),
            np.mean(raw[cap] > 0.9 * raw[cap].max()),
        ]
    )
np.savetxt(p / "175-core/sky.csv", rows, delimiter=",", fmt="%.10g")
