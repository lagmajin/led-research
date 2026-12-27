from pathlib import Path
import numpy as np

out = Path(__file__).resolve().parents[1] / "experiments/radiometry/194-history"
keys = np.loadtxt(out.parent / "190-yaw/d0.csv", delimiter=",").reshape(-1, 3, 4)[
    :, 0, :2
]
from day140_fetch import root

raw = {
    r[:16]: list(map(float, r.split(",")[1:3]))
    for r in next(root.glob("Data/Measurements/SkyIrradiance/Raw_csv-txt/DL_NL*.csv"))
    .read_text()
    .splitlines()[1:]
}
weather = []

for day, h in keys:
    for lag in range(-6, 1):
        t = round(h * 60) + lag
        weather.append(
            [day, h, lag, *raw[f"{int(day):02}/03/2020 {t // 60:02}:{t % 60:02}"]]
        )
np.savetxt(out / "history.csv", weather, delimiter=",")
