from day141 import solar, np
from pathlib import Path

out = Path(__file__).resolve().parents[1] / "experiments/radiometry/202-cone"
a = np.loadtxt(out.parent / "190-yaw/d0.csv", delimiter=",").reshape(-1, 3, 4)
np.savetxt(
    out / "sun.csv",
    [[d, h, *solar(h, date=f"2020-03-{int(d):02}")] for d, h in a[:, 0, :2]],
    delimiter=",",
)
