"""Compare FHD mixed-light water noise at approximately matching render time."""

from pathlib import Path
import numpy as np, json

root = Path(__file__).resolve().parent
dest = root.parent / "experiments/simulation/110-mixed-wavelength/timed.json"
mask = np.load(root / "output110-mask/water.npy")
coeff = np.array([0.2126729, 0.7151522, 0.0721750], dtype=np.float64)
cases = {}
for method in ("baseline", "broad"):
    p = root / f"output110-mixed-{method}-time"
    prof = json.loads((p / "profile.json").read_text(encoding="utf8"))
    assert (
        prof["mix110"] == "mixed"
        and prof["sampling110"] == method
        and prof["passes"] == 8
    )
    a = np.stack(
        [np.load(p / f"pass-{i}.npy")[mask] @ coeff for i in range(15001, 15009)]
    )
    gram = a @ a.T / a.shape[1]
    se = a.std(0, ddof=1) / np.sqrt(8)
    cases[method] = {
        "spp": int(prof["spp"] * 8),
        "seconds": sum(prof["render_s"]),
        "mean": float(a.mean()),
        "pass_means": a.mean(1).tolist(),
        "gram": gram.tolist(),
        "stderr_p95": float(np.quantile(se, 0.95)),
    }
dest.write_bytes(
    (
        json.dumps({"water_pixels": int(mask.sum()), "cases": cases}, indent=2) + "\n"
    ).encode()
)
print("wrote", dest)
