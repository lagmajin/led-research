"""NumPy-only checks on the model, PDF extraction and archived rendering probes."""

import numpy as np
import json
from pathlib import Path

here = Path(__file__).resolve().parent


def spectrum():
    x, y, p10, p50, p90 = np.loadtxt(here / "black131.csv", delimiter=",").T
    assert np.array_equal(x, np.arange(360, 741, 5)) and np.all((p10 <= p50) & (p50 <= p90))
    print(
        "path median rms 410-740, below floor",
        np.sqrt(np.mean((y[10:] - p50[10:]) ** 2)),
        (y < 0.005).sum(),
    )
    mu = -np.log(np.clip(y, 0.005, 1.0)) * 0.18 / 0.010
    print("nm T mu (1/m) T(20mm) min p10/p90")
    for w in [360, 410, 460, 510, 550, 560, 610, 660, 710, 740]:
        i = int((w - 360) / 5)
        print(w, *(f"{v:.6f}" for v in (y[i], mu[i], np.exp(-mu[i] * 0.02), p10[i], p90[i])))
    assert np.allclose(np.exp(-0.01 * mu / 0.18), np.maximum(y, 0.005))
    print("GGX D peak ratio", (0.021**2) / (0.014 * 0.0315), "anisotropy", 0.0315 / 0.014)


def direction():
    # Horizontal separation and depth ranges conservatively spanning the interior.
    rho = np.linspace(0.21, 0.32, 1201)
    depth = np.linspace(0, 0.045, 80)[:, None]
    h = 0.29612216353416443 - 0.05634327469462699
    u = rho
    for i in range(4):
        slope = u / np.sqrt(1.333**2 * h * h + (1.333**2 - 1.0) * u * u)
        u = rho - depth * slope
    dx = u - h * 1.333 * slope / np.sqrt(1 - (1.333**2 - 1.0) * slope * slope)
    q = 0.045 / (1.333 * h)
    print(
        "contraction bound, max horizontal miss um, cone half-angles deg",
        q,
        np.max(abs(dx)) * 1e6,
        np.degrees(np.arccos([0.99955, 0.982])),
    )
    assert q < 0.15 and np.max(abs(dx)) < 0.0001


def cone():
    # Exact integral of cos(theta)/pi over a narrow internal cone. Outside the
    # target the scene still has a small uniform background.
    c = 0.9998
    truth = 1 - c * c + 0.00015
    for mix in (0.0, 0.32, 1.0):
        rng = np.random.default_rng(131)
        select, u = rng.random((2, 2000000))
        z = np.where(select < mix, 1 - u * np.where(select < 0.78 * mix, 0.00045, 0.018), np.sqrt(u))
        # Integrate azimuth out of both densities.
        q = 0.78 * (z >= 0.99955) / 0.00045 + 0.22 * (z >= 0.982) / 0.018
        pdf = mix * q + (1 - mix) * 2 * z
        a = 2 * z * ((z >= c) + 0.00015) / pdf
        se = a.std(ddof=1) / np.sqrt(a.size)
        print("cone mix, truth, estimate, se, variance", mix, truth, a.mean(), se, a.var())
        if mix == 1:
            assert abs(a.mean() - truth) > 100 * se
        else:
            assert abs(a.mean() - truth) < 5 * se


def render(d):
    print("route mix, closure, label, mean, split, P99, peak x1e6")
    for i, g in enumerate(d["routes"]):
        assert g["closure"] < 1e-5
        for k, v in g["types"].items():
            print(
                i,
                "%.3g" % g["closure"],
                k,
                *(f"{1e6 * v[j]:.5f}" for j in ("mean", "split", "tail", "peak")),
            )
    for i, v in enumerate(d["pilot"]):
        print(
            "pilot",
            i,
            round(v["seconds"], 3),
            *(f"{1e6 * v['tea'][j]:.5f}" for j in ("mean", "split", "tail", "peak")),
        )
    for group in ["race", "local"]:
        if group not in d:
            continue
        cases = list(d[group].values())
        assert cases[0]["seed"] == cases[1]["seed"] and cases[0]["budget"] == cases[1]["budget"]
        for c in cases:
            t = sum(c["seconds"])
            assert len(c["seconds"]) == c["blocks"] and t < c["budget"] <= t + c["rejected"]
            print(
                group,
                "spp, seconds, next block",
                c["blocks"] * c["spp"],
                round(t, 4),
                round(c["rejected"], 4),
            )
            for key in ("tea", "metal", "pot"):
                if key in c:
                    v = c[key]
                    print(
                        key,
                        "Y and split med/mean/p99/peak x1e6",
                        *(f"{v[k] * 1e6:.5f}" for k in ("mean", "med", "split", "tail", "peak")),
                    )
            if "photo_mae" in c:
                print(
                    "post whole and tea code split", round(c["photo_mae"], 4), round(c["photo_tea"], 4)
                )
        a, b = [c["tea"] for c in cases]
        n = min(len(a["means"]), len(b["means"]))
        z = (np.array(b["means"][:n]) - a["means"][:n]) * 1e6
        print("paired Y delta and SE x1e6", n, z.mean(), z.std(ddof=1) / np.sqrt(n))
        print("change split and p99 %", *(round(100 * (b[k] / a[k] - 1), 4) for k in ("split", "tail")))
        for key in ("splits", "tails"):
            x, y = [np.array(c[key]) for c in cases]
            print(
                "common spp",
                cases[0]["matched"] * cases[0]["spp"],
                key,
                "median x1e6, change percent p5/50/95",
                np.median(x) * 1e6,
                np.median(y) * 1e6,
                np.percentile(100 * (y / x - 1), [5, 50, 95]),
            )
        assert np.all(np.isfinite(z)) and n >= 4
    if "full" in d:
        a, b = d["full"].values()
        for v in (a, b):
            print(
                "full, crop, seconds, Y x1e6, median, split, tail, peak, photo tea/frame",
                v["full"],
                v["crop"],
                round(v["seconds"], 4),
                *(round(v["tea"][k] * 1e6, 5) for k in ("mean", "med", "split", "tail", "peak")),
                round(v["photo_tea"], 4),
                round(v["photo_mae"], 4),
            )
        print(
            "combined split,tail,photo change %",
            *(round(100 * (b["tea"][k] / a["tea"][k] - 1), 4) for k in ("split", "tail")),
            round(100 * (b["photo_tea"] / a["photo_tea"] - 1), 4),
        )
        assert b["tea"]["split"] < a["tea"]["split"] and b["tea"]["med"] > a["tea"]["med"]
    if "macro" in d:
        for row in d["macro"]:
            print("macro P10/50/90/99 x1e6", np.round(row, 5))
    if "spoon" in d:
        for row in d["spoon"]:
            print("spoon P10/50/90/99 x1e6", np.round(row, 5))


if __name__ == "__main__":
    f = json.loads((here / "furnace131.json").read_bytes())
    print("GPU furnace", f)
    assert (
        f["n"] == 1048576
        and abs(f["mean"] - 0.72) < 5 * f["se"]
        and f["maximum"] < 1e-5
        and f["pdf"] < 1e-4
    )
    spectrum()
    direction()
    cone()
    render(json.loads((here / "results131.json").read_bytes()))
