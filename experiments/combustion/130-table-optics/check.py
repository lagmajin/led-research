"""NumPy only. Recheck archived GPU data without Mitsuba, image libraries or a network."""

from pathlib import Path
import json
import numpy as np

root = Path(__file__).resolve().parent


def read(k):
    return json.loads((root / (k + ".json")).read_bytes())


def boundaries():
    d = read("bench130")
    shifts = d.pop("offsets")
    print("normal displacement (micrometres)", {k: round(x * 1e6, 6) for k, x in shifts.items()})
    errors = []
    print("angle tag case expected GPU SE shifted_prediction residual_SE")
    for name, v in d.items():
        a, k, *more = name.split("-")
        mu = {"R": 0.0, "T": 0.0, "red": 17.0, "blue": 172.0}[k]
        case = more[0] if more else "1.0"
        span = case[4:] if case.startswith("span") else "8.0"
        scale = 1.0 if case.startswith("span") else float(case)
        c = np.cos(np.deg2rad(float(a)))
        u = np.sqrt(1 - (1 - c * c) / 1.333**2)
        R = 0.5 * (((c - 1.333 * u) / (c + 1.333 * u)) ** 2 + ((1.333 * c - u) / (1.333 * c + u)) ** 2)
        y = R if k == "R" else (1 - R) * np.exp(-mu * 0.02 / u)
        z = y * np.exp(mu * shifts[span] / (scale * u))
        m = np.mean(v)
        se = np.std(v, ddof=1) / np.sqrt(len(v))
        assert len(v) == 8 and se > 0
        errors.append((abs(m - y), abs(m - z), abs(m - z) / se))
        if not more or (a == "0" and k == "blue"):
            print(a, k, case, *(f"{x:.8f}" for x in (y, m, se, z, (m - z) / se)))
        if k == "R":
            assert np.max(abs(np.array(v) + np.array(d[a + "-T"]) - 1)) < 1e-7
    print("max abs original, shifted, max shifted / SE", np.max(errors, axis=0))
    assert np.max(errors, axis=0)[2] < 5
    print(
        "20 mm normal, 2 mm equal optical thickness relative difference %",
        100 * (np.mean(d["0-blue-0.1"]) / np.mean(d["0-blue"]) - 1),
    )
    # GGX projected micro-normal density integrates to 1. HWHM of D alone.
    for alpha in [0.064, 0.021]:
        h = np.arcsin(alpha * np.sqrt((np.sqrt(2) - 1) / (1 - alpha**2)))
        theta = (np.arange(200000) + 0.5) * np.pi / 400000

        def D(t):
            return alpha**2 / (np.pi * (1 + (alpha**2 - 1) * np.cos(t) ** 2) ** 2)

        assert np.isclose(D(h) / D(0), 0.5)
        integral = (D(theta) * np.sin(theta) * np.cos(theta)).mean() * np.pi**2
        print("GGX alpha, D half angle deg, normalization", alpha, np.degrees(h), integral)
        assert abs(integral - 1) < 1e-6
    x = np.geomspace(1e-6, 1e5, 10001)
    y = np.minimum(x, 1) + np.log(np.maximum(x, 1))
    assert np.all(np.diff(y) > 0) and np.array_equal(x[x <= 1], y[x <= 1])
    print(
        "primary full, crop, saved %",
        1920 * 1080 * 32768,
        320 * 128 * 32768,
        100 * (1 - 320 * 128 / (1920 * 1080)),
    )


def captures():
    d = read("table130")
    g = d["geometry"]
    print("geometry", g)
    assert g["clearance_mm"] > 1.9 and max(g["contact_mm"]) < 1e-6
    a, b, c = g["radius_mm"]
    assert a < b < c
    print("capture seconds, tea split %, tea mean, metal p10 p90 p99")
    for k, v in d["captures"].items():
        assert v["blocks"] * v["spp"] == 1536
        print(
            k,
            round(v["seconds"], 3),
            round(v["tea"]["split"], 4),
            v["tea"]["mean"],
            *(round(v["metal"][q], 3) for q in ("lo", "hi", "tail")),
        )
    print("additional, detail seconds", d["patch"], d["t130-detail-old"], d["t130-detail"])
    for k, v in d["ablation"].items():
        print(k, v["split"], v["top10"])
    assert d["ablation"]["t130-patch"]["split"] > d["ablation"]["t130-dark"]["split"]
    for name, curves in d["curves"].items():
        for key, v in curves.items():
            print(name, key, v["white"], v["ceiling"], v["codes"], round(v["p90"] - v["p10"], 4))
        assert curves["mid"]["white"] == 0 and curves["old"]["white"] > 1000
        assert curves["mid"]["codes"] > curves["old"]["codes"]


if __name__ == "__main__":
    boundaries()
    captures()
