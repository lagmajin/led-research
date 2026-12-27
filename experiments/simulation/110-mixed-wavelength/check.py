"""Importance mixtures for an idealized narrow-band/background integrand."""

import numpy as np
from pathlib import Path
import json

seed = 110
N = 400000
rng = np.random.default_rng(seed)
W = 0.020610104
P = 4 * W
START = 0.154317743
assert P < 1 and START > 0 and START + W < 0.25


def inside(u):
    phase = u - np.floor(u * 4) * 0.25
    return (phase >= START) & (phase < START + W)


def proposal(beta, n):
    t = rng.random(n)
    if beta == 1:
        u = t
    else:
        z = (t - beta) / (1 - beta)
        band = np.minimum(np.floor(4 * z), 3)
        focus = START + 0.25 * band + W * (4 * z - band)
        u = np.where(t < beta, t / beta, focus)
    q = beta + (1 - beta) / P * inside(u)
    return u, q


print("contrast beta analytic_integral analytic_variance MC_mean MC_variance")
for contrast in (1.0, 5.0, 25.0):
    exact = P * contrast + 1 - P
    for beta in (1.0, 0.75, 0.5, 0.25):
        qin = beta + (1 - beta) / P
        variance = P * contrast**2 / qin + (1 - P) / beta - exact**2
        variance = max(variance, 0.0)
        u, q = proposal(beta, N)
        sample = np.where(inside(u), contrast, 1.0) / q
        mean = sample.mean()
        vm = sample.var(ddof=1)
        print(
            f"{contrast:.0f} {beta:.2f} {exact:.8f} {variance:.8f} {mean:.8f} {vm:.8f}"
        )
        assert abs(mean - exact) < 6 * np.sqrt(variance / N) + 1e-12
        assert abs(vm - variance) < max(0.04 * variance, 1e-10)
# Important counterexamples: a single proposal cannot dominate all mixtures.
v = lambda r, b: P * r * r / (b + (1 - b) / P) + (1 - P) / b - (P * r + 1 - P) ** 2
assert v(1.0, 0.25) > 1 and abs(v(1.0, 1.0)) < 1e-12
assert v(5.0, 0.75) < v(5.0, 0.25) and v(25.0, 0.25) < v(25.0, 0.75)

# Unprocessed FHD results from eight independent passes of each fixed scene.
m = json.loads((Path(__file__).resolve().parent / "measurements.json").read_text())
assert m["pixels"]["water"] == 70911 and m["pixels"]["blue"] == 4770


def stderr_rms(region):
    g = np.asarray(region["gram"], dtype=np.float64)
    n = len(g)
    assert g.shape == (8, 8) and np.allclose(g, g.T)
    assert np.linalg.eigvalsh(g).min() > -1e-16
    v = (np.trace(g) - g.sum() / n) / (n * (n - 1))
    assert v > -1e-16
    return np.sqrt(max(v, 0))


print(
    "scene method spp seconds water_rms blue_rms sky_rms sodium_face_rms white_face_rms"
)
for scene in ("mixed", "environment"):
    for method in ("baseline", "focused", "balanced", "broad"):
        row = m["cases"][scene + "_" + method]
        r = row["regions"]
        assert row["spp"] == 4096
        print(
            scene,
            method,
            row["spp"],
            f"{row['seconds']:.3f}",
            *(
                f"{stderr_rms(r[k]):.9g}"
                for k in ("water", "blue", "sky", "sodium_face", "white_face")
            ),
        )
print("scene method region paired_mean_difference paired_stderr")
for scene in ("mixed", "environment"):
    base = m["cases"][scene + "_baseline"]["regions"]
    for method in ("focused", "balanced", "broad"):
        now = m["cases"][scene + "_" + method]["regions"]
        for region in ("water", "blue", "sky"):
            delta = np.array(now[region]["pass_means"]) - np.array(
                base[region]["pass_means"]
            )
            print(
                scene,
                method,
                region,
                f"{delta.mean():.9g}",
                f"{delta.std(ddof=1) / np.sqrt(8):.9g}",
            )
# Concrete counterexamples for this saved experiment, not universal guarantees.
r = m["cases"]
assert stderr_rms(r["environment_focused"]["regions"]["sky"]) > stderr_rms(
    r["environment_baseline"]["regions"]["sky"]
)
assert stderr_rms(r["mixed_focused"]["regions"]["sodium_face"]) < stderr_rms(
    r["mixed_baseline"]["regions"]["sodium_face"]
)
assert stderr_rms(r["mixed_focused"]["regions"]["white_face"]) > stderr_rms(
    r["mixed_baseline"]["regions"]["white_face"]
)
# Independently adjustable product-health endpoints, transposed as a proxy to
# the modeled fixtures. Flux scales, spectral shape and direction are fixed.
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "renderer"))
import mixture110

print("health led_ratio sox_ratio led_model_lm sox_model_lm")
for led, sox in [
    ("fresh", "new"),
    ("clean200a", "new"),
    ("dirty200a", "new"),
    ("fresh", "nominal5000"),
]:
    lr = mixture110.LED_HEALTH[led]
    sr = mixture110.SOX_HEALTH[sox]
    print(
        led + "/" + sox,
        f"{lr:.9f}",
        f"{sr:.9f}",
        f"{8575 * lr:.6f}",
        f"{8575 * sr:.6f}",
    )
assert mixture110.LED_HEALTH["dirty200a"] < mixture110.LED_HEALTH["clean200a"] < 1
assert mixture110.SOX_HEALTH["nominal5000"] == 0.9
# Common-seed health comparisons. Ratios are proxies from different products.
h = json.loads((Path(__file__).resolve().parent / "health.json").read_text())
assert h["region_pixels"]["water"] == 70911 and h["region_pixels"]["white_face"] == 665
print("state region paired_mean ratio_to_fresh paired_difference paired_stderr")
fresh = h["cases"]["fresh"]["regions"]
for state in ("clean200a", "dirty200a", "sox5000"):
    state_regions = h["cases"][state]["regions"]
    for region in ("water", "blue", "sodium_face", "white_face"):
        a = np.array(fresh[region]["pass_means"])
        b = np.array(state_regions[region]["pass_means"])
        diff = b - a
        print(
            state,
            region,
            f"{b.mean():.9g}",
            f"{b.mean() / a.mean():.9f}",
            f"{diff.mean():.9g}",
            f"{diff.std(ddof=1) / 2:.9g}",
        )
print(
    "health_linear_combination_relative_rms",
    f"{h['dirty_interpolated_from_paired_relative_rms']:.9g}",
    "max_abs",
    f"{h['dirty_interpolated_from_paired_max_abs']:.9g}",
)
assert h["dirty_interpolated_from_paired_relative_rms"] < 1e-5
assert (
    abs(
        h["cases"]["dirty200a"]["regions"]["white_face"]["mean"]
        / fresh["white_face"]["mean"]
        - 11341 / 16399
    )
    < 1e-5
)
assert (
    abs(
        h["cases"]["sox5000"]["regions"]["sodium_face"]["mean"]
        / fresh["sodium_face"]["mean"]
        - 0.9
    )
    < 1e-5
)
print("metric ratio change_percent")


def report_ratio(label, a, b):
    q = a / b
    print(label, f"{q:.9f}", f"{100 * (q - 1):+.6f}")


r = m["cases"]
report_ratio(
    "mixed_broad_water_stderr",
    stderr_rms(r["mixed_broad"]["regions"]["water"]),
    stderr_rms(r["mixed_baseline"]["regions"]["water"]),
)
report_ratio(
    "mixed_broad_elapsed", r["mixed_broad"]["seconds"], r["mixed_baseline"]["seconds"]
)
report_ratio(
    "mixed_focused_sodium_face_stderr",
    stderr_rms(r["mixed_focused"]["regions"]["sodium_face"]),
    stderr_rms(r["mixed_baseline"]["regions"]["sodium_face"]),
)
report_ratio(
    "mixed_focused_white_face_stderr",
    stderr_rms(r["mixed_focused"]["regions"]["white_face"]),
    stderr_rms(r["mixed_baseline"]["regions"]["white_face"]),
)
report_ratio(
    "environment_focused_sky_stderr",
    stderr_rms(r["environment_focused"]["regions"]["sky"]),
    stderr_rms(r["environment_baseline"]["regions"]["sky"]),
)
for state in ("clean200a", "dirty200a", "sox5000"):
    report_ratio(
        "health_" + state + "_water",
        h["cases"][state]["regions"]["water"]["mean"],
        h["cases"]["fresh"]["regions"]["water"]["mean"],
    )
timed = json.loads((Path(__file__).resolve().parent / "timed.json").read_text())
assert timed["water_pixels"] == 70911
print("timed_method spp seconds water_mean water_stderr_rms water_stderr_p95")
for name in ("baseline", "broad"):
    v = timed["cases"][name]
    print(
        name,
        v["spp"],
        f"{v['seconds']:.3f}",
        f"{v['mean']:.9g}",
        f"{stderr_rms(v):.9g}",
        f"{v['stderr_p95']:.9g}",
    )
tbase = timed["cases"]["baseline"]
tbroad = timed["cases"]["broad"]
report_ratio("timed_broad_water_stderr", stderr_rms(tbroad), stderr_rms(tbase))
report_ratio("timed_broad_elapsed", tbroad["seconds"], tbase["seconds"])
assert 0.8 < tbroad["seconds"] / tbase["seconds"] < 1.2
