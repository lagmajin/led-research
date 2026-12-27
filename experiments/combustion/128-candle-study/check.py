"""Axisymmetric, non-isothermal absorbing candle model. SI, spectral units per nm.
NumPy reference, also called with CuPy arrays by the optional image generator.
"""

from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
R, H = 0.0055, 0.016
W = np.arange(360.0, 831.0)
table = np.loadtxt(
    ROOT / "experiments/simulation/57-cie-multibounce/CIE_xyz_1931_2deg.csv", delimiter=","
)
assert np.array_equal(table[:, 0], W)
CIE = table[:, 1:].copy()
CIE[[0, -1]] *= 0.5
K1, K2 = 1.1910429723971884e-16, 1.4387768775039338e-2
NODES = np.array([385.0, 530.0, 775.0])
CH_CENTER, CH_SIGMA = 431.0, 5.0
CH_STRENGTH = 1.6  # assumed peak spectral emissivity in W/(m^3 sr nm)


def planck(w, T, xp=np):
    """Spectral radiance in W/(m^2 sr nm)."""
    m = w * 1e-9
    return (1e-9 * K1 / m**5) / xp.expm1(K2 / (m * T))


def width_fraction(q, xp=np, model="soot"):
    scale = 0.8 if model == "narrow" else 1.0
    return scale * R * xp.sqrt(4 * q * (1 - q)) * (1.00 - 0.62 * q)


def chem_source(r, z, xp=np, model="zoned"):
    q = xp.clip(z / (2 * H), 0.0, 1.0)
    u = r / xp.maximum(width_fraction(q, xp, model), 1e-7)
    layer = xp.exp(-(((q - 0.18) / 0.123) ** 2) - ((u - 0.912) / 0.098) ** 2) * xp.clip(
        (q - 0.037) / 0.08, 0.0, 1.0
    )
    return CH_STRENGTH * layer


def profile(r, z, xp=np, model="soot"):
    """Radial and vertical coordinates in metres. An assumed steady, still-air field."""
    q = xp.clip(z / (2 * H), 0.0, 1.0)
    width = width_fraction(q, xp, model)
    u = r / xp.maximum(width, 1e-7)
    front = xp.exp(-(((u - 0.86) / 0.21) ** 2))
    gap = xp.clip((0.56 - q) / 0.38, 0.0, 1.0)
    gap = gap * gap * (3 - 2 * gap)
    # Soot concentration drops near the tip and in the cold vapour pocket.
    soot = xp.exp(-(((q - 0.52) / 0.305) ** 2)) * xp.exp(-((xp.minimum(u, 2.0) / 0.84) ** 6))
    soot *= xp.exp(-(gap**2) * (xp.maximum(0.0, 0.71 - u) / 0.21) ** 2) * xp.clip(
        (q - 0.095) / 0.16, 0.0, 1.0
    )
    temp = 1590 + 375 * front - 535 * gap * xp.maximum(0.0, 1 - u) - 178 * ((q - 0.53) / 0.5) ** 2
    if model in ("zoned", "narrow"):
        # Distinguish a cool, fuel-rich pocket from the soot sheet.
        # No fit to the reference photographs or to a particular wick.
        f = xp.clip((q - 0.164 - 0.113 * xp.maximum(0.0, 1 - u / 0.95)) / 0.173, 0.0, 1.0)
        soot *= f * f * (3.0 - 2.0 * f)
        start = xp.clip((q - 0.395) / 0.18, 0, 1)
        soot *= 1.0 - 0.85 * xp.exp(-((u / 0.41) ** 2)) * (1.0 - start * start * (3 - 2 * start))
        temp -= xp.maximum(0.0, 0.43 - q) ** 2 * 1020
    # Simplified black wick. Absorption here is spectrally neutral.
    wick = (r < 0.00083) & (z < 0.0069) & (z > 0)
    return temp, soot * 54.0, wick


def wick_hit(b, v, angle, xp=np):
    """Line intersection with the opaque axial wick, in scaled coordinates."""
    c = xp.cos(angle)
    s = xp.sin(angle)
    half = xp.sqrt(xp.maximum(0.0, 1 - b * b - v * v))
    # Restrict the line to z <= wick top, then minimize transverse radius.
    cap = (0.0069 / H - 1 - v * c) / xp.where(xp.abs(s) > 1e-10, s, 1.0)
    lo = xp.where(s < -1e-10, xp.maximum(-half, cap), -half)
    hi = xp.where(s > 1e-10, xp.minimum(half, cap), half)
    q = xp.minimum(hi, xp.maximum(lo, v * s / xp.maximum(c, 1e-12)))
    return (
        (lo <= hi)
        & (1 + v * c + q * s <= 0.0069 / H + 1e-6)
        & ((q * c - v * s) ** 2 + b * b < (0.00083 / R) ** 2)
    )


def field(b, v, angle, n=128, xp=np, branch="auto", model="soot"):
    """Impact b and elevation v in unit sphere, viewing angle in *scaled* space."""
    c, s = xp.cos(angle)[..., None], xp.sin(angle)[..., None]
    b, v = b[..., None], v[..., None]
    h = xp.sqrt(xp.maximum(0.0, 1 - b * b - v * v))
    end = -h
    blocked = wick_hit(b[..., 0], v[..., 0], angle, xp)
    if branch != "full":
        # From the observer, t decreases. Intersect z<=wick top and the infinite tube.
        delta = xp.sqrt(xp.maximum(0.0, (0.00083 / R) ** 2 - b * b))
        outer = (delta + v * s) / xp.maximum(c, 1e-8)
        roof = xp.where(s > 1e-8, (0.0069 / H - 1 - v * c) / xp.maximum(s, 1e-8), h)
        cut = xp.clip(xp.minimum(outer, roof), -h, h)
        end = cut if branch == "cut" else xp.where(blocked[..., None], cut, -h)
    t = h - (h - end) * (xp.arange(n, dtype=b.dtype) + 0.5) / n
    r = R * xp.sqrt((t * c - v * s) ** 2 + b * b)
    z = H * (1 + t * s + v * c)
    ds = (h - end) * xp.sqrt((R * c) ** 2 + (H * s) ** 2) / n
    T, a, _ = profile(r, z, xp, model)
    dt = a * ds
    data = T, dt, xp.cumsum(dt, axis=-1) - dt, blocked, dt.sum(axis=-1)
    if model == "soot":
        return data
    assert model in ("zoned", "narrow")
    # CH* sensitivity function, not a measured absolute emission strength.
    j = chem_source(r, z, xp, model)
    # End cap / char on the upper part of an opaque wick.
    z0 = H * (1.0 + end[..., 0] * s[..., 0] + v[..., 0] * c[..., 0])
    wickT = 670.0 + 570.0 * xp.clip((z0 - 0.0048) / 0.0021, 0.0, 1.0) ** 2
    return data + (j * ds, wickT)


def line(data, w, xp=np):
    dt = data[1] * (550.0 / w)
    source = xp.exp(-0.5 * ((w - CH_CENTER) / CH_SIGMA) ** 2)
    # Emission j ds; this term remains nonzero even when there is no soot.
    average = xp.where(dt < 1e-6, 1.0 - dt * 0.5, -xp.expm1(-dt) / xp.maximum(dt, 1e-20))
    return source * xp.sum(data[5] * average * xp.exp(-data[2] * (550.0 / w)), axis=-1)


def integrate(data, w, thin=False, xp=np):
    T, dt, pre = data[:3]
    factor = 550.0 / w
    src = planck(w, T, xp)
    if thin:
        return xp.sum(src * dt * factor, axis=-1)
    return xp.sum(src * xp.exp(-pre * factor) * (-xp.expm1(-dt * factor)), axis=-1)


def trace(b, v, a, n=128, xp=np, branch="auto", model="soot"):
    data = field(b, v, a, n, xp, branch, model)
    values = []
    for l in NODES:
        val = integrate(data, float(l), xp=xp)
        values.append(val)
    values.append(xp.exp(-data[4]) if branch != "auto" else xp.where(data[3], 0.0, xp.exp(-data[4])))
    if model in ("zoned", "narrow"):
        values.append(line(data, CH_CENTER, xp))
        if branch == "auto":
            # These two are derived per ray at render time (no extra GPU texture).
            values.extend([data[6], xp.where(data[3], xp.exp(-data[4]), 0.0)])
    return xp.stack(values, axis=-1)


def weights(w):
    h = 1000.0 / NODES
    x = 1000.0 / w
    return [
        ((x - h[i - 1]) * (x - h[i - 2])) / ((h[i] - h[i - 1]) * (h[i] - h[i - 2])) for i in range(3)
    ]


def recover(lut, w, include_line=True):
    # Interpolate log(L_lambda * lambda^6) in 1/lambda.
    logs = np.log(np.maximum(lut[..., :3], 1e-28) * (NODES / 550.0) ** 6)
    cont = np.exp(logs @ np.stack(weights(w))) * (550.0 / w) ** 6
    if lut.shape[-1] == 7:
        cont += planck(w, lut[..., 5, None]) * lut[..., 6, None] ** (550.0 / w)
    if lut.shape[-1] >= 5 and include_line:
        cont += lut[..., 4, None] * np.exp(-0.5 * ((w - CH_CENTER) / CH_SIGMA) ** 2)
    return cont


def xyz(spec):
    return (683 * spec) @ CIE


def intensity(angle, n=128, side=128, model="soot", include_line=True):
    u = (np.arange(side) + 0.5) * 2 / side - 1
    b, v = np.meshgrid(u, u)
    a = np.arctan2(np.sin(angle) / H, np.cos(angle) / R)
    area = np.pi * R * np.hypot(R * np.sin(angle), H * np.cos(angle))
    total = np.zeros(3)
    for i in range(0, side, 8):
        L = trace(b[i : i + 8], v[i : i + 8], np.asarray(a), n, model=model)
        total += xyz(recover(L, W, include_line)).sum(axis=(0, 1))
    return total * area * 4 / (np.pi * side**2)


def zoned_validation(b, v, a):
    # Same rays for comparing the continuum-only reconstruction and the line.
    lut = trace(b, v, a, 256, model="zoned")
    data = field(b, v, a, 256, model="zoned")

    def eval_w(l):
        char = np.where(data[3], planck(l, data[6]) * np.exp(-data[4] * (550.0 / l)), 0.0)
        return integrate(data, l) + char + (line(data, l) if abs(l - CH_CENTER) <= 50 else 0.0)

    spec = np.stack([eval_w(l) for l in W], axis=-1)
    true = xyz(spec)
    mask = true[:, 1] > true[:, 1].max() * 0.01
    xy = lambda x: x[mask, :2] / x[mask].sum(axis=1)[:, None]
    print("zoned, rays Y>1% of max", mask.sum())
    joint = lut[:, :5].copy()
    joint[:, :3] += planck(NODES, lut[:, 5, None]) * lut[:, 6, None] ** (550.0 / NODES)
    for tag, val in [
        ("omit CH", recover(lut, W, False)),
        ("include wick in anchors", recover(joint, W)),
        ("separate char and CH", recover(lut, W)),
    ]:
        x = xyz(val)
        dY = abs(x[mask, 1] / true[mask, 1] - 1)
        dxy = np.linalg.norm(xy(x) - xy(true), axis=1)
        band = abs(val[:, 71] - spec[:, 71])
        print(
            tag,
            "Y % median p95 max",
            *np.percentile(100 * dY, [50, 95, 100]),
            "xy max",
            dxy.max(),
            "431nm L1 %",
            100 * band.sum() / spec[:, 71].sum(),
        )
        if tag == "omit CH":
            assert band.sum() / spec[:, 71].sum() > 0.10 and dxy.max() > 0.02
        if tag == "include wick in anchors":
            assert dY.max() > 0.01
    assert dY.max() < 0.01 and dxy.max() < 0.002
    assert band.sum() / spec[:, 71].sum() < 0.01
    for model in ("soot", "zoned"):
        z = np.linspace(0.0, 2 * H, 321)[:, None]
        r = np.linspace(0.0, R, 200)[None, :]
        k = profile(r, z, model=model)[1]
        peak = z[np.argmax((k * r).sum(axis=1)), 0]
        cd = intensity(0, 128, 96, model)[1]
        print(
            model, "peak integrated opacity height mm", peak * 1e3, "fraction", peak / (2 * H), "cd", cd
        )
        assert 0.45 < peak / (2 * H) < 0.55
    near = np.array([0.004, 0.005, 0.006, 0.007, 0.008, 0.016]) / H - 1
    for model in ("soot", "zoned"):
        t = trace(near * 0, near, np.array(0.0), 256, model=model)
        print(model, "center Y cd/m2 at 4 5 6 7 8 16 mm", xyz(recover(t, W))[:, 1])
    print("zoned no CH cd", intensity(0, 128, 96, "zoned", False)[1])
    # 471 wavelength tabulation vs anchors. Both count transmittance.
    cells = 97 * 257 * 129 + 193 * 129 * 65
    for k in [472, 4, 5]:
        print("LUT channels", k, "bytes", cells * k * 4, "saved %", 100 * (1 - k / 472))
    # Linear sRGB (D65) and BT.2020 both require signed components.
    M = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ]
    )
    wide = np.array(
        [[0.627404, 0.329282, 0.043314], [0.069097, 0.919540, 0.011363], [0.016391, 0.088013, 0.895596]]
    )
    to_xyz = M @ np.linalg.inv(wide)
    ch = xyz(np.exp(-0.5 * ((W - CH_CENTER) / CH_SIGMA) ** 2))
    ch /= ch[1]
    for name, mat in [("sRGB", M), ("BT.2020", to_xyz), ("XYZ", np.eye(3))]:
        v = np.linalg.solve(mat, ch)
        clamped = np.maximum(v, 0)
        print("CH alone, no adaptation", name, v, "clamped Y / Y", mat[1] @ clamped)
        if name == "XYZ":
            assert np.all(v > 0) and np.isclose(mat[1] @ clamped, 1.0)
        else:
            assert v.min() < 0 and mat[1] @ clamped > 2


def validation():
    rng = np.random.default_rng(128)
    r = np.sqrt(rng.random(512))
    phi = rng.random(512) * 2 * np.pi
    b, v = r * np.cos(phi), r * np.sin(phi)
    a = rng.uniform(-np.pi / 2, np.pi / 2, 512)
    d = field(b, v, a, 256)
    lut = trace(b, v, a, 256)
    reference = np.stack([integrate(d, l) for l in W], axis=-1)
    thin = np.stack([integrate(d, l, True) for l in W], axis=-1)
    restored = recover(lut, W)
    true = xyz(reference)
    assert (thin + 1e-12 >= reference).all()
    assert np.isfinite(restored).all()
    mask = true[:, 1] > true[:, 1].max() * 0.01
    print("512 rays, Y>1% of max count", mask.sum())
    for name, spec in [("thin", thin), ("3 anchor", restored)]:
        cand = xyz(spec)
        diff = abs(cand[mask, 1] / true[mask, 1] - 1) * 100
        xy = lambda x: x[mask, :2] / x[mask].sum(axis=1)[:, None]
        error = np.linalg.norm(xy(cand) - xy(true), axis=-1)
        print(
            name,
            "|dY| % median p95 max",
            *np.percentile(diff, [50, 95, 100]),
            "xy max",
            error.max(),
            "Y sum ratio",
            cand[:, 1].sum() / true[:, 1].sum(),
        )
    assert np.max(abs(xyz(restored)[mask, 1] / true[mask, 1] - 1)) < 0.004
    assert np.max(abs(xyz(thin)[mask, 1] / true[mask, 1] - 1)) > 0.50
    assert np.allclose(recover(lut, NODES), lut[:, :3], rtol=1e-12, atol=1e-25)
    for m in [32, 64, 128, 256]:
        result = intensity(0, m, 96)
        print("horizontal", m, "cd", result[1], "xy", *(result[:2] / result.sum()))
    for angle in [-90, -45, 0, 45, 90]:
        result = intensity(np.radians(angle), 128, 96)
        print(angle, "cd", result[1], "xy", *(result[:2] / result.sum()))
    # Isothermal analytic slab, no opaque wick.
    dt = np.full(128, 0.35 / 128)
    case = (np.full(128, 1810.0), dt, dt.cumsum() - dt, False)
    for wave in [390.0, 550.0, 720.0]:
        expected = planck(wave, 1810.0) * (-np.expm1(-0.35 * 550 / wave))
        assert np.isclose(integrate(case, wave), expected, rtol=1e-12, atol=0)
    print("slab ok")
    zoned_validation(b, v, a)


def sampling_check():
    # Exact two-point noise law. Enumerate two independent reference halves.
    noise = np.array([-2.0, 2.0])
    a, b = np.meshgrid(noise, noise)
    for true, v in [(0.0, 1.0), (3.0, 3.0), (4.0, 1.5)]:
        u, w = true + a, true + b
        cross = ((u - v) * (w - v)).mean()
        mse = (((u + w) / 2 - v) ** 2).mean()
        est_noise = (((u - w) / 2) ** 2).mean()
        reuse = ((u - v) * (u - v)).mean()
        print("cross, observed MSE, estimated noise, same-seed MSE", cross, mse, est_noise, reuse)
        assert cross == (true - v) ** 2 and mse == cross + est_noise and reuse == cross + 4.0
    # Same-measure similarity transform in projected area, independent of spectrum.
    r = np.random.default_rng(128)
    n = 500
    vertices = r.uniform(-0.016, 0.016, (n, 3, 3))
    directions = r.normal(size=(n, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    L = r.exponential(size=(n, 5))

    def integrate_power(s):
        tri = vertices * s
        area = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]) * 0.5
        projected = np.maximum(0, (area * directions).sum(1))
        return (L / s**2) * projected[:, None]

    for scale in (0.0625, 0.7):
        baseline = integrate_power(1.0)
        err = np.max(abs(integrate_power(scale) - baseline)) / baseline.max()
        print("orthographic similarity", scale, "max / peak", err)
        assert err < 1e-14
    # Cost based on stored scalar counts. Do not multiply throughput by this ratio.
    size = 97 * 257 * 129 + 17 * 81 * 25 * 97
    print(
        "bent field bytes 472 floats / 5 floats / saved / %",
        size * 472 * 4,
        size * 5 * 4,
        size * 467 * 4,
        100 * 467 / 472,
    )
    print(
        "same 1536 spp, old budget 8192, saved samples, reduction %",
        8192 - 1536,
        100 * (1 - 1536 / 8192),
    )


def published(path):
    """Read only the compact capture record; GPU reproduction is a separate program."""
    import json

    data = json.loads(Path(path).read_bytes())
    assert data["version"] == 1 and data["resolution"] == [1920, 1080]
    for k in ("zoned", "narrow"):
        t = data["gpu"][k]
        e = t["curved"]
        assert t["variant"] == "cuda_ad_spectral" and t["bent"] and t["model"] == k
        assert e["mismatches"] == 0 and e["max_transmission_error"] < 0.002
        assert e["Y_L1_percent"] < 1 and abs(t["patch_cd"][1] / t["camera_cd"] - 1) < 0.02
        print(
            "GPU",
            k,
            "lines hit wrong maxTr Y_L1% peak% camera_cd tilted_cd patch_cd SE",
            e["rays"],
            e["hits"],
            e["mismatches"],
            *(
                f"{x:.8f}"
                for x in (
                    e["max_transmission_error"],
                    e["Y_L1_percent"],
                    e["peak_error_percent"],
                    t["camera_cd"],
                    t["tilted_cd"],
                    t["patch_cd"][1],
                    t["patch_se"][1],
                )
            ),
        )
    size = data["gpu"]["zoned"]["size"]
    assert len(size) == 3
    print(
        "size Y ratio max rel error / largest L1",
        max(abs(v["Y_ratio"] - 1) for v in size),
        max(v["L1"] for v in size),
    )
    assert all(abs(v["Y_ratio"] - 1) < 0.0005 and v["L1"] < 0.001 for v in size)
    for name, m in data["ibl"].items():
        assert abs(m["relative_percent"]) < 2
        print(name, "lx %.6f se %.6f %% %+.5f" % (m["measured"], m["se"], m["relative_percent"]))

    def numbers(*xs):
        return " ".join(f"{x:.4f}" for x in xs)

    for k, d in data["oled"].items():
        w, t, box = [d["regions"][x] for x in ("wall", "table", "box")]
        print(
            "OLED",
            k,
            "wall/noise/table/box change/seconds",
            numbers(w["fixed_pct"], w["noise_pct"], t["fixed_pct"], box["change_pct"], d["seconds"]),
        )
    c = data["oled"]
    d = c["baseline"]
    print(
        "blue negative/encoded zero, changed >=5 %, max",
        numbers(
            d["negative_blue_percent"],
            d["raw_blue_zeros_percent"],
            d["changed_5_code_percent"],
            d["max_channel_error"],
        ),
    )
    assert d["changed_5_code_percent"] > 1 and d["max_channel_error"] > 15
    assert c["normal"]["regions"]["wall"]["fixed_pct"] > c["texture"]["regions"]["wall"]["fixed_pct"]
    assert c["bevel"]["regions"]["box"]["change_pct"] > 10
    for name, stats in data["meshes"].items():
        assert (
            stats["closed"]
            and stats["refined"] == 16 * stats["faces"]
            and stats["min_projected_fraction"] > 0
        )
        print(
            "mesh",
            name,
            stats["faces"],
            stats["refined"],
            "longest mm before/after, volume %",
            numbers(stats["max_edge_mm"], stats["max_after_mm"], stats["delta_volume_percent"]),
        )
    for k, v in data["contacts"].items():
        print(
            k,
            "offset, prior overlap, refined mm",
            numbers(v["offset_mm"], v["prior_overlap_mm"], v["refined_mm"]),
        )
    s = data["room"]
    assert s["names"] == ["cafe-off", "cafe-point", "cafe", "cafe-small"]
    for key, y, se in zip(s["regions"], np.array(s["cd_m2"]).T, np.array(s["se"]).T):
        print(key, "cd/m2", " ".join(f"{i:.6f} ({j:.6f})" for i, j in zip(y, se)))
        if key == "background":
            assert np.ptp(y) < 0.00001
    r = s["transition"]
    for name, v in r.items():
        lo, hi = np.array(v["interval95"])[:, 2]
        print(
            name,
            "width px, interval, mm, valid",
            numbers(v["values"][2], lo, hi, v["values"][3]),
            v["accepted"],
        )
        assert 0 < lo < v["values"][2] < hi and v["accepted"] > 1350
    assert r["cafe"]["interval95"][0][2] > max(
        r[k]["interval95"][1][2] for k in ("cafe-point", "cafe-small")
    )
    for name, v in s["quality"].items():
        assert v["spp"] == 1536
        print(
            name,
            v["spp"],
            "spp seconds raw & developed split",
            numbers(v["seconds"], v["raw_half_delta"], v["display_half_delta"]),
        )
    for k, v in data["photographs"]["photos"].items():
        print(
            "JPEG/monitor",
            k,
            "width at 235 245 250, white %, median [range], ratio",
            numbers(
                v["width_D_235"],
                v["width_D_245"],
                v["width_D_250"],
                v["white_core_percent"],
                v["wick_median_code"],
                *v["wick_perturbed_range"],
                v["wax_ratio"],
            ),
        )
    for k, v in data["psf"].items():
        print(
            "macro",
            k,
            "wick/width/energy",
            numbers(v["wick_median_code"], v["width_D_245"], v["energy_ratio"]),
        )
        assert abs(v["energy_ratio"] - 1) < 0.005
    clamp = data["photographs"]["clamp"]
    print(
        "blue mean Y ratios",
        numbers(
            clamp["wide_clamp_ratio"],
            clamp["filtered"]["macro-field"],
            clamp["filtered"]["macro-field-xyz"],
        ),
    )
    assert clamp["wide_clamp_ratio"] > 3 and abs(clamp["filtered"]["macro-field-xyz"] - 1) < 0.02
    f = data["fidelity"]
    assert f["reference_spp"] == 8192 and f["reference_seed"] >= f["source_seed"] + 48
    print(
        "independent reference spp, seconds, split MAE",
        f["reference_spp"],
        numbers(f["reference_seconds"], f["reference_split_mae"]),
    )
    for k, v in f["values"].items():
        print(
            k,
            "seconds MAE all wood gilt pot flame taper P99.9 all Y estimated signed RMS % all wood gilt",
            numbers(
                f["timing"][k.split("-")[-1]],
                *[v[s]["mae"] for s in ("image", "wood", "gilt", "pot", "flame", "taper")],
                v["image"]["p999"],
                *[v[s]["signed_sqrt_percent"] for s in ("image", "wood", "gilt")],
            ),
        )
    assert f["values"]["raw-1536"]["image"]["mae"] < f["values"]["raw-64"]["image"]["mae"]
    print("all archived capture checks passed")


if __name__ == "__main__":
    import runpy

    validation()
    runpy.run_path(str(Path(__file__).with_name("bent.py")))["validate"](globals())
    sampling_check()
    published(Path(__file__).with_name("captures.json"))
    for test in ("depth","wax","plane","audit"):
        runpy.run_path(str(Path(__file__).with_name(test+".py")),run_name="__main__")
