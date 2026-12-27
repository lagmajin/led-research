"""Half-space transport, 635 nm, distances in mm. CPU and compact archive tests.
Only a normalized outgoing angular response is available from the paper.
"""

import numpy as np
from pathlib import Path

BASE = Path(__file__).resolve().parent
THETA, MEASURED = np.loadtxt(BASE / "wax-response.csv", delimiter=",").T
assert np.array_equal(THETA, np.arange(-75, 76, 5))
WAVE = 635.0
AOLD = float(np.interp(WAVE, np.linspace(360, 830, 6), [0.62, 0.70, 0.88, 0.94, 0.955, 0.96]))
# mu_t (per mm), single-scattering albedo, HG g, eta, offset r mm, spot radius mm.
MODELS = {
    "caption": (1.5, 2.0 / 3.0, 0.0, 1.4, 1.5, 0.5),
    "optical": (4.4, 2.0 / 3.0, 0.0, 1.4, 1.5, 0.5),
    "farther": (1.5, 2.0 / 3.0, 0.0, 1.4, 4.4, 0.5),
    "smooth-scene": (0.335, AOLD, 0.44, 1.473, 1.5, 0.5),
}


def fresnel(cosine, n1, n2):
    u = np.clip(cosine, 0, 1)
    z = np.sqrt(np.maximum(0.0, 1 - (n1 / n2) ** 2 * (1.0 - u * u)))
    return 0.5 * (
        ((n1 * u - n2 * z) / np.maximum(n1 * u + n2 * z, 1e-40)) ** 2
        + ((n1 * z - n2 * u) / np.maximum(n1 * z + n2 * u, 1e-40)) ** 2
    )


def phase(c, g):
    # Drop the same factor 1/(4*pi) at the connection to the collimated beam.
    return (1 - g * g) / (1 + g * g - 2 * g * np.clip(c, -1, 1)) ** 1.5


def segment(p, d, ci, si, t, R):
    """Expected attenuated beam response at the next collision, before the wall.
    q(s) is the point on the interface from which the beam reaches p+s*d.
    """
    x, y, z = p
    u, v, w = d
    ox = x - z * si / ci
    dx = u - w * si / ci
    a = dx * dx + v * v
    b = dx * ox + v * y
    c = ox * ox + y * y - R * R
    wall = np.where(w < 0.0, z / np.maximum(-w, 1.0e-30), np.inf)
    h = b * b - a * c
    root = np.sqrt(np.maximum(h, 0.0))
    lo = np.maximum(0.0, (-b - root) / np.maximum(1e-28, a))
    hi = np.minimum(wall, (-b + root) / np.maximum(1e-28, a))
    aligned = (a < 1e-28) & (c <= 0)
    lo = np.where(aligned, 0.0, lo)
    hi = np.where(aligned, wall, hi)
    ok = (h > 0.0) & (a >= 1e-28) & (hi > lo) | aligned
    slope = 1.0 + w / ci
    infinite = np.isposinf(hi)
    # On an infinite interval slope is positive. Substitute the limit at +infinity.
    lo = np.where(ok, lo, 0.0)
    hi = np.where(ok & ~infinite, hi, lo)
    length = hi - lo
    base = t * (z / ci + np.minimum(slope * lo, slope * hi))
    delta = t * abs(slope) * length
    phi = np.where(delta == 0.0, 1.0, -np.expm1(-delta) / np.maximum(1e-28, delta))
    integral = t * length * phi
    integral = np.where(infinite, 1.0 / np.maximum(slope, 1.0e-28), integral)
    return np.where(ok, integral * np.exp(-np.maximum(0.0, base)), 0.0)


def ray(angle, model, azimuth=0.0):
    t, rho, g, eta, r, R = model
    si = np.sin(np.deg2rad(20.0)) / eta
    ci = np.sqrt(1.0 - si**2)
    so = np.sin(np.deg2rad(angle)) / eta
    co = np.sqrt(1.0 - so * so)
    az = np.deg2rad(azimuth)
    return np.array([r, 0.0, 0.0]), np.array([so * np.cos(az), so * np.sin(az), co]), ci, si


def single(angle, model, azimuth=0.0):
    t, rho, g, eta, r, R = model
    p, d, ci, si = ray(angle, model, azimuth)
    return rho * phase(-si * d[0] - ci * d[2], g) * segment(p, d, ci, si, t, R)


def estimate(angle, model, count, seed, azimuth=0.0, conditional=True):
    """A separate NumPy implementation. Analog collision payoff or segment expectation.
    Analog termination at absorption / transmission. Return before exit transmission.
    """
    t, rho, g, eta, r, R = model
    a, d, ci, si = ray(angle, model, azimuth)
    p = np.tile(a[:, None], count)
    d = np.tile(d[:, None], count)
    rng = np.random.default_rng(seed)
    idx = np.arange(count)
    order = np.zeros(count, int)
    values = np.zeros((2, count))
    for step in range(2048):
        size = len(idx)
        if not size:
            break
        flight = rng.exponential(1.0 / t, size)
        endpoint = p + d * flight
        inside = endpoint[2] >= 0.0
        if conditional:
            q = segment(p, d, ci, si, t, R)
        else:
            x, y, z = endpoint
            q = np.where(
                inside & ((x - z * si / ci) ** 2 + y * y <= R * R),
                np.exp(-np.maximum(z, 0) * t / ci),
                0.0,
            )
        values[np.minimum(order, 1), idx] += rho * q * phase(-d[0] * si - d[2] * ci, g)
        survival = np.where(inside, rho, fresnel(-d[2], eta, 1.0))
        use = rng.random(size) < survival
        reflect = ~inside
        # Restart with a fresh exponential flight after a specular boundary reflection.
        collision = p + d * (p[2] / np.maximum(-d[2], 1e-30))
        collision[2] = 0.0
        p = np.where(reflect, collision, endpoint)[:, use]
        d[2, reflect] *= -1
        d = d[:, use]
        idx = idx[use]
        order = (order + inside)[use]
        scatter = inside[use]
        u = rng.random(scatter.sum())
        ct = (1 + g * g - ((1 - g * g) / (1 - g + 2 * g * u)) ** 2) / (2 * g) if g else 1 - 2 * u
        phi = rng.random(len(ct)) * 2.0 * np.pi
        st = np.sqrt(np.maximum(0, 1.0 - ct * ct))
        w = d[:, scatter]
        # Orthonormal basis about the incoming direction.
        inv = 1.0 / (1.0 + abs(w[2]))
        sign = np.where(w[2] < 0.0, -1.0, 1.0)
        m = -w[0] * w[1] * inv
        tangent = np.array([1.0 - w[0] ** 2 * inv, m, -sign * w[0]])
        bitangent = np.array([m * sign, sign * (1.0 - w[1] ** 2 * inv), -w[1]])
        d[:, scatter] = w * ct + st * (tangent * np.cos(phi) + bitangent * np.sin(phi))
    else:
        raise ValueError("path tail still active")
    return values.mean(1), values.std(1, ddof=1) / np.sqrt(count)


def statistics(x):
    y = x / x.max()
    e = abs(y - MEASURED)
    return np.array(
        [
            np.sqrt(np.mean(e**2)),
            np.median(e),
            np.percentile(e, 95),
            np.max(e),
            THETA[y.argmax()],
            y[3],
            y[-4],
        ]
    )


def validate():
    assert np.isclose(fresnel(1, 1.0, 1.4), (1 / 6) ** 2)
    assert fresnel(0.1, 1.4, 1.0) == 1.0
    assert np.isclose(segment((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 1.0, 0.0, 1.5, 0.5), 0.5)
    assert np.isclose(segment((0.0, 0.0, 1.0), (0.0, 0.0, -1.0), 1.0, 0.0, 1.5, 0.5), 1.5 * np.exp(-1.5))
    for angle in [-60.0, 0.0, 60.0]:
        model = MODELS["caption"]
        a, b = estimate(angle, model, 131072, 128)
        x, y = estimate(angle, model, 131072, 785, conditional=False)
        print("conditional/analog", angle, a, b, x, y)
        assert abs(a[0] - single(angle, model)) < 1.0e-11
        assert np.all(abs(a - x) <= 6 * np.hypot(b, y) + 1.0e-12)
    print(
        "measured contrast +/-60, ratio, symmetric RMS floor",
        MEASURED[3] - MEASURED[-4],
        MEASURED[3] / MEASURED[-4],
        np.sqrt(np.mean(((MEASURED - MEASURED[::-1]) / 2) ** 2)),
    )
    for name, params in MODELS.items():
        t, rho, g, eta, r, R = params
        print(name, "mfp mm, optical radius", 1 / t, t * r)
        response = 1.0 - fresnel(np.cos(np.deg2rad(THETA)), 1.0, eta)
        print("Fresnel", statistics(response))
        assert np.array_equal(response, response[::-1])
    assert MEASURED[3] / MEASURED[-4] > 3.5


def captured(data):
    result = {}
    perf = data["timing"]
    assert perf["count_per_angle"] == 2097152
    assert data["external"] == [0, 0]
    for key, model in MODELS.items():
        mean = data["gpu"][key + "-segment"]
        other = data["gpu"][key + "-analog"]
        assert mean["count"] == other["count"] == 16777216
        assert mean["conditional"] and not other["conditional"] and mean["seed"] == other["seed"]
        ss, ms = [np.array(mean[k]) for k in ("single", "multi")]
        exact = np.array([single(a, model) for a in THETA])
        direct = abs(exact - ss).max()
        assert direct < 1e-6
        v0, v1 = [np.sum(np.square(row["total_se"])) for row in (other, mean)]
        vs = v1 / v0
        t0, t1 = np.median(np.asarray(perf["times"][key]), axis=1)
        total = ss + ms
        analog = np.array(other["single"]) + np.array(other["multi"])
        err = np.linalg.norm(total - analog) / np.linalg.norm(total)
        assert err < 0.02 and vs < 0.8
        trans = 1.0 - fresnel(np.cos(np.deg2rad(THETA)), 1.0, model[3])
        prediction = total * trans
        raw = np.array(data["beam"][key]["means"])
        ext = raw * (4 * np.pi * model[3] ** 2)
        std = np.array(data["beam"][key]["se"]) * (4 * np.pi * model[3] ** 2)
        delta = abs(ext - prediction)
        relative = 100 * delta.sum() / prediction.sum()
        maximum = 100 * delta.max() / prediction.max()
        z = delta / np.hypot(std, trans * np.array(mean["total_se"]))
        print(
            "beam",
            key,
            "single max, analog relative L2, renderer L1 %, peak %, max standardized",
            *(f"{a:.9g}" for a in (direct, err, relative, maximum, z.max())),
        )
        print(
            "perf",
            key,
            "V ratio, saved %, ms analog/segment, V x time ratio",
            *(f"{a:.6f}" for a in (vs, (1 - vs) * 100, t0, t1, vs * t1 / t0)),
        )
        assert relative < 3.0 and maximum < 4.0 and z.max() < 7.0
        curves = {"full": prediction, "multiple": ms * trans, "renderer": ext}
        if key == "caption":
            curves["reverse"] = prediction[::-1]
            across = data["gpu"][key + "-across"]
            curves["across"] = (np.array(across["single"]) + across["multi"]) * trans
        for tag, x in curves.items():
            print(
                "shape",
                key,
                tag,
                "rmse median p95 max, peak deg, -60, +60",
                *(f"{a:.5f}" for a in statistics(x)),
            )
        assert statistics(prediction)[0] < statistics(trans)[0]
        if key == "caption":
            assert statistics(prediction)[0] < statistics(curves["reverse"])[0]
            assert statistics(prediction)[0] < statistics(curves["across"])[0]
        result[key] = dict((tag, (vals / vals.max()).tolist()) for tag, vals in curves.items())
    return result


if __name__ == "__main__":
    import json

    validate()
    captured(json.loads((BASE / "wax.json").read_bytes()))
