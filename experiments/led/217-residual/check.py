"""Fixed white-preserving fits to an independent measured LED, using derived colorimetry offline."""

from pathlib import Path
import sys
from hashlib import sha256
from xml.etree import ElementTree as ET
import numpy as np


# CIEDE2000 with unit parametric factors, shared with experiment 214.
def de00(first, second):
    L, a, b = np.stack([first, second]).T
    C = np.hypot(a, b).mean(axis=1)

    def ratio(c):
        return np.sqrt(c**7 / (c**7 + 25**7))

    ap = a * (1 + 0.5 * (1 - ratio(C)))[:, None]
    cp = np.hypot(ap, b)
    h = np.degrees(np.arctan2(b, ap)) % 360

    def cos(x):
        return np.cos(np.radians(x))

    def diff(x):
        return x[:, 1] - x[:, 0]

    prod = cp.prod(axis=1)
    dh = diff(h)
    dh = np.where(abs(dh) > 180, dh - 360 * np.sign(dh), dh)
    H = h.mean(axis=1)
    H = np.where(abs(diff(h)) > 180, (H + 180) % 360, H)
    H = np.where(prod == 0, h.sum(axis=1), H)
    T = (
        1
        - 0.17 * cos(H - 30)
        + 0.24 * cos(2 * H)
        + 0.32 * cos(3 * H + 6)
        - 0.20 * cos(4 * H - 63)
    )
    C = cp.mean(axis=1)
    q = (L.mean(axis=1) - 50) ** 2
    dl = diff(L) / (1 + 0.015 * q / np.sqrt(20 + q))
    dc = diff(cp) / (1 + 0.045 * C)
    dH = 2 * np.sqrt(prod) * np.sin(np.radians(dh / 2)) / (1 + 0.015 * C * T)
    rt = -2 * ratio(C) * np.sin(np.radians(60 * np.exp(-(((H - 275) / 25) ** 2))))
    return np.sqrt(dl**2 + dc**2 + dH**2 + rt * dc * dH)


def lab(xyz, white):
    t = xyz / white
    d = 6 / 29
    x, y, z = np.where(t > d**3, np.cbrt(t), t / (3 * d * d) + 4 / 29).T
    return np.c_[116 * y - 16, 500 * (x - y), 200 * (y - z)]


data = Path(__file__).resolve().parents[2] / "simulation"
grid = np.loadtxt(data / "57-cie-multibounce/CIE_xyz_1931_2deg.csv", delimiter=",")
measured = np.loadtxt(
    data / "58-measured-surfaces/tu_berlin_reflectance.csv",
    skiprows=1,
    delimiter=";",
    usecols=range(29),
)
assert np.array_equal(measured[:, 0], np.arange(380, 781, 5))
wl = np.arange(380, 781)
cmf = grid[(grid[:, 0] >= 380) & (grid[:, 0] <= 780)]
assert np.array_equal(wl, cmf[:, 0])
M = cmf[:, 1:]
R = np.array([np.interp(wl, measured[:, 0], row) for row in measured[:, 1:].T])
assert R.shape == (28, 401) and R.min() >= 0 and R.max() <= 1


# No material information enters the white-point solve.
def g(center, sigma):
    return np.exp(-0.5 * ((wl - center) / sigma) ** 2)


bands = np.stack([g(450, 10), g(535, 25), g(625, 20), g(565, 55)])
A = M.T @ bands.T

# Store only the reference white, 28 material XYZs and three scalar summaries.

out = Path(__file__).resolve().parent
raw = data.parents[1] / "renderer/local-data/acuvivid.spdx"
C = A[:, :3]
direction = np.r_[-np.linalg.solve(C, A[:, 3]), 1]
N = direction @ bands
assert np.linalg.norm(N @ M) < 1e-10 and np.linalg.norm(N) > 0


def reference():
    payload = raw.read_bytes()
    assert (
        sha256(payload).hexdigest()
        == "23db51350e2e911fd76289c39811a1cc143651de40e61c47ae7d42b001f2e5b8"
    )
    nodes = ET.fromstring(payload).findall(".//{*}SpectralData")
    weights = np.array([[float(e.attrib["wavelength"]), float(e.text)] for e in nodes])
    assert np.array_equal(weights[:, 0], np.arange(350, 851))
    src = weights[30:431, 1]
    assert np.min(src) >= 0
    s = src * 500 / (683 * src @ M[:, 1])
    return np.vstack(
        [
            683 * s @ M,
            683 * (R * s) @ M,
            [s @ s, s @ N, s @ (np.linalg.solve(C, s @ M) @ bands[:3])],
        ]
    ), s


if "--prepare" in sys.argv:
    np.savetxt(out / "responses.csv", reference()[0], delimiter=",", fmt="%.16e")
values = np.loadtxt(out / "responses.csv", delimiter=",")
source = None
if raw.exists() or "--measured" in sys.argv:
    table, source = reference()
    np.testing.assert_allclose(values, table, rtol=1e-12, atol=1e-15)
    print("UL input verified")
else:
    print("offline: derived values only")
white = values[0]
xyz = values[1:29]
ss, sn, s0 = values[29]
assert abs(white[1] - 500) < 1e-10 and xyz.shape == (28, 3)
base = np.r_[np.linalg.solve(C, white / 683), 0]
assert np.all(direction[:3] < 0) and np.all(base[:3] > 0)
limit = np.min(-base[:3] / direction[:3])
start = base @ bands
proj = sn - start @ N
opt = np.clip(proj / (N @ N), 0, limit)
assert 0 < opt < limit
print("white, upper limit", white, limit)
V = 683 * (R * N) @ M
B = 683 * (R * start) @ M


def fit(mask):
    return np.clip(np.sum(V[mask] * (xyz - B)[mask]) / np.sum(V[mask] ** 2), 0, limit)


train = np.arange(len(R)) % 2 == 0
target = fit(train)
print("fit t", target)
print("target on swapped training", fit(~train))


def error(t):
    coeff = base + t * direction
    spd = coeff @ bands
    assert np.min(coeff) > -1e-12 and np.max(abs(683 * spd @ M - white)) < 1e-9
    pred = B + t * V
    assert np.max(abs(pred - 683 * (R * spd) @ M)) < 1e-9

    delta = t * t * (N @ N) - 2 * t * proj
    if source is not None:
        assert np.isclose(
            delta,
            np.sum((spd - source) ** 2) - np.sum((start - source) ** 2),
            atol=1e-14,
        )
        assert np.isclose(
            np.sum((spd - source) ** 2), ss + start @ start - 2 * s0 + delta, atol=1e-14
        )
    e = de00(lab(pred, white), lab(xyz, white))
    return delta / ss, e


def report(t):
    delta, e = error(t)
    print("t, rel norm", t, np.sqrt((ss + start @ start - 2 * s0) / ss + delta))
    for m in [~train, np.ones_like(train)]:
        v = e[m]
        print(
            "count mean median p95 max >1",
            len(v),
            v.mean(),
            np.median(v),
            np.percentile(v, 95),
            v.max(),
            sum(v > 1),
        )
    return e


e0, e1, e2 = map(report, [0, opt, target])
print("worse all, held", sum(e1 > e0), sum(e1[~train] > e0[~train]))
print("held swap", *[error(t)[1][train].mean() for t in [0, opt, fit(~train)]])
assert error(opt)[0] < 0 and e1[~train].mean() > e0[~train].mean()
for mask in [train, ~train]:
    best = fit(mask)
    sq = lambda t: np.sum((B[mask] + t * V[mask] - xyz[mask]) ** 2)
    assert sq(best) <= min(sq(t) for t in np.linspace(0, limit, 1001)) + 1e-10
print("training scalar candidates, analytic", 1001, 1)

rng = np.random.default_rng(217)
for trial in rng.uniform(0, limit, 32):
    assert error(trial)[0] >= error(opt)[0] - 1e-13
assert e2[~train].max() < 1 and e2[~train].mean() < e0[~train].mean()
assert np.count_nonzero(e1 > e0) == 24
assert error(fit(~train))[1][train].mean() < e0[train].mean()
print("fit saving percent", 100 * (1 - 1 / 1001))
