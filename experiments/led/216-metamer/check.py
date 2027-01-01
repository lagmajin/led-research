"""A same-white LED pair, held-out materials and an exact one-coordinate correction."""

from pathlib import Path
import sys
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
one = np.array([1.5, 0, 0, 1.0])
two = np.r_[np.linalg.solve(A[:, :3], A @ one), 0.0]
assert two.min() >= 0 and np.linalg.matrix_rank(A) == 3
scale = 500 / (683 * (A @ one)[1])
pair = scale * np.stack([one, two]) @ bands
W = 683 * pair @ M
white = W[0]
if "--tables" in sys.argv:
    np.savetxt(
        sys.stdout,
        np.c_[wl, pair.T, R.T],
        delimiter=",",
        header="nm,SPD1,SPD2,reflectances 1..28",
    )
print("weights", two)
for v in W:
    print("white XYZ xy", v, (v / v.sum())[:2])
print("white max", np.max(abs(W[0] - W[1])))
assert np.max(abs(W[0] - W[1])) < 1e-10
assert abs(white[1] - 500) < 1e-10 and pair.min() >= 0
print(
    "5nm max white mismatch",
    abs(683 * 5 * (pair[0, ::5] - pair[1, ::5]) @ M[::5]).max(),
)
# 28 direct cases and 406 distinct two-reflector products including self.
i, j = np.triu_indices(len(R))
for label, rho in [("direct", R), ("double", R[i] * R[j])]:
    first, second = (683 * (rho * s) @ M for s in pair)
    errors = de00(lab(first, white), lab(second, white))
    k = errors.argmax()
    print(
        label,
        len(errors),
        "mean median p95 max",
        errors.mean(),
        np.median(errors),
        np.percentile(errors, 95),
        errors[k],
        "count>1",
        (errors > 1).sum(),
        "index",
        k + 1 if label == "direct" else (int(i[k] + 1), int(j[k] + 1)),
    )
    print("worst XYZ", first[k], second[k])
    if "--tables" in sys.argv:
        indices = np.arange(1, len(R) + 1)
        ids = np.c_[indices, indices * 0] if label == "direct" else np.c_[i + 1, j + 1]
        np.savetxt(
            sys.stdout,
            np.c_[ids, first, second, errors],
            delimiter=",",
            header=label + " id1,id2,X1,Y1,Z1,X2,Y2,Z2,DE00",
        )
    # Precompute response to four spectral basis vectors, then reconstruct
    # arbitrary mixtures from three white coordinates and yellow amplitude.
    B = np.array([683 * (rho * b) @ M for b in bands])
    K = np.linalg.solve(A[:, :3].T, B[:3].reshape(3, -1))
    correction = B[3].ravel() - A[:, 3] @ K
    rng = np.random.default_rng(216)
    u = rng.random((32, 4)) * scale
    exact = ((u @ bands)[:, None, :] * rho) @ (683 * M)
    approx = ((u @ A.T) @ K + u[:, 3, None] * correction).reshape(exact.shape)
    print("packed XYZ max", abs(approx - exact).max())
    assert abs(approx - exact).max() < 1e-9
    assert np.allclose((pair[0] @ M) @ K, (pair[1] @ M) @ K)
    assert errors.max() > 1
    assert np.allclose((second - first).ravel(), -scale * correction, atol=1e-10)
    assert (errors > 1).sum() == (23 if label == "direct" else 394)
    assert k == 6 if label == "direct" else i[k] == j[k] == 3
    first5, second5 = (683 * 5 * (rho[:, ::5] * s[::5]) @ M[::5] for s in pair)
    err5 = de00(lab(first5, white), lab(second5, white))
    print(
        "5nm delta E00 absolute difference mean max",
        abs(err5 - errors).mean(),
        abs(err5 - errors).max(),
    )
    # Unit grey is insensitive to all white-preserving spectral perturbations.
    assert np.allclose(0.25 * W[0], 0.25 * W[1], atol=1e-10)
    if label == "direct":
        # Sharma et al. CIEDE2000 test pair 1.
        e = de00(
            np.array([[50.0, 2.6772, -79.7751]]), np.array([[50.0, 0.0, -82.7485]])
        )
        assert np.isclose(e[0], 2.0425, atol=0.00005)
        print("DE00 check", e[0])
print(
    "per response products, saving percent", 3 * len(wl), 3 * 4, 100 * (1 - 4 / len(wl))
)
