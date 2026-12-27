"""Cylindrical symmetry of the *gas*, not of the char. Everything here is in SI."""

from pathlib import Path
import runpy
import numpy as np

# A polyline with rounded joints. Temperature is a position on the filament,
# not gas temperature. These example dimensions are not fitted to a photograph.
NODES = np.array(
    [
        [0.0, 0.0, 0.65, 670.0],
        [-0.14, 0.06, 3.11, 700.0],
        [-0.034, 0.07, 4.43, 790.0],
        [0.384, -0.05, 5.62, 940.0],
        [1.12, -0.10, 6.14, 1130.0],
        [2.12, -0.16, 6.02, 1270.0],
        [2.58, -0.25, 5.49, 1400.0],
    ]
)
NODES[:, :3] *= 0.001
RADII = np.array([0.65, 0.62, 0.59, 0.566, 0.492, 0.433]) * 0.001
MAX_R, MAX_Z = 0.0032, 0.0072
R, H = 0.0055, 0.016


def hit(p, d, ops=np):
    """Nearest opaque point to a viewer along +d. p is anywhere on the line.
    Evaluate the union of capsules via infinite cylinder and end sphere roots.
    The same algebra also traces Dr.Jit arrays. d has unit length.
    """
    pick = ops.where if ops is np else ops.select

    def dot(a, b):
        return sum(x * y for x, y in zip(a, b))

    def sub(a, b, k=1.0):
        return tuple(x - y * k for x, y in zip(a, b))

    def add(a, b, k):
        return tuple(x + y * k for x, y in zip(a, b))

    best = d[0] * 0.0 - 1.0
    temp = d[0] * 0.0 + 670.0
    for j, rad in enumerate(RADII):
        A = NODES[j, :3].tolist()
        B = NODES[j + 1, :3].tolist()
        L = float(np.linalg.norm(np.subtract(B, A)))
        E = [(b - a) / L for a, b in zip(A, B)]
        rad = float(rad)
        U = sub(p, A)
        de, ue = dot(d, E), dot(U, E)
        m = sub(d, E, de)
        v = sub(U, E, ue)
        q = dot(m, m)
        t0 = -dot(v, m) / ops.maximum(q, 1e-10)
        foot = add(v, m, t0)
        h2 = rad * rad - dot(foot, foot)
        side = t0 + ops.sqrt(ops.maximum(0.0, h2) / ops.maximum(q, 1e-10))
        axial = ue + side * de
        valid = (h2 >= 0.0) & (q > 1e-10) & (axial >= 0.0) & (axial <= L)
        t = pick(valid, side, -1.0)
        for cap in (A, B):
            V = sub(p, cap)
            t0 = -dot(V, d)
            foot = add(V, d, t0)
            h2 = rad * rad - dot(foot, foot)
            t = ops.maximum(t, pick(h2 >= 0.0, t0 + ops.sqrt(ops.maximum(0.0, h2)), -1.0))
        u = ops.clip((ue + t * de) / L, 0.0, 1.0)
        T = float(NODES[j, 3]) * (1.0 - u) + float(NODES[j + 1, 3]) * u
        temp = pick(t > best, T, temp)
        best = ops.maximum(t, best)
    ok = best > -0.5
    return ok, add(p, d, pick(ok, best, 0.0)), temp, best


def outward(ref, r, z, phi, a, steps=128, xp=np, model="zoned"):
    """Gas integral from a general endpoint outward. phi is cos(relative azimuth).
    a is the elevation in sphere coordinates, not in world coordinates.
    """
    c, s = xp.cos(a), xp.sin(a)
    x, y = r / R, z / H - 1.0
    h = x * phi * c + y * s
    t = xp.maximum(0.0, xp.sqrt(xp.maximum(0.0, h * h + 1 - x * x - y * y)) - h)
    # Extend the interpolant smoothly past the boundary on grid nodes outside
    # the domain of the solid. Only inside endpoints are queried.
    u = t[..., None] * (1.0 - (xp.arange(steps, dtype=r.dtype) + 0.5) / steps)
    w = c[..., None] * u
    r0 = R * xp.sqrt(xp.maximum(0.0, x[..., None] ** 2 + w * w + 2.0 * w * (x * phi)[..., None]))
    z0 = z[..., None] + H * s[..., None] * u
    ds = (t * xp.sqrt((c * R) ** 2 + (s * H) ** 2) / steps)[..., None]
    T, k, _ = ref["profile"](r0, z0, xp, model)
    dt = ds * k
    data = (
        T,
        dt,
        xp.cumsum(dt, axis=-1) - dt,
        True,
        dt.sum(axis=-1),
        ref["chem_source"](r0, z0, xp, model) * ds,
    )
    return xp.stack(
        [
            *[ref["integrate"](data, float(l), xp=xp) for l in ref["NODES"]],
            xp.exp(-data[4]),
            ref["line"](data, ref["CH_CENTER"], xp),
        ],
        axis=-1,
    )


def coords(e, d):
    r = np.hypot(e[0], e[1])
    h = np.hypot(d[0], d[1])
    az = np.clip((e[0] * d[0] + e[1] * d[1]) / np.maximum(1e-16, h * r), -1, 1)
    return r, e[2], az, np.arctan2(d[2] / H, h / R)


def signed_distance(x):
    best = np.full(x.shape[1], np.inf)
    for j, r in enumerate(RADII):
        o = NODES[j, :3, None]
        u = NODES[j + 1, :3, None] - o
        loc = np.clip(((x - o) * u).sum(0) / (u * u).sum(), 0.0, 1.0)
        best = np.minimum(best, np.linalg.norm(x - o - u * loc, axis=0) - r)
    return best


def lines(n=4096):
    rng = np.random.default_rng(1284)
    z = rng.uniform(-1.0, 1.0, n)
    psi = rng.uniform(0.0, 2 * np.pi, n)
    d = np.array([np.cos(psi) * np.sqrt(1 - z * z), np.sin(psi) * np.sqrt(1 - z * z), z])
    p = rng.uniform([-0.002, -0.002, 0.0], [0.003, 0.002, 0.007], (n, 3)).T
    return p, d


def radiance(ref, p, d, w, steps=128, ch=1.0, model="zoned"):
    """Physical line, origin in bottom coordinates. No LUT or mesh traversal."""
    ok, pt, temp, t = hit(p, d)
    diag = np.array([R, R, H])[:, None]
    q = (p - [[0.0], [0.0], [H]]) / diag
    direction = d / diag
    direction /= np.linalg.norm(direction, axis=0)
    phi = np.arctan2(direction[1], direction[0])
    sin = direction[2]
    cos = np.hypot(direction[0], direction[1])
    b = q[1] * np.cos(phi) - q[0] * np.sin(phi)
    v = q[2] * cos - sin * (q[0] * np.cos(phi) + q[1] * np.sin(phi))
    data = ref["trace"](b, v, np.arctan2(sin, cos), steps, branch="full", model=model)
    data[ok] = outward(ref, *coords(np.array(pt)[:, ok], d[:, ok]), steps, model=model)
    data[:, 4] *= ch
    raw = ref["recover"](data, w)
    raw[ok] += ref["planck"](w, temp[ok, None]) * data[ok, 3, None] ** (550.0 / w)
    return raw, np.where(ok, 0.0, data[:, 3])


def power(ref, yaw=0.0, side=128, ch=1.0, model="zoned"):
    u = (np.arange(side) + 0.5) * 2 / side - 1
    b, v = np.meshgrid(u, u)
    res = 0.0
    c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    for i in range(0, side, 8):
        x, z = R * b[i : i + 8].ravel(), H * (v[i : i + 8].ravel() + 1.0)
        p = np.array([c * x, s * x, z])
        d = np.tile(np.array([s, -c, 0.0])[:, None], (1, len(x)))
        raw, _ = radiance(ref, p, d, ref["W"], ch=ch, model=model)
        res += ref["xyz"](raw)[:, 1].sum()
    return res * (4 * R * H / side**2)


def validate(ref):
    p, d = lines()
    ok, pt, temp, t = hit(p, d)
    e = np.array(pt)[:, ok]
    dist = signed_distance(e)
    inside = np.array([R, R, H])[:, None]
    print(
        "bent: lines, hits, max surface distance (m), max ellipsoid coordinate",
        len(ok),
        ok.sum(),
        abs(dist).max(),
        np.linalg.norm((e - [[0], [0], [H]]) / inside, axis=0).max(),
    )
    assert abs(dist).max() < 1e-12 and np.all(signed_distance(e + 1e-7 * d[:, ok]) > 0.0)
    # Independent sampled distance along the line, including rays with no hit.
    earlier = np.full(len(ok), -1.0)
    for t0 in np.linspace(-0.009, 0.009, 901):
        earlier[signed_distance(p + d * t0) <= 0] = t0
    assert not np.any((earlier > -0.5) & ~ok)
    seen = ok & (earlier > -0.5)
    gaps = t[seen] - earlier[seen]
    print(
        "bent: 20um stepper missed intersections, median/p99/max gap um",
        (ok & ~seen).sum(),
        *np.percentile(gaps * 1e6, [50, 99, 100]),
    )
    assert gaps.min() > -1e-10 and np.percentile(gaps, 99) <= 0.00002001
    r, z, phi, a = coords(e, d[:, ok])
    assert r.max() < MAX_R and z.max() < MAX_Z

    def evaluate(n):
        v = outward(ref, r, z, phi, a, n)
        w = ref["W"]
        return ref["recover"](v, w) + ref["planck"](w, temp[ok, None]) * v[:, 3, None] ** (550.0 / w)

    true = ref["xyz"](evaluate(512))
    for n in [32, 64, 128]:
        y = ref["xyz"](evaluate(n))[:, 1]
        err = abs(y - true[:, 1])
        print(
            "bent: steps",
            n,
            "relative Y L1, peak-normalized max",
            err.sum() / true[:, 1].sum(),
            err.max() / true[:, 1].max(),
        )
    assert err.sum() / true[:, 1].sum() < 0.001
    for az in (0, 90, 180, 270):
        print("bent: 128x128 horizontal yaw and cd", az, power(ref, az))
    print(
        "bent: 192x192 horizontal cd and reduced CH", power(ref, side=192), power(ref, side=192, ch=0.22)
    )
    print("bent: 80% radius, 192x192 cd at reduced CH", power(ref, side=192, ch=0.22, model="narrow"))


if __name__ == "__main__":
    validate(runpy.run_path(str(Path(__file__).with_name("check.py"))))
