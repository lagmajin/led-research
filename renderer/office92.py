"""Reduced EL_NL geometry. Run with uv run --python 3.12 --with numba --with rhino3dm."""

from pathlib import Path
import sys
import numpy as np, rhino3dm, json
from numba import njit, prange, set_num_threads
from math import sqrt, pi, sin, cos, atan2, acos

set_num_threads(4)
root = Path(__file__).parent
data = root / "local-data/zen92/Data"
out = root / "output92-validation"
out.mkdir(exist_ok=True)
doc = rhino3dm.File3dm.Read(str(next(data.rglob("*Lark.3dm"))))
assert doc.Settings.ModelUnitSystem == rhino3dm.UnitSystem.Meters


def bounds(i):
    b = list(doc.Objects)[i].Geometry.GetBoundingBox(True)
    return np.array([[v.X, v.Y, v.Z] for v in (b.Min, b.Max)])


def refl(name):
    vals = next(data.rglob("*_" + name + "_Radiance.txt")).read_text().split()
    return float(np.dot(np.array(vals[-5:-2], float), [0.265, 0.67, 0.065]))


panels = np.array([bounds(i)[0] for i in (65, 66)])
eyes = np.array([bounds(i)[0] for i in (5, 6, 58)])
normals = np.array([[-1.0, 0, 0], [0.0, -1.0, 0], [-1.0, 0, 0]])
rect = []


def add(k, c, x0, x1, y0, y1, mat):
    rect.append([k, c, x0, x1, y0, y1, refl(mat)])


# Cyclic coordinates: x-normal planes use y,z. y-normal planes use z,x.
add(2, 10.1, 0.198, 5.564, -5.737, -2.89, "GreyCarpet")
add(2, 12.784, 0.198, 5.564, -5.737, -2.89, "WhiteCeiling")
add(0, 0.198, -5.737, -2.89, 10.1, 12.784, "WhiteWindowShading")
add(0, 5.564, -5.737, -2.89, 10.1, 12.784, "WhitePlasterWall")
add(1, -5.737, 10.1, 12.784, 0.198, 5.564, "WhitePlasterWall")
add(1, -2.89, 10.1, 12.784, 0.198, 5.564, "WhitePlasticPartition")
for i in (15, 24, 55, 12, 21, 52):
    a, b = bounds(i)
    k = int(np.argmin(b - a))
    l = (k + 1) % 3
    m = (k + 2) % 3
    add(
        k,
        b[k],
        a[l],
        b[l],
        a[m],
        b[m],
        "GreyTableTop" if i in (15, 24, 55) else "BlackScreenWindow",
    )
rect = np.array(rect)
ies = np.fromstring(
    next(data.rglob("*LEDCOOL*.ies")).read_text().split("TILT=NONE")[1], sep=" "
)
assert list(ies[3:7]) == [35, 19, 1, 2]
angles = ies[13:48]
intensities = ies[67:].reshape(19, 35) * ies[2]
side = length = ies[7]
fl = "--fluorescent" in sys.argv
if fl:
    from lightlab.fluorescent import Fluorescent

    fixture = Fluorescent(depth=0.8)
    panels = np.array([bounds(i)[0] for i in (63, 64)])
    side, length = fixture.width, fixture.length
    angles, intensities = np.arange(0., 91., 5.), fixture.cd
    edge, depth = fixture.edge, fixture.depth
else:
    edge, depth = 0.06, 0.0


@njit
def intensity(d):
    theta = acos(min(1.0, abs(d[2]))) * 180 / pi
    phi = atan2(abs(d[1]), abs(d[0])) * 36 / pi
    if fl:
        phi = atan2(abs(d[0]), abs(d[1])) * 12 / pi
    i = min(len(intensities)-2, int(phi))
    j = max(0, min(len(angles)-2, np.searchsorted(angles, theta) - 1))
    f = phi - i
    t = (theta - angles[j]) / (angles[j + 1] - angles[j])
    return (1 - f) * ((1 - t) * intensities[i, j] + t * intensities[i, j + 1]) + f * (
        (1 - t) * intensities[i + 1, j] + t * intensities[i + 1, j + 1]
    )


@njit
def hit(o, d, limit):
    idx = -1
    for i in range(len(rect)):
        r = rect[i]
        k = int(r[0])
        if abs(d[k]) < 1.0e-10:
            continue
        t = (r[1] - o[k]) / d[k]
        if t < 1e-6 or t >= limit:
            continue
        l = (k + 1) % 3
        m = (k + 2) % 3
        if r[2] <= o[l] + t * d[l] <= r[3] and r[4] <= o[m] + t * d[m] <= r[5]:
            idx = i
            limit = t
    return idx, limit


@njit
def direct(p, n):
    result = 0.0
    for light in panels:
        d = light - p
        if d[2] <= 0:
            continue
        d[0] += side * (np.random.random() - 0.5)
        dy = length * (np.random.random() - 0.5)
        d[1] += dy
        u = max(0., 1 - (length/2 - abs(dy))/edge)
        profile = (1 - depth*u*u)/(1 - 2*edge*depth/(3*length))
        dist = sqrt(d @ d)
        d /= dist
        c = d @ n
        if c > 0 and hit(p, d, dist - 1e-6)[0] < 0:
            result += profile * c * intensity(d) / (dist * dist)
    return result


@njit
def cosine(n):
    k = np.argmax(np.abs(n))
    u = np.random.random()
    phi = 2 * pi * np.random.random()
    d = n * sqrt(1 - u)
    d[(k + 1) % 3] = sqrt(u) * cos(phi)
    d[(k + 2) % 3] = sqrt(u) * sin(phi)
    return d


@njit
def trace(p, d, levels, camera):
    result = 0.0
    weight = 1.0
    for j in range(levels):
        i, t = hit(p, d, 1e5)
        if i < 0:
            break
        p = p + t * d
        if i == 1 and not fl:
            for light in panels:
                if abs(p[0] - light[0]) < side / 2 and abs(p[1] - light[1]) < side / 2:
                    if j == 0 and camera:
                        return intensity(d) / (side**2 * abs(d[2]))
                    return result
        k = int(rect[i, 0])
        n = np.zeros(3)
        n[k] = -1.0 if d[k] > 0 else 1.0
        weight *= rect[i, 6]
        result += weight * direct(p, n) / pi
        d = cosine(n)
    return result


@njit(parallel=True)
def run():
    vals = np.zeros((48, 3, 3))
    for m in prange(48):
        np.random.seed(9200 + m)
        for i in range(3):
            for j in range(2000):
                p = eyes[i]
                n = normals[i]
                vals[m, i, 0] += direct(p, n)
                for k in range(2):
                    vals[m, i, k + 1] += pi * trace(p, cosine(n), 8 + 8 * k, False)
    return vals / 2000


@njit(parallel=True)
def image():
    result = np.zeros((318, 318))
    for y in prange(318):
        np.random.seed(19200 + y)
        for x in range(318):
            dx = (x - 158.5) / 159
            dy = (158.5 - y) / 159
            r = sqrt(dx * dx + dy * dy)
            if r > 1:
                continue
            t = pi * r / 2
            d = np.array([-dx * sin(t) / r, -cos(t), dy * sin(t) / r])
            for j in range(32):
                result[y, x] += trace(eyes[1], d, 16, True) / 32
    return result


v = run()
print(
    "direct, indirect8, indirect16",
    v.mean(0),
    "total16",
    v[:, :, [0, 2]].sum(2).mean(0),
    "stderr",
    v[:, :, [0, 2]].sum(2).std(0, ddof=1) / np.sqrt(48),
    flush=True,
)
if fl:
    measured = np.array([np.loadtxt(next(data.rglob(f"EL_NL_FL_Desk{i}_Vertical.csv")),
                                    delimiter=",", skiprows=1, usecols=3).mean() for i in (1,2,3)])
    predicted = v[:, :, [0, 2]].sum(2).mean(0)
    print("measured, signed error, error with LLF 0.8", measured, predicted-measured, .8*predicted-measured)
    sys.exit()
np.save(out / "office_samples.npy", v)
np.save(out / "office.npy", image())
