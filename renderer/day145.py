"""March afternoon solar-disk quadrature. Minute input is piecewise constant."""

from pathlib import Path
import numpy as np
import day143 as p
from day143 import old, mi, d
from day144_direct import trans
from functools import lru_cache

out = Path(__file__).parent / "output145"
out.mkdir(exist_ok=True)
R = np.radians(0.266)
offsets = np.arange(-3, 4)
weights = np.array([[0, 0, 0, 1, 0, 0, 0], [0, 0, 1, 1, 1, 0, 0], [0.5, 1, 1, 1, 1, 1, 0.5]])
weights /= weights.sum(1, keepdims=True)


def rawdata():
    raw = next((old.prev.root / "Measurements/SkyIrradiance/Raw_csv-txt").glob("DL_NL*"))
    return {
        s[:16]: [float(x) for x in s.split(",")[1:3]]
        for s in raw.read_text(encoding="utf-8-sig").splitlines()[1:]
        if "/03/2020 " in s and s[11:13] in ("15", "16")
    }


weather = rawdata()


def position(day, h):
    return d.solar(h, date=f"2020-03-{day:02}")


@lru_cache(None)
def minutes(day, h):
    dew = old.record("DewPointTemperature", day, h)[0]
    vals = []
    for k in offsets:
        m = round(h * 60) + k
        b, a = weather[f"{day:02}/03/2020 {m // 60:02}:{m % 60:02}"]
        vals.append(old.perez(position(day, m / 60)[2], a, max(0, b), dew))
    return np.array(vals)


@lru_cache(None)
def source(day, h):
    if day < 13:
        return old.inputs(day, h)
    w = position(day, h)
    b, a = d.atmosphere(d.nm, w[2], 0)
    S, B = minutes(day, h)[3]
    return a * S / (old.W @ a), b * B / (old.W @ b), w


def disk(w, n):
    i = np.arange(n)
    # Uniform solid angle on a cone.
    c = 1 - (1 - np.cos(R)) * (i + 0.5) / n
    u = np.cross(w, [0, 0, 1])
    u /= np.linalg.norm(u)
    phase = i * (np.pi * (3 - np.sqrt(5)))
    return c[:, None] * w + np.sqrt(1 - c * c)[:, None] * (
        np.cos(phase)[:, None] * u + np.sin(phase)[:, None] * np.cross(w, u)
    )


def prepare(meters):
    return p.prepare(4, meters, suffix="time145", source=source)


def visibility(sc, q, eye):
    v = mi.Vector3f(q.T.copy())
    ray = mi.Ray3f(mi.Point3f(eye), v)
    ok = True
    for name in ("pane1", "pane0"):
        hit = sc.ray_intersect(ray)
        ok = ok & (hit.shape == next(x for x in sc.shapes() if x.id() == name))
        ray = hit.spawn_ray(v)
    return np.asarray(ok & ~sc.ray_test(ray)).copy()


def direct(sc, day, h, n):
    w = position(day, h)
    centers = np.array([position(day, h + k / 60) for k in offsets])
    q = np.vstack([w] + [disk(c, n) for c in centers])
    beam = source(day, h)[1]
    if old.W @ beam < 1e-7:
        beam = d.atmosphere(d.nm, w[2], 0)[0]
    y = beam * old.W / (old.W @ beam)
    mu = abs(q[:, 0])
    grid = np.linspace(mu.min(), mu.max(), 32)
    T = np.interp(mu, grid, [trans(m) @ y for m in grid])
    result = []
    for eye, normal in zip(d.eyes, d.normals):
        v = visibility(sc, q, eye)
        k = v * T * np.maximum(q @ normal, 0)
        K = k[1:].reshape(7, n).mean(1) / ((1 + np.cos(R)) / 2)
        result.append([k[0], *K, *v[1:].reshape(7, n).mean(1)])
    return np.array(result)


def run():
    days = (9, 11, 2, 3, 13, 14, 17)
    sc, init = prepare(False)
    init(16, 9)
    mc, update = prepare(True)
    sun = mi.traverse(next(e for e in mc.emitters() if e.id() == "sun"))
    rows = []
    for day in days:
        for j in range(158, 166):
            h = j / 10
            # No matching HDR within five seconds in the public archive.
            if (day == 2 and j < 160) or (day == 14 and j > 162):
                continue
            light = minutes(day, h)
            ref = old.prev.observed(day, h)[:, 0]
            assert np.isfinite(ref).all() and np.isfinite(light).all()
            update(h, day)
            beam = source(day, h)[1]
            if old.W @ beam < 1.0e-7:
                beam = d.atmosphere(d.nm, position(day, h)[2], 0)[0]
            sun["irradiance.values"] = mi.Float(beam * 50000 / (old.W @ beam))
            sun.update()
            F = old.prev.meter(mc, 262144, 142)[:, 1]
            sun["irradiance.values"] = mi.Float(np.full(401, 1e-16))
            sun.update()
            S = old.prev.meter(mc, 262144, 142)[:, 1]
            a = direct(sc, day, h, 512)
            b = direct(sc, day, h, 4096)
            print(day, h, b[:, 11], flush=True)
            for i in range(3):
                rows.append([day, h, i + 1, ref[i], F[i], S[i], *light.T.ravel(), *b[i], *a[i, 1:8]])
    np.savetxt(
        out / "audit.csv",
        rows,
        delimiter=",",
        fmt="%.11g",
        header="day,hour,seat,ref_lx,sky_plus_50klx_beam_lx,sky_lx,DHI_lx[7],DNI_lx[7],point_factor,disk_factor[7],visible[7],coarse_factor[7]",
    )


if __name__ == "__main__":
    run()
