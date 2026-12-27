"""Explicit directional-source connection at the meter, for a straight two-pane path."""

from day144 import prev, mi, old, np, prepare, out, train, test
from lightlab import WEIGHTS


from functools import lru_cache

@lru_cache(None)
def table_data():
    return np.loadtxt(prev.d.find("*Glazing.usr"), skiprows=22)

def trans(mu):
    n = 1.52
    ct = np.sqrt(1 - (1 - mu**2) / n**2)
    R = 0.5 * (((mu - n * ct) / (mu + n * ct)) ** 2 + ((n * mu - ct) / (n * mu + ct)) ** 2)
    R0 = ((n - 1) / (n + 1)) ** 2
    table = table_data()
    T0 = np.interp(prev.d.nm, 1000 * table[:, 0], table[:, 1])
    T = ((1 - R) / (1 + R)) ** 2 * (T0 * ((1 + R0) / (1 - R0)) ** 2) ** (1 / ct)
    assert np.all((T >= 0) & (T <= 1))
    if mu == 1:
        assert np.allclose(T, T0)
    return T


def trace(sc, w, eye):
    ray = mi.Ray3f(eye, w)
    for target in ["pane1", "pane0", None]:
        hit = sc.ray_intersect(ray)
        key = hit.shape[0].id() if hit.is_valid()[0] else None
        if key != target:
            if key is None:
                raise ValueError("open aperture without both panes")
            return False
        if key is None:
            return True
        ray = hit.spawn_ray(mi.Vector3f(w))


def run(cases, name):
    sc, _ = prepare("full", False)
    W = WEIGHTS[20:421].copy()
    W[[0, -1]] *= 0.5
    trans(1.0)
    rows = []
    for day, h in cases:
        _, beam, w = old.inputs(day, h)
        xyz = (beam * trans(abs(w[0]))) @ W
        for i, (eye, n) in enumerate(zip(prev.d.eyes, prev.d.normals)):
            cosine = max(0, np.dot(n, w))
            ok = cosine > 0 and trace(sc, w, eye)
            rows.append([day, h, i + 1, int(ok), cosine, *(xyz * cosine * ok)])
    np.savetxt(
        out / (name + "_direct.csv"),
        rows,
        delimiter=",",
        fmt="%.10g",
        header="day,h,desk,open,cos,XYZ[3]",
    )


if __name__ == "__main__":
    import sys

    for name in sys.argv[1:]:
        t = np.loadtxt(out / (name + ".csv"), delimiter=",")
        run(t[::3, :2].astype(int), name)

    path = next((old.prev.root / "Measurements/SkyIrradiance/Raw_csv-txt").glob("DL_NL*"))
    raw = path.read_text(encoding="utf-8-sig").splitlines()
    rows = []
    for day in (9, 11):
        for s in raw:
            if s.startswith(f"{day:02}/03/2020 ") and s[11:16] in ("15:59", "16:00", "16:01"):
                rows.append([day, 60 * int(s[11:13]) + int(s[14:16]) - 960, float(s.split(",")[1])])
    np.savetxt(out / "timing.csv", rows, delimiter=",", fmt="%.8g")
