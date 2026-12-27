"""Joint disk and aperture quadrature on 145's measured afternoons."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import day145 as m
from day145 import d, mi, np, Path, old

out = Path(__file__).parent / "output146"
out.mkdir(exist_ok=True)
data = np.loadtxt(out.parents[1] / "experiments/radiometry/145-disk/audit.csv", delimiter=",")


def limb(n):
    x = 1000 / d.nm
    alpha = np.interp(x, [2.4, 2.8], [-0.023 + 0.292 * 2.4, -0.507 + 0.441 * 2.8])
    alpha = np.where(x <= 2.4, -0.023 + 0.292 * x, alpha)
    c = 1 - (1 - np.cos(m.R)) * (np.arange(n) + 0.5) / n
    mu = np.sqrt(np.maximum(0, 1 - (1 - c * c) / np.sin(m.R) ** 2))
    L = mu[:, None] ** alpha
    return L / (c @ L / n)


def prepare(mm, meters=False, frame=False):
    def edit(obj):
        if mm:
            name = "WhiteWindowFrame" if frame else "WhiteWindowShading"
            center, span = (-2.8685, 5.161) if frame else (-5.157, 0.12)
            T = d.T
            obj[name]["to_world"] = (
                T.translate([0, center, 0])
                @ T.scale([1, 1 + mm * 0.001 / span, 1])
                @ T.translate([0, -center, 0])
            )

    return m.p.prepare(
        4, meters, suffix="new146" + str(mm + 10) + str(int(frame)), customize=edit, source=m.source
    )


def aperture(n):
    rng = np.random.default_rng(146)
    r = np.sqrt((np.arange(n) + 0.5) / n)
    a = rng.permutation(n) * np.pi * 2 / n
    return np.c_[r * np.cos(a), r * np.sin(a)][rng.permutation(n)]


def run(n=8192, *, cases=None, target=out):

    L = limb(n)
    uv = aperture(n)
    for kind, width, frame in cases or [
        ("nom", 0, False),
        ("thin", -5, False),
        ("wide", 5, False),
        ("narrowFrame", -10, True),
        ("wideFrame", 10, True),
    ]:
        if n != 8192 and kind != "nom":
            continue
        sc, u = prepare(width, frame=frame)
        if cases is not None:
            u(16,9)
        rows = []
        for row in data[::3]:
            day, h = int(row[0]), row[1]
            w = m.position(day, h)
            q = m.disk(w, n)
            sp = m.source(day, h)[1]
            if old.W @ sp < 1.0e-7:
                sp = d.atmosphere(d.nm, w[2], 0)[0]
            y = sp * old.W / (old.W @ sp)
            grid = np.linspace(abs(q[:, 0]).min(), abs(q[:, 0]).max(), 16)
            T = np.array([m.trans(x) * y for x in grid])
            dark = L @ T.T
            pos = np.linspace(0, n - 1, n, dtype=int)
            g = (abs(q[:, 0]) - grid[0]) / (grid[-1] - grid[0]) * 15
            i = np.clip(g.astype(int), 0, 14)
            trans = dark[pos, i] * (1 - g + i) + dark[pos, i + 1] * (g - i)
            for eye, normal in zip(d.eyes, d.normals):
                j = 1 if normal[0] else 0

                def one(radius, dy=0, uniform=False):
                    e = np.tile(eye, (n, 1))
                    e[:, j] += uv[:, 0] * radius / 1000
                    e[:, 2] += uv[:, 1] * radius / 1000
                    e[:, 1] += dy / 1000
                    v = m.visibility(sc, q, e.T.copy())
                    t = (
                        np.interp(abs(q[:, 0]), grid, T.sum(1)) / ((1 + np.cos(m.R)) / 2)
                        if uniform
                        else trans
                    )
                    return np.mean(v * t * np.maximum(0, q @ normal))

                if kind == "nom":
                    rows.append(
                        [
                            one(0, uniform=True),
                            one(0),
                            one(4),
                            one(8),
                            one(16),
                            one(8, -10),
                            one(8, 10),
                            one(8, uniform=True),
                        ]
                    )
                else:
                    rows.append([one(8)])
        np.savetxt(target / ((kind if n == 8192 else "fine") + ".csv"), rows, delimiter=",", fmt="%.11g")
        print(kind, flush=True)
        del sc, u


if __name__ == "__main__":
    run()
    run(32768)
