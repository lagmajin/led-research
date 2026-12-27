"""Disk overlap quadrature and isotropic calibration of the cylinder."""

from day146 import m, d, np, out, limb, old, mi


dest = out.with_name("output154")
dest.mkdir(exist_ok=True)
n = 8192
L = limb(n)
rows = []


def moment(day, h):
    day = int(day)
    w = m.position(day, h)
    sp = m.source(day, h)[1]
    if old.W @ sp < 1e-7:
        sp = d.atmosphere(d.nm, w[2], 0)[0]
    y = sp * old.W / (old.W @ sp)
    q = m.disk(w, n)
    mu = abs(q[:, 0])
    grid = np.linspace(mu.min(), mu.max(), 16)
    dark = L @ np.array([m.trans(x) * y for x in grid]).T
    g = (mu - grid[0]) / (grid[-1] - grid[0]) * 15
    i = np.clip(g.astype(int), 0, 14)
    j = np.arange(n)
    k = dark[j, i] * (1 + i - g) + dark[j, i + 1] * (g - i)

    cos = -q[:, 1]
    result = []
    for mm in range(5):
        shift = mm * np.sqrt(1 - cos**2) / (16 * cos)
        shift = np.clip(shift, 0, 1)
        trans = 2 / np.pi * (np.arccos(shift) - shift * np.sqrt(1 - shift**2))
        result.append(np.mean(trans * cos * k))
    return result


base = dest.parents[1] / "experiments/radiometry/152-angular"
v = np.vstack(
    [
        np.loadtxt(base / (key + ".csv"), delimiter=",")[:, :15]
        for key in ["vectors", "extra"]
    ]
)
np.savetxt(
    dest / "direct.csv", [moment(*x[:2]) for x in v if x[5] == x[9] == 1], delimiter=","
)
p = np.array(d.eyes[1])
normal = np.array(d.normals[1])
for mm in range(5):
    obj = dict(
        type="scene",
        integrator=dict(type="path"),
        sky=dict(type="constant"),
        meter=dict(
            type="disk",
            to_world=d.T.look_at(
                origin=p.tolist(), target=(p + normal).tolist(), up=[0, 0, 1]
            )
            @ d.T.scale(0.008),
            sensor=dict(
                type="irradiancemeter",
                film=dict(
                    type="hdrfilm",
                    width=1,
                    height=1,
                    pixel_format="xyz",
                    rfilter=dict(type="box"),
                ),
            ),
        ),
    )
    if mm:
        obj["rim"] = dict(
            type="cylinder",
            p0=p.tolist(),
            p1=(p + normal * mm * 0.001).tolist(),
            radius=0.008,
            bsdf=dict(type="diffuse", reflectance=0.0),
        )
    sc = mi.load_dict(obj)
    rows.append(
        [
            np.asarray(mi.render(sc, spp=1048576, seed=seed))[0, 0, 1]
            for seed in [142, 154]
        ]
    )
np.savetxt(dest / "sky.csv", rows, delimiter=",")
print(np.array(rows) / np.array(rows)[0])
