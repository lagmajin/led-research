"""Furnace and sample vs eval/pdf check using the actual CUDA wrapper."""

from tea131 import mi, dr, register
import numpy as np
import json
from study128_display import folder


def check():
    register([-0.123116, 0.097, 0.296122], 0.056343, 0.32)
    b = mi.load_dict(
        dict(
            type="guide131", original=dict(type="diffuse", reflectance=dict(type="uniform", value=0.72))
        )
    )
    ctx = mi.BSDFContext()
    n = 1 << 20
    rng = np.random.default_rng(131)
    si = dr.zeros(mi.SurfaceInteraction3f, n)
    si.sh_frame = mi.Frame3f(mi.Vector3f(0.0, 0.0, 1.0))
    si.n = mi.Normal3f(0.0, 0.0, 1.0)
    si.p = mi.Point3f(0.063, -0.088, 0.025)
    si.wi = mi.Vector3f(0.0, 0.0, 1.0)
    u, v, w = [mi.Float(rng.random(n, dtype=np.float32)) for i in range(3)]
    bs, wt = b.sample(ctx, si, u, mi.Point2f(v, w))
    f, p = b.eval_pdf(ctx, si, bs.wo)
    value = np.asarray(wt[0], dtype=float)
    delta = np.asarray(abs(wt[0] * p - f[0]))
    result = dict(
        n=n,
        maximum=float(delta.max()),
        pdf=float(dr.max(abs(bs.pdf - p))[0]),
        mean=float(value.mean()),
        se=float(value.std(ddof=1) / np.sqrt(n)),
    )
    print(result)
    assert (
        result["maximum"] < 1e-5
        and result["pdf"] < 1e-4
        and abs(result["mean"] - 0.72) < 5 * result["se"]
    )
    (folder / "furnace131.json").write_text(json.dumps(result))


if __name__ == "__main__":
    check()
