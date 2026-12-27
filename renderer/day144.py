from pathlib import Path
import sys
import day143 as prev
from day143 import mi, np, old

out = Path(__file__).parent / "output144"
out.mkdir(exist_ok=True)
train = [(5, 15), (5, 16)] + [(day, h) for day in [7, 12] for h in range(14, 17)]
test = [(day, h) for day in [9, 11] for h in range(14, 17)]


def prepare(kind, meters=True):
    def setup(obj):
        for k, v in obj.items():
            if not isinstance(v, dict) or "bsdf" not in v or k.startswith("pane"):
                continue
            if (
                kind == "direct"
                or kind == "black"
                and (k in ("NeighboringBuilding", "frame", "sill") or k.startswith("bay"))
            ):
                v["bsdf"] = dict(type="diffuse", reflectance=0.0)

    sc, update = prev.prepare(4, meters, customize=setup, suffix="day144" + kind)
    sun = mi.traverse(next(e for e in sc.emitters() if e.id() == "sun"))
    sky = mi.traverse(next(e for e in sc.emitters() if e.id() == "sky").nested)

    def setlight(day, h, a=1.0, b=1.0):
        update(h, day)
        for params, key, gain in [(sun, "irradiance.values", b), (sky, "radiance.values", a)]:
            if gain != 1:
                params[key] = params[key] * max(gain, 1.0e-16)
                params.update()

    return sc, setlight


def measure(cases, name):
    rows = []
    for day, h in cases:
        old.inputs(day, h)
        for i, x in enumerate(old.prev.observed(day, h)):
            rows.append([day, h, i + 1, *x])
    for kind in ["full", "black", "direct"]:
        sc, setlight = prepare(kind)
        for j, (day, h) in enumerate(cases):
            for a, b in [(0, 1)] if kind == "direct" else [(1, 1), (1, 0)]:
                setlight(day, h, a, b)
                v = old.prev.meter(sc, 262144, 142)
                for i, x in enumerate(v):
                    rows[j * 3 + i].extend(x)
                print(kind, day, h, a, b, v[:, 1].round(1), flush=True)
    np.savetxt(
        out / (name + ".csv"),
        rows,
        delimiter=",",
        fmt="%.10g",
        header="day,h,desk,lx,refXYZ[3],fullXYZ[3],skyXYZ[3],blackXYZ[3],blackSkyXYZ[3],sunDirectXYZ[3]",
    )


holdout = [(4, 15), (4, 16), (6, 16), (8, 15), (8, 16)]
if __name__ == "__main__":
    measure(dict(train=train, test=test, holdout=holdout)[sys.argv[1]], sys.argv[1])
