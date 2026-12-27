"""One extra solve to separate direct-normal-source and sky contributions."""

from day142 import prepare, cases, out, inputs, prev, W, record
import numpy as np


def run():
    sc, update = prepare("perez")
    emit = prev.mi.traverse(next(e for e in sc.emitters() if e.id() == "sun"))
    rows = []
    for day, h in cases:
        update(day, h)
        emit["irradiance.values"] = prev.mi.Float(np.full(len(W), 1e-16))
        emit.update()
        sky = prev.meter(sc, spp=262144, seed=142)[:, 1]
        s, b, w = inputs(day, h)
        old_s, old_b = prev.split(*prev.data(day, h))
        rows.append(
            [
                day,
                h,
                *record("SkyIrradiance", day, h),
                *record("DewPointTemperature", day, h),
                w[2],
                W @ old_s,
                W @ old_b,
                W @ s,
                W @ b,
                *sky,
            ]
        )
    np.savetxt(
        out / "component.csv",
        rows,
        delimiter=",",
        fmt="%.10g",
        header="day CET GHI DHI DNI dewpoint sun_z fixed_D_lx fixed_B_lx perez_D_lx perez_B_lx sky_lx_1 sky_lx_2 sky_lx_3",
    )


if __name__ == "__main__":
    run()
