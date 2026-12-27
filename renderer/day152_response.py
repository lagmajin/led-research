"""Optional seat-2 diagnostic, never changes scene illumination."""

import numpy as np


def estimate(
    dni,
    background,
    coeff,
    reference=None,
    full=False,
    gain=0.625583030080162,
    threshold=1000.0,
):
    """Lux. background/coeff last dimension = seats 1 and 2. Reference = seat 1."""
    bg = np.asarray(background)
    k = np.asarray(coeff)
    base = bg[..., 1] + dni * k[..., 1]
    if reference is None:
        return base
    safe = (
        np.asarray(full)
        & (np.asarray(dni) >= threshold)
        & (k[..., 0] > 0)
        & np.isfinite(reference)
    )
    residual = np.maximum(0, np.asarray(reference) - bg[..., 0])
    adjusted = bg[..., 1] + gain * k[..., 1] * residual / np.where(safe, k[..., 0], 1.0)
    return np.where(safe, adjusted, base)


if __name__ == "__main__":
    from pathlib import Path
    import runpy

    a = runpy.run_path(
        str(
            Path(__file__).resolve().parents[1]
            / "experiments/radiometry/152-angular/check.py"
        )
    )
    assert np.isclose(a["fit"](a["train"])[0], 0.625583030080162)
    e = a["read"]("extra")
    t = a["read"]("../146-limb/timing")
    ref = np.array(
        [t[(t[:, 0] == d) & (t[:, 1] == round(h * 60)), 4].item() for d, h in e[:, :2]]
    )
    power = e[:, 15]
    bg = e[:, 16:18] + power[:, None] * (e[:, 19:21] - e[:, 16:18]) / 50000
    k = -e[:, [6, 11]]
    full = (e[:, 5] == 1) & (e[:, 9] == 1)
    baseline = estimate(power, bg, k)
    assert np.array_equal(estimate(power, bg, k, np.nan, full), baseline)
    pred = estimate(power, bg, k, ref, full)
    assert np.array_equal(pred[~full], baseline[~full])
    assert np.isfinite(pred).all()
    out = Path(__file__).parent / "output152"
    out.mkdir(exist_ok=True)
    np.savetxt(out / "diagnostic.csv", np.c_[e[:, :2], baseline, pred], delimiter=",")
