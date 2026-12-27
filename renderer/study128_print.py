"""Fixed scene-linear input. Compare camera choices with no local retouching."""

import json
import numpy as np
import camera103
from study128_color import transform, apply, reference_gain, channel_stats
from study128_develop import encoded, to_img
from study128_display import adapt, folder, save, XYZ


def develop():
    k = camera103.kernels()
    k[1] = k[0]
    # Test a fourfold larger projected pixel pitch, centred area bins.
    out = np.zeros_like(k)
    for i in range(25):
        for j in range(25):
            out[..., 12 + round((i - 12) / 4), 12 + round((j - 12) / 4)] += k[..., i, j]
    assert np.allclose(out.sum((-2, -1)), 1.0)
    p = transform()
    g, _ = reference_gain(p)
    src = np.load(folder / "cafe-rr-ref-display-linear.npy")
    psf = camera103.measured(src, out)
    ratio = float((psf @ XYZ[1]).sum() / (src @ XYZ[1]).sum())
    assert abs(ratio - 1) < 0.005
    print("energy", ratio)
    results = {"energy": ratio}
    for key, linear, wb, ev, aces in [
        ("before", src, 3800, -0.45, False),
        ("core", psf, 3800, -0.45, False),
        ("transform", psf, 3800, -0.45, True),
        ("print", psf, 3200, -0.45, True),
        ("low", psf, 3200, -1.45, True),
    ]:
        a = linear @ np.float32((adapt(wb) @ np.linalg.inv(adapt(3800))).T)
        b = apply(p, a * (75000 * g * 2**ev)) if aces else encoded(a, ev, 0.0017, True)
        stats = channel_stats(b)
        print(
            key,
            stats["foot"]["magenta_count"],
            stats["taper"]["white_fraction"],
            stats["wood"]["median"],
        )
        results[key] = stats
        save("cafe-proof-" + key, to_img(b))
    (folder / "proof.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    develop()
