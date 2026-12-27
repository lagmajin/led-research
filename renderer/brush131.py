"""Synthetic anisotropic polish. UV in metres in the spoon's own frame."""

import numpy as np
from scipy.ndimage import gaussian_filter
from candle128 import mi


def polish(bsdf):
    rng = np.random.default_rng(131)

    # 160 x 40 mm in 2048 x 512 texels. Model unresolved streak clusters.
    def field(y, x):
        v = gaussian_filter(rng.standard_normal((512, 2048)), (y, x), mode="wrap")
        return v / v.std()

    z = 0.18 * field(1.1, 42) + 0.09 * field(3.6, 160)
    # Keep mean log roughness near the polished control, not its peak specular response.
    k = np.exp(np.clip(z, -0.52, 0.52))

    def tex(alpha):
        return dict(
            type="bitmap",
            bitmap=mi.Bitmap(np.float32(alpha * k)),
            raw=True,
            to_uv=mi.ScalarTransform3f.translate([0.18, 0.5]) @ mi.ScalarTransform3f.scale([6.25, 25.0]),
        )

    bsdf.update(alpha_u=tex(0.014), alpha_v=tex(0.0315))
