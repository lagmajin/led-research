"""Independent pixel integration for the Mitsuba lat-long convention."""

from warm102 import tex, out, np, mi, lum, json, save
from scipy.ndimage import map_coordinates


def integrate(n):
    h, w = tex.shape[:2]
    f = 960 / np.tan(np.deg2rad(37))
    x = ((np.arange(1920 * n) + 0.5) / n - 960) / f
    u = (0.5 + (np.arctan(x) + np.deg2rad(69)) / (2 * np.pi)) * w - 0.5
    outimg = np.empty((1080, 1920, 3), "f")
    for j in range(0, 1080, 24):
        y = ((np.arange(24 * n)[:, None] + 0.5) / n + j - 540) / f
        v = (0.5 + np.arctan2(y, np.sqrt(1 + x * x)) / np.pi) * (h - 1)
        for c in range(3):
            outimg[j : j + 24, :, c] = (
                map_coordinates(tex[:, :, c], [v, np.broadcast_to(u, v.shape)], order=1)
                .reshape(24, n, 1920, n)
                .mean((1, 3))
            )
    return outimg


if __name__ == "__main__":
    ref = integrate(4)
    save("matched", ref)
    y = lum(ref)
    d = {}
    for k in ["photo", "rgb", "empty"]:
        a = np.array(mi.Bitmap(str(out / (k + ".exr"))))
        z = lum(a)
        noise = (
            lum(np.load(out / (k + "-half.npy"))) - z
            if k != "photo"
            else np.zeros_like(z)
        )
        d[k] = dict(
            y2=float(np.mean(y * y)),
            mse=float(np.mean((z - y) ** 2)),
            mc=float(np.mean(noise**2)),
            mean=float(z.mean() / y.mean()),
            p50=float(np.median(abs(z - y)) / np.median(y)),
        )
        print(k, d[k], flush=True)
    (out / "footprint.json").write_text(json.dumps(d))
