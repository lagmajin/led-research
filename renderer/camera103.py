"""Measured-field PSF bridge. Pre-CFA linear RGB, no extra star or bloom."""

from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
out = root / "output103"
dest = root.parent / "experiments/simulation/103-facets"


def kernels():
    # Recenter each measured field point without flattening its asymmetric shape.
    a = np.load(dest / "measured.npz")["tiles"].astype(float)
    a /= a.sum((-2, -1), keepdims=True)
    k = np.zeros((*a.shape[:3], 25, 25))
    for index in np.ndindex(a.shape[:3]):
        v = a[index]
        p = np.indices(v.shape, dtype=float)
        p += 12 - (p * v).sum((1, 2), keepdims=True)
        x, y = np.floor(p).astype(int)
        f, g = p - [x, y]
        for i, u in enumerate([1 - f, f]):
            for j, t in enumerate([1 - g, g]):
                np.add.at(k[index], (x + i, y + j), v * u * t)
    return k


def weights(size, count):
    p = (np.arange(size) + 0.5) * count / size - 0.5
    return np.maximum(
        1 - abs(np.clip(p, 0, count - 1)[None] - np.arange(count)[:, None]), 0
    )


def measured(a, k):
    import cv2

    h, w = a.shape[:2]
    b = np.zeros_like(a)
    yy, xx = weights(h, 6), weights(w, 8)
    for i, y in enumerate(yy):
        for j, x in enumerate(xx):

            def roi(v):
                q = np.flatnonzero(v)
                return slice(max(0, q.min() - 12), q.max() + 13)

            r, c = roi(y), roi(x)
            for ch, m in enumerate((0, 1, 1)):
                patch = cv2.filter2D(
                    a[r, c, ch],
                    -1,
                    k[m, i, j, ::-1, ::-1],
                    borderType=cv2.BORDER_REPLICATE,
                )
                b[r, c, ch] += patch * (y[r, None] * x[None, c])
    return b


def veil(x, v=0.00391):
    # Uniform wide-angle stray light. VGI in the limit of a tiny black target.
    return x * (1 - v) + x.mean((0, 1), dtype=float) * v


def main():
    from view92 import Image, encode, show, mi, json
    from design98 import adapt

    k = kernels()
    assert np.allclose(measured(np.ones((108, 192, 3)), k), 1)
    data = {"bridge": np.loadtxt(out / "camera.txt").tolist()}
    masks = {}
    for key in ["top", "glass", "strip", "peak"]:
        for tag in ["off", "on"]:
            masks[tag, key] = np.load(root / f"output103-probe-{tag}" / (key + ".npy"))
    assert np.array_equal(masks["on", "glass"], masks["off", "glass"])
    assert np.array_equal(masks["on", "top"], masks["off", "top"])
    strip = masks["on", "strip"].astype(int) - masks["off", "strip"]
    data["hit"] = [
        int(masks["off", "strip"].sum()),
        int(masks["on", "strip"].sum()),
        int((strip > 0).sum()),
        int((strip < 0).sum()),
    ]
    for tag in ["off", "on"]:
        z = masks[tag, "peak"][masks[tag, "top"]]
        data[tag + "peak"] = np.percentile(z, [50, 95, 99, 99.9]).tolist()

    def read(k):
        return np.fromfile(out / (k + ".bin"), dtype=float).reshape(1080, 1920, 3)

    def y(a):
        return a @ np.array([0.2126, 0.7152, 0.0722])

    areas = {
        "top": masks["on", "top"],
        "glass": masks["on", "glass"],
        "all": np.s_[:, :],
    }
    for tag in ["off", "on"]:
        src = read(tag)
        lens = measured(src, k)
        mono = measured(src, k[[0, 0]])
        imgs = {
            "raw": src,
            "psf": mono,
            "scatter": veil(src),
            "both": veil(mono),
            "two": lens,
            "two-veil": veil(lens),
            "analytic": read(tag + "-analytic"),
        }
        for mode, img in imgs.items():
            name = tag + "-" + mode
            a = y(img)
            assert np.isfinite(a).all()
            data[name] = {
                label: [a[m].mean(), np.percentile(a[m], 99)]
                for label, m in areas.items()
            }
            mi.Bitmap(img.astype("f")).write(str(out / (name + ".exr")))
            im = Image.fromarray(encode(show(adapt(img)), 1))
            im.save(out / (name + ".png"))
            im.resize((800, 450)).save(out / (name + "-small.png"))
            for region, rect in [
                ("wood", (365, 720, 1165, 1060)),
                ("bottle", (992, 160, 1872, 528)),
                ("lamp", (524, 0, 1004, 330)),
            ]:
                im.crop(rect).save(out / (name + "-" + region + ".png"))
        del imgs
    delta = np.stack(
        [
            y(
                np.load(root / f"output103-on/pass-{i}.npy")
                - np.load(root / f"output103-off/pass-{i}.npy")
            )
            for i in range(231001, 231009)
        ]
    )
    data["pairs"] = {}
    for label, m in areas.items():
        b = np.stack([x[m].ravel() for x in delta])
        data["pairs"][label] = dict(
            count=b.shape[1], gram=(b @ b.T / b.shape[1]).tolist()
        )
    (out / "measurements.json").write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
