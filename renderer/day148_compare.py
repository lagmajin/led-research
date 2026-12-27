"""Freeze alignment, spectral-channel gains and JPEG fit on March 9 only."""

import numpy as np, cv2
from day148_fetch import out, cases
from day147_compare import extract
from day147_camera import camera, image, path
from lightlab import WEIGHTS
import day140 as d
from PIL import Image

regions = [
    (260, 825, 430, 975),
    (690, 847, 807, 1000),
    (835, 478, 1290, 655),
    (1140, 969, 1280, 1050),
    (478, 150, 707, 391),
]


def roi(img, r):
    x, y, X, Y = regions[r]
    return img[y:Y, x:X]


def bgr(x):
    return np.maximum(
        1e-9,
        x @ np.float32([[0.0557, -0.9689, 3.2406], [-0.204, 1.8758, -1.5372], [1.057, 0.0415, -0.4986]]),
    )


def smooth(x):
    return cv2.GaussianBlur(x, (0, 0), 2.0)


def y709(x):
    return x @ np.float32([0.0722, 0.7152, 0.2126])


def response(x, gamma, scale):
    return np.uint8(np.clip(np.maximum(0, x) ** gamma * scale + 0.5, 0, 255))


def reinhard(rgb, e):
    x = rgb * e
    x = x / (1 + x)
    return np.uint8(255 * np.where(x < 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055))


def run():
    uv = camera()[-1]
    stats = []
    raw = []
    edges = []
    tiles = []
    for j, (day, h) in enumerate(cases):
        key = f"{day}_{h}"
        f = cv2.rotate(cv2.imread(str(out / f"{key}.hdr"), -1), cv2.ROTATE_90_CLOCKWISE)
        jpg = image(1, day, h * 6)
        if j == 0:
            init = np.float32([[1.028, 0, -16], [0, 1.028, 100]])
            cc, M = cv2.findTransformECC(
                np.float32(jpg.mean(2) / 255),
                np.minimum(np.float32(f.mean(2)) / 60, 1) ** 0.45,
                init,
                cv2.MOTION_AFFINE,
                (3, 40, 1.0e-6),
            )
            print("registration", cc, M)
            mapxy = cv2.transform(uv, M)
        hdr = cv2.remap(f, mapxy, None, cv2.INTER_LINEAR)
        target = cv2.remap(jpg, uv, None, cv2.INTER_LINEAR)
        linear = [
            smooth(np.load(file) * WEIGHTS[:, 1].sum().astype("f"))
            for file in (path / f"match_{key}.npy", out / f"ggx_{key}.npy", out / f"matte_{key}.npy")
        ]
        if j == 0:
            gamma = []
            scale = []
            for c in range(3):
                x = hdr[::5, ::5, c].ravel()
                y = target[::5, ::5, c].ravel()
                valid = (x > 0.08) & (y > 12) & (y < 245)
                g, b = np.polyfit(np.log(x[valid]), np.log(y[valid].astype(float)), 1)
                gamma.append(g)
                scale.append(np.exp(b))
            gamma = np.array(gamma)
            scale = np.array(scale)
            gain = np.median(roi(hdr, 0), axis=(0, 1)) / np.median(bgr(roi(linear[0], 0)), axis=(0, 1))
            sub = bgr(linear[0][::8, ::8])
            exp = min(
                np.geomspace(0.00002, 0.003, 160),
                key=lambda e: cv2.absdiff(reinhard(sub, e), target[::8, ::8]).mean(),
            )
            from scipy.optimize import nnls

            x = sub.reshape(-1, 3).astype(float)
            y = hdr[::8, ::8].reshape(-1, 3).astype(float)
            w = 1 / np.maximum(np.mean(y, 1, keepdims=True), 1)
            matrix = np.column_stack([nnls(x * w, (y * w)[:, i])[0] for i in range(3)])
            np.savetxt(out / "camera.csv", np.vstack([matrix, [exp] * 3]), delimiter=",")
            np.savetxt(out / "response.csv", np.array([gamma, scale, gain]), delimiter=",")
        cm = [response(bgr(x) * gain, gamma, scale) for x in linear]
        neutral = response(bgr(linear[1]) * gain.mean(), gamma, scale)
        replay = response(hdr, gamma, scale)
        before = cv2.imread(str(path / f"match_{key}.png"))
        after = cv2.imread(str(out / f"ggx_{key}.png"))
        for k, x in [
            ("ref", target),
            ("replay", replay),
            ("neutral", neutral),
            ("display", cm[0]),
            ("both", cm[1]),
        ]:
            cv2.imwrite(str(out / f"{k}_{key}.png"), x)
        exposure = reinhard(bgr(linear[0]), exp)
        calibrated = [response(bgr(x) @ matrix, gamma, scale) for x in linear]
        for name, im in zip(
            ["corrected", "coat", "double", "exp", "mattefit"], [*calibrated, exposure, cm[2]]
        ):
            cv2.imwrite(str(out / f"{name}_{key}.png"), im)
        group = [before, after, cm[0], cm[1], neutral, replay, exposure, cm[2], *calibrated]
        for r in range(len(regions)):
            med = [
                np.median(roi(x, r))
                for x in (y709(hdr), linear[0][:, :, 1], linear[1][:, :, 1], linear[2][:, :, 1])
            ]
            raw.append([day, h, r, *med])
        for ix, x in enumerate(group):
            err = cv2.absdiff(target, x).astype("f")
            stats.append([day, h, ix, err.mean(), *[roi(err, r).mean() for r in range(5)]])
        for yy, line in enumerate(zip(*[extract(x)[0] for x in [target, *group[:4], *group[8:]]])):
            edges.append([day, h, 780 + 5 * yy, *line])
        # Linear domain, fixed 32x18 grid. All model values use XYZ Y.
        grids = [
            cv2.resize(t, (32, 18), interpolation=cv2.INTER_AREA).ravel()
            for t in [y709(hdr), linear[0][:, :, 1], linear[1][:, :, 1], linear[2][:, :, 1]]
        ]
        for i, v in enumerate(zip(*grids)):
            tiles.append([day, h, i, *v])
    for name, arr in [("display", stats), ("linear", raw), ("edges", edges), ("tiles", tiles)]:
        np.savetxt(out / (name + ".csv"), arr, delimiter=",", fmt="%.9g")
    w = WEIGHTS[20:421, 1].copy()
    w[[0, -1]] *= 0.5
    spectra = []
    for k in ["GreyTableTop", "BlackScreenWindow", "BlackScreenFrame"]:
        spectra.append(
            np.fromstring(d.geometry()[k]["bsdf"]["material"]["reflectance"]["values"], sep=",")
        )
    np.savetxt(out / "reflectance.csv", np.array([d.nm, w, *spectra]).T, delimiter=",", fmt="%.10g")


if __name__ == "__main__":
    run()
