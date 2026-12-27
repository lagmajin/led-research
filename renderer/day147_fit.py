import numpy as np, cv2
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from day147_fetch import path, photo


def image(i, d, t):
    return cv2.rotate(cv2.imread(str(photo(i, d, t))), cv2.ROTATE_90_CLOCKWISE)


def matrix(b, i):
    axes = (
        np.array([[0, 1, 0], [0, 0, -1], [-1, 0, 0]])
        if i == 1
        else np.array([[-1, 0, 0], [0, 0, -1], [0, -1, 0]])
    )
    return Rotation.from_rotvec(b[3:6]).as_matrix() @ axes


def project(b, i, P):
    x, y, z = matrix(b, i) @ (np.asarray(P) - b[:3]).T
    r = np.hypot(x, y)
    return 350 + b[6] * np.arctan2(r, z)[..., None] * np.stack([x, y], axis=-1) / np.maximum(
        r[..., None], 1e-8
    )


def ray(b, i, xy):
    q = (np.array(xy) - 350) / b[6]
    theta = np.linalg.norm(q, axis=-1, keepdims=True)
    return np.concatenate([q * np.sinc(theta / np.pi), np.cos(theta)], axis=-1) @ matrix(b, i)


def plane(b, i, xy, axis, z):
    v = ray(b, i, xy)
    return b[:3] + v * ((z - b[axis]) / v[..., axis : axis + 1])


def fit(i, sigma=0.06, f=223):
    eye = [1.203, -4.307, 11.3] if i == 1 else [2.303, -3.457, 11.3]
    if i == 1:
        P = (
            [[0.603, y, z] for z in (11.25, 10.915) for y in (-4.512, -4.102)]
            + [[0.453, y, 10.85] for y in (-5.157, -3.457)]
            + [[0.313, -5.157, 12.754], [0.313, -2.89, 12.754]]
        )
        pix = [
            [288, 378],
            [439, 378],
            [294, 492],
            [430, 488],
            [166, 466],
            [539, 457],
            [220, 139],
            [544, 178],
        ]
    else:
        P = (
            [[x, -4.057, z] for z in (11.25, 10.915) for x in (2.508, 2.098)]
            + [[x, -4.207, 10.85] for x in (3.153, 1.453)]
            + [[0.603, y, z] for z in (11.25, 10.915) for y in (-4.512, -4.102)]
        )
        pix = [
            [257, 369],
            [410, 371],
            [262, 481],
            [400, 479],
            [132, 452],
            [502, 448],
            [549, 357],
            [593, 360],
            [548, 399],
            [590, 410],
        ]
    b0 = np.r_[eye, 0, 0, 0, f]

    def err(b):
        return np.r_[
            ((project(b, i, P) - pix) / 4).ravel(), (b[:3] - eye) / sigma, b[3:6] / 0.08, (b[6] - f) / 7
        ]

    b = least_squares(err, b0).x
    residual = project(b, i, P) - pix
    return b, residual


def solve(sigma=0.06, f=223):
    b, e = fit(1, sigma, f)
    c, r = fit(2, sigma, f)
    im = image(1, 7, 720).mean(2)
    xy = []
    for y in range(190, 316, 5):
        x = np.argmax(np.diff(im[y, 182:244])) + 182.5
        xy.append([x, y])
    width = 1000 * (plane(b, 1, xy, 0, 0.283)[:, 1] + 5.157)
    mount = plane(c, 2, [[518, 355]], 0, 1.203)[0]
    return b, c, width, mount, e, r


if __name__ == "__main__":
    rows = []
    for sigma, f in [(0.06, 223), (0.03, 223), (0.12, 223), (0.06, 216), (0.06, 230)]:
        b, c, w, p, e, r = solve(sigma, f)
        rows.append(
            [
                sigma,
                f,
                *b,
                *c,
                *np.percentile(w, [10, 50, 90]),
                *p,
                np.mean(e**2) ** 0.5,
                np.mean(r**2) ** 0.5,
            ]
        )
        print(np.round(rows[-1], 3))
    np.savetxt(path / "fit.csv", rows, delimiter=",")
    b, c, w, p, e, r = solve()
    print(e.round(1), r.round(1))
