from pathlib import Path
import numpy as np

base = Path(__file__).resolve().parent


def uv(x):
    return x[..., :2] * [4, 9] / (x @ [1, 15, 3])[..., None]


def test():
    a = np.loadtxt(base / "audit.csv", delimiter=",").reshape(8, 16, 3, 11)
    b = np.loadtxt(base / "component.csv", delimiter=",")
    assert np.isfinite(a).all() and np.all(a[:, :, :, 1:8] == a[0, :, :, 1:8])
    assert np.array_equal(a[0, :, 0, 1:3], b[:, :2])
    assert np.all(b[:7, 0] == 7)
    ref = a[0, :, :, 4]
    err = a[:, :, :, 9] - ref
    de = np.linalg.norm(uv(a[:, :, :, 5:8]) - uv(a[:, :, :, 8:11]), axis=-1)
    np.set_printoptions(suppress=True, precision=5, linewidth=140)
    for idx in [slice(0, 7), slice(7, None), slice(None)]:
        m = np.mean(abs(err[:, idx]), axis=(1, 2))
        print(
            "bias MAE maximum delta_uv",
            np.c_[err[:, idx].mean((1, 2)), m, abs(err[:, idx]).max((1, 2)), de[:, idx].mean((1, 2))],
        )
        print("MAE reduction %", 100 * (1 - m[2] / m[1]))
        assert m[2] < m[1]
    sky = b[:, 11:]
    sun = a[2, :, :, 9] - sky
    fixed_sky = sky * (b[:, 7] / b[:, 9])[:, None]
    fixed_sun = sun * (b[:, 8] / b[:, 10])[:, None]
    recon = fixed_sky + fixed_sun
    rel = np.abs(recon / a[1, :, :, 9] - 1)
    print("reconstruction max %", 100 * rel.max())
    print("MAE on day7 for fixed / sky only updated / direct only updated / both / transferred 141 gain")
    print(
        [
            float(abs((e - ref)[:7]).mean())
            for e in (
                recon,
                sky + fixed_sun,
                fixed_sky + sun,
                sky + sun,
                recon + 0.4037862189714088 * fixed_sky,
            )
        ]
    )
    print("hour, ref, fixed, new, sky, sun, fixed outdoor sky, new outdoor sky")
    print(
        np.c_[
            b[:7, 1],
            ref[:7, 0],
            a[1, :7, 0, 9],
            a[2, :7, 0, 9],
            sky[:7, 0],
            sun[:7, 0],
            b[:7, 7],
            b[:7, 9],
        ]
    )
    assert rel.max() < 0.001
    transfer = np.loadtxt(base / "transfer.csv", delimiter=",").reshape(7, 3, 5)
    assert np.array_equal(transfer[:, :, :2], a[0, :7, :, 2:4])
    assert np.max(abs((recon + 0.4037862189714088 * fixed_sky)[:7] / transfer[:, :, 3] - 1)) < 0.001
    print(
        "transfer MAE, delta_uv, seat1",
        abs(transfer[:, :, 3] - ref[:7]).mean(),
        np.linalg.norm(uv(transfer[:, :, 2:]) - uv(a[0, :7, :, 5:8]), axis=-1).mean(),
        transfer[:, 0, 3],
    )
    print("delta from perez lux mean and max abs for 3-7")
    for e in err[3:, :7] - err[2, :7]:
        print(e.mean(), abs(e).max())


if __name__ == "__main__":
    test()
