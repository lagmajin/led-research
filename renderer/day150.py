"""Reproject the same linear HDR as 148, then sample shifted desk patches."""

from day148_compare import camera, cv2, out, np, image, y709, regions, smooth, WEIGHTS
from pathlib import Path
import runpy

dest = out.with_name("output150")
dest.mkdir(exist_ok=True)
uv = camera()[-1]
rows = []
for day, h in [(9, 160), (11, 160), (17, 158), (13, 159)]:
    key = f"{day}_{h}"
    f = cv2.rotate(cv2.imread(str(out / f"{key}.hdr"), -1), cv2.ROTATE_90_CLOCKWISE)
    if day == 9:
        jpg = image(1, day, h * 6)
        init = np.float32([[1.028, 0, -16], [0, 1.028, 100]])
        _, M = cv2.findTransformECC(
            np.float32(jpg.mean(2) / 255),
            np.minimum(np.float32(f.mean(2)) / 60, 1) ** 0.45,
            init,
            cv2.MOTION_AFFINE,
            (3, 40, 1.0e-6),
        )
        mapxy = cv2.transform(uv, M)
        continue
    real = y709(cv2.remap(f, mapxy, None, cv2.INTER_LINEAR))
    sky = np.load(out.with_name("output149") / f"sky_{key}.npy")
    full = np.load(out / f"ggx_{key}.npy")
    S, F = [smooth(x * WEIGHTS[:, 1].sum().astype("f"))[:, :, 1] for x in (sky, full)]
    for dx in [0, -12, 12]:
        for dy in [0, -12, 12]:
            for j in (1, 0, 3):
                x, y, X, Y = regions[j]
                rows.append(
                    [
                        day,
                        h,
                        dx,
                        dy,
                        j,
                        real[y + dy : Y + dy, x + dx : X + dx].mean(dtype=float),
                        S[y:Y, x:X].mean(dtype=float),
                        F[y:Y, x:X].mean(dtype=float),
                    ]
                )
np.savetxt(dest / "patches.csv", rows, delimiter=",")

from day148_compare import bgr, response

audit = runpy.run_path(
    str(Path(__file__).parents[1] / "experiments/radiometry/150-shadow/check.py")
)
assert np.allclose(np.array(rows), audit["p"].reshape(-1, 8))
gamma, scale, _ = np.loadtxt(out / "response.csv", delimiter=",")
mat = np.loadtxt(out / "camera.csv", delimiter=",")[:3]
frames = []
stats = []
for i, (day, h) in enumerate([(11, 160), (17, 158), (13, 159)]):
    key = f"{day}_{h}"
    sky = np.load(out.with_name("output149") / f"sky_{key}.npy")
    full = np.load(out / f"ggx_{key}.npy")
    x = audit["gain"][i, 0] * (sky + audit["q"][i, 0] * (full - sky))
    new = response(bgr(smooth(x * WEIGHTS[:, 1].sum())) @ mat, gamma, scale)
    assert new.shape == (1080, 1920, 3) and np.isfinite(x).all()
    cv2.imwrite(str(dest / f"joint_{key}.png"), new)
    ref, old = [cv2.imread(str(out / f"{name}_{key}.png")) for name in ["ref", "coat"]]
    frames.append(
        cv2.resize(
            np.hstack([ref, old, new]), (1440, 270), interpolation=cv2.INTER_AREA
        )
    )
    stats.append([day, *[np.abs(ref.astype(float) - v).mean() for v in [old, new]]])
np.savetxt(dest / "rgb.csv", stats, delimiter=",")
cv2.imwrite(str(dest / "comparison.jpg"), np.vstack(frames))
