from day148_compare import camera, cv2, np, cases, out, image, y709

dst = out.with_name("output165")
dst.mkdir(exist_ok=True)
exp = out.parents[1] / "experiments/radiometry/165-hdr"
boxes = [
    (690, 847, 807, 918),
    (1140, 969, 1280, 1009),
    (690, 930, 807, 1000),
    (1140, 1010, 1280, 1050),
]


def means(a):
    dy, dx = np.mgrid[-16:17, -16:17].reshape(2, -1)
    result = []
    for x, y, X, Y in boxes:
        crop = a[y - 16 : Y + 16, x - 16 : X + 16]
        assert crop.min() > 0
        I = cv2.integral(crop, sdepth=cv2.CV_64F)
        l, t = dx + 16, dy + 16
        r, b = l + X - x, t + Y - y
        v = (I[b, r] - I[b, l] - I[t, r] + I[t, l]) / ((X - x) * (Y - y))
        for i in (0, 544, 1088):
            assert np.isclose(
                v[i],
                a[y + dy[i] : Y + dy[i], x + dx[i] : X + dx[i]].mean(dtype=float),
                rtol=1e-9,
            )
        result.append(v)
    return np.column_stack(result)


def run():
    uv = camera()[-1]
    stats = []
    raw = []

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

        real = y709(hdr)
        pair = np.load(dst.with_name("output164") / f"{key}.npy")[:, :, :, 1]
        values = means(real)
        stats.append(np.c_[np.full(1089, day), values])
        samples = [values[544], *[means(a)[544] for a in pair]]
        raw.append(samples)
        frames = []
        for k, (a, v) in enumerate(zip([real, *pair], samples)):
            im = np.uint8(255 * np.clip(a / v[1] / 6, 0, 1) ** (1 / 2.2))
            assert im.shape == (1080, 1920) and cv2.imwrite(
                str(dst / f"{key}_{k}.png"), im
            )
            patch = cv2.cvtColor(im[780:1080, 190:1490], cv2.COLOR_GRAY2BGR)
            for i, (x, y, X, Y) in enumerate(boxes):
                cv2.rectangle(
                    patch,
                    (x - 190, y - 780),
                    (X - 191, Y - 781),
                    [(255, 195, 30), (20, 185, 255)][i % 2],
                    2,
                )
            frames.append(cv2.resize(patch, (520, 120), interpolation=cv2.INTER_AREA))
        if j:
            tiles.append(np.hstack(frames))
    np.savetxt(exp / "shift.csv", np.vstack(stats), delimiter=",", fmt="%.10g")
    np.savetxt(exp / "means.csv", np.vstack(raw), delimiter=",", fmt="%.10g")
    cv2.imwrite(str(exp / "comparison.jpg"), np.vstack(tiles))


if __name__ == "__main__":
    run()
