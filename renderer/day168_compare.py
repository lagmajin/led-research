from day148_compare import camera, cv2, np, cases, out, image, y709

dst = out.with_name("output168")
dst.mkdir(exist_ok=True)
exp = out.parents[1] / "experiments/radiometry/168-normal"


def run():
    uv = camera()[-1]
    stats = []
    edges = []
    from day148_compare import WEIGHTS, bgr, response

    matrix = np.loadtxt(out / "camera.csv", delimiter=",")[:3]
    gamma, scale, _ = np.loadtxt(out / "response.csv", delimiter=",")
    boards = []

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

        # Same horizontal band to avoid the monitor. Compare a strip near the wall with the sunlit reference.
        mask = cv2.imread(str(dst.with_name("output160") / "mask.png"))
        yy = np.arange(780, 861)
        left = np.all(mask[yy] == [128, 75, 180], axis=2).argmax(1)
        assert np.all(left > 55)

        def add(a):
            edges.append(
                a[yy[:, None], left[:, None] + np.arange(-55, 56)].mean(0, dtype=float)
            )
            for y in [780, 850, 920]:
                stats.append(a[y : y + 70, 490:790].mean(0, dtype=float))

        add(real)
        frames = [cv2.imread(str(dst.with_name("output161") / f"{key}_photo.png"))]
        for g in [0, -2, 2, -1, 1]:
            path = (
                dst / f"{key}_{g}_1.npy"
                if g
                else dst.with_name("output167") / f"{key}_0.08_1.npy"
            )
            xyz = cv2.GaussianBlur(
                np.load(path) * WEIGHTS[:, 1].sum().astype("f"), (0, 0), 4
            )
            add(xyz[:, :, 1])
            frame = response(bgr(xyz) @ matrix, gamma, scale)
            assert frame.shape == (1080, 1920, 3) and cv2.imwrite(
                str(dst / f"{key}_{g}.png"), frame
            )
            frames.append(frame)
        if j == 0:
            p = np.array(stats).reshape(6, 3, 300)[:, 1, :200].argmax(1)
            pick = 1 + abs(p[1:] - p[0]).argmin()
            print(p, pick)
        if j:
            boards.append(
                np.hstack(
                    [
                        cv2.resize(frames[k], (480, 270), interpolation=cv2.INTER_AREA)
                        for k in [0, 1, pick]
                    ]
                )
            )
    np.savetxt(exp / "edge.csv", edges, delimiter=",", fmt="%.9g")
    np.savetxt(exp / "strip.csv", stats, delimiter=",", fmt="%.9g")
    cv2.imwrite(str(exp / "comparison.jpg"), np.vstack(boards))
    (exp / "meter.csv").write_bytes((dst / "meter.csv").read_bytes())


if __name__ == "__main__":
    run()
