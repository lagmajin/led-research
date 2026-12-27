from day148_compare import camera, cv2, np, cases, out, image, y709

dst = out.with_name("output166")
dst.mkdir(exist_ok=True)
exp = out.parents[1] / "experiments/radiometry/166-gloss"


def run():
    uv = camera()[-1]
    stats = []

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
        def profile(a):
            return a[850:920, 490:790].reshape(70, 15, 20).mean((0, 2), dtype=float)

        stats.append(profile(real))
        for g in [0, 0.3, 0.08]:
            for power in [0, 1]:
                f = np.load(dst / f"{key}_{g}_{power}.npy")
                stats.append(profile(cv2.GaussianBlur(f[:, :, 1], (0, 0), 4)))
    np.savetxt(exp / "strip.csv", stats, delimiter=",")


if __name__ == "__main__":
    run()
