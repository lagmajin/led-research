from day148_compare import out, cv2, np, response, bgr

src = out.with_name("output164")
exp = src.parents[1] / "experiments/radiometry/164-mix"
matrix = np.loadtxt(out / "camera.csv", delimiter=",")[:3]
gamma, scale, _ = np.loadtxt(out / "response.csv", delimiter=",")
boxes = [
    (690, 847, 807, 918),
    (1140, 969, 1280, 1009),
    (690, 930, 807, 1000),
    (1140, 1010, 1280, 1050),
    (260, 825, 430, 975),
]


def read(a):
    return np.array([a[y:Y, x:X].mean(dtype=float) for x, y, X, Y in boxes])


rows = []
panels = []
for key in ["9_160", "17_158", "13_159", "11_160"]:
    photo = cv2.imread(str(src.with_name("output161") / f"{key}_photo.png"))
    pair = np.load(src / f"{key}.npy")
    for x, y, X, Y in boxes[:4]:
        assert photo[y:Y, x:X, 1].min() > 0
        for a0 in pair:
            assert np.min(bgr(a0[y:Y, x:X])) > 1e-9
    target = read((photo[:, :, 1] / scale[1]) ** (1 / gamma[1]))
    a, b = [read((bgr(x) @ matrix)[:, :, 1]) for x in pair]
    r = target[0] / target[1]
    u, v = a[0] / a[1], b[0] / b[1]
    if not min(u, v) < r < max(u, v):
        w = float(abs(r - v) < abs(r - u))
    else:
        w = np.clip((r * a[1] - a[0]) / ((b[0] - a[0]) - r * (b[1] - a[1])), 0, 1)
    frames = [photo]
    for j, q in enumerate([0, 1, w]):
        lin = bgr(pair[0] * (1 - q) + pair[1] * q) @ matrix
        gain = target[1] / read(lin[:, :, 1])[1]
        img = response(lin * gain, gamma, scale)
        assert cv2.imwrite(str(src / f"{key}_{j}.png"), img)
        frames.append(img)
        rows.append(
            [
                *map(int, key.split("_")),
                q,
                gain,
                *target,
                *read(lin[:, :, 1]),
                *read(cv2.absdiff(img, photo)),
                cv2.absdiff(img, photo).mean(),
                *read(photo[:, :, 1] == 255),
            ]
        )
    if key != "9_160":
        panels.append(
            np.hstack(
                [
                    cv2.resize(f, (400, 225), interpolation=cv2.INTER_AREA)
                    for f in frames
                ]
            )
        )
np.savetxt(exp / "regions.csv", rows, delimiter=",")
cv2.imwrite(str(exp / "comparison.jpg"), np.vstack(panels))
