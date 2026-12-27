"""Offline gallery data. Paths are relative to study131.html."""

import json
import numpy as np
from PIL import Image
from study128_display import folder, adapt, XYZ, save
from study128_fidelity import load, read
from study128_develop import encoded, to_img


def code(x):
    return to_img(encoded(x @ np.float32(adapt(3800).T), -0.45, 0, True, shoulder=1.0))


def review():
    data = read("results131")
    review = Image.new("RGB", (960, 512))
    for i in (0, 1):
        name = f"q131-race{i}"
        a, b = [load(name + "-" + k) @ XYZ[1] for k in "ab"]
        # Same absolute residual transfer curve, fixed anchors for both frames.
        q = np.clip(np.arcsinh(abs(a - b) * 1e6) / np.arcsinh(25.0), 0, 1)
        save(name + "-diff", Image.fromarray(np.uint8(np.round(q * 255))))
        if "local" in data:
            name = f"q131-local{i}"
            code(load(name + "-mean")).save(folder / (name + "-view.png"))
            for j, k in enumerate(("raw", "photo")):
                im = Image.open(folder / f"q131-full{i}-{k}.png")
                review.paste(im.crop((912, 672, 1232, 800)).resize((480, 192)), (480 * i, 192 * j))
            review.paste(im.crop((1136, 912, 1616, 1040)), (480 * i, 384))
            name = f"q131-full{i}"
            a, b = [load(name + "-" + k) @ XYZ[1] for k in "ab"]
            q = np.clip(np.arcsinh(abs(a - b) * 1e6) / np.arcsinh(25.0), 0, 1)
            save(name + "-diff", Image.fromarray(np.uint8(np.round(q * 255))))
    if "local" in data:
        review.save(folder / "q131-review.png")
    if (folder / "q131-polish2.json").exists():
        data["spoon"] = []
        for i in range(3):
            v = load(f"q131-polish{i}-mean")
            code(v).save(folder / f"q131-polish{i}-view.png")
            y = v[35:108, 32:160] @ XYZ[1]
            data["spoon"].append(np.percentile(y * 1e6, [10, 50, 90, 99]).tolist())
    if (folder / "q131-macro2.json").is_file():
        from analysis131 import display

        data["macro"] = []
        for i in range(3):
            name = f"q131-macro{i}"
            display(name)
            v = load(name + "-mean")
            r = v[543:730, 380:1320] @ XYZ[1]
            data["macro"].append(np.percentile(r * 1e6, [10, 50, 90, 99]).tolist())
    (folder / "metrics131.json").write_text(json.dumps(data, allow_nan=False, indent=2))
    points = np.loadtxt(
        folder.parents[1] / "experiments/combustion/131-tea-paths/black131.csv", delimiter=","
    )
    data["spectra"] = points.tolist()
    (folder / "board131.js").write_text("window.study=" + json.dumps(data, allow_nan=False) + ";\n")


if __name__ == "__main__":
    review()
