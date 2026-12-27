"""Full HD paired frames, fixed exposure, raw XYZ retained."""

from day141 import mi, prepare, out, np
from PIL import Image
import time


def render(tags=("base", "calibrated", "splitGain")):
    audit = np.loadtxt(out / "audit.csv", delimiter=",")
    for tag in tags:
        sc, update = prepare(tag, False)
        for day, h in [(12, 14), (5, 12), (12, 9), (12, 12), (12, 15), (12, 16)]:
            name = f"{tag}_{day}_{h}"
            start = time.perf_counter()
            update(day, h, 1 if tag == "base" else audit[27 * (5 if tag == "calibrated" else 7), -1])
            samples = 0
            for k in range(32):
                samples = samples + np.array(mi.render(sc, seed=14100 + k, spp=16))
            xyz = samples / 32
            assert xyz.shape == (1080, 1920, 3) and np.isfinite(xyz).all()
            np.save(out / (name + ".npy"), xyz)
            denoise = mi.OptixDenoiser(input_size=(1920, 1080))
            a = np.array(denoise(mi.TensorXf(xyz)))
            rgb = a @ np.array(
                [[3.2406, -0.9689, 0.0557], [-1.5372, 1.8758, -0.204], [-0.4986, 0.0415, 1.057]]
            )
            rgb = np.maximum(rgb * 110, 0)
            rgb = rgb / (1 + rgb)
            Image.fromarray(
                np.uint8(255 * np.where(rgb < 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - 0.055))
            ).save(out / (name + ".png"))
            print(name, round(time.perf_counter() - start, 2), xyz[:, :, 1].mean(), flush=True)


if __name__ == "__main__":
    render()
