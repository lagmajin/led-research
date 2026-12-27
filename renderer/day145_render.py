from day145 import *
import time, sys
from PIL import Image


def render(sc, update, day, h, finite):
    start = time.perf_counter()
    update(h, day)
    sky = mi.traverse(next(e for e in sc.emitters() if e.id() == "sky").nested)
    sun = mi.traverse(next(e for e in sc.emitters() if e.id() == "sun"))
    a, b, w = source(day, h)
    light = minutes(day, h)
    total = 0
    for i in range(48):
        if finite:
            k = i % 3 - 1 if finite == 1 else 0
            center = position(day, h + k / 60)
            v = disk(center, 16)[i // 3] if finite == 1 else disk(center, 48)[i]
            A, B = light[3 + k if finite != 2 else 4]
            sky["radiance.values"] = mi.Float(a * A / (old.W @ a) / np.pi)
            sky.update()
            sun["irradiance.values"] = mi.Float(
                np.maximum(1e-16, b * B / (old.W @ b) / ((1 + np.cos(R)) / 2))
            )
            sun["to_world"] = d.T.look_at(origin=[0, 0, 0], target=(-v).tolist(), up=[0, 0, 1])
            sun.update()
        total += np.array(mi.render(sc, seed=14500 + i, spp=12))
    xyz = total / 48
    assert xyz.shape == (1080, 1920, 3) and np.isfinite(xyz).all()
    name = ["point", "avg", "lag", "disk"][finite] + f"_{day}_{round(h * 10)}"
    np.save(out / (name + ".npy"), xyz)
    denoise = mi.OptixDenoiser(input_size=(1920, 1080))
    rgb = np.array(denoise(mi.TensorXf(xyz))) @ np.array(
        [[3.2406, -0.9689, 0.0557], [-1.5372, 1.8758, -0.204], [-0.4986, 0.0415, 1.057]]
    )
    x = np.maximum(110 * rgb, 0)
    x = x / (1 + x)
    Image.fromarray(
        np.uint8(255 * np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055))
    ).save(out / (name + ".png"))
    print(name, time.perf_counter() - start, flush=True)


if __name__ == "__main__":
    sc, update = prepare(False)
    for day, h in [(17, 15.8), (11, 16), (13, 16), (9, 16), (3, 16), (17, 16)]:
        for flag in range(4):
            if (
                len(sys.argv) > 1
                and (out / ("point avg lag disk".split()[flag] + f"_{day}_{round(h * 10)}.png")).exists()
            ):
                continue
            render(sc, update, day, h, flag)
