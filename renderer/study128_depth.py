"""Measure the same deep paths before and after imposing a hard depth limit."""

from pathlib import Path
import json, runpy
import numpy as np
from study128_display import folder, XYZ, save
from PIL import Image
from study128_run import experiment, launch, FINE, DSK

ref = runpy.run_path(str(experiment / "depth.py"))


def read(k):
    return json.loads((folder / (k + ".json")).read_bytes())


def render():
    for k in ("24", "48", "96", "192", "rr"):
        n = "hold-" + k
        if not (folder / (n + ".json")).is_file():
            launch(
                "study128_tile.py",
                n,
                "--depth",
                k if k != "rr" else "-1",
                "--seed",
                "35800",
                "--spp",
                "512",
                "--blocks",
                "64",
            )
    if not (folder / "cafe-unbound.json").exists():
        launch("candle128.py", "--name", "cafe-unbound", *FINE.replace("depth 24", "depth -1").split())
    launch("study128_develop.py", "cafe-unbound", *DSK.split())


def reduce():
    out = dict(
        version=1,
        spp=32768,
        full_spp=1536,
        tile_seed=35800,
        frame_seed=12800,
        tile_rectangles=ref["WAX"],
        full_rectangles=ref["FULL"],
        tile={},
        full={},
    )
    for k in ("24", "48", "96", "192", "rr"):
        m = read("hold-" + k)
        assert m["depth"] == (-1 if k == "rr" else int(k))
        assert (
            m["parent"] == "cafe-fine" and m["seed"] == 35800 and m["blocks"] == 64 and m["spp"] == 512
        )
        assert (
            m["rectangle"] == [754, 32, 80, 272]
            and m["sampler"] == "independent"
            and m["integrator"] == "volpath"
        )
        out["tile"][k] = dict(seconds=sum(m["seconds"]), Y=m["hist"])
    a = read("cafe-fine")
    a.setdefault("sampler", "independent")
    for k, name in [("24", "cafe-fine"), ("rr", "cafe-unbound")]:
        m = read(name)
        m.setdefault("sampler", "independent")
        assert m["depth"] == (-1 if k == "rr" else int(k))
        assert m.get("sampler", "independent") == "independent"
        for field, value in a.items():
            if field not in ("depth", "name", "seconds", "setup"):
                assert value == m[field], field
        assert m["seed"] == 12800 and m["blocks"] == 48 and m["spp"] == 32 and m["width"] == 1920
        rows = []
        for i in range(m["blocks"]):
            rgb = np.load(folder / f"{name}-pass-{i:03d}.npy", mmap_mode="r")
            y = rgb @ XYZ[1]
            rows.append([float(y[t:b, l:r].mean()) for l, t, r, b in ref["FULL"].values()])
        out["full"][k] = dict(seconds=sum(m["seconds"]), Y=rows)
    dest = folder / "depth.json"
    dest.write_text(json.dumps(out, allow_nan=False, separators=(",", ":")) + "\n")
    table, _ = ref["validate"](dest)
    # Positive missing radiance as fraction of full estimate, aggregated over small bins.
    a, b = [
        np.load(folder / (k + "-mean.npy"), mmap_mode="r") @ XYZ[1]
        for k in ("cafe-fine", "cafe-unbound")
    ]

    def block(x):
        return x.reshape(270, 4, 480, 4).sum((1, 3))

    gain = (block(b) - block(a)) / np.maximum(block(b), 1e-25)
    v = np.uint8(255 * np.clip(gain / 0.4, 0.0, 1.0))
    save("depth-loss", Image.fromarray(v).resize((1920, 1080), Image.Resampling.NEAREST))
    return table


if __name__ == "__main__":
    import sys

    if "--render" in sys.argv:
        render()
    reduce()
