"""Check the single source coefficient edit at a common random seed."""

from study128_fidelity import read, load, XYZ
from study128_display import folder, save
from PIL import Image
import numpy as np
import json


def compare():
    names = ["cafe-unbound", "cafe-ch-test"]
    a, b = map(read, names)
    for key in set(a) | set(b):
        if key not in ("ch", "setup", "seconds", "name"):
            assert a.get(key) == b.get(key), key
    assert a["ch"] == 0.22 and b["ch"] == 0.022
    panels = Image.new("RGB", (360, 300))
    result = {}
    for i, name in enumerate(names):
        v = load(name + "-mean")
        im = Image.open(folder / (name + "-photo.png"))
        panels.paste(im.crop((705, 10, 885, 310)), (180 * i, 0))
        rgb = np.asarray(im).astype(float)
        z = rgb[99:112, 781:809]
        rec = dict(
            purple=int((np.minimum(z[..., 0], z[..., 2]) > z[..., 1] + 51).sum()),
            white=int((rgb[112:266, 775:815].min(2) >= 245).sum()),
        )
        for label, sl in [
            ("frame", np.s_[:, :]),
            ("pot", np.s_[534:759, 1281:1593]),
            ("foot", np.s_[99:112, 781:809]),
        ]:
            rec[label] = float((v[sl] @ XYZ[1]).mean())
        result[name] = rec
    panels.save(folder / "ch-split.png")
    (folder / "ch.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    compare()
