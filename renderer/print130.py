"""Ablate the SDR shoulder on the exact same signed, adapted HDR."""

import sys
import json
import numpy as np
from PIL import Image
from study128_develop import encoded, to_img
from study128_display import folder, XYZ, save


def develop(name):
    im = np.load(folder / (name + "-display-linear.npy"))
    record = {}
    for key, k in [("old", None), ("soft", 0.65), ("mid", 1.0), ("hard", 1.6), ("luma", "luma")]:
        code = encoded(im, -0.45, 0.0017, True, shoulder=k)
        rgb = np.asarray(to_img(code))
        if k is None:
            assert np.array_equal(rgb, np.asarray(Image.open(folder / (name + "-photo.png"))))
        else:
            save(name + "-" + key, to_img(code))
        area = rgb[112:266, 775:815]
        spot = rgb[120:139, 785:805]
        l = spot @ XYZ[1]
        white = int((area.min(2) >= 245).sum())
        record[key] = dict(
            white=white,
            p10=float(np.percentile(l, 10)),
            p90=float(np.percentile(l, 90)),
            codes=len(np.unique(np.rint(l))),
            mean=float(l.mean()),
            ceiling=int((area.max(2) == 255).sum()),
        )
        print(name, key, record[key])
    (folder / (name + "-curve.json")).write_text(json.dumps(record))


if __name__ == "__main__":
    for name in sys.argv[1:]:
        develop(name)
