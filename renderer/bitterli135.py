"""Optional scene compatibility probe. Archives and renders stay local."""

import hashlib, urllib.request, zipfile
from candle128 import mi, folder
import numpy as np
from PIL import Image

ARCHIVES = {
    "cornell-box": ("D57FFB9D176D34CC45D3D570B51E75BE1DC6A4EDC78879BA6FE40E2CE093E645", 1024, 1024),
    "veach-mis": ("B90851BA861C802ACE8A61CDE43116576EDC754A12B1DDD7308B68D65371770C", 1280, 720),
    "water-caustic": ("054D899C6DA58532BA0E1055ED185FA4415519D4A34F79CD5DC94A20B4DAA8BA", 0, 0),
}


def main():
    root = (folder / "bitterli135").resolve()
    root.mkdir(exist_ok=True)
    for name, (digest, w, h) in ARCHIVES.items():
        archive = root / (name + ".zip")
        if not archive.exists():
            urllib.request.urlretrieve(
                "https://benedikt-bitterli.me/resources/mitsuba/" + name + ".zip", archive
            )
        if hashlib.sha256(archive.read_bytes()).hexdigest().upper() != digest:
            raise ValueError(f"Archive changed: {name}")
        with zipfile.ZipFile(archive) as z:
            if "CC0" not in z.read(name + "/LICENSE.txt").decode():
                raise ValueError(name)
            if not w:
                print(name, [f for f in z.namelist() if f.endswith(".xml")])
                continue
            for f in z.namelist():
                if not (root / f).resolve().is_relative_to(root / name):
                    raise ValueError(f)
            z.extractall(root)
        scene = mi.load_file(str(root / name / "scene_v3.xml"))
        v = np.array(mi.render(scene, seed=135, spp=64))
        assert v.shape == (h, w, 3) and np.isfinite(v).all() and v.mean() > 0
        mi.Bitmap(v).write(str(root / (name + ".exr")))
        positive = np.maximum(v, 0)
        preview = mi.Bitmap(positive / (1 + positive)).convert(
            mi.Bitmap.PixelFormat.RGB, mi.Struct.Type.UInt8, True
        )
        preview.write(str(root / (name + ".png")))
        im = Image.fromarray(np.asarray(preview))
        im.thumbnail((480, 360))
        im.save(root / (name + "-sm.png"))
        print(
            name,
            mi.__version__,
            mi.variant(),
            v.shape,
            len(scene.shapes()),
            len(scene.emitters()),
            float(v.mean()),
            flush=True,
        )


if __name__ == "__main__":
    main()
