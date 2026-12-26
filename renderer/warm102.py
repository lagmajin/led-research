"""Counter materials in Warm Bar, with camera and sampler controls."""

from view92 import mi, root, Image, encode, show, np, json
from interior101 import project, lum
from shop89 import add_assets
from opal92 import finish_assets
from design98 import finish_labels
import time, hashlib, sys

T = mi.ScalarTransform4f
out = root / "output102"
out.mkdir(exist_ok=True)
hdr = root / "output101/warm_bar.exr"
assert (
    hashlib.sha256(hdr.read_bytes()).hexdigest()
    == json.loads(
        (
            root.parent / "experiments/simulation/101-interior/measurements.json"
        ).read_text()
    )["warm_bar"]["hash"]
)
tex = np.array(
    mi.Bitmap(str(hdr)).convert(
        mi.Bitmap.PixelFormat.RGB, mi.Struct.Type.Float32, False
    )
)
ref = project(tex, 69)
exposure = 0.00016 / np.median(lum(ref))


def save(name, y):
    assert np.isfinite(y).all()
    mi.Bitmap(y).write(str(out / (name + ".exr")))
    im = Image.fromarray(encode(show(y * exposure), 1))
    im.save(out / (name + ".png"))
    im.resize((720, 405)).save(out / (name + "-sm.png"))


save("photo", ref)
sensor = dict(
    type="perspective",
    fov=74.0,
    fov_axis="x",
    to_world=T.look_at(origin=[0, 0, 1.0], target=[0, 1, 1.0], up=[0, 0, 1]),
    film=dict(type="hdrfilm", width=1920, height=1080, rfilter=dict(type="box")),
    sampler=dict(type="independent", sample_count=8),
)
sky = dict(
    type="envmap",
    bitmap=mi.Bitmap(tex),
    to_world=T.rotate([0, 0, 1], 249) @ T.rotate([1, 0, 0], 90),
)


def scene(depth):
    return dict(
        type="scene",
        sensor=sensor,
        sky=sky,
        integrator=dict(type="volpath", max_depth=depth, rr_depth=5),
    )


def render(name, d, n):
    s = mi.load_dict(d)
    total = np.zeros_like(ref)
    for j in range(n):
        start = time.perf_counter()
        img = np.array(mi.render(s, spp=8, seed=102001 + j))
        total += img
        if j in (0, n - 1):
            print(name, j, time.perf_counter() - start, lum(img).mean(), flush=True)
        if j == 0:
            save("preview-" + name, img)
        if j == n // 2 - 1:
            np.save(out / (name + "-half.npy"), total / (j + 1))
    save(name, total / n)


def assets():
    d = scene(16)
    add_assets(d, out, T, [[(0, 1.12, 0, 82, 1)], [(0, 1.12, 0.732, 0, 1)]])
    finish_assets(d, out)
    finish_labels(d)
    import trimesh

    table = trimesh.load(out / "asset0_1.obj")
    # The inset slats are slightly lower than the perimeter.
    flat = table.triangles_center[
        (table.face_normals[:, 1] > 0.999) & (table.area_faces > 0.015), 1
    ]
    top = float(np.median(flat))
    assert abs(top - 0.731631) < 1e-5
    for i, (x, y, ang, offset) in enumerate(
        [
            (-0.191, 1.155, -12, 0.298),
            (-0.073, 1.117, 29, 0.108),
            (0.103, 1.192, 4, -0.302),
            (0.195, 1.068, -28, -0.092),
        ]
    ):
        bottom = float(trimesh.load(out / f"asset1_{i * 4}dry.ply").bounds[0, 1])
        pose = (
            T.translate([x, y, top - bottom])
            @ T.rotate([0, 0, 1], ang)
            @ T.rotate([1, 0, 0], 90)
            @ T.translate([-offset, 0, 0])
        )
        for j in (0, 1, 3):
            d[f"asset1_{4 * i + j}_0"]["to_world"] = pose
    return d


def variant(base, name):
    d = base.copy()
    if name == "clear":
        for k, v in base.items():
            if k.endswith("wine"):
                d[k] = dict(v, sigma_t=0.0)
    if name == "bare":
        import copy

        key = "asset0_1"
        d[key] = copy.deepcopy(base[key])
        b = d[key]["shape"]["bsdf"]
        while "bsdf" in b:
            b = b["bsdf"]
        b["clearcoat"] = 0.0
    if name == "deep":
        d["integrator"] = dict(d["integrator"], max_depth=48)
    return d


if __name__ == "__main__":
    render("empty", scene(16), int(sys.argv[1]))
    base = assets()
    for name in ["base", "bare", "clear", "deep"]:
        render(name, variant(base, name), int(sys.argv[1]))
