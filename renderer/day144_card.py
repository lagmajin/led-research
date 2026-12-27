"""Independent direct-light check via Lambertian targets seen by a pinhole."""

from day144 import mi, prev, old, np, out
from lightlab import WEIGHTS

d = prev.d


def run():
    _, beam, w = old.inputs(9, 16)

    def setup(obj):
        del obj["camera"]
        del obj["sky"]
        obj["sun"] = dict(type="directional", direction=(-w).tolist(), irradiance=d.sp(beam))
        for k, v in obj.items():
            if isinstance(v, dict) and "bsdf" in v and not k.startswith("pane"):
                v["bsdf"] = dict(type="diffuse", reflectance=0.0)
        old.prev.modify(obj)
        for i, (p, n) in enumerate(zip(d.eyes, d.normals)):
            q = (np.array(p) + np.array(n) * 0.02).tolist()
            obj[f"white{i}"] = dict(
                type="disk",
                to_world=d.T.look_at(origin=p, target=q, up=[0, 0, 1]) @ d.T.scale(0.004),
                bsdf=dict(type="diffuse", reflectance=1.0),
            )
            obj[f"cam{i}"] = dict(
                type="perspective",
                fov=3.0,
                near_clip=0.001,
                to_world=d.T.look_at(origin=q, target=p, up=[0, 0, 1]),
                film=dict(type="hdrfilm", pixel_format="xyz", width=1, height=1),
            )

    sc = d.scene(12, modify=setup)
    result = []
    for sensor in sorted(sc.sensors(), key=lambda s: s.id()):
        result.append(
            np.array(mi.render(sc, sensor=sensor, spp=524288, seed=144))[0, 0]
            * np.pi
            * WEIGHTS[:, 1].sum()
        )
    print(result)
    np.savetxt(out / "card.csv", result, delimiter=",")


if __name__ == "__main__":
    run()
