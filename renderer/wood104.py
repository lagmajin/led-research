"""Static finish variation modulated by the glTF roughness and metal maps."""

from facet103 import Facet, mi, dr


class Grain(Facet):
    def __init__(self, base, metal):
        super().__init__(False, base, True)
        self.metal = mi.load_dict(metal)

    def eval_1(self, si, active=True):
        r = self.base.eval_1(si, active)
        dielectric = 1 - dr.clip(self.metal.eval_1(si, active), 0, 1)
        polish = self.field(si.p)[2] * dielectric * dr.clip(1 - r, 0, 1)
        return dr.lerp(r, dr.minimum(r, 0.22), polish)


def apply(scene):
    count = 0
    for key, obj in scene.items():
        if key.startswith(("asset0_", "asset3_")) and obj.get("type") == "shapegroup":
            m = obj["shape"]["bsdf"]
            while "bsdf" in m:
                m = m["bsdf"]
            if m["type"] == "principled" and isinstance(m.get("metallic"), dict):
                m["roughness"] = Grain(m["roughness"], m["metallic"])
                count += 1
    assert count, "missing furniture maps"
    print("wood104", count, flush=True)
