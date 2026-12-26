"""RGB camera baseline to isolate RGB-to-spectrum conversion. Primary-hit masks."""

from warm102 import *


def masks():
    from scipy.ndimage import binary_erosion
    import drjit as dr

    d = assets()
    s = mi.load_dict(d)
    idx = dr.arange(mi.UInt32, 1920 * 1080)
    uv = mi.Point2f((idx % 1920 + 0.5) / 1920, (idx // 1920 + 0.5) / 1080)
    ray, _ = s.sensors()[0].sample_ray(0, 0.5, uv, mi.Point2f(0.5))
    hit = s.ray_intersect(ray)
    valid = hit.is_valid()
    for k, mask in [
        ("glass", valid & hit.is_medium_transition()),
        ("top", valid & (dr.abs(hit.p.z - 0.7318594) < 0.0004) & (hit.n.z > 0.99)),
    ]:
        z = binary_erosion(np.array(mask).reshape(1080, 1920), iterations=2)
        print(k, z.sum(), flush=True)
        np.save(out / (k + ".npy"), z)
        Image.fromarray(np.uint8(z) * 255).save(out / (k + ".png"))


if __name__ == "__main__":
    masks()
    mi.set_variant("cuda_ad_rgb")
    R = mi.ScalarTransform4f
    d = scene(16)
    d["sensor"] = dict(
        sensor, to_world=R.look_at(origin=[0, 0, 1.0], target=[0, 1, 1.0], up=[0, 0, 1])
    )
    d["sky"] = dict(sky, to_world=R.rotate([0, 0, 1], 249) @ R.rotate([1, 0, 0], 90))
    render("rgb", d, 64)
