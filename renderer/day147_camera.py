"""Match the fisheye camera using a common rectilinear projection."""

import day146_render as r
from day147_fit import *
from day146 import prepare, d, mi


def camera():
    b, _, w, *_ = solve()
    R = matrix(b, 1)
    tilt = np.radians(18)
    z = R[2] * np.cos(tilt) + R[1] * np.sin(tilt)
    right = R[0]
    down = R[1] * np.cos(tilt) - R[2] * np.sin(tilt)
    y, x = np.mgrid[:1080, :1920]
    scale = np.tan(np.radians(55)) / 960
    dirs = z + (x[..., None] + 0.5 - 960) * scale * right + (y[..., None] + 0.5 - 540) * scale * down
    uv = project(b, 1, b[:3] + dirs.reshape(-1, 3)).reshape(1080, 1920, 2)
    return b, z, down, uv.astype("f")


if __name__ == "__main__":
    import sys

    baseline = "base" in sys.argv
    b, z, down, uv = camera()
    r.out = path
    sc, u = prepare(0 if baseline else np.median(solve()[2]).item() - 120)
    par = mi.traverse(sc.sensors()[0])
    par["to_world"] = mi.Transform4f(
        d.T.look_at(origin=b[:3].tolist(), target=(b[:3] + z).tolist(), up=(-down).tolist())
    )
    par["x_fov"] = 110.0
    par.update()
    for day, h in [(17, 15.8), (9, 16), (13, 15.9), (11, 16)]:
        photo = image(1, day, round(60 * h))
        cv2.imwrite(
            str(path / f"real_{day}_{round(10 * h)}.png"), cv2.remap(photo, uv, None, cv2.INTER_LINEAR)
        )
        r.render(sc, u, day, h, "base" if baseline else "match")
