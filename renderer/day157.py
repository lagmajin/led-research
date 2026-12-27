"""Seat 2. Exact planar clipping inside a disk for a restricted edge layout."""

from day146 import m, d, np, out, prepare, aperture
from day147_fit import solve
import cupy as cp
import time

dest = out.with_name("output157")
dest.mkdir(exist_ok=True)
root = dest.parents[1] / "experiments/radiometry"
delta = float(np.median(solve()[2]) - 120)
sc, _ = prepare(delta)
shapes = {o.id(): o for o in sc.shapes()}
p = np.array(d.eyes[1])
dy = -5.037 + delta * 0.001 - p[1]
kernel = cp.ElementwiseKernel(
    "float64 x,float64 y,float64 z,float64 dy",
    "float64 area",
    r"""
const double l=fmin(1.,fmax(-1.,-1.+.5*x/y));
const double h=fmax(l,fmin(1.,(.283-2.303-dy*x/y)/.008));
double a=fabs(z/x);
double b=(z>=0 ? 1.454-2.095*a : .442-2.125*a)/.008;
double g=1.+a*a, u=primitive(l), v=primitive(h);
if (b>=sqrt(g)) area=(v-u)*2./M_PI;
else if (b<=-sqrt(g)) area=0.;
else{
 double r=sqrt(fmax(0.,g-b*b));
 double left=fmax(l,fmin(h,(a*b-r)/g)), right=fmax(l,fmin(h,(a*b+r)/g));
 double c=primitive(left), e=primitive(right);
 double total=e-c+(right-left)*(b-.5*a*(right+left));
 if(b>a*(l+left)*.5) total+=2.*(c-u);
 if(b>a*(right+h)*.5) total+=2.*(v-e);
 area=fmax(0.,total/M_PI);
}
""",
    "seat2_corner",
    preamble="__device__ double primitive(double x){return .5*(asin(x)+x*sqrt(fmax(0.,1.-x*x)));}",
)


def fast(q):
    x = cp.asarray(q)
    return cp.asnumpy(kernel(x[:, :, 0], x[:, :, 1], x[:, :, 2], dy).mean(1))


def trace(q, uv):
    e = np.tile(p, (len(uv), 1))
    e[:, [0, 2]] += uv
    from day146 import mi

    vec = mi.Vector3f(q.reshape(-1, 3).T.copy())
    ray = mi.Ray3f(mi.Point3f(np.tile(e, (len(q), 1)).T.copy()), vec)
    ok = True
    for name in ["pane1", "pane0"]:
        hit = sc.ray_intersect(ray)
        ok = ok & (hit.shape == shapes[name])
        ray = hit.spawn_ray(vec)
    w=np.asarray(ok).reshape(q.shape[:2])
    return (w & (uv[:, 0] - 0.004 * q[:, :, 0] / q[:, :, 1] >= -0.008)).mean(1)


def batch(q, fn):
    return np.concatenate([fn(q[i : i + 8]) for i in range(0, len(q), 8)])


centers = list(np.loadtxt(root / "156-strip/area.csv", delimiter=",")[:, 2:5])
w = m.position(17, 16)
centers.extend([np.r_[w[:2], z] for z in [0.4, 0.6, 0.8, 1.0]])
for angle in [1.454 / 2.095, -0.442 / 2.125]:
    for slope in [1.271, 1.41]:
        for off in np.arange(-8, 9) * 0.002:
            centers.append([-1, -1 / slope, angle + off])
centers = np.array(centers)
centers /= np.linalg.norm(centers, axis=1)[:, None]
results = []
bench = []
for n in [1024, 32768, 131072]:
    q = np.stack([m.disk(w, n) for w in centers])
    uv = aperture(n) * 0.008
    for i, fn in enumerate([fast, lambda z: trace(z, uv)]):
        if i and n == 1024:
            continue
        batch(q[:8], fn)
        for rep in range(7 if n < 131072 else 1):
            t = time.perf_counter()
            res = batch(q, fn)
            bench.append([n, i, rep, (time.perf_counter() - t) * 1000])
        results.append(res)
        print(bench[-1], flush=True)
    del q
q = np.stack([m.disk(w, 32768) for w in centers[-34:]])
uv = aperture(32768) * 0.008
e = np.tile(p, (len(uv), 1))
e[:, [0, 2]] += uv
sky = m.visibility(sc, q.reshape(-1, 3), np.tile(e, (len(q), 1)).T.copy()).reshape(
    q.shape[:2]
)
np.savetxt(
    dest / "sky.csv",
    (sky & (uv[:, 0] - 0.004 * q[:, :, 0] / q[:, :, 1] >= -0.008)).mean(1),
    delimiter=",",
)
np.savetxt(dest / "corners.csv", np.c_[centers, np.array(results).T], delimiter=",")
np.savetxt(dest / "bench.csv", bench, delimiter=",")
for z in np.array(results)[[1, 4]]:
    print(z[91:].round(3))
