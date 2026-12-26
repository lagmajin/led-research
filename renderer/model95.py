"""Two-sided panel integral on a fixed opal sphere."""

import numpy as np
from pathlib import Path
import time
from panels94 import field

root = Path(__file__).parent
normal = np.array([0.68, -0.7332121112, 0])
normal /= np.linalg.norm(normal)
tangent = np.array([-normal[1], normal[0], 0])


def sphere(n, offset=0.5):
    i = np.arange(n)
    z = 2 * (i + offset) / n - 1
    r = np.sqrt(1 - z * z)
    a = (i + offset) * 2.399963229728653
    return np.column_stack([r * np.cos(a), r * np.sin(a), z])


def features(u):
    x = u @ normal
    return np.column_stack([x, u[:, 2], abs(x - 0.058 / 0.103), np.ones(len(x))])


def train():
    t = time.perf_counter()
    u = sphere(32768)
    y = field(u)
    rng = np.random.default_rng(95)
    w = rng.normal(size=(96, 4)) * rng.choice([2, 5, 9], (96, 1))
    w[:, 3] -= w[:, 0] * 0.65
    h = np.tanh(features(u) @ w.T)
    v = np.linalg.solve(h.T @ h + np.eye(len(w)) * 1e-5, h.T @ np.log(y))
    net = np.column_stack([w, v]).astype("f")
    print("fit_s", time.perf_counter() - t, "weights", abs(v).max())
    t = time.perf_counter()
    a, b = np.meshgrid(
        np.linspace(0, np.pi, 129), np.linspace(-np.pi / 2, np.pi / 2, 65)
    )
    lut = field(
        np.cos(b.ravel())[:, None]
        * (np.cos(a.ravel())[:, None] * normal + np.sin(a.ravel())[:, None] * tangent)
        + np.sin(b.ravel())[:, None] * [0, 0, 1]
    ).astype("f")
    print("lut_s", time.perf_counter() - t)
    src = np.array(
        [
            ((delta + dx) * tangent + 0.058 * normal + [0, 0, 0.012 + z]) / 0.103
            for delta in [-0.033, 0.033]
            for dx in ((np.arange(6) + 0.5) / 6 - 0.5) * 0.012
            for z in ((np.arange(6) + 0.5) / 6 - 0.5) * 0.052
        ],
        dtype="f",
    )
    np.savez(root / "model95.npz", net=net, lut=lut, src=src)
    u = sphere(8192, 0.371)
    r = field(u)
    pred = np.exp(np.tanh(features(u) @ w.T) @ v)
    print("rmse max", np.std(pred - r), abs(pred - r).max(), (4 * r - 3 * pred).min())


if __name__ == "__main__":
    train()

modes = ("full", "lut", "neural", "corrected")
cuda = r"""
extern "C" __global__ void evaluate(const float *u,const float *m,float *out,int n,int phase){
    unsigned i=blockDim.x*blockIdx.x+threadIdx.x;
#if MODE==3
    unsigned h=i*747796405u+2891336453u;
    h=((h>>((h>>28)+4))^h)*277803737u;
    i=4*i+(((h^(h>>22))+phase)&3);
#endif
    if(i>=n)return;
    float x=u[i*3],y=u[i*3+1],z=u[i*3+2],a=.68f*x-.7332121112f*y;
#if MODE==0 || MODE==3
    float v=0;
    #pragma unroll 4
    for(int j=0;j<72;j++){
        float dx=x-m[3*j],dy=y-m[3*j+1],dz=z-m[3*j+2];
        float r=dx*dx+dy*dy+dz*dz;
        v+=fabsf(.68f*dx-.7332121112f*dy)*(x*dx+y*dy+z*dz)/(r*r);
    }
    v=.38f+.62f*v/36.f;
    #if MODE==3
    out[i]=out[i]+4*(v-out[i]);
    #else
    out[i]=v;
    #endif
#elif MODE==1
    float s=atan2f(fabsf(.7332121112f*x+.68f*y),a)*40.74366543f;
    float t=asinf(fminf(1.f,fmaxf(-1.f,z)))*20.371832716f+32;
    int k=min(127,int(s)),l=min(63,max(0,int(t)));
    m+=129*l+k;
    s-=k;t-=l;
    out[i]=(1-t)*((1-s)*m[0]+s*m[1])+t*((1-s)*m[129]+s*m[130]);
#else
    float v=0;
    #pragma unroll 4
    for(int j=0;j<96;j++,m+=5)
        v+=m[4]*tanhf(m[0]*a+m[1]*z+m[2]*fabsf(a-.058f/.103f)+m[3]);
    out[i]=expf(v);
#endif
}
"""


class GPU:
    def __init__(self, mode):
        import cupy as cp

        self.cp = cp
        self.steps = []
        with np.load(root / "model95.npz") as data:
            for j in [2, 3] if mode == "corrected" else [modes.index(mode)]:
                k = cp.RawKernel("#define MODE %d\n" % j + cuda, "evaluate")
                k.compile()
                self.steps.append(
                    (
                        k,
                        cp.asarray(data[("src", "lut", "net", "src")[j]]),
                        4 if j == 3 else 1,
                    )
                )

    def call(self, x, y, phase):
        for k, m, stride in self.steps:
            width = stride * 256
            k(
                ((len(y) + width - 1) // width,),
                (256,),
                (x, m, y, np.int32(len(y)), np.int32(phase)),
            )

    def bake(self, u, phase):
        x = self.cp.asarray(u, dtype="f", order="C")
        y = self.cp.empty(len(x), "f")
        self.call(x, y, phase)
        return y.get().astype(float)


def project(u, areas, power, mode, phase, out):
    import json

    # Freeze discretization and area normalization across methods. Training only.
    cache = root / "mesh95.npz"
    if mode == "prepare":
        ref = field(u)
        labels = np.minimum(
            31,
            (32 * np.log(ref / ref.min()) / np.log(ref.max() / ref.min())).astype(int),
        )
        np.savez_compressed(
            cache,
            labels=labels.astype("uint8"),
            ref=ref.astype("f"),
            scale=power / (areas @ ref),
        )
        return None
    with np.load(cache) as d:
        labels = d["labels"]
        ref = d["ref"].astype(float)
        scale = float(d["scale"])
    assert len(u) == len(ref) and np.isclose(areas @ ref * scale, power, rtol=1e-6)
    t = time.perf_counter()
    gpu = GPU(mode)
    init = time.perf_counter() - t
    t = time.perf_counter()
    y = gpu.bake(u, phase)
    elapsed = time.perf_counter() - t
    assert np.isfinite(y).all() and y.min() > 0

    def stats(z):
        return [
            float(np.sqrt(np.average((z - ref) ** 2, weights=areas))),
            float(areas @ z * scale / power - 1),
        ]

    (out / "bake95.json").write_text(
        json.dumps(
            dict(
                mode=mode,
                phase=phase,
                n=len(u),
                init=init,
                elapsed=elapsed,
                errors=stats(y),
            )
        )
    )
    return labels, y, scale, ref
