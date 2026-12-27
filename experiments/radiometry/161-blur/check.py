from pathlib import Path
import numpy as np


def read(name):
    return np.loadtxt(Path(__file__).parent / (name + ".csv"), delimiter=",")


m = read("metrics").reshape(4, 6, 17)
assert np.all(m[:, :, 0] == np.array([9, 17, 13, 11])[:, None])
assert np.all(m[:, :, 1] == [2, 4, 6, 8, 12, 16])
fit = m[0, :, 5].argmin()
soft = m[0, :, 2].argmin()
assert (fit, soft) == (1, 5)
v = m[1:].mean(0)
print("sigma RGB roof_dx roof_grad shadow_dx shadow_grad")
print(v[:, [1, 2, 3, 5, 10, 12]].round(4))
print("max offsets", m[1:, :, [4, 11]].max(0))
assert v[soft, 2] < v[fit, 2] < v[0, 2]
for k in [5, 12]:
    assert v[fit, k] < v[0, k] < v[soft, k]
assert v[0, 10] < v[fit, 10] < v[soft, 10]
a = read("../160-glass/meter").reshape(4, 4, 2, 2, 8)[2, 1:]
audit = read("../145-disk/audit").reshape(-1, 3, 42)
idx = [
    np.flatnonzero((audit[:, 0, 0] == d) & (audit[:, 0, 1] == t / 10)).item()
    for d, t in a[:, 0, 0, :2]
]
assert np.all(a[..., 2] == 3) and np.all(a[..., 3] == np.array([0, 50000])[:, None])
direct = read("../147-photo/width").reshape(-1, 3)[idx] * audit[idx, 0, 16, None]
base = a[:, 0, :, 5:].mean(1)
bg = base + (a[:, 1, :, 5:].mean(1) - base) * audit[idx, 0, 16, None] / 50000
ref = audit[idx, :, 3]
print("day seat measured background direct excess direct-only lower bound on abs error")
print(
    np.c_[
        np.repeat(a[:, 0, 0, 0], 3),
        np.tile([1, 2, 3], 3),
        *[
            x.flatten()
            for x in (ref, bg, direct, bg + direct - ref, np.maximum(0, direct - ref))
        ],
    ].round(2)
)
assert np.all(bg >= 0)
print(
    "MAE, lower bound",
    abs(bg + direct - ref).mean(),
    np.maximum(0, direct - ref).mean(),
)

floor = np.maximum(0, direct - ref)
assert np.count_nonzero(floor) == 2 and np.all(floor[2, :2] > 0)
sun = bg - base + direct
assert np.all(sun > 0)
print("day, sky only, required solar scale by seat")
print(np.c_[a[:, 0, 0, 0], base, (ref - base) / sun].round(4))
