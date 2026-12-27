from day169 import sc, mi, np, exp, trace, cases, cv2
from day167 import delta

par = mi.traverse(sc)
k = "WhiteWindowShading.positions"
a = np.array(par[k])
faces = np.array(par["WhiteWindowShading.faces"]).reshape(-1, 3)
target = (a[:, 1] >= -5.158) & (a[:, 1] < -5)
assert np.all(target[faces].all(1) == target[faces].any(1))
original = -5.157 + (a[:, 1] + 5.157) / (1 + delta / 120)
np.savetxt(
    exp / "geometry.csv",
    np.unique(np.c_[a[:, 1], original, target], axis=0),
    delimiter=",",
)
rows = []
for mm in [0, 10, 20]:
    v = a.copy()
    v[~target, 1] = original[~target]
    v[target, 1] += mm / 1000 * (original[target] + 5.157) / 0.12
    par[k] = mi.TensorXf(v)
    par.update()
    for day, t in cases:
        raw = trace(day, t, 12)
        for data in [raw[1], raw[4] + raw[5]]:
            rows.append(cv2.GaussianBlur(data, (0, 0), 4)[850:920, 490:790].mean(0))
np.savetxt(exp / "probe.csv", rows, delimiter=",")
