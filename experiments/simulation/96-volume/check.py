from pathlib import Path
import numpy as np, json, sys

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[2] / "renderer"))
from model96 import validation, reference, slab, root, direct, local, modes

configs, u = validation()
s, k = (configs[:, 7, None] * configs[:, 8:]).T
T, B = slab(s, k)
R = B / (1 + B)
assert np.all((T > 0) & (R > 0) & (R + T < 1))
assert np.allclose(
    T * (1 + B),
    1
    / (
        np.cosh(np.sqrt(k * (k + 2 * s)))
        + k * np.sinh(np.sqrt(k * (k + 2 * s))) / np.sqrt(k * (k + 2 * s))
    ),
)
for i in range(128):
    a = np.array([[-s[i] - k[i], s[i]], [-s[i], s[i] + k[i]]])
    v, V = np.linalg.eig(a)
    assert np.allclose(
        V @ np.diag(np.exp(v)) @ np.linalg.inv(V) @ [1, R[i]],
        [T[i], 0],
        atol=1e-12,
        rtol=0,
    )
print("integrated T/(1-R) range", min(T * (1 + B)), max(T * (1 + B)))
net = np.load(root / "net96.npy")
w = net[960:].reshape(-1, 5).astype(float)
glass = np.exp(
    np.tanh(np.column_stack([np.log(s), k * 5, np.ones(len(k))]) @ w[:, :3].T)
    @ w[:, 3:]
)
print("glass NN max error T, B", np.max(abs(glass - np.column_stack([T, B])), axis=0))
assert np.all(glass[:, 0] * (1 + glass[:, 1]) <= 1)
r = np.array([reference(u, q) for q in configs])
fine = np.array([reference(u, q, 18) for q in configs])
err = np.sqrt(np.mean((r - fine) ** 2))
print("6 vs 18 RMS", err)
data = json.loads((here / "measurements.json").read_text())
for name in modes:
    g = data["gpu"][name]
    scene = data["scene"][name]
    assert g["min"] > 0 and len(g["11016"]) == 15 and len(g["1048576"]) == 15
    print(
        name,
        g["modelBytes"],
        g["poolBytes"],
        *(
            np.round(np.percentile(g[n], [25, 50, 75]) * 1000, 3)
            for n in ["11016", "1048576"]
        ),
    )
    print(
        "rms fine max p95 phaseMeanMax fluxMax%",
        g["rmse"],
        g["fine"],
        g["max"],
        g["p95"],
        g["meanMax"],
        100 * g["fluxMax"],
    )
    print(
        "shop seconds,MiB,flux%,pre/post grouping,LDR error",
        sum(scene["times"]),
        scene["peak"] / 2**20,
        scene["fluxPercent"],
        scene["fieldRMSE"],
        scene["groupedRMSE"],
        scene["display"],
    )
g = data["gpu"]
assert abs(g["full"]["fine"] - err) < 1e-6
assert g["corrected"]["meanMax"] < 1e-5
assert abs(g["corrected"]["rmse"] - np.sqrt(3) * g["neural"]["rmse"]) < 1e-6
