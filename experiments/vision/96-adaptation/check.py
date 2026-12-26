"""Exact enumeration; no stochastic draws."""
import numpy as np

np.random.seed(96)
common = np.arange(4)[:, None]
choices = {
    "shared": np.repeat(common, 6, axis=1),
    "independent": np.indices((4,) * 6).reshape(6, -1).T,
    "cycle": (common + np.arange(6)) % 4,
    "balanced": (common + [0, 1, 2, 3, 1, 2]) % 4,
}
print("weights method sigma_A bias_R rmse_R")
for label, weights in [("equal", [2] * 6), ("unequal", [4, 1, 1, 1, 4, 1])]:
    w = np.array(weights, dtype=float)
    values = {}
    for method, phases in choices.items():
        # One of four phases adds four times the residual.
        error = ((4 * (phases == 0) - 1) @ w) * 0.1
        A = 8 + w.sum() + error
        response = 20 / (20 + A)
        delta = response - 0.5
        assert np.isclose(A.mean(), 20)
        assert delta.mean() > 0
        if method in ("shared", "independent"):
            v = w.sum() ** 2 if method == "shared" else w @ w
            assert np.isclose(A.var(), 0.03 * v)
        else:
            groups = np.bincount(phases[0], weights=w, minlength=4)
            assert np.isclose(A.var(), 0.16 * groups.var())
        values[method] = A.std()
        print(label, method, f"{A.std():.6f} {delta.mean():.8f} {np.mean(delta**2)**0.5:.8f}")
    assert values["cycle"] < values["independent"] if label == "equal" else values["cycle"] > values["independent"]
    assert values["balanced"] < values["independent"]
