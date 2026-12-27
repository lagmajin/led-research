"""Two idealized pulses matching the same two catalogue widths and total exposure."""
import numpy as np

# All times in ms. Amplitude is relative to the common peak.
half = 1000 / 2600
tenth = 1000 / 1000
tau1, tau2 = half / np.log(2), (tenth - half) / np.log(5)
prefix = .5 * tau1 + .4 * tau2
area = prefix + .1 * tau2
models = [
    (np.array([1.]), np.array([tau2])),
    (np.array([.8, .2]), np.array([.25, 4.]) * tau2),
]


def curve(t, model):
    w, tau = model
    tail = .1 * (np.exp(-np.maximum(t[..., None] - tenth, 0) / tau) @ w)
    return np.where(t < 0, 0, np.where(t < half, np.exp(-t / tau1),
                    np.where(t < tenth, .5 * np.exp(-(t - half) / tau2), tail)))


def loss(t, model):
    # Exposure [0,t]. Emitter starts at zero. Return fraction remaining.
    w, tau = model
    delay = np.asarray(t)[..., None] - tenth
    if np.any(delay < 0):
        raise ValueError("Closing time must be at or after t0.1.")
    return (.1 / area) * (np.exp(-delay / tau) @ (w * tau))


def validate():
    print("tau1_ms tau2_ms area_ms peak_lx")
    print("%.8f %.8f %.8f %.8f" % (tau1, tau2, area, 1000 / area))
    ends = np.array([1., 1.25, 1.5, 2., 3., 5.])
    for model in models:
        w, tau = model
        np.testing.assert_allclose([sum(w), w @ tau], [1., tau2], atol=1e-14, rtol=0)
        np.testing.assert_allclose(curve(np.array([0., half, tenth]), model),
                                   [1., .5, .1], atol=1e-14, rtol=0)
        for end in ends:
            # Independently integrate the captured part, split at each join.
            samples = (np.arange(32768) + .5) / 32768
            edges = [0., half, tenth, end]
            captured = sum((b-a)*curve(a+(b-a)*samples, model).mean()
                           for a, b in zip(edges, edges[1:]) if b > a) / area
            assert abs(1. - captured - loss(end, model)) < 2e-9
    print("end_ms lost_A_pct lost_B_pct delta_pp")
    for end, x, y in zip(ends, *(100 * loss(ends, m) for m in models)):
        print(f"{end:.2f} {x:.6f} {y:.6f} {y-x:.6f}")
    assert loss(2., models[0]) < .01 < loss(2., models[1])
    grid = np.linspace(1, 5, 4001)
    err = 100 * np.abs(loss(grid, models[1]) - loss(grid, models[0]))
    print("absolute_delta_pp p50 p95 max at_ms")
    print("%.6f %.6f %.6f %.3f" % (*np.percentile(err, [50, 95]), err.max(), grid[err.argmax()]))
    assert err.max() > 2


if __name__ == "__main__":
    validate()
