"""Exposure with frame-shared xenon trigger jitter, all times in microseconds."""
import numpy as np

TAU = 1.0
WIDTH = 1.2
J = 0.2


def gate(start):
    """Captured fraction when a causal exponential begins at start."""
    return np.exp(np.minimum(start, 0.0) / TAU) - np.exp(np.minimum(start - WIDTH, 0.0) / TAU)


def moments(mu):
    lo, hi = mu - J, mu + J
    total = np.zeros(2)
    for left, right, a, b in [(-np.inf, 0, 0, -np.expm1(-WIDTH / TAU)),
                              (0, WIDTH, 1, -np.exp(-WIDTH / TAU))]:
        x, y = max(lo, left), min(hi, right)
        if y <= x:
            continue
        e1 = TAU * np.exp(x / TAU) * np.expm1((y - x) / TAU)
        e2 = TAU / 2 * np.exp(2 * x / TAU) * np.expm1(2 * (y - x) / TAU)
        total += [a * (y - x) + b * e1, a*a * (y - x) + 2*a*b*e1 + b*b*e2]
    m, m2 = total / (2 * J)
    return m, np.sqrt(max(0.0, m2 - m*m))


def main():
    grid = np.linspace(-0.6, 1.6, 221)
    jitter = np.linspace(-J, J, 20000, endpoint=False) + J / 20000
    rows = np.array([moments(mu) for mu in grid])
    quadrature = np.array([(z.mean(), z.std()) for z in (gate(mu + jitter) for mu in grid)])
    err = np.max(abs(rows - quadrature), axis=0)
    print("midpoint max residual mean sd", err)
    assert err.max() < 1e-8
    print("mu  nominal  uniform_mean  uniform_sd  binary_mean")
    for mu in [-.4, 0, .6, 1.2, 1.5]:
        binary = gate(mu + np.array([-J, J]) / np.sqrt(3)).mean()
        print(f"{mu:.1f}", *(f"{x:.7f}" for x in (gate(mu), *moments(mu), binary)))
    delta = abs(rows[:, 0] - gate(grid))
    print("nominal abs error p50 p95 max at_us", *np.percentile(delta, [50, 95, 100]), grid[delta.argmax()])
    assert delta.max() > .04 and moments(WIDTH)[0] > 0 and gate(WIDTH) == 0
    assert moments(1.5) == (0., 0.)
    assert abs(moments(0)[0] - gate(np.array([-J, J]) / np.sqrt(3)).mean()) > .005
    rng = np.random.default_rng(132)
    v = gate(rng.uniform(-J, J, (32768, 64)))
    shared = v[:, 0]
    independent = v.mean(axis=1)
    m, sd = moments(0)
    print("case mean sd predicted_sd")
    for name, x, target in [("shared", shared, sd), ("independent", independent, sd/8)]:
        print(name, *(f"{a:.7f}" for a in (x.mean(), x.std(), target)))
        assert abs(x.mean()-m) < 5*target/np.sqrt(len(x))
        assert abs(x.std()/target - 1) < .02
    print("draws per FHD frame, saved %", 1920*1080, 1, 100*(1-1/(1920*1080)))


if __name__ == "__main__":
    main()
