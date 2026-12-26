"""Two-zone excitation-temperature example for two Ne I lines (numpy only)."""
import numpy as np


def gauss(lam, mu, lo, hi=None):
    sigma = lo if hi is None else np.where(lam < mu, lo, hi)
    return np.exp(-0.5 * ((lam - mu) / sigma) ** 2)


def cmf(lam):
    x = (1.056 * gauss(lam, 599.8, 37.9, 31.0)
         + 0.362 * gauss(lam, 442.0, 16.0, 26.7)
         - 0.065 * gauss(lam, 501.1, 20.4, 26.2))
    y = 0.821 * gauss(lam, 568.8, 46.9, 40.5) + 0.286 * gauss(lam, 530.9, 16.3, 31.1)
    z = 1.217 * gauss(lam, 437.0, 11.8, 36.0) + 0.681 * gauss(lam, 459.0, 26.0, 13.8)
    return np.array([x, y, z]).T


# NIST ASD Ne I values also used in experiments 05 and 18.
# wavelength [nm], A_ki [s^-1], upper energy [eV], J_k
LINES = np.array([
    [585.2488, 6.150e7, 18.96595, 0.0],
    [640.2248, 5.149e7, 18.55511, 3.0],
])


def emissivity(ktexc):
    wavelength, a_ki, energy, j = LINES.T
    return (2.0 * j + 1.0) * a_ki * np.exp(-energy / ktexc) / wavelength


def xy(weights):
    xyz = (weights[:, None] * cmf(LINES[:, 0])).sum(axis=0)
    return xyz[0] / xyz.sum(), xyz[1] / xyz.sum()


def main():
    t_cold, t_hot = 0.10, 0.30
    t_mean = 0.5 * (t_cold + t_hot)
    uniform = emissivity(t_mean)
    mixture = 0.5 * emissivity(t_cold) + 0.5 * emissivity(t_hot)
    rows = []
    for label, weights in (("uniform_mean", uniform), ("two_zone_equal_volume", mixture)):
        x, y = xy(weights)
        ratio_640_585 = weights[1] / weights[0]
        rows.append((label, weights, x, y, ratio_640_585))

    print("model                   585.25_rel 640.22_rel  640/585       x       y")
    for label, weights, x, y, ratio in rows:
        normalized = weights / weights.sum()
        print(f"{label:23s} {normalized[0]:10.6f} {normalized[1]:10.6f} {ratio:9.6f} {x:7.5f} {y:7.5f}")

    uniform_ratio = rows[0][4]
    mix_ratio = rows[1][4]
    delta_xy_l1 = abs(rows[0][2] - rows[1][2]) + abs(rows[0][3] - rows[1][3])
    assert np.all(mixture > 0.0)
    assert abs(uniform_ratio - mix_ratio) > 0.05
    assert delta_xy_l1 > 1.0e-3
    # Averaging the two zones' unnormalized emissivities is the model definition.
    # It is deliberately not an average of the separately normalized colors.
    print(f"ratio_change_pct={100.0 * (mix_ratio / uniform_ratio - 1.0):.3f}")
    print(f"delta_xy_l1={delta_xy_l1:.6f}")
    print("assert: passed")


if __name__ == "__main__":
    main()
