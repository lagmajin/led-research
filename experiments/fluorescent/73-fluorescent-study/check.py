import numpy as np

# Idealized conversion of absorbed 254 nm photons to three representative
# phosphor bands. Fractions are photon fractions, not measured lamp data.
np.random.seed(73)
lam_exc_nm = 254.0
eta_q = 0.85
lam = np.arange(360.0, 831.0)


def g(mu, sigma):
    return np.exp(-0.5 * ((lam - mu) / sigma) ** 2)


def cie_g(mu, lo, hi):
    sigma = np.where(lam < mu, lo, hi)
    return np.exp(-0.5 * ((lam - mu) / sigma) ** 2)


# Wyman et al. analytic approximation of CIE 1931 2-degree color matching functions.
xbar = 1.056*cie_g(599.8, 37.9, 31.0) + .362*cie_g(442, 16, 26.7) - .065*cie_g(501.1, 20.4, 26.2)
ybar = .821*cie_g(568.8, 46.9, 40.5) + .286*cie_g(530.9, 16.3, 31.1)
zbar = 1.217*cie_g(437, 11.8, 36) + .681*cie_g(459, 26, 13.8)
cmf = np.stack((xbar, ybar, zbar))
centers = np.array([450.0, 545.0, 610.0])
bands = np.stack([g(mu, 18.0) for mu in centers])
bands /= np.trapezoid(bands, lam, axis=1)[:, None]
band_mean_nm = np.trapezoid(bands * lam, lam, axis=1)

cases = {
    "cool": np.array([.60, .30, .10]),
    "balanced": np.array([.20, .50, .30]),
    "warm": np.array([.10, .40, .50]),
}
print("eta_q=0.85 exc_nm=254 band_centers_nm=450,545,610")
print("band center_nm mean_nm center_approx_error_nm center_approx_error_pct")
for center, mean_nm in zip(centers, band_mean_nm):
    delta_pct = 100.0 * (center / mean_nm - 1.0)
    print(f"{center:.1f} {mean_nm:.8f} {center-mean_nm:+.8f} {delta_pct:+.8f}")
print("case photon_fractions output_W_per_absorbed_W heat_fraction lm_per_absorbed_W x y")
rows = {}
for name, fractions in cases.items():
    assert np.isclose(fractions.sum(), 1.0)
    radiant_weights = eta_q * fractions * lam_exc_nm / centers
    spd_per_input_watt = radiant_weights @ bands
    xyz = np.trapezoid(spd_per_input_watt * cmf, lam, axis=1)
    output = float(np.trapezoid(spd_per_input_watt, lam))
    heat = 1.0 - output
    xy = xyz[:2] / xyz.sum()
    lumens = 683.0 * xyz[1]
    # Independent photon/energy accounting must match spectral integral.
    analytic_output = float(np.sum(radiant_weights))
    assert np.isclose(output, analytic_output, rtol=1e-12, atol=1e-12)
    assert np.isclose(output + heat, 1.0, rtol=0, atol=1e-12)
    assert output <= eta_q + 1e-12
    # For a radiant-power-normalized band, emitted photon count is
    # proportional to mean(lambda); its mean photon energy is hc / mean(lambda).
    continuous_weights = eta_q * fractions * lam_exc_nm / band_mean_nm
    continuous_output = float(np.sum(continuous_weights))
    approx_error = output - continuous_output
    assert abs(approx_error / continuous_output) < 1e-6
    rows[name] = (output, heat, lumens, xy)
    print(f"{name} {fractions.tolist()} {output:.6f} {heat:.6f} {lumens:.6f} {xy[0]:.6f} {xy[1]:.6f}")
    print(f"  continuous_photon_balance_output={continuous_output:.9f} center_approx_abs_error={approx_error:.9e} center_approx_rel_error_pct={100*approx_error/continuous_output:.8f}")
assert rows["cool"][0] > rows["warm"][0]
assert abs(rows["cool"][3][0] - rows["warm"][3][0]) > .05
print("assert: passed")
