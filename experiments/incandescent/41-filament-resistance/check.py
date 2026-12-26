import numpy as np

# Hypothetical calibrated filament: radiation only, resistivity represented by a power law.
T0, Ta, R0, V0, exponent = 2800.0, 300.0, 160.0, 120.0, 1.2
P0 = V0**2 / R0
loss_coeff = P0 / (T0**4 - Ta**4)
wl = np.arange(360., 831., 1.)
def gauss(mu, left, right):
    width = np.where(wl < mu, left, right)
    return np.exp(-0.5 * ((wl - mu) / width)**2)
ybar = 0.821 * gauss(568.8, 46.9, 40.5) + 0.286 * gauss(530.9, 16.3, 31.1)
def visible(T):
    # Wavelength in metres, constant terms cancel in the ratio.
    lam = wl * 1e-9
    B = 1 / (lam**5 * np.expm1(1.438776877e-2 / (lam * T)))
    trap = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz
    return trap(B * ybar, wl)
Y0 = visible(T0)
def solve(V):
    lo, hi = Ta, T0
    for _ in range(100):
        mid = (lo + hi) / 2
        balance = (V*V)/(R0*(mid/T0)**exponent) - loss_coeff*(mid**4-Ta**4)
        if balance > 0: lo = mid
        else: hi = mid
    return (lo+hi)/2
print('T0_K=2800 Ta_K=300 R0_ohm=160 V0_V=120 n=1.2 P0_W=90')
print('| V/V0 | T_R(T)_K | T_fixed_R_K | R_ohm | P_W | Y_ratio | fixed_Y_ratio | fixed_Y_error_% |')
print('|---:|---:|---:|---:|---:|---:|---:|---:|')
last = 0
for v in [0.4, 0.5, 0.6, 0.8, 1.0]:
    voltage = V0*v
    T = solve(voltage)
    resistance = R0*(T/T0)**exponent
    P = voltage**2 / resistance
    fixed_T = (Ta**4 + v**2*(T0**4-Ta**4))**0.25
    Y, fixed_Y = visible(T)/Y0, visible(fixed_T)/Y0
    assert abs(P-loss_coeff*(T**4-Ta**4)) < 1e-10
    assert T>last and T>=Ta and resistance>0
    last=T
    print(f'| {v:.1f} | {T:.3f} | {fixed_T:.3f} | {resistance:.3f} | {P:.3f} | {Y:.6f} | {fixed_Y:.6f} | {100*(fixed_Y/Y-1):+.3f} |')
assert abs(solve(V0)-T0)<1e-9
assert abs(visible(T0)/Y0-1)<1e-14
print('assert: passed')
