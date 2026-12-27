"""OLED angular-profile counterexample: matched on-axis L and hemispheric flux."""
import numpy as np

np.random.default_rng(113)  # Fixed seed; this deterministic integration draws no random numbers.
L = 1.0  # cd/m^2
a = 1.0  # idealized dimensionless angular-profile coefficient
N = 100000

def primitive(u):
    return u + a * (u*u - u*u*u)

def numeric(U, n):
    u = (np.arange(n) + .5) * U / n
    return np.pi * L * U * np.mean(1 + a*u*(2-3*u))

print('theta_deg normalized_radiance')
for theta in [0, 30, 45, 60, 90]:
    u = np.sin(np.deg2rad(theta))**2
    print(f'{theta:3d} {1+a*u*(2-3*u):.9f}')
print('h_over_R U uniform_lux anisotropic_lux relative_difference_percent numeric_rel_error')
for h in [.25, .5, 1., 2., 4., 10.]:
    U = 1 / (1 + h*h)
    uniform = np.pi * L * U
    exact = np.pi * L * primitive(U)
    num = numeric(U, N)
    error = abs(num/exact-1)
    print(f'{h:7.2f} {U:.9f} {uniform:.9f} {exact:.9f} {(exact/uniform-1)*100:.9f} {error:.3e}')
    assert error < 1e-10
assert abs(numeric(1, N) / np.pi - 1) < 1e-10
assert abs(primitive(1)-1) < 1e-15
assert abs(1+a*0*(2-3*0)-1) < 1e-15
