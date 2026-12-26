"""Synthetic periodic two-rate adaptation, deterministic. No observer fit."""
import numpy as np

bright, dark = 100., 1.  # cd/m^2
tau_up, tau_down = .4, 4.  # s
N = 4096


def cycle(A, up, down):
    at_shop = bright + (A - bright) * up
    return at_shop, dark + (at_shop - dark) * down


print("dwell_s before_shop after_shop symmetric_before abs_error_pct iterations_1pct")
for t in (.02, .1, .5, 1., 4.):
    a, b = np.exp(-t / np.array([tau_up, tau_down]))
    q = a * b
    A = dark + (bright-dark)*b*(1-a)/(1-q)
    B, end = cycle(A, a, b)
    assert dark < A < B < bright and np.isclose(end, A, atol=1e-11, rtol=0)
    # Equal rate surrogate preserving the per-cycle error multiplier.
    r = np.sqrt(q)
    symmetric = dark + (bright-dark)*r/(1+r)
    assert np.isclose(cycle(symmetric, r, r)[1], symmetric)
    assert symmetric < A and np.isclose(r*r, q)
    k = int(np.ceil(np.log(.01) / np.log(q)))
    assert q**k <= .01 < q**(k-1)
    x = np.array([dark, bright])
    for n in range(1, N+1):
        _, x = cycle(x, a, b)
        if n in (1, k, N):
            assert np.allclose(x, A + q**n*(np.array([dark, bright])-A), rtol=1e-12)
    assert np.allclose(x, A, rtol=1e-12)
    print(f"{t:.2f} {A:.6f} {B:.6f} {symmetric:.6f} {100*abs(symmetric/A-1):.6f} {k}")
print("reference_updates closed_form_phases")
print(2*N, 2)
