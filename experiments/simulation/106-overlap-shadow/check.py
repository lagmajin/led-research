"""Two opaque radial half-disk blockers in a coaxial disk light."""
import numpy as np

n = 1600
v = (np.arange(n) + .5) * (2 / n) - 1
x, y = np.meshgrid(v, v)
r2 = x*x + y*y
disk = r2 < 1
q = 1.0
weight = np.where(disk, q*q / (q*q + r2)**2, 0.0)
phi = np.arctan2(y, x)
v1 = np.cos(phi) >= 0
unblocked = weight.sum()
print("angle_deg exact_fraction sampled_fraction independent_fraction error_pct_of_unoccluded")
for degrees in [0, 30, 60, 90, 120, 150, 180]:
    theta = np.deg2rad(degrees)
    v2 = np.cos(phi-theta) >= 0
    numerical = weight[v1 & v2].sum() / unblocked
    exact = (np.pi-theta)/(2*np.pi)
    independent = (weight[v1].sum()/unblocked) * (weight[v2].sum()/unblocked)
    assert abs(numerical-exact) < .00025
    assert abs(independent-.25) < .00025
    print(f"{degrees:3d} {exact:.6f} {numerical:.6f} {independent:.6f} {100*(independent-exact):+.3f}")
assert abs(unblocked*(2/n)**2 - np.pi/2) < 2e-4
