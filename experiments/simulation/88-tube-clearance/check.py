"""Ideal lateral cylinder vs a solid backing half-space, distances in mm."""
import numpy as np
theta=(np.arange(1000000)+.5)*(2*np.pi/1000000)
print("d_mm gap_mm hidden_exact hidden_numeric visible")
for d in (0,6,16,85):
    exact=np.arccos(min(1,d/16))/np.pi
    hidden=np.mean(16*np.cos(theta)>d)
    assert abs(hidden-exact)<=2/len(theta)
    print(f"{d} {d-16} {exact:.7f} {hidden:.7f} {1-exact:.7f}")
assert np.all(85-16*np.cos(theta)>0)
