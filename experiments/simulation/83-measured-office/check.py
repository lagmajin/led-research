"""An analytic equal-flux counterexample: Lambert versus cosine-squared."""
import numpy as np
n=1000000
u=(np.arange(n)+.5)/n
phi=1.0
# I(theta)=K cos(theta)^p; 2 pi K/(p+1)=Phi.
I1=phi/np.pi
I2=3*phi/(2*np.pi)
for p,I in [(1,I1),(2,I2)]:
 integral=2*np.pi*np.mean(I*u**p)
 print(f'p {p} flux {integral:.12f} nadir_cd {I:.12f}')
 assert abs(integral-phi)<1e-10
print(f'nadir_ratio {I2/I1:.9f} off_axis_60deg_ratio {(I2*.5**2)/(I1*.5):.9f}')
assert np.isclose(I2/I1,1.5) and np.isclose((I2*.5**2)/(I1*.5),.75)
