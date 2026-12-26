"""Projected eye-plane illuminance with latitude-longitude solid angle."""
import numpy as np

# Unit luminance L=1 cd m^-2; an unobstructed 2*pi steradian hemisphere.
# Longitude is relative to forward gaze, latitude is elevation.
print('grid weighted_lx relative_error_percent equal_pixel_lx equal_pixel_error_percent')
for n in (16,32,64,128,256,512):
    lat=-np.pi/2+(np.arange(n)+.5)*np.pi/n
    lon=-np.pi/2+(np.arange(n)+.5)*np.pi/n
    cl=np.cos(lat);cp=np.cos(lon)
    projected=cl[:,None]*cp[None,:]
    weighted=np.sum(projected*cl[:,None])*(np.pi/n)**2
    equal_pixel=2*np.pi*np.mean(projected)
    print(f'{n:4d} {weighted:.9f} {100*(weighted/np.pi-1):+.9f} {equal_pixel:.9f} {100*(equal_pixel/np.pi-1):+.9f}')
    if n==512:
        assert abs(weighted-np.pi)<1e-5
        assert abs(equal_pixel-8/np.pi)<1e-5

# Fixed-seed uniform solid-angle samples: azimuth uniform, forward cosine uniform.
rng=np.random.default_rng(848484)
u=rng.random(200000)
mc=2*np.pi*np.mean(u)
se=2*np.pi*np.std(u,ddof=1)/np.sqrt(len(u))
print(f'analytic_lx {np.pi:.9f} equal_pixel_limit_lx {8/np.pi:.9f}')
print(f'uniform_hemisphere_samples {len(u)} seed 848484 estimate_lx {mc:.9f} stderr_lx {se:.9f}')
assert abs(mc-np.pi)<5*se
