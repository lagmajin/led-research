import numpy as np

# Two independent lamps with equal mean illuminance and sinusoidal modulation.
# Analytic rectangular-exposure integral; f=100 Hz, mean=100 lux, depth=0.8.
f, e, m = 100.0, 100.0, 0.8
phases = np.array([0., np.pi/2, np.pi])
print('phase_deg duration_ms min_lux max_lux mid_lux rms_lux')
for phi in phases:
    for t in (0.001, 0.0025, 0.005, 0.01):
        theta=np.linspace(0,2*np.pi,4096,endpoint=False)
        s=np.sinc(f*t)
        exact=2*e+e*m*s*(np.cos(theta)+np.cos(theta+phi))
        mid=2*e+e*m*(np.cos(theta)+np.cos(theta+phi))
        assert np.max(np.abs(exact-(2*e+2*e*m*s*np.cos(phi/2)*np.cos(theta+phi/2))))<1e-10
        if t==.01: assert np.max(abs(exact-2*e))<1e-10
        print(f'{np.degrees(phi):.0f} {t*1000:.1f} {exact.min():.6f} {exact.max():.6f} {mid.max():.6f} {np.sqrt(np.mean((mid-exact)**2)):.6f}')
