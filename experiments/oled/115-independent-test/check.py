"""Area and solid-angle sampling for an ideal OLED disk (NumPy only)."""
import numpy as np

rng = np.random.default_rng(115)
R = 1.0
L = 1.0
runs = 4096
samples = 256
print('h_over_R analytic_lx area_mean_lx area_se_lx solid_mean_lx solid_se_lx area_var solid_var var_ratio')
for h in (0.25, 0.5, 1.0, 2.0, 4.0):
    exact = np.pi*L*R*R/(h*h+R*R)
    u = rng.random((runs, samples))
    area_values = np.pi*R*R*L*h*h/(h*h+R*R*u)**2
    area = area_values.mean(axis=1)
    z = rng.random((runs, samples))
    lo=1/h; span=lo-1/np.sqrt(h*h+R*R)
    solid_u=((lo-z*span)**-2-h*h)/(R*R)
    norm=R*R/(2*span)
    solid_values=np.pi*R*R*L*h*h/norm/np.sqrt(h*h+R*R*solid_u)
    solid=solid_values.mean(axis=1)
    va=area.var(ddof=1); vs=solid.var(ddof=1)
    sea=np.sqrt(va/runs); ses=np.sqrt(vs/runs)
    print(f'{h/R:.2f} {exact:.9f} {area.mean():.9f} {sea:.9f} {solid.mean():.9f} {ses:.9f} {va:.9f} {vs:.9f} {vs/va:.9f}')
    assert abs(area.mean()-exact)<6*sea
    assert abs(solid.mean()-exact)<6*ses
    assert vs < va
