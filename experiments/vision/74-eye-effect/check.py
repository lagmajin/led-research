import numpy as np

# Two plausible, illustrative positive XYZ vectors, both normalized to Y=1.
a = np.array([0.50, 1.0, 0.10])
b = np.array([0.15, 1.0, 1.50])
mean = (a + b) / 2
amp = 0.8 * (a - b) / 2
tau = 0.010  # s; hypothetical and not an individual human response
n = 65536
phase = np.arange(n) * (2 * np.pi / n)
xy_mean_xyz = mean[:2] / mean.sum()
print('f_hz attenuation luminance_modulation xy_peak_to_peak_x xy_peak_to_peak_y mean_x mean_y x_of_mean y_of_mean delta_mean_x delta_mean_y')
for f in (1.0, 5.0, 20.0, 100.0):
    attenuation = 1.0 / np.sqrt(1.0 + (2 * np.pi * f * tau) ** 2)
    shift = np.arctan(2 * np.pi * f * tau)
    filtered = mean + np.cos(phase - shift)[:, None] * amp * attenuation
    xy = filtered[:, :2] / filtered.sum(axis=1)[:, None]
    avg = xy.mean(axis=0)
    contrast = (filtered[:, 1].max() - filtered[:, 1].min()) / (filtered[:, 1].max() + filtered[:, 1].min())
    print(f'{f:.0f} {attenuation:.9f} {contrast:.9f} {np.ptp(xy[:,0]):.9f} {np.ptp(xy[:,1]):.9f} {avg[0]:.9f} {avg[1]:.9f} {xy_mean_xyz[0]:.9f} {xy_mean_xyz[1]:.9f} {avg[0]-xy_mean_xyz[0]:+.9f} {avg[1]-xy_mean_xyz[1]:+.9f}')
    assert contrast < 1e-14
    assert np.max(np.abs(filtered.mean(axis=0) - mean)) < 1e-12
    assert np.ptp(xy[:,0]) > 0.001
    # Check analytic output against the exact discrete-time one-pole response.
    alpha = np.exp(-1/(n*f*tau))
    omega = 2*np.pi/n
    h = (1-alpha)/(1-alpha*np.exp(-1j*omega))
    discrete = mean + np.real(np.exp(1j*phase)*h)[:,None]*amp
    assert np.max(np.abs(discrete-filtered)) < 1e-4
print('equal_source control:', np.max(np.abs(((mean + np.cos(phase)[:,None]*mean*0.4)[:,:2] / (mean + np.cos(phase)[:,None]*mean*0.4).sum(axis=1)[:,None]) - xy_mean_xyz)))
print('assert: passed; response is assumed; these values are not visual thresholds')
