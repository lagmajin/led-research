import numpy as np

# Hypothetical equal-strength lines near the sodium D doublet; no claim to be sodium measurements.
trap=np.trapezoid if hasattr(np, 'trapezoid') else np.trapz
x=np.linspace(580.0,599.0,19001)
center=589.3
separation=0.6
line_centers=np.array([center-separation/2,center+separation/2])
print('two equal unit-area lines; centers_nm=%.1f,%.1f; grid_step_nm=%.3f' % (*line_centers,x[1]-x[0]))
print('FWHM_nm sigma_nm split_condition modes area centroid_nm midpoint_over_peak')
for width in [.10,.20,.40,.60,.70,.80,1.00]:
    sigma=width/(2*np.sqrt(2*np.log(2)))
    spec=sum(np.exp(-.5*((x-mu)/sigma)**2)/(np.sqrt(2*np.pi)*sigma) for mu in line_centers)
    area=trap(spec,x)
    centroid=trap(x*spec,x)/area
    peaks=np.flatnonzero((spec[1:-1]>spec[:-2]) & (spec[1:-1]>spec[2:]))+1
    modes=len(peaks)
    threshold=separation>2*sigma
    ratio=spec[np.argmin(abs(x-center))]/spec.max()
    assert abs(area-2)<1e-10
    assert abs(centroid-center)<1e-10
    assert modes==(2 if threshold else 1)
    print(f'{width:7.2f} {sigma:8.5f} {str(threshold):>15s} {modes:5d} {area:8.6f} {centroid:11.6f} {ratio:18.6f}')
print(f'critical_FWHM_nm={separation*np.sqrt(2*np.log(2)):.6f}')
print('assert: passed')
