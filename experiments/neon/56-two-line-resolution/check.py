import math
import numpy as np

# Two idealized unit-area Gaussian lines; shifted together relative to grid.
sigma = 0.12
centers = np.array([-0.3, 0.3])
sqrt2 = np.sqrt(2.)
def density(x, phase):
    return np.exp(-0.5*((x[:, None]-centers[None, :]-phase)/sigma)**2).sum(axis=1)/(sigma*np.sqrt(2*np.pi))
def exact_bin_sum(edges, phase):
    # Each bin is integrated, not sampled at its center.
    total = 0.
    for center in centers + phase:
        total += sum(0.5*(math.erf((b-center)/(sqrt2*sigma))-math.erf((a-center)/(sqrt2*sigma))) for a,b in zip(edges[:-1], edges[1:]))
    return total
print('step_nm point_min_ratio point_max_ratio worst_abs_error_pct bin_max_abs_error')
for step in [0.1,0.2,0.5,1.,2.]:
    phases=np.linspace(0., step, 401, endpoint=False)
    # Fixed bin boundaries span [-20,20] nm, far beyond both lines.
    edges=np.arange(-20.,20.+step/2,step); x=(edges[:-1]+edges[1:])/2
    ratios=np.array([step*density(x,p).sum()/2 for p in phases])
    bin_errors=np.array([abs(exact_bin_sum(edges,p)-2) for p in phases[::40]])
    print(f'{step:.1f} {ratios.min():.8f} {ratios.max():.8f} {100*np.max(abs(ratios-1)):.6f} {bin_errors.max():.3e}')
    assert bin_errors.max()<1e-12
    if step==1.: assert np.max(abs(ratios-1))>.1
    if step==.1: assert np.max(abs(ratios-1))<1e-6
print('assert: passed')
