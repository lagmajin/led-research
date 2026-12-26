import numpy as np

# Experiment 40's illustrative spectral model, split into junction and phosphor temperatures.
w=np.arange(360.,831.)
trap=np.trapezoid if hasattr(np,'trapezoid') else np.trapz
def gaussian(mu, lo, hi=None):
    width=lo if hi is None else np.where(w<mu,lo,hi)
    return np.exp(-.5*((w-mu)/width)**2)
cmf=np.array([1.056*gaussian(599.8,37.9,31)+.362*gaussian(442,16,26.7)-.065*gaussian(501.1,20.4,26.2),
              .821*gaussian(568.8,46.9,40.5)+.286*gaussian(530.9,16.3,31.1),
              1.217*gaussian(437,11.8,36)+.681*gaussian(459,26,13.8)])
ph=gaussian(555,50,70); ph/=trap(ph,w)
def xyz(tj,tp):
    peak=450+.05*(tj-25)
    blue=gaussian(peak,11); blue/=trap(blue,w)
    c=np.exp(-.00075*(tj-25))
    q=np.exp(np.log(.94)*(tp-25)/60)
    spectrum=c*(.10*blue+.65*q*(peak/450)*ph)
    return np.array([trap(spectrum*row,w) for row in cmf])
def uv(v):
    x,y=v[:2]/v.sum(); d=-2*x+12*y+3
    return np.array([4*x/d,9*y/d])

# Ryu & Ryu 2015: 350 mA, pulsed 1 ms / 1%; heatsink, not measured junction T.
# 40's coefficients borrow other observables from this paper; this is not a fully independent test.
flux20,flux80=112.,98.
y20=xyz(20,20)[1]; y80=xyz(80,80)[1]
pred=flux20*y80/y20
print('RYU: 350 mA; heatsink 20/80 C; 20 C flux sets scale')
print('T_C observed_lm predicted_lm error_lm relative_error_percent')
print(f'{20:3d} {flux20:.3f} {flux20:.3f} {0.:+.3f} {0.:+.3f}')
print(f'{80:3d} {flux80:.3f} {pred:.3f} {pred-flux80:+.3f} {100*(pred/flux80-1):+.3f}')
print(f'ratio_observed={flux80/flux20:.6f} ratio_predicted={y80/y20:.6f}')

# Keppens et al. 2010 table 1, all at Tj 60 C, ambient 25 C, 350 mA.
# Three distinct devices; do not treat these as samples on a single thermal curve.
names=['LED1','LED2','LED3']; tp_data=[37.,44.1,34.5]
print('KEPPENS: measured junction and phosphor temperatures, 350 mA; ambient 25 C')
print('device Tj_C Tp_measured_C equal_Tp_error_K')
for name,tp in zip(names,tp_data):
    print(f'{name} {60.:.1f} {tp:.1f} {60-tp:+.1f}')

# Two-node steady conductance network; these parameters are illustrative, not fitted.
print('TWO-NODE example: LED1 temperature pair is enforced, not an independent prediction')
print('Gj Gp Gjp Qj_W Qp_W Tj_C Tp_C')
for gj,gp,gjp in [(0.10,0.20,0.05),(0.20,0.30,0.03)]:
    matrix=np.array([[gj+gjp,-gjp],[-gjp,gp+gjp]])
    measured_rise=np.array([35.,12.])
    heat=matrix@measured_rise
    solved=25+np.linalg.solve(matrix,heat)
    assert np.allclose(solved,[60,37])
    print(f'{gj:.2f} {gp:.2f} {gjp:.2f} {heat[0]:.3f} {heat[1]:.3f} {solved[0]:.1f} {solved[1]:.1f}')

# Cross-device sensitivity only: optical response is hypothetical, not Keppens measurements.
print('ILLUSTRATION ONLY: experiment 40 optical coefficients + Keppens temperature pairs')
print('device Y_two_over_equal delta_uvprime_from_equal')
v_equal=xyz(60,60)
for name,tp in zip(names,tp_data):
    v=xyz(60,tp)
    print(f'{name} {v[1]/v_equal[1]:.6f} {np.linalg.norm(uv(v)-uv(v_equal)):.6f}')
    assert v[1]>v_equal[1]
assert abs(pred-100.8)<1.0
assert np.isclose(flux80/flux20,.875)
assert all(60-tp>15 for tp in tp_data)
# An independent analytic Y decomposition checks the spectral sum.
b=gaussian(450+.05*35,11); b/=trap(b,w)
q=np.exp(np.log(.94)*35/60); c=np.exp(-.00075*35)
analytic_y=c*(.1*trap(b*cmf[1],w)+.65*q*(451.75/450)*trap(ph*cmf[1],w))
assert np.isclose(xyz(60,60)[1],analytic_y,rtol=1e-14)
print('assert: passed')

