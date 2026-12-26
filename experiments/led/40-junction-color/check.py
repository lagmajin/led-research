import numpy as np

# CIE 1931 2° analytic approximation, 360–830 nm at 1 nm.
w = np.arange(360., 831.)
def g(mu, left, right=None):
    s = left if right is None else np.where(w < mu, left, right)
    return np.exp(-0.5*((w-mu)/s)**2)
cmf = np.array([1.056*g(599.8,37.9,31)+0.362*g(442,16,26.7)-0.065*g(501.1,20.4,26.2),
                0.821*g(568.8,46.9,40.5)+0.286*g(530.9,16.3,31.1),
                1.217*g(437,11.8,36)+0.681*g(459,26,13.8)])
trap = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz
weights = np.ones(w.size); weights[[0,-1]] = 0.5
# radiant W/nm, two area-normalized bands, fixed-current example
phos = g(555,50,70); phos /= trap(phos,w)
def spd(T, shift=True, quench=True, chip=True):
    dt = T-25.
    peak = 450.+(0.05*dt if shift else 0.)
    blue = g(peak,11.); blue /= trap(blue,w)
    chip_factor = np.exp(-0.00075*dt) if chip else 1.
    qe = np.exp(np.log(.94)*dt/60.) if quench else 1.
    # Fixed conversion fraction and photons; lambda ratio is Stokes energy correction.
    return chip_factor*(0.10*blue + 0.65*qe*(peak/450.)*phos)
def xyz(s): return (s*weights) @ cmf.T
def xy(v): return v[:2]/v.sum()
def uv(v):
    x,y=xy(v); den=-2*x+12*y+3
    return np.array([4*x/den,9*y/den])
ref=xyz(spd(25))
print('STEADY (fixed current, illustrative coefficients)')
print('T_C blue_peak_nm radiant_W relative_Y x y delta_uvprime')
for t in [20,25,40,60,80,100]:
    s=spd(t); v=xyz(s); x,y=xy(v)
    print(f'{t:3d} {450+.05*(t-25):.2f} {trap(s,w):.6f} {v[1]/ref[1]:.6f} {x:.6f} {y:.6f} {np.linalg.norm(uv(v)-uv(ref)):.6f}')
print('ABLATION at 85 C (relative to 25 C)')
print('case relative_Y x y delta_uvprime')
for name,kwargs in [('all',{}),('shift_only',dict(quench=False,chip=False)),('quench_only',dict(shift=False,chip=False)),('chip_only',dict(shift=False,quench=False))]:
    v=xyz(spd(85,**kwargs)); x,y=xy(v)
    print(f'{name:12s} {v[1]/ref[1]:.6f} {x:.6f} {y:.6f} {np.linalg.norm(uv(v)-uv(ref)):.6f}')
print('PWM (ambient 25 C, R=10 K/W, tau=0.1 s, heat on 2 W, duty=0.3)')
print('Hz on_mean_C Y_vs_31C_percent delta_uvprime_from_31C')
duty=.3; tau=.1; n=4000
for f in [.5,2,10,100,1000]:
    T=1/f; a=np.exp(-duty*T/tau); b=np.exp(-(1-duty)*T/tau)
    high=20*(1-a)/(1-a*b); low=b*high
    t=(np.arange(n)+.5)*duty*T/n
    temps=25+20+(low-20)*np.exp(-t/tau)
    # Mean radiance while ON, then multiply by duty for exposure average.
    meanxyz=np.mean([xyz(spd(temp)) for temp in temps],axis=0)
    if f == .5:
        t2=(np.arange(2*n)+.5)*duty*T/(2*n)
        temp2=45+(low-20)*np.exp(-t2/tau)
        meanxyz2=np.mean([xyz(spd(temp)) for temp in temp2],axis=0)
        assert np.max(np.abs(meanxyz2-meanxyz)/meanxyz2)<1e-7
    baseline=xyz(spd(31))
    print(f'{f:6.1f} {temps.mean():.6f} {100*(meanxyz[1]/baseline[1]-1):+.6f} {np.linalg.norm(uv(meanxyz)-uv(baseline)):.8f}')
    assert abs((duty*meanxyz)[1]/(duty*baseline)[1]-meanxyz[1]/baseline[1])<1e-12
    analytic_on_mean=25+20+(low-20)*tau*(1-a)/(duty*T)
    assert abs(temps.mean()-analytic_on_mean)<2e-6
    assert 25+low <= temps.mean() <= 25+high
assert np.allclose(xy(2*ref),xy(ref)) and np.allclose(uv(2*ref),uv(ref))
assert np.isclose(trap(spd(25),w),.75)
assert np.allclose(xy(xyz(spd(85,shift=False,quench=False))),xy(ref),atol=1e-14)
assert xyz(spd(100))[1] < ref[1]
print('assert: passed')





