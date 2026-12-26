import numpy as np

# Synthetic example, not measured data. CIE 1931 2-degree analytic approximation.
w = np.arange(360., 831.)
def g(mu, left, right=None):
    s = left if right is None else np.where(w < mu, left, right)
    return np.exp(-0.5*((w-mu)/s)**2)
def norm(a):
    return a / np.trapezoid(a, w)
cmf = np.array([
    1.056*g(599.8,37.9,31)+0.362*g(442,16,26.7)-0.065*g(501.1,20.4,26.2),
    0.821*g(568.8,46.9,40.5)+0.286*g(530.9,16.3,31.1),
    1.217*g(437,11.8,36)+0.681*g(459,26,13.8)])
q = np.ones(w.size); q[[0,-1]] = 0.5
def xyz(s): return (s*q) @ cmf.T
def xy(v): return v[:2]/v.sum()
def uv(v):
    x,y=xy(v); d=-2*x+12*y+3
    return np.array([4*x/d,9*y/d])
def bands(tj,tp):
    d=tj-25.; p=tp-25.
    blue=norm(g(450+0.05*d,11))
    yellow=norm(g(545,39,53))
    red=norm(g(615,48,65))
    chip=np.exp(-0.00075*d)
    return [blue,yellow,red],chip*np.array([0.10,0.42*np.exp(-0.0012*p),0.23*np.exp(-0.004*p)])
def spd(tj,tp):
    b,a=bands(tj,tp)
    return np.asarray(b).T @ a

base=spd(25,25); v0=xyz(base); p0=np.trapezoid(base,w)
print('SYNTHETIC: Tj_C Tp_C radiant_W true_Y_rel true_x true_y oneT_Y_error_pct oneT_duv grey_Y_error_pct grey_duv')
for tj in [25,50,75,100]:
    tp=25+0.55*(tj-25)
    s=spd(tj,tp); v=xyz(s)
    one=xyz(spd(tj,tj))
    grey=xyz(base*(np.trapezoid(s,w)/p0))
    vals=(tj,tp,np.trapezoid(s,w),v[1]/v0[1],*xy(v),100*(one[1]/v[1]-1),np.linalg.norm(uv(one)-uv(v)),100*(grey[1]/v[1]-1),np.linalg.norm(uv(grey)-uv(v)))
    print('%d %.2f %.6f %.6f %.6f %.6f %+.4f %.6f %+.4f %.6f'%vals)
    b,a=bands(tj,tp)
    collapsed=np.asarray([xyz(x) for x in b]).T @ a
    assert np.allclose(collapsed,v,rtol=1e-14,atol=1e-14)
    if tj==100:
        assert abs(one[1]/v[1]-1)>0.01
        assert np.linalg.norm(uv(grey)-uv(v))>0.001
print('assert: passed')
