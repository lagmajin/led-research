"""Photopic effect of repeated NIST sample reflectance on digitized GU10 SPD."""
import numpy as np
import halogen114 as h

w=np.arange(380.,731.);s=h.gamma_chart_spectrum(w);rho=h.nist_al_reflectance(w)
cmf=np.loadtxt(h.ROOT.parent/'experiments/simulation/57-cie-multibounce/CIE_xyz_1931_2deg.csv',delimiter=',')
xyz=np.stack([np.interp(w,cmf[:,0],cmf[:,i]) for i in (1,2,3)],axis=1)
base=np.trapezoid(s*xyz[:,1],w)
print('bounce Y_ratio x y')
last=np.inf
for n in (0,1,2,4):
    a=np.trapezoid((s*rho**n)[:,None]*xyz,w,axis=0);ratio=a[1]/base
    print(n,ratio,a[0]/sum(a),a[1]/sum(a))
    assert ratio<last;last=ratio
