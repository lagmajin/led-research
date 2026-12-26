from pathlib import Path
import sys,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent));import photometry
root=Path(__file__).resolve().parent.parent
ies=photometry.IESFullTypeC(root/'renderer/local-data/acuvivid.ies');assert ies.quarter
q=np.radians(ies.horizontal);gamma=np.radians(ies.vertical);per_c=np.trapezoid(ies.values*np.sin(gamma)[None,:],gamma,axis=1);lumen=4*np.trapezoid(per_c,q)
spd=np.loadtxt(root/'renderer/local-data/acuvivid.csv',delimiter=',');cmf=np.loadtxt(root/'experiments/simulation/57-cie-multibounce/CIE_xyz_1931_2deg.csv',delimiter=',');s=(spd[:,0]>=380)&(spd[:,0]<=780);wave=spd[s,0];xyz=np.trapezoid(spd[s,1,None]*np.stack([np.interp(wave,cmf[:,0],cmf[:,i]) for i in (1,2,3)],axis=1),wave,axis=0);xy=xyz[:2]/xyz.sum();flux=683*xyz[1]
print(f'SPD_x={xy[0]:.8f} SPD_y={xy[1]:.8f} SPD_flux_lm={flux:.6f} IES_flux_lm={lumen:.6f}')
assert np.allclose(xy,[.3233,.3279],atol=.00006) and abs(flux-329.3)<.2 and abs(lumen-328.7)<.2
# The four quadrants reproduce the same directional intensity under the symmetry encoded in IES.
a=np.radians(37);v=np.array([[np.sin(a)*np.cos(t),np.sin(a)*np.sin(t),np.cos(a)] for t in np.radians([20,160,200,340])]);z=ies.shape(v);assert np.allclose(z,z[0]);print('quarter_symmetry_probe',z);print('assert: passed')
