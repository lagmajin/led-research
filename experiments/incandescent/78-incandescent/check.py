"""Compare blackbody XYZ interpolation schemes against held-out temperatures."""
from pathlib import Path
import numpy as np
h=6.62607015e-34; c=299792458.; k=1.380649e-23
root=Path(__file__).resolve().parents[3]
cmf=np.loadtxt(root/'experiments/simulation/57-cie-multibounce/CIE_xyz_1931_2deg.csv',delimiter=',')
w=np.arange(380.,781.); m=w*1e-9
xyzbar=np.stack([np.interp(w,cmf[:,0],cmf[:,i]) for i in (1,2,3)],axis=1)
q=np.ones(len(w));q[[0,-1]]=.5

def xyz(T):
 T=np.asarray(T,dtype=float); bb=2*h*c*c/(m[None,:]**5*np.expm1(h*c/(m[None,:]*k*T[:,None])))*1e-9
 return (bb*q[None,:])@xyzbar

def uv(v):
 den=v[:,0]+15*v[:,1]+3*v[:,2]
 return np.stack([4*v[:,0]/den,9*v[:,1]/den],axis=1)

nodes=np.array([2400.,2700.,3000.]); table=xyz(nodes)
temps=np.arange(2401.,3000.); target=xyz(temps); j=np.minimum(np.searchsorted(nodes,temps,side='right')-1,1)
a=(temps-nodes[j])/(nodes[j+1]-nodes[j]);b=(1/temps-1/nodes[j])/(1/nodes[j+1]-1/nodes[j])
approximations={'linear_XYZ':(1-a[:,None])*table[j]+a[:,None]*table[j+1],
 'log_XYZ_T':np.exp((1-a[:,None])*np.log(table[j])+a[:,None]*np.log(table[j+1])),
 'log_XYZ_invT':np.exp((1-b[:,None])*np.log(table[j])+b[:,None]*np.log(table[j+1]))}
print('method T_K Y_relative_error_pct delta_uv')
for name,values in approximations.items():
 dY=(values[:,1]/target[:,1]-1)*100;du=np.linalg.norm(uv(values)-uv(target),axis=1)
 for t in (2550,2850):
  i=int(t-2401);print(name,int(t),f'{dY[i]:+.9f}',f'{du[i]:.9f}')
 print(name,'max_abs_Y_pct',f'{np.max(np.abs(dY)):.9f}','at_K',int(temps[np.argmax(np.abs(dY))]),'max_duv',f'{np.max(du):.9f}','at_K',int(temps[np.argmax(du)]))
 assert np.isfinite(values).all() and np.all(values>0)
assert np.min(approximations['linear_XYZ'][:,1]-target[:,1])>=-1e-7
assert np.min(approximations['log_XYZ_invT']/target)>1-1e-12
assert np.max(np.abs(approximations['log_XYZ_invT'][:,1]/target[:,1]-1))<.01
print('assert: passed; node_table_values',len(table)*3,'test_temperatures',len(temps),'wavelength_samples',len(w))
