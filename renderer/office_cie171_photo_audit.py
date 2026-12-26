"""Inspect EPBD CIE171 test case 4.1 CFL photometry (NumPy only).

Run office_cie171_photo_fetch.py first; source LDT retained under local-data.
Relative candela is in cd/klm, per lamp flux. Gamma is nadir angle; room C0 is
+Y. C90=-X is a conventional right-handed rotation assumption unless the
original CIE coordinate convention is independently confirmed.
"""
from pathlib import Path
import hashlib
import numpy as np
from office_cie171_photo_fetch import DATA_SHA
ROOT=Path(__file__).resolve().parent/'local-data/cie171'
def read_luminaire(index):
 p=ROOT/f'CIE_171_test_cases_CFL_Lum{index}.ldt';data=p.read_bytes()
 if hashlib.sha256(data).hexdigest()!=DATA_SHA[index-1]:raise ValueError('LDT hash mismatch')
 lines=data.decode('latin1').splitlines()
 assert len(lines)==535 and int(lines[2])==0 and int(lines[3])==12 and int(lines[5])==37
 az=np.asarray(lines[42:54],float);theta=np.asarray(lines[54:91],float);v=np.asarray(lines[91:],float).reshape(12,37)
 assert np.allclose(az,np.arange(12)*30) and np.allclose(theta,np.arange(37)*5) and np.all(v>=0)
 flux=float(lines[28]);factor=float(lines[23]);lor=float(lines[22]);down_percent=float(lines[21])
 return az,theta,v,flux,factor,lor,down_percent

def intensity(v,flux,gamma_deg,plane_deg,factor=1.):
 """Bilinear LDT interpolation, C in degrees, gamma=0 down and 180 up."""
 g,c=np.broadcast_arrays(np.asarray(gamma_deg,float),np.asarray(plane_deg,float))
 assert np.all(np.isfinite(g)) and np.all(np.isfinite(c)) and np.all((g>=0)&(g<=180))
 x=np.mod(c,360)/30;y=g/5;i=np.floor(x).astype(int)%12;j=np.minimum(np.floor(y).astype(int),35);u=x-np.floor(x);t=y-j
 lower=(1-u)*v[i,j]+u*v[(i+1)%12,j];upper=(1-u)*v[i,j+1]+u*v[(i+1)%12,j+1]
 return ((1-t)*lower+t*upper)*flux/1000*factor

def main():
 expected=[2182,2196,2203,2182];tables=[]
 print('lamp nominal_flux_lm integrated_flux_lm fraction direction_down_flux_lm direction_down_pct lor_header_pct')
 for lamp in range(1,5):
  C,G,V,flux,factor,lor,down=read_luminaire(lamp);assert flux==expected[lamp-1] and factor==1
  rad=np.deg2rad(G);density=V.mean(axis=0)*np.sin(rad);total=2*np.pi*np.trapezoid(density,rad)*flux/1000*factor;lower=2*np.pi*np.trapezoid(density[:19],rad[:19])*flux/1000*factor
  print(lamp,f'{flux:.3f}',f'{total:.6f}',f'{total/flux:.9f}',f'{lower:.6f}',f'{100*lower/total:.6f}',f'{lor:.2f}')
  assert abs(total/flux-lor/100)<.002 and abs(lower/total-down/100)<.001
  fine=np.linspace(0,np.pi,36001);spherical=np.interp(fine,rad,V.mean(axis=0))*np.sin(fine)
  continuous=2*np.pi*np.trapezoid(spherical,fine)*flux/1000*factor
  print(f'  gamma_linear_interpolated_integral_lm {continuous:.6f} relative {continuous/flux:.9f}')
  assert abs(continuous/flux-lor/100)<.001
  tables.append(V)
 assert all(np.array_equal(tables[0],t) for t in tables[1:])
 print('same_relative_grid_all_4 true')
 for gamma in (0,30,60,90,120,150,180):
  a=tables[0][:,gamma//5];print(f'gamma_deg {gamma} cd_per_klm_min {a.min():.3f} max {a.max():.3f}')
 v=tables[0];d=np.abs(v-v[[(-i)%12 for i in range(12)]]);print(f'azimuth_mirror_max_cd_per_klm {d.max():.6f} mean {d.mean():.9f}')
 for i in range(12):
  for j in range(37):assert abs(intensity(v,1000,5*j,30*i)-v[i,j])<1e-10
 print('native_nodes_and_periodic_interpolation: passed')
if __name__=='__main__':main()
