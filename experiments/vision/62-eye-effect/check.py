from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[3]
a=np.loadtxt(Path(__file__).with_name('CIE_sle_scotopic.csv'),delimiter=',')
b=np.loadtxt(root/'experiments/simulation/57-cie-multibounce/CIE_xyz_1931_2deg.csv',delimiter=',')
f=np.loadtxt(root/'experiments/fluorescent/52-measured-temperature-spd/osram_18w_840_temperature.csv',delimiter=',',skiprows=1)
mask=(f[:,0]>=380)&(f[:,0]<=780);w=f[mask,0];white=f[mask,4]
v=np.interp(w,b[:,0],b[:,2]);vp=np.interp(w,a[:,0],a[:,1])
def integrate(y):return np.trapezoid(y,w)
def gaussian(mu):return np.exp(-.5*((w-mu)/10)**2)
def metrics(name,s):
 phot=integrate(s*v);norm=s/phot;scot=integrate(norm*vp)
 print(f'{name:12s} {integrate(norm):.8f} {integrate(norm*v):.8f} {scot:.8f} {1700/683*scot:.8f}')
 return norm,scot
print('source radiant_rel photopic_equal rod_rel scotopic_to_photopic_approx')
blue,sb=metrics('blue_460',gaussian(460));green,sg=metrics('green_510',gaussian(510));red,sr=metrics('red_610',gaussian(610));fluor,sf=metrics('fluor_20C',white)
print(f'rod_ratio_blue_to_red {sb/sr:.8f}')
print(f'Vpeak_nm {b[np.argmax(b[:,2]),0]:.0f} Vprime_peak_nm {a[np.argmax(a[:,1]),0]:.0f}')
assert all(abs(integrate(s*v)-1)<1e-12 for s in [blue,green,red,fluor])
assert sb>sr and sg>sr and (sb/sr)>10
assert np.all(v>=0) and np.all(vp>=0)
assert np.isclose(integrate(3.7*fluor*vp)/integrate(3.7*fluor*v),sf,rtol=1e-14)
print('assert: passed')
