"""Compare relative SPDs in the same measured-profile office; lamp/profile are not matched."""
from pathlib import Path
import argparse,sys
import numpy as np
import office_realistic as office
p=argparse.ArgumentParser();p.add_argument('--lamp',choices=['fluorescent','neon'],required=True);args,rest=p.parse_known_args()
root=Path(__file__).resolve().parent
paths={'fluorescent':root/'local-data/hdm-kf55.csv','neon':root/'local-data/getty-neon-reference.csv'}
source=np.loadtxt(paths[args.lamp],delimiter=','); ref=np.loadtxt(office.DATA/'Fluorescent_840.csv',delimiter=',',skiprows=1)
cmf=np.loadtxt(root.parent/'experiments/simulation/57-cie-multibounce/CIE_xyz_1931_2deg.csv',delimiter=',')
w=np.arange(380.,731.);v=np.interp(w,source[:,0],source[:,1]);y=np.interp(w,cmf[:,0],cmf[:,2]);reference=np.interp(w,ref[:,0],ref[:,1]);norm=np.trapezoid(reference*y,w)/np.trapezoid(v*y,w);v*=norm
original=office.spectrum
def spectrum(file,scale=1):
 if Path(file).name=='Fluorescent_840.csv': return {'type':'regular','wavelength_min':380.,'wavelength_max':730.,'values':', '.join(str(float(x*scale)) for x in v)}
 return original(file,scale)
office.spectrum=spectrum
print('relative source',args.lamp,'normalization',norm,'same photopic integral 380-730 nm; unrelated measured Task70 photometry used as proxy',flush=True)
sys.argv=[sys.argv[0],*rest];office.main()
