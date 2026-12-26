"""Compare a hash-verified RGL raw BRDF measurement to the processed BSDF.

CAUTION: never unpickle arbitrary data. This script accepts exactly the expected
SHA-256 before restricted unpickling, and rejects all non-allowlisted globals and
persistent IDs. The data publisher is EPFL RGL: https://rgl.epfl.ch/materials/.

Each raw angular tuple is (phi_i, theta_i, phi_o, theta_o) in degrees, with
angles from the surface normal. Raw spectral samples and Mitsuba eval are
compared as f_r*cos(theta_o), units sr^-1. These are the *same* measurements
used by RGL's processing pipeline, not a held-out measurement or validation
of unmeasured angular extrapolation. Four closest raw channels to the requested
wavelengths are used; only finite samples >1e-4 with both zenith angles <85°. The report gives all valid configurations and
a separate subset excluding <=0.0001° directions: exact-normal azimuth is singular
are retained. Error is computed without discarding outliers.

Requires NumPy and Mitsuba 3 CUDA spectral. Default paths are temporary files
from the local RGL retrieval; use --raw and --bsdf to specify trusted copies.
"""
from pathlib import Path
import argparse
import datetime
import hashlib
import io
import pickle
import pickletools
import sys
import tempfile
import warnings
import numpy as np

RAW_SHA='73883f1949da6f78743ce87458fac1957fc7238dcb42a9753360a32bae7cfd84'
BSDF_SHA='baa9adc41745960c58002affe402eeabea91fead3e64f58c1a966caa80995154'
RAW_NAME='colodur_kalahari_2a.pickle'
BSDF_NAME='colodur_kalahari_2a_spec.bsdf'

class RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        # These are the only globals used by this hash-pinned file. In
        # particular no import, eval, callable supplied by the file, or builtins
        # other than NumPy reconstruction are authorized.
        core=getattr(np,'_core',None)
        if core is None:
            import numpy.core as core
        multiarray=core.multiarray
        allowed={('datetime','datetime'):datetime.datetime,
                 ('numpy','dtype'):np.dtype,
                 ('numpy','ndarray'):np.ndarray,
                 ('numpy.core.multiarray','scalar'):multiarray.scalar,
                 ('numpy.core.multiarray','_reconstruct'):multiarray._reconstruct}
        if (module,name) not in allowed:
            raise pickle.UnpicklingError(f'Global denied: {module}.{name}')
        return allowed[(module,name)]
    def persistent_load(self, pid):
        raise pickle.UnpicklingError('Persistent IDs are not allowed')

def verified(path, expected, max_bytes):
    path=Path(path)
    if path.stat().st_size>max_bytes:
        raise ValueError(f'File exceeds size limit: {path}')
    data=path.read_bytes()
    actual=hashlib.sha256(data).hexdigest()
    if actual!=expected:
        raise ValueError(f'SHA-256 mismatch: {path}: {actual}')
    return data

def raw_measurements(data):
    # Disallow protocol features that bypass or extend ordinary named globals.
    forbidden={'EXT1','EXT2','EXT4','PERSID','BINPERSID','INST','OBJ','NEWOBJ_EX'}
    for op,_,_ in pickletools.genops(data):
        if op.name in forbidden:
            raise pickle.UnpicklingError(f'Opcode denied: {op.name}')
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='dtype\\(\\): align should')
        obj=RestrictedUnpickler(io.BytesIO(data)).load()
    if not isinstance(obj,dict) or obj.get('sample_name')!='colodur_kalahari_2a':
        raise ValueError('Unexpected raw material')
    wave=np.asarray(obj['wavelengths'],dtype=float)
    if wave.shape!=(256,) or not np.all(np.diff(wave)>0):
        raise ValueError('Unexpected wavelength data')
    measurements=[value for key,value in obj.items()
                  if isinstance(key,tuple) and key and key[0]=='spectra']
    angles=np.asarray([v[0] for v in measurements],dtype=float)
    values=np.asarray([v[1] for v in measurements],dtype=float)
    if angles.shape!=(2967,4) or values.shape!=(2967,256):
        raise ValueError('Unexpected raw measurement shape')
    return wave,angles,values

def main():
    temp=Path(tempfile.gettempdir())
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw',type=Path,default=temp/RAW_NAME)
    parser.add_argument('--bsdf',type=Path,default=temp/BSDF_NAME)
    parser.add_argument('--variant',default='cuda_ad_spectral')
    args=parser.parse_args()
    raw=verified(args.raw,RAW_SHA,10_000_000)
    verified(args.bsdf,BSDF_SHA,8_000_000)
    wave,angles,values=raw_measurements(raw)
    try:
        import mitsuba as mi
    except ModuleNotFoundError:
        sys.path.insert(0,str(temp/'mitsuba-rgltest'))
        import mitsuba as mi
    mi.set_variant(args.variant)
    bsdf=mi.load_dict({'type':'measured','filename':str(args.bsdf.resolve())})
    ai=np.deg2rad(angles)
    si=mi.SurfaceInteraction3f()
    si.wi=mi.Vector3f(mi.Float(np.sin(ai[:,1])*np.cos(ai[:,0])),
                      mi.Float(np.sin(ai[:,1])*np.sin(ai[:,0])),
                      mi.Float(np.cos(ai[:,1])))
    wo=mi.Vector3f(mi.Float(np.sin(ai[:,3])*np.cos(ai[:,2])),
                   mi.Float(np.sin(ai[:,3])*np.sin(ai[:,2])),
                   mi.Float(np.cos(ai[:,3])))
    idx=np.array([np.argmin(abs(wave-w)) for w in (450,550,650,750)])
    si.wavelengths=mi.Spectrum(*[mi.Float(float(wave[i])) for i in idx])
    pred=np.asarray(bsdf.eval(mi.BSDFContext(),si,wo),dtype=float)
    raw_values=values[:,idx].T
    # Use one common set so aggregate stats weight the four channels equally.
    base=(np.all(np.isfinite(raw_values),axis=0) & np.all(raw_values>1e-4,axis=0)
          & np.all(np.isfinite(pred),axis=0) & np.all(np.isfinite(angles),axis=1)
          & (angles[:,1]<85) & (angles[:,3]<85))
    if base.sum()<100: raise AssertionError('Insufficient usable measurements')
    print('material colodur_kalahari_2a', 'measurements',len(angles),
          'quantity f_r*cos(theta_o) [sr^-1]')
    print('common conditions: all four raw channels >1e-4; theta_i,theta_o <85 deg')
    normal=(angles[:,1]<=0.0001) | (angles[:,3]<=0.0001)
    for label,mask in [('all_including_normal',base),('non_normal_only',base & ~normal),
                       ('normal_direction_only',base & normal)]:
        d=pred[:,mask]-raw_values[:,mask]
        ratio=np.sqrt(np.mean(d*d)/np.mean(raw_values[:,mask]**2))
        print(label,'configurations',int(mask.sum()),'relative_RMSE',ratio,
              'max_abs',np.max(abs(d)))
        if label=='non_normal_only':
            for i in range(4):
                print(f'  wavelength_nm {wave[idx[i]]:.3f} MAE {np.mean(abs(d[i])):.9g} '
                      f'max_abs {np.max(abs(d[i])):.9g}')
    print('At exact-normal directions the azimuth is singular; observed CUDA '
          'results vary across runs, so do not report a single fixed value.')
    print('This compares training measurements with their processed representation; '
          'it does not validate unseen angles.')

if __name__=='__main__': main()
