"""Compare cosine and uniform hemisphere quadratures of measured spectral BRDF."""
from pathlib import Path
import sys,tempfile
import numpy as np
try: import mitsuba as mi
except ImportError:
 sys.path.insert(0,str(Path(tempfile.gettempdir())/'mitsuba-rgltest'));import mitsuba as mi
from office_brdf import fetch
mi.set_variant('cuda_ad_spectral'); bsdf=mi.load_dict({'type':'measured','filename':str(fetch().resolve())})
n=200000; rng=np.random.default_rng(7171)
for deg in (0,45):
 si=mi.SurfaceInteraction3f();theta=np.deg2rad(deg);si.wi=mi.Vector3f(float(np.sin(theta)),0,float(np.cos(theta)));si.wavelengths=mi.Spectrum(450.,550.,650.,700.)
 results=[]
 for kind in ('cosine','uniform'):
  u=rng.random(n);v=rng.random(n);mu=np.sqrt(1-u) if kind=='cosine' else u
  st=np.sqrt(1-mu*mu);phi=2*np.pi*v
  w=mi.Vector3f(mi.Float(st*np.cos(phi)),mi.Float(st*np.sin(phi)),mi.Float(mu))
  fc=np.asarray(bsdf.eval(mi.BSDFContext(),si,w),dtype=np.float64)
  pdf=(mu/np.pi if kind=='cosine' else np.full(n,1/(2*np.pi)))
  x=fc/pdf[None,:]; results.append((x.mean(axis=1),x.std(axis=1,ddof=1)/np.sqrt(n)))
 a,b=results;se=np.sqrt(a[1]**2+b[1]**2)
 print('incidence_deg',deg,'wavelengths_nm 450 550 650 700')
 print('cosine_hemispherical_reflectance',a[0]);print('uniform_hemispherical_reflectance',b[0]);print('combined_stderr',se)
 assert np.all(np.isfinite(a[0])) and np.all(a[0]>=0) and np.all(a[0]<1.05)
 assert np.all(np.abs(a[0]-b[0])<6*se+1e-6)
print('independent quadratures',n,'samples each seed 7171: passed')
