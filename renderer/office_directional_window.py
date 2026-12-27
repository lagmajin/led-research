"""Task 70 window directional attenuation and simplified sunny sky.

The visible-band directional factors derive from the Task70 no-blinds WINDOW
Klems matrix (calculated, not measured); each factor applies to the normal
incidence spectral transmittance from OPTICS. Sky is isotropic D65; direct sun
is D65-shaped and directional. Scene has open glazing apertures: there is no
physical window mesh, reflection, refracted parallax, exterior or blind.
"""
from pathlib import Path
import io, zipfile
import numpy as np
HERE=Path(__file__).resolve().parent
DATA=HERE/'local-data/task70'
CSV=Path(__file__).with_name('office_directional_window.csv')
EDGES=np.array([0.,5.,15.,25.,35.,45.,55.,65.,75.,90.])
COUNTS=np.array([1,8,16,20,24,24,24,16,12])

def extract_archive(archive, out=CSV):
    import hashlib
    data=Path(archive).read_bytes()
    expected='b24f2785707e875784e7bc5b9d7b3dcf03e75e006383d7096a68687e30e67f0f'
    if hashlib.sha256(data).hexdigest()!=expected: raise ValueError('archive hash mismatch')
    z=zipfile.ZipFile(io.BytesIO(data));inner=zipfile.ZipFile(io.BytesIO(z.read('Models/T70_Office.zip')))
    text=inner.read('T70_Office/window/CSV/Bauing_ILM_Lamelle_XXX.csv').decode('utf8')
    lines=[line.strip() for line in text.splitlines() if line.strip()]
    i=lines.index('"Visible Tf"');m=np.array([[float(v) for v in line.split(',') if v.strip()] for line in lines[i+1:i+146]])
    assert m.shape==(145,145) and np.count_nonzero(m-np.diag(np.diag(m)))==0
    diagonal=np.diag(m);outvals=[];j=0
    for lo,hi,n in zip(EDGES[:-1],EDGES[1:],COUNTS):
        v=diagonal[j:j+n];assert np.allclose(v,v[0]);omega=np.pi*(np.sin(np.deg2rad(hi))**2-np.sin(np.deg2rad(lo))**2)/n
        outvals.append(v[0]*omega);j+=n
    np.savetxt(out,np.column_stack((EDGES[:-1],EDGES[1:],outvals)),delimiter=',',header='angle_min_deg,angle_max_deg,visible_T',comments='',fmt='%.12f')
    return np.array(outvals)

def transmittance(theta_deg):
    t=np.loadtxt(CSV,delimiter=',',skiprows=1);theta=np.asarray(theta_deg)
    k=np.clip(np.searchsorted(EDGES[1:],theta,side='right'),0,len(t)-1)
    return np.where((theta>=0)&(theta<90),t[k,2],0.)

def spectrum(mi, scale):
    """D65 times the window system's normal spectral transmission."""
    a=np.loadtxt(DATA/'BauIng_518_Window_t_vis.csv',delimiter=',',skiprows=1)
    wave=np.arange(380,731,5);tau=np.interp(wave,a[:,0],a[:,1]); d=mi.load_dict({'type':'d65'});vals=[]
    for j in range(0,len(wave),4):
        w=wave[np.minimum(np.arange(j,j+4),len(wave)-1)]
        si=mi.SurfaceInteraction3f();si.wavelengths=mi.Spectrum(*[float(v) for v in w]);vals.extend(np.asarray(d.eval(si),dtype=float).reshape(-1)[:min(4,len(wave)-j)])
    result=np.array(vals)*tau*scale
    assert np.all(np.isfinite(result)) and np.all(result>=0)
    return {'type':'regular','wavelength_min':380.,'wavelength_max':730.,'values':', '.join(map(str,result))}

def register(mi, sky_factor=None, plugin='office_directional_window', asymmetric=False):
    import drjit as dr
    vals=mi.Float(np.loadtxt(CSV,delimiter=',',skiprows=1)[:,2]);base=float(np.loadtxt(CSV,delimiter=',',skiprows=1)[0,2]);cuts=EDGES[1:-1]
    class DirectionalWindowEnvironment(mi.Emitter):
        def __init__(self,props):
            mi.Emitter.__init__(self,props);self.nested=props['nested_emitter'];self.m_flags=self.nested.flags()
        def prepare_window(self,scene): self._scene=scene;self.nested.set_scene(scene)
        def factor(self,w,wl):
            if hasattr(sky_factor,"spectral"):return sky_factor.spectral(w,wl)
            if sky_factor is not None: return sky_factor(w)
            # Glazing plane in CAD has outward normal (-1,+0.014,0).
            normal=mi.Vector3f(-1.,.01396,0.);mu=dr.abs(dr.dot(w,normal))/np.sqrt(1+.01396**2)
            angle=dr.acos(dr.clip(mu,0.,1.))*(180./np.pi);k=dr.zeros(mi.UInt32,dr.width(angle))
            for cutoff in cuts:k+=mi.UInt32(angle>=cutoff)
            return dr.select(mu>1e-6,dr.gather(mi.Float,vals,k)/base,0.)
        def eval(self,si,active):return self.nested.eval(si,active)*self.factor(-si.wi if asymmetric else si.wi,si.wavelengths)
        def sample_direction(self,it,sample,active):
            ds,weight=self.nested.sample_direction(it,sample,active);return ds,weight*self.factor(ds.d,it.wavelengths)
        def eval_direction(self,it,ds,active):return self.nested.eval_direction(it,ds,active)*self.factor(ds.d,it.wavelengths)
        def pdf_direction(self,it,ds,active):return self.nested.pdf_direction(it,ds,active)
        def sample_ray(self,time,sample1,sample2,sample3,active):
            ray,weight=self.nested.sample_ray(time,sample1,sample2,sample3,active);return ray,weight*self.factor(ray.d,ray.wavelengths)
        def bbox(self):return self.nested.bbox()
        def to_string(self):return 'DirectionalWindowEnvironment[Task70 no blinds visible Klems]'
    mi.register_emitter(plugin,lambda props:DirectionalWindowEnvironment(props))

def prepare_scene(scene):
    for emitter in scene.emitters():
        if hasattr(emitter,'prepare_window'):emitter.prepare_window(scene)

def scene_entries(mi,sky_scale=.04,sun_scale=.14,sun_to=(-0.7424038765,-0.3461886131,0.5735764364)):
    sun=np.array(sun_to,dtype=float);sun/=np.linalg.norm(sun)
    if sun[2]<=0 or sun[0]>=0:raise ValueError('sun must be above horizon and on window side')
    normal=np.array([-1.,.01396,0.]);normal/=np.linalg.norm(normal)
    theta=np.rad2deg(np.arccos(np.clip(np.dot(sun,normal),0,1)))
    factor=float(transmittance(theta)/transmittance(0))
    print('sun_to',sun,'window_incidence_deg',theta,'visible_T_ratio',factor,flush=True)
    result={'sky':{'type':'office_directional_window','nested_emitter':{'type':'constant','radiance':spectrum(mi,sky_scale)}}}
    if sun_scale>0:result['sun']={'type':'directional','direction':(-sun).tolist(),'irradiance':spectrum(mi,sun_scale*factor)}
    return result

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);a=p.parse_args();print('visible directional T',extract_archive(a.archive))
