"""Task 70 photometric area source for Mitsuba.

Use register(), then set the shape's emitter to
 {'type':'office_measured_area', 'nested_emitter': {'type':'area','radiance': ...}}.
After mi.load_dict(scene), call prepare_scene(scene).  C0 is assumed along world
+X and C90 along +Y; this orientation needs verification from manufacturer data.
The fitted far-field I is converted to a spatially uniform area radiance I/cos.
"""
from pathlib import Path
import numpy as np

LDT=Path(__file__).resolve().parent/'local-data/task70/2722-001_98W.ldt'

def read_profile(path=LDT):
    lines=path.read_text().splitlines()
    assert [int(lines[i]) for i in (2,3,5)] == [4,4,181]
    assert np.allclose([float(t) for t in lines[42:46]],[0,90,180,270])
    assert np.allclose([float(t) for t in lines[46:227]],np.arange(181)*.5)
    values=np.asarray([float(t) for t in lines[227:]],dtype=float).reshape(2,181)
    assert np.all(values>=0) and np.allclose(values[:,0],values[0,0])
    return values

def intensity_np(v, theta_deg, phi_deg):
    theta,phi=np.broadcast_arrays(theta_deg,phi_deg)
    g=np.clip(theta*2,0,180)
    i=np.minimum(np.floor(g).astype(int),179); f=g-i
    a=v[0,i]*(1-f)+v[0,i+1]*f; b=v[1,i]*(1-f)+v[1,i+1]*f
    p=np.abs((phi+180)%360-180); p=np.minimum(p,180-p)/90
    return ((1-p)*a+p*b)/v[0,0]

def register(profile=None, name='office_measured_area', upward=False, cutoff=90., modulation=None):
    import mitsuba as mi
    import drjit as dr
    vals=read_profile() if profile is None else profile; v0=mi.Float(vals[0]/vals[0,0]); v1=mi.Float(vals[1]/vals[0,0])
    class MeasuredArea(mi.Emitter):
        def __init__(self, props):
            mi.Emitter.__init__(self,props)
            self.nested_emitter=props['nested_emitter']
            self.m_flags=self.nested_emitter.flags()
        def prepare(self):
            # Strong reference avoids dangling pointer for nested emitters.
            self._shape=self.get_shape()
            self.nested_emitter.set_shape(self._shape)
        def angular_factor(self, w):
            mu=dr.maximum(w.z if upward else -w.z,0.)
            # The source table is zero above 75 degrees, so no grazing singularity.
            gamma=dr.acos(dr.clip(mu,0.,1.))*(180./np.pi)
            g=dr.clip(gamma*2.,0.,180.)
            j=dr.minimum(mi.UInt32(g),179);f=g-mi.Float(j)
            a=dr.gather(mi.Float,v0,j)*(1-f)+dr.gather(mi.Float,v0,j+1)*f
            b=dr.gather(mi.Float,v1,j)*(1-f)+dr.gather(mi.Float,v1,j+1)*f
            frac=dr.atan2(dr.abs(w.y),dr.abs(w.x))*(2./np.pi)
            # mu<epsilon evaluates to zero; no unintended backside emission.
            return dr.select(mu>max(1e-6,float(np.cos(np.deg2rad(cutoff)))),((1-frac)*a+frac*b)/dr.maximum(mu,1e-6),0.)
        def factor(self,w,uv,wavelengths):
            value=self.angular_factor(w)
            if modulation is None:
                return value
            return value*modulation(w,uv,wavelengths)
        def eval(self, si, active):
            return self.nested_emitter.eval(si,active)*self.factor(si.to_world(si.wi),si.uv,si.wavelengths)
        def sample_direction(self, it, sample, active):
            ds,weight=self.nested_emitter.sample_direction(it,sample,active)
            return ds,weight*self.factor(-ds.d,ds.uv,it.wavelengths)
        def eval_direction(self,it,ds,active):
            return self.nested_emitter.eval_direction(it,ds,active)*self.factor(-ds.d,ds.uv,it.wavelengths)
        def pdf_direction(self,it,ds,active):
            return self.nested_emitter.pdf_direction(it,ds,active)
        def sample_ray(self,time,sample1,sample2,sample3,active):
            ray,weight=self.nested_emitter.sample_ray(time,sample1,sample2,sample3,active)
            uv=self._shape.sample_position(time,sample2,active).uv if modulation is not None else None
            return ray,weight*self.factor(ray.d,uv,ray.wavelengths)
        def bbox(self):
            return self.nested_emitter.bbox()
        def to_string(self):
            return f'MeasuredArea[{name}]'
    mi.register_emitter(name,lambda props:MeasuredArea(props))

def prepare_scene(scene):
    for emitter in scene.emitters():
        if hasattr(emitter,'prepare'): emitter.prepare()
