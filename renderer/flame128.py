"""An emission/absorption boundary for a convex, axisymmetric non-scattering volume.

Use a spectral variant and the volpath integrator. The outgoing radiance and
single-pass transmittance are queried at the near side of an empty enclosure.
Only exterior observation, no geometry inside; the wick is part of the table.
"""
import math
import numpy as np
import office_realistic
import mitsuba as mi
import drjit as dr
from flame128_table import generate,ref,R,H,folder,NODES

def ellipsoid():
    import trimesh
    filename=folder/'unit-128.ply'
    mesh=trimesh.creation.icosphere(subdivisions=4)
    mesh.export(filename)
    return str(filename)

class LightField:
    def __init__(self,values,split=True,ch_scale=1.):
        self.ch_scale=ch_scale
        self.model='zoned' if values.shape[-1]==5 else 'soot'
        texture=lambda a:mi.Texture3f(mi.TensorXf(np.ascontiguousarray(a)))
        self.tex=texture(values[...,:4])
        self.line=texture(values[...,4:]) if self.model=='zoned' else None
        self.count=mi.Vector3f(*values.shape[:3][::-1])
        self.split=split
        if not split:
            assert self.model=='soot'
            return
        near=generate((193,129,65),branch='cut',model=self.model)
        self.near=texture(near[...,:4])
        self.near_line=texture(near[...,4:]) if self.model=='zoned' else None
        self.near_count=mi.Vector3f(*near.shape[:3][::-1])
    def lookup(self,p,d,occlusion=False):
        # World position and direction relative to the volume, in metres.
        diag=mi.Vector3f(R,R,H)
        unit=dr.normalize(d/diag)
        q=p/diag
        az=dr.atan2(unit.y,unit.x)
        sn,cs=dr.sincos(az)
        b=dr.abs(q.y*cs-q.x*sn)
        xy=dr.sqrt(dr.maximum(0.,1.-unit.z*unit.z))
        v=xy*q.z-unit.z*(q.x*cs+q.y*sn)
        t=dr.atan2(unit.z,xy)/math.pi+.5
        coords=mi.Point3f(b,.5*v+.5,t)
        coords=(coords*(self.count-1)+.5)/self.count
        value=self.tex.eval(coords)
        if self.line is not None and not occlusion:
            value=[*value,self.line.eval(coords)[0]]
        if not self.split:
            return value[3] if occlusion else value
        # Interpolating through a binary wick silhouette leaks background light.
        half=dr.sqrt(dr.maximum(0.,1.-b*b-v*v))
        cap=(.0069/H-1.-v*xy)/dr.select(dr.abs(unit.z)>1e-10,unit.z,1.)
        lo=dr.select(unit.z< -1e-10,dr.maximum(-half,cap),-half)
        hi=dr.select(unit.z>1e-10,dr.minimum(half,cap),half)
        q0=dr.minimum(hi,dr.maximum(lo,v*unit.z/dr.maximum(xy,1e-12)))
        hit=(lo<=hi)&(1+v*xy+q0*unit.z<=.0069/H+1e-6)&((q0*xy-v*unit.z)**2+b*b<(.00083/R)**2)
        if occlusion:
            return dr.select(hit,0.,value[3])
        delta=dr.sqrt(dr.maximum(0.,(.00083/R)**2-b*b))
        half_span=dr.abs(unit.z)*delta
        f=(v+xy+half_span)/dr.maximum(1e-8,(.0069/H)*xy+2*half_span)
        uvw=mi.Point3f(b*(R/.00083),f,t)
        uvw=(uvw*(self.near_count-1)+.5)/self.near_count
        near=self.near.eval(uvw,hit)
        if self.line is not None:
            near=[*near,self.near_line.eval(uvw,hit)[0]]
        result=[dr.select(hit,near[i],value[i]) for i in range(len(value))]
        if self.line is not None:
            # First intersection at min(cylinder wall, cap). The cut table
            # stores transmission up to the opaque surface, not past it.
            cut=dr.minimum(hi,(delta+v*unit.z)/dr.maximum(xy,1e-8))
            z0=H*(1.+cut*unit.z+v*xy)
            temp=670.+570.*dr.square(dr.clip((z0-.0048)/.0021,0.,1.))
            result.extend([temp,dr.select(hit,near[3],0.)])
        return result
    def emission(self,p,d,w):
        value=self.lookup(p,d)
        result=mi.Spectrum(0.)
        for i,weight in enumerate(ref['weights'](w)):
            result+=weight*dr.log(dr.maximum(value[i],1e-28)*(float(NODES[i])/550.)**6)
        continuum=dr.exp(result)*(550./w)**6
        if self.line is not None:
            continuum+=self.ch_scale*value[4]*dr.exp(-.5*dr.square((w-ref['CH_CENTER'])/ref['CH_SIGMA']))
            # exp(-x)/(1-exp(-x)) keeps the Wien tail finite in FP32.
            inv=dr.exp(-(ref['K2']*1e9)/(w*value[5]))
            char=(ref['K1']*1e36/dr.power(w,5))*inv/(1.-inv)
            continuum+=char*dr.power(dr.maximum(0.,value[6]),550./w)
        return continuum
    def transmission(self,p,d,w):
        value=self.lookup(p,d,True)
        return dr.power(dr.clip(value,0.,1.),550./w)

def register(values=None,model='soot',ch_scale=1.):
    field=LightField(generate(model=model) if values is None else values,ch_scale=ch_scale)
    def inverse(v,angle):
        c,s=math.cos(angle),math.sin(angle)
        return mi.Vector3f(c*v.x-s*v.z,v.y,s*v.x+c*v.z)
    class Veil(mi.BSDF):
        def __init__(self,props):
            super().__init__(props)
            self.center=mi.Point3f(props['center'])
            self.angle=props['angle']
            self.m_flags=mi.BSDFFlags.Null|mi.BSDFFlags.FrontSide|mi.BSDFFlags.BackSide
            self.m_components=[self.m_flags]
        def eval_null(self,si,active=True):
            w=si.to_world(si.wi)
            tr=field.transmission(inverse(si.p-self.center,self.angle),inverse(w,self.angle),si.wavelengths)
            return dr.select(si.wi.z>0,tr,mi.Spectrum(1.))
        def sample(self,ctx,si,sample1,sample2,active=True):
            bs=mi.BSDFSample3f()
            bs.pdf=1.
            bs.eta=1.
            bs.sampled_type=mi.UInt32(+mi.BSDFFlags.Null)
            bs.sampled_component=0
            bs.wo=-si.wi
            return bs,self.eval_null(si,active)
        def eval(self,*args):
            return mi.Spectrum(0.)
        def pdf(self,*args):
            return mi.Float(0.)
        def eval_pdf(self,*args):
            return mi.Spectrum(0.),mi.Float(0.)
        def to_string(self):
            return 'CandleTransmission[]'
    class Candle(mi.Emitter):
        def __init__(self,props):
            super().__init__(props)
            self.inner=props['nested_emitter']
            self.center=mi.Point3f(props['center'])
            self.angle=props['angle']
            self.m_flags=self.inner.flags()
        def spectral(self,p,d,w):
            return field.emission(inverse(p-self.center,self.angle),inverse(d,self.angle),w)
        def prepare(self):
            self._shape=self.get_shape()
            self.inner.set_shape(self._shape)
        def eval(self,si,active=True):
            return self.inner.eval(si,active)*self.spectral(si.p,si.to_world(si.wi),si.wavelengths)
        def sample_direction(self,it,sample,active=True):
            ds,wt=self.inner.sample_direction(it,sample,active)
            return ds,wt*self.spectral(ds.p,-ds.d,it.wavelengths)
        def eval_direction(self,it,ds,active=True):
            return self.inner.eval_direction(it,ds,active)*self.spectral(ds.p,-ds.d,it.wavelengths)
        def pdf_direction(self,it,ds,active=True):
            return self.inner.pdf_direction(it,ds,active)
        def sample_ray(self,time,sample1,sample2,sample3,active=True):
            ray,wt=self.inner.sample_ray(time,sample1,sample2,sample3,active)
            return ray,wt*self.spectral(ray.o,ray.d,ray.wavelengths)
        def bbox(self):
            return self.inner.bbox()
        def to_string(self):
            return 'CandleVolume[]'
    mi.register_bsdf('flame_absorption128',lambda p:Veil(p))
    mi.register_emitter('flame_emission128',lambda p:Candle(p))
    return field

def flame(bottom,emit=True,absorb=True,tilt=0.):
    T=mi.ScalarTransform4f
    angle=math.radians(tilt)
    rot=T.rotate([0,1,0],tilt)
    center=mi.ScalarPoint3f(*map(float,bottom))+mi.ScalarVector3f(math.sin(angle)*H,0,math.cos(angle)*H)
    obj=dict(type='ply',filename=ellipsoid(),face_normals=True,
             to_world=T.translate(center)@rot@T.scale([R,R,H]),
             bsdf=dict(type='flame_absorption128',center=center,angle=angle) if absorb else dict(type='null'))
    if emit:
        obj['emitter']=dict(type='flame_emission128',center=center,angle=angle,
                            nested_emitter=dict(type='area',radiance=dict(type='uniform',value=1.)))
    return obj
