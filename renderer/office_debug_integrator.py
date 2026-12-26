"""First camera-surface diffuse reflection, with all subsequent light transport.

One source is selected by the enclosing scene. The diffuse mode excludes
camera-visible emission and other first events; remainder mode retains them.
"""
import drjit as dr
import mitsuba as mi

class DiffuseFirstIntegrator(mi.SamplingIntegrator):
 def __init__(self,props):
  super().__init__(props);self.max_depth=int(props.get('max_depth',24));self.rr_depth=int(props.get('rr_depth',5));self.remainder=bool(props.get('remainder',False))
 @dr.syntax
 def sample(self,scene,sampler,ray,medium=None,active=True):
  active=mi.Bool(active);ray=mi.Ray3f(ray);depth=mi.UInt32(0);L=mi.Spectrum(0);beta=mi.Spectrum(1);eta=mi.Float(1)
  prev_si=dr.zeros(mi.SurfaceInteraction3f);prev_pdf=mi.Float(1);prev_delta=mi.Bool(True);prev_two=mi.Bool(True)
  all_ctx=mi.BSDFContext();diff_ctx=mi.BSDFContext();diff_ctx.type_mask=int(mi.BSDFFlags.All) & ~int(mi.BSDFFlags.DiffuseReflection) if self.remainder else int(mi.BSDFFlags.DiffuseReflection)
  valid=mi.Bool(False)
  while dr.hint(active,max_iterations=self.max_depth,label='diffuse first camera surface'):
   si=scene.ray_intersect(ray,active=active);bsdf=si.bsdf();valid |= si.is_valid() & active
   ds=mi.DirectionSample3f(scene,si=si,ref=prev_si)
   epdf=scene.pdf_emitter_direction(prev_si,ds,prev_two,active & ~prev_delta)
   a=prev_pdf*prev_pdf;b=epdf*epdf;mis=dr.select(prev_delta,1,dr.select(a+b>0,a/(a+b),0))
   Le=ds.emitter.eval(si,active & ((depth>0) | self.remainder));L += beta*mis*Le
   advance=active & si.is_valid() & (depth+1<self.max_depth)
   two=mi.has_flag(bsdf.flags(),mi.BSDFFlags.Transmission) | (dr.dot(si.n,ray.d)>=0)
   em_active=advance & mi.has_flag(bsdf.flags(),mi.BSDFFlags.Smooth)
   de,ew=scene.sample_emitter_direction(si,sampler.next_2d(),test_visibility=True,two_sided=two,active=em_active)
   em_active &= de.pdf!=0
   wo=si.to_local(de.d)
   f_all,p_all=bsdf.eval_pdf(all_ctx,si,wo,em_active & (depth>0))
   f_diff,p_diff=bsdf.eval_pdf(diff_ctx,si,wo,em_active & (depth==0))
   f=dr.select(depth==0,f_diff,f_all);p=dr.select(depth==0,p_diff,p_all)
   aa=de.pdf*de.pdf;bb=p*p;wm=dr.select(de.delta,1,dr.select(aa+bb>0,aa/(aa+bb),0));L += beta*f*ew*wm
   u=sampler.next_1d();v=sampler.next_2d()
   s0,w0=bsdf.sample(diff_ctx,si,u,v,advance & (depth==0))
   s1,w1=bsdf.sample(all_ctx,si,u,v,advance & (depth>0))
   bs=dr.select(depth==0,s0,s1);weight=dr.select(depth==0,w0,w1)
   beta*=weight;eta*=bs.eta;prev_si=si;prev_pdf=bs.pdf;prev_delta=bs.is_delta();prev_two=two
   ray=si.spawn_ray(si.to_world(bs.wo));depth+=1
   q=dr.minimum(dr.max(mi.unpolarized_spectrum(beta))*eta**2,.95);rr=depth>=self.rr_depth
   beta=dr.select(rr,beta*dr.rcp(dr.maximum(q,1e-8)),beta)
   active=advance & (dr.max(mi.unpolarized_spectrum(beta))>0) & (~rr | (sampler.next_1d()<q))
  return L,valid

def register():mi.register_integrator('debug_diffuse_first',lambda p:DiffuseFirstIntegrator(p))
