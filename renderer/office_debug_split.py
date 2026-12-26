"""Debug path tracer with the first BSDF event handled outside the loop."""
import drjit as dr
import mitsuba as mi
class SplitFirstIntegrator(mi.SamplingIntegrator):
 def __init__(self,props):
  super().__init__(props);self.max_depth=int(props.get('max_depth',24));self.rr_depth=int(props.get('rr_depth',5));self.remainder=bool(props.get('remainder',False))
 @dr.syntax
 def sample(self,scene,sampler,ray,medium=None,active=True):
  active=mi.Bool(active);ray=mi.Ray3f(ray);depth=mi.UInt32(0);beta=mi.Spectrum(1);eta=mi.Float(1);L=mi.Spectrum(0)
  prev_si=dr.zeros(mi.SurfaceInteraction3f);prev_pdf=mi.Float(1);prev_delta=mi.Bool(True);prev_two=mi.Bool(True)
  ctx=mi.BSDFContext();first=mi.BSDFContext();first.type_mask=int(mi.BSDFFlags.All) & ~int(mi.BSDFFlags.DiffuseReflection) if self.remainder else int(mi.BSDFFlags.DiffuseReflection)
  si=scene.ray_intersect(ray,active=active);bsdf=si.bsdf();valid=si.is_valid() & active
  ds=mi.DirectionSample3f(scene,si=si,ref=prev_si)
  epdf=scene.pdf_emitter_direction(prev_si,ds,prev_two,active & ~prev_delta)
  aa=prev_pdf*prev_pdf;bb=epdf*epdf;mis=dr.select(prev_delta,1,dr.select(aa+bb>0,aa/(aa+bb),0))
  L+=beta*mis*ds.emitter.eval(si,active & self.remainder)
  advance=active & si.is_valid() & (depth+1<self.max_depth)
  two=mi.has_flag(bsdf.flags(),mi.BSDFFlags.Transmission) | (dr.dot(si.n,ray.d)>=0)
  em_active=advance & mi.has_flag(bsdf.flags(),mi.BSDFFlags.Smooth)
  de,ew=scene.sample_emitter_direction(si,sampler.next_2d(),test_visibility=True,two_sided=two,active=em_active);em_active &= de.pdf!=0
  f,p=bsdf.eval_pdf(first,si,si.to_local(de.d),em_active);aa=de.pdf*de.pdf;bb=p*p;wm=dr.select(de.delta,1,dr.select(aa+bb>0,aa/(aa+bb),0));L+=beta*f*ew*wm
  u=sampler.next_1d();v=sampler.next_2d();bs,weight=bsdf.sample(first,si,u,v,advance)
  beta*=weight;eta*=bs.eta;prev_si=si;prev_pdf=bs.pdf;prev_delta=bs.is_delta();prev_two=two;ray=si.spawn_ray(si.to_world(bs.wo));depth+=1
  q=dr.minimum(dr.max(mi.unpolarized_spectrum(beta))*eta**2,.95);rr=depth>=self.rr_depth;beta=dr.select(rr,beta*dr.rcp(dr.maximum(q,1e-8)),beta)
  active=advance & (dr.max(mi.unpolarized_spectrum(beta))>0) & (~rr | (sampler.next_1d()<q))
  while dr.hint(active,max_iterations=self.max_depth,label='debug later camera surfaces'):
   si=scene.ray_intersect(ray,active=active);bsdf=si.bsdf();valid |= si.is_valid() & active
   ds=mi.DirectionSample3f(scene,si=si,ref=prev_si);epdf=scene.pdf_emitter_direction(prev_si,ds,prev_two,active & ~prev_delta)
   aa=prev_pdf*prev_pdf;bb=epdf*epdf;mis=dr.select(prev_delta,1,dr.select(aa+bb>0,aa/(aa+bb),0));L+=beta*mis*ds.emitter.eval(si,active)
   advance=active & si.is_valid() & (depth+1<self.max_depth)
   two=mi.has_flag(bsdf.flags(),mi.BSDFFlags.Transmission) | (dr.dot(si.n,ray.d)>=0)
   em_active=advance & mi.has_flag(bsdf.flags(),mi.BSDFFlags.Smooth)
   de,ew=scene.sample_emitter_direction(si,sampler.next_2d(),test_visibility=True,two_sided=two,active=em_active);em_active &= de.pdf!=0
   f,p=bsdf.eval_pdf(ctx,si,si.to_local(de.d),em_active);aa=de.pdf*de.pdf;bb=p*p;wm=dr.select(de.delta,1,dr.select(aa+bb>0,aa/(aa+bb),0));L+=beta*f*ew*wm
   u=sampler.next_1d();v=sampler.next_2d();bs,weight=bsdf.sample(ctx,si,u,v,advance)
   beta*=weight;eta*=bs.eta;prev_si=si;prev_pdf=bs.pdf;prev_delta=bs.is_delta();prev_two=two;ray=si.spawn_ray(si.to_world(bs.wo));depth+=1
   q=dr.minimum(dr.max(mi.unpolarized_spectrum(beta))*eta**2,.95);rr=depth>=self.rr_depth;beta=dr.select(rr,beta*dr.rcp(dr.maximum(q,1e-8)),beta)
   active=advance & (dr.max(mi.unpolarized_spectrum(beta))>0) & (~rr | (sampler.next_1d()<q))
  return L,valid

def register():mi.register_integrator('debug_diffuse_split',lambda p:SplitFirstIntegrator(p))
