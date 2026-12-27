"""Experimental first-non-null camera-delta contribution, NOT production MIS.

Register after selecting a Mitsuba JIT variant. Cross null samples without
counting them as a scattering bounce, then keep only the first non-null BSDF
if its selected component is delta. Directly seen emission is intentionally
omitted because the particle estimator may already contain it.  Assumes a
surface-only scene, no participating media, exact complementary sensor-path
support and no overlaps. Symbolic traversal is capped; paths exceeding the
cap are omitted (bias). Optional diagnostic mode places the cap-hit flag in
alpha; use an RGBA film. Validate all assumptions before application.
Optional inner_splits averages conditionally sampled continuations. It leaves
the shared camera-side variance and any pre-existing estimator bias intact.
"""
import mitsuba as mi
import drjit as dr

class FirstNonNullDelta(mi.SamplingIntegrator):
 def __init__(self,props):
  super().__init__(props)
  self.max_null=int(props.get('null_cap',128));self.track_cap=bool(props.get('track_cap',False))
  self.max_depth=int(props.get('max_depth',10));self.rr_depth=int(props.get('rr_depth',8))
  self.inner_splits=int(props.get('inner_splits',1))
  if self.max_null<1 or self.max_depth<2 or self.rr_depth<2 or not 1<=self.inner_splits<=16:raise ValueError('invalid null cap, depth, roulette depth, or split count')
  self.inner=mi.load_dict({'type':'path','max_depth':self.max_depth-1,'rr_depth':self.rr_depth-1})

 @dr.syntax
 def sample(self,scene,sampler,ray,medium=None,active=True):
  ray=mi.Ray3f(ray);throughput=mi.Spectrum(1.);active=mi.Bool(active)
  saved_ray=mi.Ray3f(ray);saved_weight=mi.Spectrum(0.);found=mi.Bool(False);cap_hit=mi.Bool(False);steps=mi.UInt32(0)
  ctx=mi.BSDFContext()
  while dr.hint(active,max_iterations=self.max_null,label='first non-null surface'):
   si=scene.ray_intersect(ray,active);valid=active&si.is_valid();bsdf=si.bsdf()
   bs,w=bsdf.sample(ctx,si,sampler.next_1d(valid),sampler.next_2d(valid),valid)
   next_ray=si.spawn_ray(si.to_world(bs.wo))
   is_null=mi.has_flag(bs.sampled_type,mi.BSDFFlags.Null)
   delta=valid&~is_null&mi.has_flag(bs.sampled_type,mi.BSDFFlags.Delta)&(bs.pdf>0)
   saved_ray=dr.select(delta,next_ray,saved_ray)
   saved_weight=dr.select(delta,throughput*w,saved_weight);found|=delta
   keep=valid&is_null&(bs.pdf>0);throughput=dr.select(keep,throughput*w,throughput)
   steps+=1;cap_hit|=keep&(steps>=self.max_null)
   ray=dr.select(keep,next_ray,ray);active=keep&(steps<self.max_null)
  radiance=mi.Spectrum(0.);hit=mi.Bool(False)
  for _ in range(self.inner_splits):
   part,part_hit=self.inner.sample(scene,sampler,saved_ray,medium,found)
   radiance+=part;hit|=part_hit
  radiance/=self.inner_splits
  # In diagnostic mode only, alpha=1 flags rays still active at the cap.
  # This alpha is NOT an opacity image and must not be used as such.
  valid_out=cap_hit if self.track_cap else found&hit
  return dr.select(found,saved_weight*radiance,mi.Spectrum(0.)),valid_out

def register():
 mi.register_integrator('first_nonnull_delta_122',lambda props:FirstNonNullDelta(props))
