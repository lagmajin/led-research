"""Full-lobe sampler consistency for both incident sides."""
from day160 import mi,np
import drjit as dr
bsdf=mi.load_dict(dict(type="leaf160",rho=dict(type="uniform",value=.18)))
ctx=mi.BSDFContext()
n=12000
s=mi.Float((np.arange(n)+.5)/n)
for sign in [-1,1]:
    si=mi.SurfaceInteraction3f()
    si.wi=mi.Vector3f(0,0,sign)
    si.wavelengths=mi.Spectrum(550.)
    bs,weight=bsdf.sample(ctx,si,s,mi.Point2f(.31,.79))
    same=np.asarray(bs.wo.z*sign)>0
    val,pdf=bsdf.eval_pdf(ctx,si,bs.wo)
    assert np.allclose(np.asarray(val),np.asarray(weight*pdf))
    assert np.allclose(np.asarray(weight),.27)
    assert same.sum()==8000
    print(sign,same.sum(),n-same.sum(),np.asarray(weight).mean())
