import numpy as np
import ward

rng=np.random.default_rng(630); N=400000; prob=.1
for deg in (0,45,75):
    a=np.radians(deg); wo=np.array([np.sin(a),0.,np.cos(a)])
    mu,w=np.polynomial.legendre.leggauss(256);mu=(mu+1)/2;w=w/2
    ph=(np.arange(720)+.5)*2*np.pi/720
    m,p=np.meshgrid(mu,ph,indexing="ij");r=np.sqrt(1-m*m)
    wi=np.stack([r*np.cos(p),r*np.sin(p),m],axis=-1).reshape(-1,3)
    n=np.broadcast_to([0.,0.,1.],wi.shape); view=np.broadcast_to(wo,wi.shape)
    fs,_=ward.evaluate(n,view,wi); rev,_=ward.evaluate(n,wi,view)
    assert np.allclose(fs,rev,rtol=1e-12,atol=1e-12)
    ref=ward.RHO_D+np.sum(fs.reshape(m.shape)*m*w[:,None])*2*np.pi/len(ph)
    u=rng.random(N);v=rng.random(N);choose=rng.random(N)<prob
    nn=np.broadcast_to([0.,0.,1.],(N,3));vv=np.broadcast_to(wo,(N,3))
    dr=np.sqrt(u);dp=2*np.pi*v
    directions=np.stack([dr*np.cos(dp),dr*np.sin(dp),np.sqrt(1-u)],axis=1)
    directions[choose]=ward.sample(nn[choose],vv[choose],u[choose],v[choose])
    f,pdf=ward.evaluate(nn,vv,directions); cos=np.maximum(directions[:,2],0)
    val=np.where(choose,f*cos/np.maximum(prob*pdf,1e-30),ward.RHO_D/(1-prob))
    mean=val.mean();err=val.std(ddof=1)/np.sqrt(N)
    assert abs(mean-ref)<5*err+2e-5
    print(f"angle={deg} quadrature={ref:.9f} mc={mean:.9f} stderr={err:.9f}")
print("assert: passed")
