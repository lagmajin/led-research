import numpy as np
import material

# Reciprocity and independent uniform-solid-angle quadrature vs mixture sampling.
rng=np.random.default_rng(61);N=400000;n=np.tile([0.,0.,1.],(N,1));wo=np.tile([np.sin(np.pi/4),0.,np.cos(np.pi/4)],(N,1));u=rng.random(N);phi=rng.random(N)*2*np.pi;z=u;wi=np.stack([np.sqrt(1-z*z)*np.cos(phi),np.sqrt(1-z*z)*np.sin(phi),z],axis=1)
kd,fs,pdf=material.evaluate(n,wo,wi,.04,.4);kd2,fs2,_=material.evaluate(n,wi,wo,.04,.4);reciprocity=max(np.max(np.abs(kd-kd2)),np.max(np.abs(fs-fs2)));assert reciprocity<1e-12
rho=.6; integrand=(rho*kd/np.pi+fs)*z*2*np.pi;reference=integrand.mean();referr=integrand.std(ddof=1)/np.sqrt(N)
pick=.25;choice=rng.random(N)<pick;u=rng.random(N);phi=rng.random(N)*2*np.pi;ca=np.sqrt(1-u);sa=np.sqrt(u);diff=np.stack([sa*np.cos(phi),sa*np.sin(phi),ca],axis=1);micro=material.sample_directions(n,wo,u,phi/(2*np.pi),.4);sample=np.where(choice[:,None],micro,diff)
kd,fs,pdf=material.evaluate(n,wo,sample,.04,.4);cos=np.maximum(sample[:,2],0);vals=np.where(choice,fs*cos/np.maximum(pick*pdf,1e-30),rho*kd/(1-pick));estimate=vals.mean();err=vals.std(ddof=1)/np.sqrt(N)
assert abs(estimate-reference)<5*np.sqrt(referr**2+err**2)
assert 0<reference<1 and np.all(np.isfinite(vals))
print(f'ggx_reciprocity_max={reciprocity:.9f}')
print(f'hemisphere_uniform={reference:.8f} stderr={referr:.8f} mixture={estimate:.8f} stderr={err:.8f}')
print('assert: passed')
