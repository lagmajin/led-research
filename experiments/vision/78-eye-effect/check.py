"""A two-illuminant diagonal-adaptation toy model; NumPy only."""
import numpy as np
A=np.array([1.6,1.,.55]);B=np.array([.65,1.,1.7]);background=(A+B)/2
print('alpha source_L source_M source_S global_L global_M global_S independently_adapted_max_error')
for alpha in (0.,.25,.5,.75,1.):
 x=alpha*A+(1-alpha)*B; global_result=x/background
 # Adapting each source with its own white before summing is not the same model.
 separate=alpha*(A/A)+(1-alpha)*(B/B)
 err=np.max(np.abs(global_result-separate))
 print(f'{alpha:.2f}',*[f'{v:.9f}' for v in x],*[f'{v:.9f}' for v in global_result],f'{err:.9f}')
 assert np.isfinite(global_result).all() and np.allclose(separate,1)
 if alpha==.5: assert err<1e-14
 if alpha==0: assert err>.4
rng=np.random.default_rng(787878);lights=rng.random((16,3));weights=rng.random(16);white=.1+rng.random(3);forward=(weights[:,None]*lights).sum(axis=0)/white;separate=(weights[:,None]*(lights/white)).sum(axis=0)
print('fixed_white_16_sources_max_abs_difference',f'{np.max(np.abs(forward-separate)):.12e}','seed',787878,'before_channel_multiplies',48,'after_channel_multiplies',3,'saved_percent',f'{100*(1-3/48):.2f}')
assert np.allclose(forward,separate,atol=1e-12,rtol=1e-12)
# Counterexample: source-specific normalization destroys genuine ratios.
assert np.max(np.abs(A/background-A/A))>.4
print('assert: passed; response vectors and adaptation are assumed, not human data')
