"""Counterexample: wavelength-dependent scatter after equal colour responses."""
import numpy as np
seed=878787
rng=np.random.default_rng(seed)
# Explicitly synthetic colour-sensitivity matrix, not measured cone functions.
base=np.array([[.90,.30,.05],[.20,.80,.15],[.01,.10,.90]])
fractions=np.array([.25,.50,.25]);S=np.column_stack([base,base@fractions])
a=np.array([.25,.50,.25,0.]);b=np.array([0.,0.,0.,1.]);halo=np.array([.05,.25,.65,.35]);core=1.-halo
before_a=S@a;before_b=S@b
assert np.allclose(before_a,before_b,atol=1e-15)
for name,source in [('A',a),('B',b)]:
 c=S@(source*core);h=S@(source*halo);assert np.allclose(c+h,S@source,atol=1e-15)
 print(f'{name} pre '+ ' '.join(f'{v:.9f}' for v in S@source))
 print(f'{name} halo '+' '.join(f'{v:.9f}' for v in h))
 print(f'{name} core '+' '.join(f'{v:.9f}' for v in c))
ha=S@(a*halo);hb=S@(b*halo);rel=np.linalg.norm(ha-hb)/np.linalg.norm(hb)
print(f'halo_difference_norm {np.linalg.norm(ha-hb):.9f} relative_to_B {rel:.9f} total_signal_max_diff {np.max(abs(before_a-before_b)):.9f}')
assert rel>.1 and np.allclose(S@(a*core)+ha,S@(b*core)+hb)
# Independent light quanta: each wavelength's halo is a binomial mean; compare
# its empirical colour-vector against the exact linear expectation.
n=500000
for name,source in [('A',a),('B',b)]:
 hits=np.array([rng.binomial(n,p) / n for p in halo]);obs=S@(source*hits);exact=S@(source*halo);err=np.max(abs(obs-exact));print(f'{name} monte_carlo_max_abs {err:.9f} samples_per_wavelength {n} seed {seed}');assert err<.003
