"""Two hypothetical OLED channels with unequal exponential decay times."""
import numpy as np

TAU=np.array([1000.,4000.]);WEIGHT=np.array([.5,.5]);LAMBDA=1/TAU
TAU_MATCH=1/(WEIGHT@LAMBDA)
print('fast_tau_h slow_tau_h tangent_tau_h')
print(f'{TAU[0]:.0f} {TAU[1]:.0f} {TAU_MATCH:.9f}')
print('time_h mixture single relative_error_pct slow_to_fast instantaneous_tau_h')
last_tau=0.
for time in (0.,500.,1000.,2000.,4000.,8000.):
 parts=WEIGHT*np.exp(-time/TAU);actual=parts.sum();single=np.exp(-time/TAU_MATCH)
 err=(single/actual-1)*100;ratio=parts[1]/parts[0];tau=actual/(parts@LAMBDA)
 print(f'{time:.0f} {actual:.9f} {single:.9f} {err:+.9f} {ratio:.9f} {tau:.9f}')
 assert single<=actual+1e-14 and tau>=last_tau-1e-10
 assert abs(ratio-np.exp(time*(LAMBDA[0]-LAMBDA[1])))<1e-10
 last_tau=tau
assert np.isclose(TAU_MATCH,1600.)
assert np.isclose(WEIGHT.sum(),1.) and np.all(TAU>0)
