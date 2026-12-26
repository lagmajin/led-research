"""Two paired cleaning cohorts in a DOE luminaire study; numpy only."""
import numpy as np
# DOE Long-term Testing of LED Luminaires, tables 6 and 8. Reported roundings.
name=np.array(['200-C','200-D','200-A','240-A']);hours=np.array([5000.,5000.,20300.,20300.])
dirty=np.array([14520.,14670.,11341.,13975.]);clean=np.array([15227.,15245.,13194.,15653.]);wdirty=np.array([237.9,238.3,232.6,276.7]);wclean=np.array([238.7,238.4,233.3,278.2])
t=dirty/clean;power=wdirty/wclean;eff=(dirty/wdirty)/(clean/wclean)
assert np.allclose(t,power*eff,atol=1e-12,rtol=0)
print('unit hours dirty_lm clean_lm transmission power_ratio efficacy_ratio')
for i in range(4):print(f'{name[i]} {hours[i]:.0f} {dirty[i]:.0f} {clean[i]:.0f} {t[i]:.9f} {power[i]:.9f} {eff[i]:.9f}')
train=t[:2].mean();pred=clean[2:]*train;res=pred-dirty[2:]
print(f'five_k_transmission_mean {train:.9f} twenty_k_mean {t[2:].mean():.9f} difference_pp {100*(train-t[2:].mean()):.9f}')
for i in range(2):print(f'test_{name[i+2]} predicted_dirty_lm {pred[i]:.9f} measured_dirty_lm {dirty[i+2]:.9f} relative_error_percent {100*res[i]/dirty[i+2]:.9f}')
print(f'test_rmse_lm {np.sqrt(np.mean(res**2)):.9f} max_abs_lm {np.max(abs(res)):.9f} two_cohort_fit_count 2 validation_count 2')
assert np.all(t>0) and np.all(t<1) and np.max(abs(100*res/dirty[2:]))>5
