"""Ideal paper response and view-dependent counterexample, numpy only."""
import numpy as np
E=631.;rho=.76;measured=149.;prediction=rho*E/np.pi
print(f'input_lx {E:.3f} reflectance {rho:.3f} ideal_cd_m2 {prediction:.9f} hdr_cd_m2 {measured:.3f} relative_difference_percent {100*(prediction/measured-1):.9f}')
assert np.isclose(prediction,152.64868901829865)
# Different camera views can disagree even with fixed incident illuminance.
photos=np.array([145.,149.,158.]);d=prediction-photos
print(f'example_views {len(photos)} rmse_cd_m2 {np.sqrt(np.mean(d*d)):.9f} maximum_abs_cd_m2 {np.max(abs(d)):.9f} signed_bias_cd_m2 {np.mean(d):.9f}')
for v in [.72,.76,.80]:print(f'reflectance {v:.2f} luminance_cd_m2 {v*E/np.pi:.9f}')
assert np.mean(abs(d))>abs(np.mean(d))
