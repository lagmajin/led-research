"""DOE CALiPER 200-B: distinguish sphere output from nadir time series.

Source: DOE GATEWAY, Long-term Testing of LED Luminaires, tables 4, 5, 12.
https://www1.eere.energy.gov/buildings/ssl/pdfs/gateway_i-35w_phaseII.pdf
Printed values are rounded measurements; no claimed measurement uncertainty.
"""
import numpy as np

SEED = 860086  # No stochastic step is needed; retained for reproducibility.
hours = np.array([100, 500, 1000, 1500, 2000, 2500, 3000, 3500,
                  4000, 4500, 5000, 5500, 6000], dtype=float)
spot_lx = np.array([692.4, 749.2, 735.8, 717.9, 680.1, 651.8, 636.8,
                    629.7, 613.7, 608.5, 601.8, 596.0, 590.7])
spot_cct_K = np.array([5573, 5506, 5411, 5347, 5320, 5336, 5322,
                       5321, 5334, 5322, 5327, 5272, 5246], dtype=float)
sphere_lm = np.array([16482., 15659.])
sphere_W = np.array([246.1, 240.5])
sphere_xy = np.array([[0.3198, 0.3462], [0.3321, 0.3666]])
sphere_cct_K = np.array([6061., 5521.])

def linear_endpoints(values):
    return np.interp(hours, hours[[0, -1]], values[[0, -1]])

def xy_to_uv(xy):
    x, y = xy.T
    denominator = -2*x + 12*y + 3
    assert np.all(denominator > 0)
    return np.column_stack((4*x/denominator, 9*y/denominator))

print('hours spot_lx linear_lx spot_CCT_K linear_CCT_K')
lx_pred = linear_endpoints(spot_lx)
cct_pred = linear_endpoints(spot_cct_K)
for row in zip(hours, spot_lx, lx_pred, spot_cct_K, cct_pred):
    print(f'{row[0]:.0f} {row[1]:.1f} {row[2]:.6f} {row[3]:.0f} {row[4]:.6f}')
for label, pred, obs in [('spot_lx', lx_pred, spot_lx),
                         ('spot_CCT_K', cct_pred, spot_cct_K)]:
    d = pred[1:-1] - obs[1:-1]
    print(f'{label}_heldout_n {len(d)} rmse {np.sqrt(np.mean(d*d)):.9f} '
          f'max_abs {np.max(np.abs(d)):.9f} '
          f'max_abs_hour {hours[1:-1][np.argmax(abs(d))]:.0f} '
          f'bias {d.mean():.9f}')
uv = xy_to_uv(sphere_xy)
duv = np.linalg.norm(uv[1]-uv[0])
ratio_lm = sphere_lm[1]/sphere_lm[0]
ratio_W = sphere_W[1]/sphere_W[0]
ratio_lx = spot_lx[-1]/spot_lx[0]
assumed_spot_lx = spot_lx[0]*ratio_lm
print(f'sphere_lm_ratio {ratio_lm:.9f} sphere_W_ratio {ratio_W:.9f} '
      f'sphere_efficacy_ratio {(ratio_lm/ratio_W):.9f}')
print(f'spot_lx_ratio {ratio_lx:.9f} '
      f'flux_scaled_spot_lx {assumed_spot_lx:.9f} '
      f'observed_6000h_spot_lx {spot_lx[-1]:.9f} '
      f'prediction_error_percent {100*(assumed_spot_lx/spot_lx[-1]-1):.9f}')
print(f'sphere_up_vp_100h {uv[0,0]:.9f} {uv[0,1]:.9f} '
      f'sphere_up_vp_6000h {uv[1,0]:.9f} {uv[1,1]:.9f} '
      f'delta_uv_prime {duv:.9f}')
print(f'sphere_CCT_K {sphere_cct_K[0]:.0f} {sphere_cct_K[1]:.0f} '
      f'spot_CCT_K {spot_cct_K[0]:.0f} {spot_cct_K[-1]:.0f}')
assert np.all(np.diff(hours) > 0)
assert spot_lx[1] > spot_lx[0] and spot_lx[-1] < spot_lx[0]
assert abs(duv - .0117) < .0001
assert np.max(abs(lx_pred[1:-1] - spot_lx[1:-1])) > 63
assert 100*(assumed_spot_lx/spot_lx[-1]-1) > 11
assert np.allclose(sphere_lm/sphere_W, [67.0, 65.1], atol=.1)
print('checks passed')
