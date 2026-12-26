import numpy as np

# Zong et al. 2021 Table 3: two matched-junction surrogates, relative to DC.
data=[('cool_white_1', .350,36.,0.0,-.3),('cool_white_2',1.000,54.,4.1,4.2)]
print('NIST Table 3, M-DCP versus DC: measured percentages')
print('device current_A T_set_C VF_match_pct peak_match_pct one_temperature_pct')
for name,i,t,v,p in data:
    print(f'{name} {i:.3f} {t:.1f} {v:+.3f} {p:+.3f} {0.:+.3f}')

# Two-component relative radiant flux at equal Tj: A constant blue + B(Tp).
# A+B(pulse)=1; phosphor pulse fraction f, quenching exp(-k*dT).
R=1+data[1][3]/100
loss=1-1/R
print('\nfit VF match 4.1%; prediction for peak-match 4.2% uses same LED, not independent validation')
print('phosphor_fraction quench_per_K delta_T_K predicted_VF_pct predicted_peak_pct residual_peak_pp')
for f,k in [(.50,.001),(.80,.001),(.50,.002),(.80,.002)]:
    dt=-np.log(1-loss/f)/k
    dc=(1-f)+f*np.exp(-k*dt)
    ratio=1/dc
    predicted=100*(ratio-1)
    residual=predicted-data[1][4]
    print(f'{f:.3f} {k:.4f} {dt:.3f} {predicted:+.3f} {predicted:+.3f} {residual:+.3f}')
    assert abs(ratio-R)<1e-12
    assert dt>0
print(f'fraction_minimum={loss:.6f}')
print(f'one_temperature_ratio={1.:.6f} measured_ratio_VF={R:.6f}')
assert abs((1+4.2/100)-R-.001)<1e-12
assert abs(100*(1/R-1)+3.938520653)<1e-6
print('assert: passed')
