"""一様な無限円柱の横向き放射: 光学深さと像内分布 (numpy のみ)。"""
import numpy as np

# R = 1 m、j = 1 W m^-3 sr^-1、吸収係数 alpha = tau/(2R)。
# 中心を通る光学深さ tau、背景ゼロ。管軸方向の端は無視。
R = 1.0
j = 1.0
b = np.linspace(-R, R, 200001)
length = 2 * np.sqrt(np.maximum(0, R * R - b * b))
print('| tau | 中心輝度 / 薄近似 | 線積分 / 薄近似 | 一様中心輝度の線積分誤差 | b=0.8R / 中心 |')
print('|---:|---:|---:|---:|---:|')
for tau in [0.01, 0.1, 0.5, 1.0, 2.0, 4.0, 10.0]:
    alpha = tau / (2 * R)
    intensity = -j / alpha * np.expm1(-alpha * length)
    center = -j / alpha * np.expm1(-tau)
    integrated = np.trapezoid(intensity, b)
    thin = j * np.pi * R * R
    ratio = integrated / thin
    flat_error = 2 * R * center / integrated - 1
    edge = -np.expm1(-0.6 * tau) / -np.expm1(-tau)
    print(f'| {tau:.2f} | {center/(2*j*R):.6f} | {ratio:.6f} | {100*flat_error:.3f}% | {edge:.6f} |')
    assert 0 < ratio <= 1 and center <= 2*j*R
    assert abs(intensity[len(b)//2] - center) < 1e-12
    # 線積分を独立な角度積分でも検算する。
    theta = np.linspace(-np.pi/2, np.pi/2, 200001)
    angular = np.trapezoid(-j/alpha*np.expm1(-tau*np.cos(theta))*R*np.cos(theta), theta)
    assert abs(integrated-angular) / angular < 1e-7
    if tau == 0.01:
        assert abs(ratio - 1) < 0.005
    if tau == 10:
        assert edge > 0.99 and flat_error < 0.03
