import numpy as np

# Synthetic luminances; the threshold is an illustrative assumption, not human data.
background = 5.0
target = 5.2
veils = np.array([0.0, 2.5, 5.0, 10.0])
threshold = 0.018
contrast = (target - background) / (background + veils)
reference = (target - background) / background
scaled = (10.0 * (target + veils) - 10.0 * (background + veils)) / (10.0 * (background + veils))
assert np.allclose(contrast, scaled, rtol=1e-13, atol=1e-15)
assert np.allclose(contrast / reference, background / (background + veils))
assert contrast[0] > threshold and contrast[-1] < threshold
print('veil_cd_m2 weber_contrast relative_to_no_veil above_assumed_threshold')
for v, c in zip(veils, contrast):
    print(f'{v:10.2f} {c:14.9f} {c/reference:19.9f} {int(c > threshold):23d}')
print('exposure  background_display target_display display_weber')
for exposure in (0.1, 0.19, 0.2, 0.21):
    bg = min(exposure * background, 1.0)
    fg = min(exposure * target, 1.0)
    displayed = (fg - bg) / bg
    print(f'{exposure:8.2f} {bg:19.9f} {fg:14.9f} {displayed:13.9f}')
    if exposure == 0.21:
        assert bg == fg == 1.0 and displayed == 0
assert np.isclose(contrast[0], 0.04)
huge = 1e17
naive = ((target + huge) - (background + huge)) / (background + huge)
factored = (target - background) / (background + huge)
assert naive == 0.0 and factored > 0.0
print(f'float64_veil_1e17 naive={naive:.9e} factored={factored:.9e}')
print('assert: passed')
