"""Explicit scene-linear display transforms; not a visual adaptation model."""
import numpy as np

def transform(rgb, exposure=1., mode='shoulder'):
    if exposure <= 0 or not np.isfinite(exposure):
        raise ValueError('exposure must be finite and positive')
    x = np.maximum(np.asarray(rgb, dtype=np.float64), 0) * exposure
    if not np.isfinite(x).all():
        raise ValueError('image must be finite')
    if mode == 'clip':
        return np.minimum(x, 1)
    if mode != 'shoulder':
        raise ValueError('unknown display transform')
    y = x @ np.array([0.2126, 0.7152, 0.0722])
    result = x / (1 + y[..., None])
    return result / np.maximum(1, np.max(result, axis=-1, keepdims=True))

def srgb_encode(linear):
    x = np.clip(linear, 0, 1)
    return np.where(x <= 0.0031308, 12.92*x, 1.055*x**(1/2.4)-0.055)

def pixels(rgb, exposure=1., mode='shoulder'):
    return np.uint8(np.clip(srgb_encode(transform(rgb, exposure, mode))*255 + .5, 0, 255))
