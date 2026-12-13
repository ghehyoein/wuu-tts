"""The same reference-conditioned pitch targets for native and browser Praat."""
import numpy as np
from scipy.ndimage import gaussian_filter1d


def target(t, hz, tg, hg, reference, meal_lower):
    voiced = hz > 0
    mid = np.median(hz[voiced])
    base = np.median(hg[hg > 0])
    goal = reference * np.clip((base / 175.) ** .65, .84, 1.17)
    offset = np.clip(12 * np.log2(goal / mid), -3.2, 3.2)
    guidance = np.interp(t, tg[hg > 0], 12 * np.log2(hg[hg > 0] / base))
    shape = 12 * np.log2(np.maximum(hz, 1) / mid)
    trust = np.interp(t, tg, (hg > 0).astype(float))
    delta = offset + .35 * np.clip(guidance - shape, -4,4) * trust
    if meal_lower:
        delta -= 1.5
    return hz * 2 ** (gaussian_filter1d(delta, .8) / 12)
