"""
Metrics from paper Section 3, "Emphasize sample complexity, not just final
performance":

  * final performance  - average reward per episode AFTER learning
  * sample complexity  - how long it takes to learn, e.g. the number of
                         episodes before a threshold average is exceeded
"""

from __future__ import annotations

import numpy as np


def moving_average(x, window: int = 100):
    """Trailing moving average. The first window-1 points use all episodes so far."""
    x = np.asarray(x, dtype=np.float64)
    c = np.cumsum(np.insert(x, 0, 0.0))
    out = np.empty_like(x)
    for i in range(len(x)):
        lo = max(0, i + 1 - window)
        out[i] = (c[i + 1] - c[lo]) / (i + 1 - lo)
    return out


def episodes_to_threshold(returns, threshold: float, window: int = 100):
    """First episode at which the average of the last `window` episodes >= threshold.

    Returns None if the threshold is never reached (only full windows count).
    """
    r = np.asarray(returns, dtype=np.float64)
    if len(r) < window:
        return None
    c = np.cumsum(np.insert(r, 0, 0.0))
    full = (c[window:] - c[:-window]) / window  # full[k] = mean(r[k : k+window])
    hits = np.flatnonzero(full >= threshold)
    return int(hits[0] + window) if hits.size else None


def timesteps_to_threshold(returns, lengths, threshold: float, window: int = 100):
    """Same as episodes_to_threshold, but counted in environment timesteps."""
    ep = episodes_to_threshold(returns, threshold, window)
    if ep is None:
        return None
    return int(np.asarray(lengths)[:ep].sum())


def summarize(values):
    """mean, std of a list that may contain None (= threshold not reached)."""
    vals = [v for v in values if v is not None]
    if not vals:
        return None, None, 0
    return float(np.mean(vals)), float(np.std(vals)), len(vals)
