"""P(over) for a line from its projection and residual distribution, as in the notebook's line_probabilities."""
import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import nbinom, poisson


def count_over_probability(mu, line, alpha):
    """Whole-number lines can push, so P(over) = P(Y > line) / P(Y != line)."""
    def cdf(k):
        if alpha > 0:
            size = 1.0 / alpha
            return nbinom.cdf(k, size, size / (size + mu))
        return poisson.cdf(k, mu)
    above, below = 1.0 - cdf(np.floor(line)), cdf(np.ceil(line) - 1)
    total = above + below
    return np.where(total > 0, above / np.where(total > 0, total, 1.0), np.nan)


def raw_p_over(frame, models):
    """Uncalibrated P(over) of frame['line_score'] from each row's projection and residual distribution."""
    p_over = np.full(len(frame), np.nan)
    predicted = frame['predicted_stat'].to_numpy(float)
    mean = frame['validation_residual_mean'].to_numpy(float)
    sigma = frame['validation_residual_std'].to_numpy(float)
    line = frame['line_score'].to_numpy(float)
    bins = frame['residual_bin'].to_numpy(float)
    keys = frame['line_model'].to_numpy(object)
    with np.errstate(invalid='ignore', divide='ignore'):
        threshold = (line - predicted - mean) / sigma
    for key in pd.unique(keys[pd.notna(keys)]):
        model = models.get(key)
        rows = (keys == key) & np.isfinite(predicted) & np.isfinite(line)
        if model is None or not rows.any():
            continue
        if model['kind'] == 'count':
            mu = np.maximum(predicted[rows] * model['factor'], 1e-6)
            p_over[rows] = count_over_probability(mu, line[rows], model['alpha'])
        elif model['kind'] == 'normal':
            usable = rows & np.isfinite(threshold)
            p_over[usable] = ndtr(-threshold[usable])
        else:
            for number, values in enumerate(model['bins']):
                selection = rows & np.isfinite(threshold) & (bins == number)
                z = np.asarray(values, dtype=float)
                p_over[selection] = 1.0 - np.searchsorted(z, threshold[selection], side='right') / len(z)
    return p_over
