"""Readable reference implementation of every estimator in the report.

Written separately from the study's own (terse) scripts so that each can check the other.
Y has shape (parents, copies): the mean score of each trained copy over 128 evaluation episodes.
V has the same shape: the estimated sampling variance of each of those means.
Parents are the independent units. Copies of one parent are not independent of each other.
"""
import numpy as np


def within_variance(Y):
    """Average variance between copies of the same parent, including evaluation noise."""
    return Y.var(axis=1, ddof=1).mean()


def between_variance(Y):
    """Unbiased between-parent variance, from the one-way random-effects model."""
    return Y.mean(axis=1).var(ddof=1) - within_variance(Y) / Y.shape[1]


def spread(Y):
    """Between-parent standard deviation, set to zero if the variance estimate is negative."""
    return max(between_variance(Y), 0.0) ** 0.5


def fixed_share(Y, V):
    """F: share of the final variance explained by the parent, with evaluation noise removed."""
    b = between_variance(Y)
    return b / (b + within_variance(Y) - V.mean())


def prediction_gap(Y, V, prediction):
    """H: squared error of a prediction about the parents' true means, as a share of the same total."""
    b, w = between_variance(Y), within_variance(Y)
    error = ((Y.mean(axis=1) - prediction) ** 2).mean() - w / Y.shape[1]
    return error / (b + w - V.mean())


def between_covariance(A, B):
    """Between-parent covariance of scores at two times.

    Uses only products of *different* copies, so chance shared within one copy cancels.
    """
    m = A.shape[1]
    a, b = A - A.mean(), B - B.mean()
    all_pairs = a.sum(axis=1) * b.sum(axis=1)
    same_copy = (a * b).sum(axis=1)
    raw = (all_pairs - same_copy).mean() / (m * (m - 1))
    # centring on the sample grand mean loses one degree of freedom
    n = A.shape[0]
    across = np.cov(A.mean(axis=1), B.mean(axis=1))[0, 1]
    correction = across - (a.mean(axis=1) * b.mean(axis=1)).sum() / n
    return raw + correction


def persistence_slope(early, late):
    """Points of lead later per point of lead earlier: 1 kept, below 1 shrinking, above 1 growing."""
    return between_covariance(early, late) / between_variance(early)


def proportional_slope(early, late):
    """The same with each lead measured relative to the average score at that time."""
    return persistence_slope(early, late) * early.mean() / late.mean()


def matched_progress(full, quarter):
    """Difference in spread (quarter minus full) when both conditions have the same average score.

    Inputs have shape (times, parents, copies). Linear interpolation between scoring times, at the
    highest average that both conditions reach, divided by that average.
    """
    curves = [np.maximum.accumulate(x.mean(axis=(1, 2))) for x in (full, quarter)]
    level = min(curves[0][-1], curves[1][-1])
    at = [np.interp(level, c + np.arange(len(c)) * 1e-9, [spread(y) for y in x]) for c, x in zip(curves, (full, quarter))]
    return (at[1] - at[0]) / level


def bootstrap(statistic, parents, resamples=4000, seed=0):
    """Resample whole parents. `statistic` receives an index array."""
    rng = np.random.default_rng(seed)
    return np.array([statistic(i) for i in rng.integers(parents, size=(resamples, parents))])


def interval(samples):
    return np.percentile(samples, [2.5, 97.5], axis=0)
