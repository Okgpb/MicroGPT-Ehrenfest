"""Exact and simulated laws for finite, period-two nearest-neighbour chains."""

from dataclasses import dataclass

import numpy as np

from core.random_walk import EhrenfestModel


@dataclass(frozen=True)
class ReflectedWalk:
    n: int
    alpha_percent: int

    def __post_init__(self):
        if not isinstance(self.n, (int, np.integer)) or self.n < 1:
            raise ValueError("N must be a positive integer")
        if not isinstance(self.alpha_percent, (int, np.integer)) or not 0 < self.alpha_percent < 100:
            raise ValueError("alpha_percent must be an integer in [1, 99]")

    @property
    def alpha(self):
        return self.alpha_percent / 100

    def transition_matrix(self):
        matrix = np.zeros((self.n + 1, self.n + 1))
        interior = np.arange(1, self.n)
        matrix[interior, interior + 1] = self.alpha
        matrix[interior, interior - 1] = 1 - self.alpha
        matrix[0, 1] = matrix[self.n, self.n - 1] = 1
        return matrix

    def exact_distributions(self, start, steps):
        EhrenfestModel(self.n)._check_initial(start)
        EhrenfestModel._check_steps(steps)
        matrix = self.transition_matrix()
        probabilities = np.zeros((steps + 1, self.n + 1))
        probabilities[0, start] = 1
        up, down = matrix.diagonal(1), matrix.diagonal(-1)
        for t in range(steps):
            probabilities[t + 1, 1:] = probabilities[t, :-1] * up
            probabilities[t + 1, :-1] += probabilities[t, 1:] * down
        return probabilities

    def expected_occupancy(self, start, steps):
        return self.exact_distributions(start, steps) @ np.arange(self.n + 1)

    def stationary_distribution(self):
        matrix = self.transition_matrix()
        log_ratios = np.log(matrix.diagonal(1)) - np.log(matrix.diagonal(-1))
        log_weights = np.r_[0., log_ratios.cumsum()]
        weights = np.exp(log_weights - log_weights.max())
        return weights / weights.sum()


def law(run):
    return (EhrenfestModel(run.n) if run.alpha_percent is None
            else ReflectedWalk(run.n, run.alpha_percent))


def sample_paths(chain, starts, steps, rng):
    """Use shared time-major uniforms and apply the given chain's exact up probabilities."""
    starts = np.asarray(starts)
    EhrenfestModel._check_steps(steps)
    if (starts.ndim != 1 or not len(starts) or not np.issubdtype(starts.dtype, np.integer)
            or np.any((starts < 0) | (starts > chain.n))):
        raise ValueError("start states must be a nonempty integer vector in [0, N]")
    up = np.r_[chain.transition_matrix().diagonal(1), 0.]
    paths = np.empty((len(starts), steps + 1), dtype=np.min_scalar_type(chain.n))
    current = starts.astype(np.int64)
    paths[:, 0] = current
    for t in range(1, steps + 1):
        current += np.where(rng.random(len(current)) < up[current], 1, -1)
        paths[:, t] = current
    return paths


def wrong_parity(start, horizon, n):
    """States outside the exact fixed-time support, indexed over the full vocabulary."""
    return (np.arange(n + 1) - start - horizon) % 2 != 0
