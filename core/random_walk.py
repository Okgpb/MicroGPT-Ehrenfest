"""Ehrenfest urn model: N labelled balls moving between boxes A and B.

State X_t is the number of balls in box A at time t. At each step,
choose one of the N balls uniformly, then move it to the other box.
"""
from __future__ import annotations
from dataclasses import dataclass
from math import lgamma, log
import numpy as np

@dataclass(frozen=True)
class Trajectory:
    """states includes t=0; selected_ball_ids[k] is the 1-based ID moved at k."""
    states: np.ndarray
    selected_ball_ids: np.ndarray
    initial_a: int

@dataclass(frozen=True)
class EhrenfestModel:
    n: int

    def __post_init__(self):
        if not isinstance(self.n, (int, np.integer)) or self.n < 1:
            raise ValueError("n must be a positive integer")

    def _check_initial(self, initial_a):
        if not isinstance(initial_a, (int, np.integer)) or not 0 <= initial_a <= self.n:
            raise ValueError(f"initial_a must be an integer between 0 and {self.n}")

    @staticmethod
    def _check_steps(steps):
        if not isinstance(steps, (int, np.integer)) or steps < 0:
            raise ValueError("steps must be a nonnegative integer")

    def transition_matrix(self):
        """M[i,j] = Pr(X_(t+1)=j | X_t=i); p_(t+1) = p_t @ M."""
        m = np.zeros((self.n + 1, self.n + 1), dtype=float)
        for i in range(self.n + 1):
            if i > 0:
                m[i, i - 1] = i / self.n
            if i < self.n:
                m[i, i + 1] = (self.n - i) / self.n
        return m

    def stationary_distribution(self):
        """Binomial(N, 1/2). Stationary but not a fixed-time limit (period 2)."""
        n = self.n
        return np.array([
            np.exp(lgamma(n + 1) - lgamma(i + 1) - lgamma(n - i + 1) - n * log(2))
            for i in range(n + 1)
        ], dtype=float)

    def exact_distributions(self, initial_a, steps):
        """Master equation: return Pr(X_t=i), shape (steps+1, N+1)."""
        self._check_initial(initial_a)
        self._check_steps(steps)
        p = np.zeros((steps + 1, self.n + 1), dtype=float)
        p[0, initial_a] = 1.0
        down = np.arange(1, self.n + 1) / self.n
        up = np.arange(self.n, 0, -1) / self.n
        for t in range(steps):
            p[t + 1, :-1] = p[t, 1:] * down
            p[t + 1, 1:] += p[t, :-1] * up
        return p

    def expected_occupancy(self, initial_a, steps):
        """Exact E[X_t] = N/2 + (X_0-N/2)(1-2/N)^t."""
        self._check_initial(initial_a)
        self._check_steps(steps)
        t = np.arange(steps + 1, dtype=int)
        return self.n / 2 + (initial_a - self.n / 2) * (1 - 2 / self.n) ** t

    def sample_trajectory(self, steps, initial_a, rng):
        """Physically select a labelled ball uniformly and toggle membership."""
        self._check_initial(initial_a)
        self._check_steps(steps)
        in_a = np.zeros(self.n, dtype=bool)
        in_a[:initial_a] = True
        states = np.empty(steps + 1, dtype=np.int32)
        selected = np.empty(steps, dtype=np.int32)
        states[0] = initial_a
        x = initial_a
        for t in range(steps):
            k = int(rng.integers(self.n))
            if in_a[k]:
                x -= 1
            else:
                x += 1
            in_a[k] = not in_a[k]
            selected[t] = k + 1
            states[t + 1] = x
        return Trajectory(states, selected, initial_a)

    def sample_many(self, steps, initial_a, n_walks, rng):
        """Vectorized aggregate walk, equivalent in law to selecting labelled balls."""
        self._check_initial(initial_a)
        self._check_steps(steps)
        if not isinstance(n_walks, (int, np.integer)) or n_walks < 1:
            raise ValueError("n_walks must be a positive integer")
        paths = np.empty((n_walks, steps + 1), dtype=np.int32)
        paths[:, 0] = initial_a
        for t in range(steps):
            now = paths[:, t]
            up = rng.random(n_walks) < (self.n - now) / self.n
            paths[:, t + 1] = now + np.where(up, 1, -1)
        return paths

def empirical_distribution(values, n):
    """Normalize histogram over 0,...,N."""
    values = np.asarray(values)
    if values.size == 0:
        raise ValueError("Cannot estimate a distribution from empty data")
    if np.any((values < 0) | (values > n)):
        raise ValueError("Observed value outside 0,...,N")
    counts = np.bincount(values.astype(np.int64).ravel(), minlength=n + 1)
    return counts / counts.sum()

def total_variation(p, q):
    return float(0.5 * np.abs(np.asarray(p) - np.asarray(q)).sum())
