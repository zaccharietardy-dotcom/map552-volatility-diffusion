"""Two simple scenario generators: Gaussian factors, and resampled past moves."""

from __future__ import annotations

import numpy as np


class PcaVar:
    """Next-day state = affine function of today's factors + Gaussian residual.

    Factors: the first n_factors principal components of standardised log-IV, plus the
    return. The full residual covariance is kept, so grid noise is reproduced too.
    """

    def __init__(self, ret, log_iv, n_factors: int = 5):
        self.mean, self.std = log_iv.mean(0), log_iv.std(0)
        z = (log_iv - self.mean) / self.std
        self.load = np.linalg.svd(z - z.mean(0), full_matrices=False)[2][:n_factors]
        x = self._design(ret[:-1], log_iv[:-1])
        y = np.column_stack([ret[1:], log_iv[1:]])
        self.coef = np.linalg.lstsq(x, y, rcond=None)[0]
        cov = np.cov((y - x @ self.coef).T)
        w, u = np.linalg.eigh(cov)
        self.root = u * np.sqrt(np.maximum(w, 0))

    def _design(self, ret, log_iv):
        f = ((log_iv - self.mean) / self.std) @ self.load.T
        return np.column_stack([np.ones(len(f)), f, ret])

    def sample(self, ret, log_iv, n: int, rng):
        mu = self._design(ret, log_iv) @ self.coef
        x = mu[:, None] + rng.standard_normal((len(mu), n, mu.shape[1])) @ self.root.T
        return x[..., 0], x[..., 1:]


class Historical:
    """Tomorrow = today's surface plus a one-day move drawn at random from the training path.

    No model and no conditioning on the level of volatility: a floor for any learned generator.
    """

    def __init__(self, ret, log_iv):
        self.ret, self.move = ret[1:], np.diff(log_iv, axis=0)

    def sample(self, ret, log_iv, n: int, rng):
        k = rng.integers(0, len(self.ret), (len(log_iv), n))
        return self.ret[k], log_iv[:, None] + self.move[k]
